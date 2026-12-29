"""ECHO v6.3 NC-boost Task 1, Part B: real antibody-antigen co-crystal interface audit
for the 20 redesigned clinical mAbs.

Discovery (public RCSB PDB only; no fabrication):
  1. exact INN full-text search  -> https://search.rcsb.org/rcsbsearch/v2/query (full_text)
  2. VH sequence search, identity_cutoff=0.95 -> same API (sequence service)
  3. RCSB GraphQL metadata (title, resolution, entities, auth chains, entity seqs)
  4. local sequence-identity verification: a candidate counts only if the PDB has
     a VH entity and a VL entity each >=95% identical to the WT refold VH/VL
     (identity/query length; local Smith-Waterman), plus >=1 non-antibody polymer
     (antigen) entity.
  5. PDB files are downloaded to results/echo_v63_nc_boost/cocrystal_pdbs/.
  6. antibody H/L chains are identified by >=95% sequence identity; antigen
     chains are all remaining polymer chains.  Each of the 5 actual mutated
     residues (WT sequence; sequential PDB index derived from the WT->mutant
     sequence diff, not from the gapped phase3 label number) is mapped onto the
     co-crystal antibody chain by global pairwise sequence alignment.
  7. min heavy-atom Euclidean distance from the mapped WT residue to any antigen
     heavy atom is classified: <4.5 A Direct Antigen Contact; 4.5-8.0 A
     Near-Interface; >=8.0 A Distal Outer Surface.

Primary co-crystal per mAb (pre-registered rule): among valid co-crystals prefer
  exact WT variable domains (VH & VL identity >=99.5%) > protein antigen >
  full Fab (VH+CH1 / VL+CL) > lowest resolution > PDB ID.  Every other valid
  co-crystal is reported as a sensitivity alternate.

Outputs:
  results/echo_v63_nc_boost/task1_cocrystal_interface_audit.csv  (100 mutation rows: 20 mAbs x 5)
  results/echo_v63_nc_boost/task1_cocrystal_per_mab.csv          (20-row per-mAb table)
  results/echo_v63_nc_boost/task1_summary.json                   (updated "cocrystal_audit")
  results/echo_v63_nc_boost/PROGRESS_LOG.md                      (append)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from Bio import Align

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from task1_common import (  # noqa: E402
    OUT,
    ROOT,
    assert_core,
    clean,
    log,
    rel,
    utc_now,
    write_json,
)
from task1_fig6_independent_audit import (  # noqa: E402
    P3_CSV,
    REFOLD_DIR,
    diff_chains,
    map_listed_to_seqpos,
    parse_mutation_label,
    parse_pdb,
)

COC_DIR = OUT / "cocrystal_pdbs"
FULLTEXT_JSON = OUT / "_rcsb_fulltext_hits.json"
SEQ_JSON = OUT / "_rcsb_seq_hits.json"
META_JSON = OUT / "_cocrystal_entry_meta.json"
AUDIT_CSV = OUT / "task1_cocrystal_interface_audit.csv"
PERMAB_CSV = OUT / "task1_cocrystal_per_mab.csv"
SUMMARY_JSON = OUT / "task1_summary.json"
DISCOVERY_LOG = OUT / "_cocrystal_audit_discovery.json"

RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_GRAPHQL = "https://data.rcsb.org/graphql"
RCSB_DOWNLOAD = "https://files.rcsb.org/download/{pdb_id}.pdb"

DIRECT_CUT = 4.5
NEAR_CUT = 8.0
AA20 = set("ACDEFGHIKLMNPQRSTVWY")

_AL = Align.PairwiseAligner()
_AL.mode = "local"
_AL.match_score = 2
_AL.mismatch_score = -1
_AL.open_gap_score = -10
_AL.extend_gap_score = -0.5


# ---------------------------------------------------------------------------
# RCSB discovery helpers
# ---------------------------------------------------------------------------
def _post(url, payload, timeout=90, retries=4):
    last = None
    for k in range(retries):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            if r.status_code in (200, 204):
                return r
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"RCSB POST failed after {retries} tries: {last}")


def rcsb_fulltext(name):
    q = {"query": {"type": "terminal", "service": "full_text", "parameters": {"value": name}},
         "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 100}}}
    r = _post(RCSB_SEARCH, q)
    if r.status_code == 204:
        return []
    return [x["identifier"] for x in r.json().get("result_set", [])]


def rcsb_seq_search(seq, identity_cutoff=0.95):
    q = {"query": {"type": "terminal", "service": "sequence",
                   "parameters": {"evalue_cutoff": 1, "identity_cutoff": identity_cutoff,
                                  "sequence_type": "protein", "value": str(seq)}},
         "return_type": "polymer_entity",
         "request_options": {"paginate": {"start": 0, "rows": 200}}}
    r = _post(RCSB_SEARCH, q)
    if r.status_code == 204:
        return []
    return [(x["identifier"], x["score"]) for x in r.json().get("result_set", [])]


def gql_entries(ids):
    """Fetch entry metadata for a list of PDB IDs (batched)."""
    q = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id struct{title}
      rcsb_entry_info{resolution_combined experimental_method}
      polymer_entities{rcsb_polymer_entity{pdbx_description}
        rcsb_polymer_entity_container_identifiers{auth_asym_ids entity_id}
        entity_poly{pdbx_seq_one_letter_code_can}}}}"""
    out = {}
    ids = list(ids)
    for i in range(0, len(ids), 60):
        batch = ids[i:i + 60]
        r = _post(RCSB_GRAPHQL, {"query": q, "variables": {"ids": batch}}, timeout=120)
        j = r.json()
        if "errors" in j:
            raise RuntimeError(f"GraphQL errors: {j['errors'][:2]}")
        for e in j["data"]["entries"]:
            out[e["rcsb_id"]] = e
    return out


def refresh_discovery(antibodies, wt_seqs):
    """Query RCSB full-text (INN) + VH/VL sequence search; save caches."""
    full, seqh = {}, {}
    for ab in antibodies:
        full[ab] = rcsb_fulltext(ab)
        seqh[ab] = {}
        for ch in ("H", "L"):
            try:
                seqh[ab][ch] = {"total": None, "hits": rcsb_seq_search(wt_seqs[ab][ch])}
                seqh[ab][ch]["total"] = len(seqh[ab][ch]["hits"])
            except Exception as e:  # noqa: BLE001
                seqh[ab][ch] = {"error": f"{type(e).__name__}: {e}"}
            time.sleep(0.25)
        log(f"RCSB discovery {ab}: fulltext={full[ab]} VH={len(seqh[ab]['H'].get('hits', []))}")
    FULLTEXT_JSON.write_text(json.dumps(full, indent=1), encoding="utf-8")
    SEQ_JSON.write_text(json.dumps(seqh, indent=1), encoding="utf-8")
    return full, seqh


# ---------------------------------------------------------------------------
# Sequence alignment
# ---------------------------------------------------------------------------
def local_identity(q, t):
    """Local alignment of query q against target t -> identity over q length."""
    if not q or not t:
        return {"identities": 0, "aligned": 0, "ident_q": 0.0, "ident_aln": 0.0, "coverage": 0.0}
    aln = _AL.align(q, t)[0]
    c = aln.counts()
    return {"identities": int(c.identities), "aligned": int(c.aligned),
            "ident_q": float(c.identities) / len(q),
            "ident_aln": float(c.identities) / max(1, int(c.aligned)),
            "coverage": float(c.aligned) / len(q)}


_GLOBAL_AL = Align.PairwiseAligner()
_GLOBAL_AL.mode = "global"
_GLOBAL_AL.match_score = 2
_GLOBAL_AL.mismatch_score = -1
_GLOBAL_AL.open_gap_score = -10
_GLOBAL_AL.extend_gap_score = -0.5


def map_wt_to_target(wt, target):
    """Map WT 1-based residue index -> target 0-based index (global alignment)."""
    aln = _GLOBAL_AL.align(str(wt), str(target))[0]
    idx = aln.indices
    m = {}
    for c in range(idx.shape[1]):
        i, j = int(idx[0, c]), int(idx[1, c])
        if i >= 0 and j >= 0:
            m[i + 1] = j
    return m


# ---------------------------------------------------------------------------
def _entry_matches(entry, wt_vh, wt_vl):
    """Find the best VH and VL entity matches in entry metadata."""
    ents = entry.get("polymer_entities") or []

    def best(q):
        b = None
        for pe in ents:
            eid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
            auth = pe["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"]
            s = (pe["entity_poly"]["pdbx_seq_one_letter_code_can"] or "").replace("\n", "")
            r = local_identity(q, s)
            r.update({"entity_id": eid, "auth_asym_ids": list(auth), "entity_len": len(s),
                      "description": pe["rcsb_polymer_entity"]["pdbx_description"], "entity_seq": s})
            if b is None or r["ident_q"] > b["ident_q"]:
                b = r
        return b

    return best(wt_vh), best(wt_vl)


def _is_protein(seq):
    return bool(seq) and set(str(seq)) <= AA20


def classify(d):
    if d is None or not np.isfinite(d):
        return "UNMAPPED"
    if d < DIRECT_CUT:
        return "Direct Antigen Contact"
    if d < NEAR_CUT:
        return "Near-Interface"
    return "Distal Outer Surface"


# ---------------------------------------------------------------------------
def analyse_cocrystal(pdb_id, entry, wt_vh, wt_vl, mutmaps, wt_seqs, ab):
    """Download + parse one co-crystal PDB; map all 5 mutated residues; distances."""
    path = COC_DIR / f"{pdb_id}.pdb"
    if not path.exists() or path.stat().st_size < 1000:
        r = requests.get(RCSB_DOWNLOAD.format(pdb_id=pdb_id), timeout=90)
        if r.status_code != 200 or len(r.text) < 1000:
            raise RuntimeError(f"PDB download failed {pdb_id}: HTTP {r.status_code}")
        path.write_text(r.text, encoding="utf-8")
    parsed = parse_pdb(str(path))
    seqs = parsed["seqs"]
    # identify antibody chains by sequence identity on the actual PDB chains
    heavy_chains, light_chains = [], []
    for ch, s in seqs.items():
        rh = local_identity(wt_vh, s)
        rl = local_identity(wt_vl, s)
        # chain identity: >=95% identity over aligned columns and >=85% WT coverage
        # (some co-crystal chains have unresolved terminal residues, e.g. 5CSZ H
        # lacks Gln1, 5NGV H lacks Gln1 and the C-terminal tag)
        if rh["ident_aln"] >= 0.95 and rh["aligned"] >= 0.85 * len(wt_vh):
            heavy_chains.append(ch)
        if rl["ident_aln"] >= 0.95 and rl["aligned"] >= 0.85 * len(wt_vl):
            light_chains.append(ch)
    heavy_chains = sorted(set(heavy_chains))
    light_chains = sorted(set(light_chains))
    if not heavy_chains or not light_chains:
        raise RuntimeError(f"cocrystal {pdb_id}: antibody chains not found by sequence (H={heavy_chains}, L={light_chains})")
    ab_chains = set(heavy_chains) | set(light_chains)
    antigen_chains = [ch for ch in seqs if ch not in ab_chains]
    if not antigen_chains:
        raise RuntimeError(f"cocrystal {pdb_id}: no antigen chains after removing antibody chains")

    # residue index: (chain, 0-based position in parsed chain) -> residue dict
    by_chain = {ch: [] for ch in seqs}
    for res in parsed["residues"]:
        by_chain[res["chain"]].append(res)
    antigen_atoms = []  # (chain, resseq, icode, resname, atomname, xyz)
    for ch in antigen_chains:
        for res in by_chain[ch]:
            for nm, el, xyz in res["atoms"]:
                antigen_atoms.append((ch, res["resseq"], res["icode"], res["resname"], nm, np.asarray(xyz, float)))
    if not antigen_atoms:
        raise RuntimeError(f"cocrystal {pdb_id}: antigen has no heavy atoms")
    A = np.asarray([a[5] for a in antigen_atoms], float)

    # interface contact check: any antibody heavy atom within 4.5 A of antigen?
    ab_atoms = []
    for ch in sorted(ab_chains):
        for res in by_chain[ch]:
            for nm, el, xyz in res["atoms"]:
                ab_atoms.append(np.asarray(xyz, float))
    ab_atoms = np.asarray(ab_atoms, float)
    from scipy.spatial import cKDTree

    d_ab, _ = cKDTree(A).query(ab_atoms, k=1)
    interface_min = float(d_ab.min())

    # map WT chain to each antibody replica chain
    maps = {"H": {}, "L": {}}
    for ch in heavy_chains:
        maps["H"][ch] = map_wt_to_target(wt_vh, seqs[ch])
    for ch in light_chains:
        maps["L"][ch] = map_wt_to_target(wt_vl, seqs[ch])

    rows = []
    for m in mutmaps[ab]:
        wt_ch = m["chain"]
        pos = m["seq_pos"]  # 1-based sequential index in WT PDB chain
        wt_aa = m["wt"]
        per_replica = []
        for ch in (heavy_chains if wt_ch == "H" else light_chains):
            j = maps[wt_ch][ch].get(pos)
            if j is None:
                per_replica.append({"replica": ch, "mapped": False, "reason": "gap_in_alignment"})
                continue
            res = by_chain[ch][j]
            if res["aa1"] != wt_aa:
                per_replica.append({"replica": ch, "mapped": False, "reason": f"aa_mismatch:{res['aa1']}!={wt_aa}"})
                continue
            atoms = res["atoms"]
            coords = np.asarray([a[2] for a in atoms], float)
            dmat = np.linalg.norm(coords[:, None, :] - A[None, :, :], axis=2)
            k = np.unravel_index(np.argmin(dmat), dmat.shape)
            dmin = float(dmat[k])
            sc_idx = [i for i, a in enumerate(atoms) if a[0] not in ("N", "CA", "C", "O", "OXT")]
            dsc = float(dmat[sc_idx].min()) if sc_idx else dmin
            an = antigen_atoms[k[1]]
            per_replica.append({
                "replica": ch, "mapped": True, "cocrystal_resseq": int(res["resseq"]),
                "cocrystal_icode": res["icode"], "cocrystal_aa": res["aa1"],
                "cocrystal_chain": ch, "min_dist_A": dmin, "min_dist_sidechain_A": dsc,
                "nearest_antigen_chain": an[0], "nearest_antigen_resseq": int(an[1]),
                "nearest_antigen_resname": an[3], "nearest_antigen_atom": an[4],
                "nearest_residue_atom": atoms[int(k[0])][0],
            })
        good = [p for p in per_replica if p.get("mapped")]
        if good:
            bestp = min(good, key=lambda p: p["min_dist_A"])
            dmin = bestp["min_dist_A"]
            dsc = bestp["min_dist_sidechain_A"]
            cls = classify(dmin)
            cls_sc = classify(dsc)
            rows.append({
                "antibody": ab, "pdb_id": pdb_id, "listed_label": m["label"],
                "seqpos_label": m["seqpos_label"], "wt_aa": wt_aa, "mut_aa": m["mut"],
                "status": "MAPPED", "mapping_status": "mapped",
                "cocrystal_chain": bestp["cocrystal_chain"],
                "cocrystal_resseq": bestp["cocrystal_resseq"],
                "cocrystal_icode": bestp["cocrystal_icode"],
                "cocrystal_aa": bestp["cocrystal_aa"],
                "min_dist_A": dmin, "min_dist_sidechain_A": dsc,
                "nearest_antigen_chain": bestp["nearest_antigen_chain"],
                "nearest_antigen_resseq": bestp["nearest_antigen_resseq"],
                "nearest_antigen_resname": bestp["nearest_antigen_resname"],
                "nearest_antigen_atom": bestp["nearest_antigen_atom"],
                "nearest_residue_atom": bestp["nearest_residue_atom"],
                "classification": cls, "classification_sidechain": cls_sc,
                "direct_lt_4p5": bool(dmin < DIRECT_CUT),
                "ge_4p5_avoids_direct": bool(dmin >= DIRECT_CUT),
                "n_replicas_mapped": len(good),
                "replica_min_dists": ";".join(f"{p['replica']}:{p['min_dist_A']:.2f}" for p in good),
            })
        else:
            rows.append({
                "antibody": ab, "pdb_id": pdb_id, "listed_label": m["label"],
                "seqpos_label": m["seqpos_label"], "wt_aa": wt_aa, "mut_aa": m["mut"],
                "status": "UNMAPPED", "mapping_status": ";".join(
                    f"{p['replica']}:{p.get('reason', '?')}" for p in per_replica),
                "classification": "UNMAPPED", "classification_sidechain": "UNMAPPED",
                "direct_lt_4p5": None, "ge_4p5_avoids_direct": None,
            })

    mapped = [r for r in rows if r["status"] == "MAPPED"]
    dd = np.asarray([r["min_dist_A"] for r in mapped], float)
    counts = {
        "n_mutations": len(rows), "n_mapped": len(mapped),
        "n_direct": int(sum(r["classification"] == "Direct Antigen Contact" for r in mapped)),
        "n_near": int(sum(r["classification"] == "Near-Interface" for r in mapped)),
        "n_distal": int(sum(r["classification"] == "Distal Outer Surface" for r in mapped)),
    }
    counts["n_ge_4p5"] = counts["n_near"] + counts["n_distal"]
    counts["frac_ge_4p5"] = counts["n_ge_4p5"] / counts["n_mapped"] if counts["n_mapped"] else None
    counts["frac_direct"] = counts["n_direct"] / counts["n_mapped"] if counts["n_mapped"] else None
    counts["mean_min_dist_A"] = float(dd.mean()) if len(dd) else None
    counts["median_min_dist_A"] = float(np.median(dd)) if len(dd) else None
    counts["min_dist_A"] = float(dd.min()) if len(dd) else None
    counts["max_dist_A"] = float(dd.max()) if len(dd) else None
    # sidechain sensitivity
    counts["n_direct_sidechain"] = int(sum(r["classification_sidechain"] == "Direct Antigen Contact" for r in mapped))

    ent_meta = {
        "pdb_id": pdb_id,
        "title": entry["struct"]["title"] if entry.get("struct") else None,
        "resolution_A": (entry.get("rcsb_entry_info", {}).get("resolution_combined") or [None])[0],
        "method": entry.get("rcsb_entry_info", {}).get("experimental_method"),
        "heavy_chains": heavy_chains, "light_chains": light_chains, "antigen_chains": antigen_chains,
        "antigen_chain_seqs": {ch: seqs[ch] for ch in antigen_chains},
        "interface_min_dist_A": interface_min,
        "interface_has_contact_lt_4p5": bool(interface_min < DIRECT_CUT),
        "n_atoms_antigen": int(len(A)),
    }
    return {"pdb_id": pdb_id, "meta": ent_meta, "rows": rows, "counts": counts}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-discovery", action="store_true", help="re-run RCSB searches")
    args = ap.parse_args()
    t0 = time.time()
    h_start = assert_core("start")
    log("START Part B co-crystal interface audit (20 INNs, RCSB); core_sha_start=" + h_start[:16] + "...")
    OUT.mkdir(parents=True, exist_ok=True)

    p3 = pd.read_csv(P3_CSV)
    listed_by_ab = dict(zip(p3["antibody"].astype(str), p3["mutations"].astype(str)))
    antibodies = sorted(listed_by_ab)
    assert len(antibodies) == 20
    wt_seqs, mut_seqs, mutmaps = {}, {}, {}
    for ab in antibodies:
        wt_seqs[ab] = parse_pdb(str(REFOLD_DIR / f"{ab}_wt_refolded.pdb"))["seqs"]
        mut_seqs[ab] = parse_pdb(str(REFOLD_DIR / f"{ab}_redesign_refolded.pdb"))["seqs"]
        listed = [parse_mutation_label(x) for x in listed_by_ab[ab].split(",")]
        mutmaps[ab] = map_listed_to_seqpos(listed, diff_chains(wt_seqs[ab], mut_seqs[ab]))
    log("loaded WT/mutant refold sequences and 20x5 actual mutation sites")

    # ---------------- discovery ----------------
    if args.refresh_discovery or not FULLTEXT_JSON.exists() or not SEQ_JSON.exists():
        full, seqh = refresh_discovery(antibodies, wt_seqs)
    else:
        full = json.loads(FULLTEXT_JSON.read_text(encoding="utf-8"))
        seqh = json.loads(SEQ_JSON.read_text(encoding="utf-8"))
    cand_ids = set()
    for ab in antibodies:
        cand_ids.update(full.get(ab, []))
        for ch in ("H", "L"):
            for ident, _score in (seqh.get(ab, {}).get(ch) or {}).get("hits", []):
                cand_ids.add(ident.split("_")[0])
    log(f"discovery: fulltext hits + VH/VL sequence hits -> {len(cand_ids)} candidate entries")
    meta = {}
    if META_JSON.exists():
        try:
            meta = json.loads(META_JSON.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    missing = [i for i in sorted(cand_ids) if i not in meta]
    if missing:
        log(f"fetching RCSB GraphQL metadata for {len(missing)} entries")
        meta.update(gql_entries(missing))
        META_JSON.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    assert all(i in meta for i in cand_ids), "missing metadata for candidates"

    # ---------------- metadata-level candidate classification ----------------
    discovery = {"per_antibody": {}, "cocrystal_candidates": [], "fab_only_entries": []}
    for ab in antibodies:
        wt_vh, wt_vl = wt_seqs[ab]["H"], wt_seqs[ab]["L"]
        rec = {"fulltext_hits": full.get(ab, []),
               "vh_seq_hits": [h[0] for h in (seqh.get(ab, {}).get("H") or {}).get("hits", [])],
               "vl_seq_hits_n": len((seqh.get(ab, {}).get("L") or {}).get("hits", [])),
               "cocrystal_candidates": [], "fab_only_candidates": []}
        for eid in sorted(cand_ids):
            e = meta[eid]
            vh, vl = _entry_matches(e, wt_vh, wt_vl)
            abmatch = (vh and vl and vh["ident_q"] >= 0.95 and vl["ident_q"] >= 0.95)
            if not abmatch:
                continue
            ab_ent_ids = {vh["entity_id"], vl["entity_id"]}
            other = []
            for pe in e.get("polymer_entities") or []:
                cid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
                if cid in ab_ent_ids:
                    continue
                s = (pe["entity_poly"]["pdbx_seq_one_letter_code_can"] or "").replace("\n", "")
                if len(s) >= 2:
                    other.append({"entity_id": cid,
                                  "auth_asym_ids": list(pe["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"]),
                                  "description": pe["rcsb_polymer_entity"]["pdbx_description"],
                                  "len": len(s), "seq": s, "is_protein": _is_protein(s)})
            item = {"pdb_id": eid, "title": (e.get("struct") or {}).get("title"),
                    "resolution_A": (e.get("rcsb_entry_info", {}).get("resolution_combined") or [None])[0],
                    "vh_ident_q": round(vh["ident_q"], 4), "vl_ident_q": round(vl["ident_q"], 4),
                    "vh_entity_len": vh["entity_len"], "vl_entity_len": vl["entity_len"],
                    "vh_entity_id": vh["entity_id"], "vl_entity_id": vl["entity_id"],
                    "antigen_entities": other}
            if other:
                rec["cocrystal_candidates"].append(eid)
                discovery["cocrystal_candidates"].append({**item, "antibody": ab})
            else:
                rec["fab_only_candidates"].append(eid)
                discovery["fab_only_entries"].append({**item, "antibody": ab})
        discovery["per_antibody"][ab] = rec
        log(f"  {ab}: co-crystal candidates={rec['cocrystal_candidates']} fab-only={rec['fab_only_candidates']}")

    # per-antibody co-crystal candidate entries (metadata match, before PDB contact check)
    cand_by_ab = {ab: discovery["per_antibody"][ab]["cocrystal_candidates"] for ab in antibodies}
    all_coc = sorted({e for v in cand_by_ab.values() for e in v})
    log(f"downloading/analysing {len(all_coc)} candidate co-crystal entries from RCSB")
    COC_DIR.mkdir(parents=True, exist_ok=True)
    analysis = {}
    errors = {}
    for eid in all_coc:
        try:
            # find which antibody this candidate belongs to (unique by VH identity)
            ab = next(a for a in antibodies if eid in cand_by_ab[a])
            res = analyse_cocrystal(eid, meta[eid], wt_seqs[ab]["H"], wt_seqs[ab]["L"], mutmaps, wt_seqs, ab)
            analysis[eid] = {"antibody": ab, **res}
            c = res["counts"]
            log(f"  {eid} ({ab}) valid={res['meta']['interface_has_contact_lt_4p5']} "
                f"mapped={c['n_mapped']} direct={c['n_direct']} near={c['n_near']} distal={c['n_distal']} "
                f"interface_min={res['meta']['interface_min_dist_A']:.2f}A")
        except Exception as e:  # noqa: BLE001
            errors[eid] = f"{type(e).__name__}: {e}"
            log(f"  {eid} FAILED: {errors[eid]}")

    # mark candidates with no antibody-antigen contact as invalid
    valid = {eid: a for eid, a in analysis.items() if a["meta"]["interface_has_contact_lt_4p5"]}

    def _full_fab(a):
        m = a["meta"]
        # from metadata: separate VH/VL entities and both longer than variable domain
        c = next(x for x in discovery["cocrystal_candidates"] if x["pdb_id"] == a["pdb_id"])
        return (c["vh_entity_id"] != c["vl_entity_id"]
                and c["vh_entity_len"] > len(wt_seqs[a["antibody"]]["H"]) + 20
                and c["vl_entity_len"] > len(wt_seqs[a["antibody"]]["L"]) + 20)

    def _protein_antigen(a):
        c = next(x for x in discovery["cocrystal_candidates"] if x["pdb_id"] == a["pdb_id"])
        return all(e["is_protein"] for e in c["antigen_entities"]) if c["antigen_entities"] else False

    def _exact(a):
        c = next(x for x in discovery["cocrystal_candidates"] if x["pdb_id"] == a["pdb_id"])
        return c["vh_ident_q"] >= 0.995 and c["vl_ident_q"] >= 0.995

    primary = {}
    alternates = {}
    for ab in antibodies:
        vc = [eid for eid in cand_by_ab[ab] if eid in valid]
        if not vc:
            primary[ab] = None
            alternates[ab] = []
            continue
        vc_sorted = sorted(vc, key=lambda eid: (
            not _exact(valid[eid]), not _protein_antigen(valid[eid]), not _full_fab(valid[eid]),
            (valid[eid]["meta"]["resolution_A"] if valid[eid]["meta"]["resolution_A"] is not None else 999.0),
            eid))
        primary[ab] = vc_sorted[0]
        alternates[ab] = vc_sorted[1:]

    # ---------------- assemble mutation-level and per-mAb tables ----------------
    mut_rows = []
    mab_rows = []
    for ab in antibodies:
        pe = primary[ab]
        # all 100 mutation rows (5 per mAb); NOT_AVAILABLE rows for mAbs without co-crystal
        if pe is None:
            for m in mutmaps[ab]:
                mut_rows.append({
                    "antibody": ab, "pdb_id": "", "listed_label": m["label"], "seqpos_label": m["seqpos_label"],
                    "wt_aa": m["wt"], "mut_aa": m["mut"], "status": "NOT_AVAILABLE",
                    "mapping_status": "no_public_cocrystal_matching_INN_or_VH95",
                    "classification": "NOT_AVAILABLE", "classification_sidechain": "NOT_AVAILABLE",
                    "direct_lt_4p5": None, "ge_4p5_avoids_direct": None,
                })
            mab_rows.append({
                "antibody": ab, "cocrystal_status": "NOT_AVAILABLE", "pdb_id": "",
                "n_mutations": 5, "n_mapped": 0, "n_direct": 0, "n_near": 0, "n_distal": 0,
                "n_ge_4p5": 0, "frac_ge_4p5": None, "frac_direct": None,
                "selection_reason": "no PDB entry with VH and VL each >=95% identical to WT and a non-antibody polymer antigen; "
                                    "exact INN full-text search and RCSB VH/VL sequence search (identity_cutoff=0.95) returned no co-crystal",
            })
            continue
        a = valid[pe]
        c = a["counts"]
        # replace this antibody's rows with the primary co-crystal's per-mutation rows (all 5 present)
        for r in a["rows"]:
            rr = dict(r)
            rr["pdb_id"] = pe
            rr["primary_cocrystal"] = True
            mut_rows.append(rr)
        for m in mutmaps[ab]:
            if not any(x["listed_label"] == m["label"] for x in a["rows"]):
                mut_rows.append({"antibody": ab, "pdb_id": pe, "listed_label": m["label"],
                                 "seqpos_label": m["seqpos_label"], "wt_aa": m["wt"], "mut_aa": m["mut"],
                                 "status": "UNMAPPED", "classification": "UNMAPPED",
                                 "direct_lt_4p5": None, "ge_4p5_avoids_direct": None, "primary_cocrystal": True})
        alts = []
        for ae in alternates[ab]:
            aa = valid[ae]
            alts.append({"pdb_id": ae, "resolution_A": aa["meta"]["resolution_A"],
                         "title": aa["meta"]["title"], "n_mapped": aa["counts"]["n_mapped"],
                         "n_direct": aa["counts"]["n_direct"], "n_near": aa["counts"]["n_near"],
                         "n_distal": aa["counts"]["n_distal"], "frac_ge_4p5": aa["counts"]["frac_ge_4p5"]})
        mab_rows.append({
            "antibody": ab, "cocrystal_status": "COCRYSTAL_FOUND", "pdb_id": pe,
            "title": a["meta"]["title"], "resolution_A": a["meta"]["resolution_A"], "method": a["meta"]["method"],
            "heavy_chains": ";".join(a["meta"]["heavy_chains"]), "light_chains": ";".join(a["meta"]["light_chains"]),
            "antigen_chains": ";".join(a["meta"]["antigen_chains"]),
            "n_mutations": c["n_mutations"], "n_mapped": c["n_mapped"],
            "n_direct": c["n_direct"], "n_near": c["n_near"], "n_distal": c["n_distal"],
            "n_ge_4p5": c["n_ge_4p5"], "frac_ge_4p5": c["frac_ge_4p5"], "frac_direct": c["frac_direct"],
            "mean_min_dist_A": c["mean_min_dist_A"], "median_min_dist_A": c["median_min_dist_A"],
            "min_dist_A": c["min_dist_A"], "max_dist_A": c["max_dist_A"],
            "n_direct_sidechain": c["n_direct_sidechain"],
            "selection_reason": "primary = pre-registered ranking (exact WT variable domains > protein antigen > full Fab > lowest resolution > PDB ID)",
            "alternates": json.dumps(alts),
        })
        log(f"PRIMARY {ab}: {pe} ({a['meta']['resolution_A']} A) mapped={c['n_mapped']} "
            f"direct={c['n_direct']} near={c['n_near']} distal={c['n_distal']} frac>=4.5={c['frac_ge_4p5']}")

    mut_df = pd.DataFrame(mut_rows)
    # canonical column order
    cols = ["antibody", "pdb_id", "primary_cocrystal", "listed_label", "seqpos_label", "wt_aa", "mut_aa",
            "status", "mapping_status", "cocrystal_chain", "cocrystal_resseq", "cocrystal_icode",
            "cocrystal_aa", "min_dist_A", "min_dist_sidechain_A", "classification",
            "classification_sidechain", "direct_lt_4p5", "ge_4p5_avoids_direct",
            "nearest_antigen_chain", "nearest_antigen_resseq", "nearest_antigen_resname",
            "nearest_antigen_atom", "nearest_residue_atom", "n_replicas_mapped", "replica_min_dists"]
    for c in cols:
        if c not in mut_df.columns:
            mut_df[c] = np.nan
    mut_df = mut_df[cols]
    mut_df.to_csv(AUDIT_CSV, index=False)
    mab_df = pd.DataFrame(mab_rows)
    mab_df.to_csv(PERMAB_CSV, index=False)

    # ---------------- aggregate counts ----------------
    with_coc = [ab for ab in antibodies if primary[ab] is not None]
    without = [ab for ab in antibodies if primary[ab] is None]
    mapped = mut_df[mut_df["status"] == "MAPPED"]
    n_map = int(len(mapped))

    def agg(df):
        d = df[df["status"] == "MAPPED"]
        n = int(len(d))
        nd = int((d["classification"] == "Direct Antigen Contact").sum())
        nn = int((d["classification"] == "Near-Interface").sum())
        ndi = int((d["classification"] == "Distal Outer Surface").sum())
        return {"n_mapped": n, "n_direct": nd, "n_near": nn, "n_distal": ndi,
                "n_ge_4p5": nn + ndi,
                "frac_ge_4p5": (nn + ndi) / n if n else None,
                "frac_direct": nd / n if n else None}

    counts = {
        "n_mabs_total": 20,
        "n_mabs_with_public_cocrystal": len(with_coc),
        "mabs_with_public_cocrystal": with_coc,
        "n_mabs_no_public_cocrystal": len(without),
        "mabs_no_public_cocrystal": without,
        "n_mutations_total_labels": 100,
        "n_mutations_in_cocrystal_mabs": 5 * len(with_coc),
        **agg(mut_df),
    }
    counts["n_unmapped_in_cocrystal_mabs"] = int(5 * len(with_coc) - counts["n_mapped"])
    counts["unmapped_details"] = [
        {"antibody": r["antibody"], "pdb_id": r.get("pdb_id"), "listed_label": r.get("listed_label"),
         "seqpos_label": r.get("seqpos_label"), "reason": r.get("mapping_status")}
        for r in mut_rows if r.get("status") == "UNMAPPED"
    ]
    # per-mAb direct/near/distal breakdown
    counts["per_mab_counts"] = {
        r["antibody"]: {k: (None if pd.isna(r.get(k)) else r.get(k))
                        for k in ["pdb_id", "n_mapped", "n_direct", "n_near", "n_distal", "n_ge_4p5", "frac_ge_4p5"]}
        for r in mab_rows if r["cocrystal_status"] == "COCRYSTAL_FOUND"
    }
    counts["fraction_ge_4p5_definition"] = "n mutations with min heavy-atom distance >=4.5 A / n mapped mutations in the primary co-crystal per mAb (9 mAbs x 5 = 45)"
    counts["sidechain_sensitivity"] = {
        "n_direct_sidechain_only": int((mapped["classification_sidechain"] == "Direct Antigen Contact").sum()),
        "n_ge_4p5_sidechain_only": int((mapped["classification_sidechain"] != "Direct Antigen Contact").sum()),
    }
    counts["replica_detail"] = {
        r["antibody"] + ":" + str(r["listed_label"]): r.get("replica_min_dists", "")
        for r in mut_rows if r.get("status") == "MAPPED"
    }

    # sensitivity across all valid co-crystal entries (alternates included)
    sens = []
    for eid, a in sorted(valid.items()):
        c = a["counts"]
        sens.append({"pdb_id": eid, "antibody": a["antibody"], "resolution_A": a["meta"]["resolution_A"],
                     "title": a["meta"]["title"], "is_primary": primary[a["antibody"]] == eid,
                     "n_mapped": c["n_mapped"], "n_direct": c["n_direct"], "n_near": c["n_near"],
                     "n_distal": c["n_distal"], "frac_ge_4p5": c["frac_ge_4p5"]})

    # per-entry details for primary
    per_mab_json = {}
    for r in mab_rows:
        ab = r["antibody"]
        if r["cocrystal_status"] != "COCRYSTAL_FOUND":
            per_mab_json[ab] = {"status": "NOT_AVAILABLE"}
            continue
        pe = r["pdb_id"]
        a = valid[pe]
        per_mab_json[ab] = {
            "status": "COCRYSTAL_FOUND", "pdb_id": pe, "title": a["meta"]["title"],
            "resolution_A": a["meta"]["resolution_A"], "method": a["meta"]["method"],
            "heavy_chains": a["meta"]["heavy_chains"], "light_chains": a["meta"]["light_chains"],
            "antigen_chains": a["meta"]["antigen_chains"],
            "antigen_sequences": a["meta"]["antigen_chain_seqs"],
            "interface_min_dist_A": a["meta"]["interface_min_dist_A"],
            "counts": a["counts"],
            "mutations": [x for x in a["rows"]],
            "alternates": [{"pdb_id": x, **valid[x]["counts"], "resolution_A": valid[x]["meta"]["resolution_A"],
                            "title": valid[x]["meta"]["title"]} for x in alternates[ab]],
        }

    # ---------------- update summary JSON ----------------
    summary = {}
    if SUMMARY_JSON.exists():
        try:
            summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary["cocrystal_audit"] = {
        "schema": "echo_v63_nc_boost.task1_cocrystal_interface_audit.v1",
        "generated_utc": utc_now(),
        "sources": {"rcsb_search_api": RCSB_SEARCH, "rcsb_graphql": RCSB_GRAPHQL,
                    "rcsb_pdb_download": RCSB_DOWNLOAD, "sabdab_used": False},
        "discovery": {
            "exact_inn_fulltext": {ab: discovery["per_antibody"][ab]["fulltext_hits"] for ab in antibodies},
            "vh_sequence_search_identity_cutoff": 0.95,
            "vl_sequence_search_identity_cutoff": 0.95,
            "candidate_entries_screened": len(cand_ids),
            "cocrystal_candidates_metadata_pass": all_coc,
            "fab_only_or_non_antigen_entries": discovery["fab_only_entries"],
            "per_antibody": discovery["per_antibody"],
            "download_or_parse_errors": errors,
            "note": "Sequence search alone (VH >=95%) found extra ipilimumab co-crystal 7ELX not present in the exact INN full-text hits (title generic); it passed 100% VH/VL identity. No other mAb without full-text hits had a VH >=95% structure.",
        },
        "method": {
            "identity_definition": "local Smith-Waterman (match +2, mismatch -1, gap open -10, extend -0.5); identity/query_length >=0.95 used as candidate match criterion; full sequence verified for both VH and VL",
            "chain_identification": "PDB antibody chains assigned by local identity >=95% over aligned columns and >=85% coverage of the WT chain (allows unresolved terminal residues, e.g. 5CSZ H lacks Gln1 and 5NGV H lacks Gln1 + C-terminal tag); antigen = all remaining polymer chains; chain copies in the asymmetric unit all used",
            "mutation_mapping": "phase3 labels use gapped reference numbering; actual WT->mutant changed sites derived from the refold WT vs mutant sequence diff and matched one-to-one to labels (order-preserving by chain/wt/mut); each actual sequential WT site is mapped to the co-crystal antibody chain by global pairwise alignment (match +2, mismatch -1, gap open -10, extend -0.5), requiring the co-crystal residue to equal the WT residue",
            "distance_definition": "minimum Euclidean distance between any heavy atom of the mapped WT residue in the co-crystal antibody chain and any heavy atom of any antigen polymer chain, across all antibody chain copies in the asymmetric unit (minimum over copies); no hydrogens; waters/ligands excluded",
            "classification": "Direct Antigen Contact: min_dist < 4.5 A; Near-Interface: 4.5 <= min_dist < 8.0 A; Distal Outer Surface: min_dist >= 8.0 A",
            "primary_selection": "among valid co-crystals (VH and VL each >=95% identical + >=1 non-antibody polymer antigen + antibody-antigen heavy-atom contact <4.5 A): exact WT variable domains (VH&VL identity >=99.5%) > protein antigen > full Fab (separate VH+CH1 / VL+CL entities) > lowest resolution > PDB ID",
            "sidechain_sensitivity": "same classification using side-chain atoms only of the WT residue (all atoms for Gly); reported separately; primary classification uses all heavy atoms of the residue",
        },
        "counts": counts,
        "alternate_cocrystal_sensitivity": sens,
        "per_mab": per_mab_json,
        "files": {"interface_audit_csv": rel(AUDIT_CSV), "per_mab_csv": rel(PERMAB_CSV),
                  "pdb_dir": rel(COC_DIR)},
        "counterpoints": [
            f"Only {len(with_coc)}/20 INNs have a public RCSB co-crystal with VH and VL each >=95% identical to the WT refold sequence and a non-antibody polymer antigen; the other {len(without)} ({', '.join(without)}) have NO such co-crystal in the PDB as of this query.",
            f"{counts['n_mapped']}/{counts['n_mutations_in_cocrystal_mabs']} mutation sites in the co-crystal mAbs could be mapped; unmapped: " +
            ("; ".join(f"{u['antibody']} {u['listed_label']} ({u['reason']})" for u in counts["unmapped_details"]) or "none") +
            ". Unmapped sites are excluded from the fraction denominator.",
            "TAP/SAP/pI/charge/ESM-2 are all computed on predicted refold Fv structures; this co-crystal audit is the only experimental-structure check and covers only the 9 mAbs with co-crystals.",
            "Crystal packing can distort side chains; distances are from a single crystal form (or minimum over copies); the 20-mAb primary set includes 5 different antigens and 9 different PDB entries, so residue-level contacts are not independent.",
            "Co-crystal structures contain the WT residue, not the designed mutant side chain; the metric is a structural context proxy, not a measured effect of the mutation (and does not account for mutant side-chain sterics/electrostatics).",
            "Alternative co-crystals and engineered variants change the direct/near/distal counts for some mAbs (see alternate_cocrystal_sensitivity); primary choice is pre-registered but not unique.",
            "For ranibizumab the 1CZ8 exact-identity ranibizumab Fab-VEGF co-crystal is primary; bevacizumab co-crystals (1BJ1/6BFT, VH 96.75% identity, >=95% threshold) and bevacizumab-DNA aptamer 7V5N are >=95% sequence matches but are not ranibizumab and are treated as alternates/excluded by the exact-variable-domain preference.",
            "For ipilimumab the best-resolution exact-identity co-crystal 7ELX (2.14 A; generic title 'CTLA-4 and Fab', found by sequence search) is primary; 6RP8 (2.6 A), 5TRU (3.0 A), 5XJ3 (3.2 A scFv) and engineered pH-variant co-crystals 7SU0/7SU1/9DQ3/9DQ4 are alternates/excluded from primary by identity preference.",
            "For bimagrumab 5NGV (ActRIIB, 2.0 A) is primary; 5NHR (ActRIIB, 3.35 A) and 5NH3 (ActRIIA, 2.35 A) are alternates.",
        ],
    }
    h_end = assert_core("end")
    summary["core_sha256_end"] = h_end
    write_json(SUMMARY_JSON, summary)
    log(f"DONE Part B in {time.time() - t0:.1f}s; mAbs_with_cocrystal={len(with_coc)}/20; "
        f"mapped={counts['n_mapped']} direct={counts['n_direct']} near={counts['n_near']} distal={counts['n_distal']} "
        f"frac_ge_4p5={counts['frac_ge_4p5']}; core_sha_end={h_end[:16]}...")

    print("\n=== PART B COUNTS ===")
    for k in ["n_mabs_with_public_cocrystal", "n_mabs_no_public_cocrystal", "n_mutations_in_cocrystal_mabs",
              "n_mapped", "n_direct", "n_near", "n_distal", "n_ge_4p5", "frac_ge_4p5", "frac_direct"]:
        print(k, counts[k])
    print("mAbs with co-crystal:", ",".join(with_coc))
    print("mAbs NOT_AVAILABLE:", ",".join(without))


if __name__ == "__main__":
    main()
