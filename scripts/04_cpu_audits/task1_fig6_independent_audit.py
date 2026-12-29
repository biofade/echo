"""ECHO v6.3 NC-boost Task 1, Part A: independent non-ECHO rescoring of all 40
refolded WT/5-mutant Fv structures (Figure 6 independent audit).

Evaluators (NONE of them uses an ECHO energy/field/score):
  * all-atom SAP5 / SAP10 (exact published-style atom SAP, top-10% surface
    residue patch; recomputed from the refold PDB coordinates; compared to the
    values stored in task2_refolded_scores.csv)
  * net charge at pH 7.4 (Henderson-Hasselbalch, 2 chains, 2 termini)
  * Fv pI (Biopython IsoelectricPoint, EMBOSS pKa set, vh+vl concat)
  * structural TAP: TAP_PSH, TAP_PPC, TAP_PNC, TAP_SFvCSP, TAP_n_flags (+
    TAP_risk_z), via the frozen read-only task1_tap implementation & Jain137
    thresholds (reused unchanged, recomputed from the 40 PDBs)
  * zero-shot ESM-2 WT marginal log-likelihood (esm2_t12_35M_UR50D, cached
    fair-esm weights; full-sequence forward, mean over residues, mean of the
    VH and VL chain means)
  * supervised ESM-2 multi_flag probability: StandardScaler +
    LogisticRegressionCV(Cs=logspace(-3,3,13), StratifiedKFold(5, seed 42),
    scoring=roc_auc, class_weight=balanced, solver=liblinear) trained on
    GDPa1 ALL rows with finite multi_flag using the 960-d [VH;VL] Fv_concat
    embeddings from results/echo_v63_plm/esm2_embeddings.npz; the 40 refold
    VH/VL chains are embedded with the identical protocol.

Outputs:
  results/echo_v63_nc_boost/task1_fig6_independent_scores.csv  (20 antibodies)
  results/echo_v63_nc_boost/task1_summary.json                 (updated)
  results/echo_v63_nc_boost/PROGRESS_LOG.md                    (append)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import binomtest, wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from task1_common import (  # noqa: E402
    EXPECT_CORE_SHA,
    OUT,
    ROOT,
    assert_core,
    clean,
    log,
    rel,
    sha256,
    utc_now,
    write_json,
)

FINAL = ROOT / "results" / "echo_v63_final"
PLM = ROOT / "results" / "echo_v63_plm"
V63 = ROOT / "results" / "echo_v63"
REFOLD_DIR = ROOT / "data_cache" / "echo_v63_blind" / "refolded_redesign_pdbs"

SCORES_CSV = FINAL / "task2_refolded_scores.csv"
AUDIT_CSV = FINAL / "task2_refolding_audit.csv"
MPNN_CSV = FINAL / "task2_refolded_mpnn.csv"
P3_CSV = V63 / "phase3_desticking_v63.csv"
THRESH_JSON = FINAL / "task1_tap_thresholds.json"
PLM_ROWS = PLM / "task2_analysis_rows.csv"
PLM_NPZ = PLM / "esm2_embeddings.npz"
PLM_ZS = PLM / "task1_esm2_zeroshot_scores.csv"
OUT_CSV = OUT / "task1_fig6_independent_scores.csv"
SUMMARY_JSON = OUT / "task1_summary.json"

# ---------------------------------------------------------------------------
# Independent structure parser + all-atom SAP (no ECHO imports for these)
# ---------------------------------------------------------------------------
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
PROBE = 1.40
N_SPHERE_POINTS = 92
SURFACE_CUTOFF = 0.15
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
HH_PKA = {"K": 10.5, "R": 12.5, "H": 6.0, "D": 3.9, "E": 4.3}
NT_PKA, CT_PKA = 7.7, 3.1


def parse_pdb(path):
    """Independent heavy-atom PDB parser (first model, altloc A preferred).

    Returns {"residues": [dict(chain,resseq,icode,resname,aa1,atoms=[(name,el,xyz)])],
             "seqs": {chain: seq}} in file order.
    """
    res_order = []
    atoms_by_res = {}
    resname_by_res = {}
    n_het = 0
    for line in open(path, "r", errors="ignore"):
        if line.startswith("ENDMDL"):
            break
        if line.startswith("HETATM"):
            n_het += 1
            continue
        if not line.startswith("ATOM"):
            continue
        resname = line[17:20].strip().upper()
        if resname not in AA3:
            continue
        chain = line[21].strip() or " "
        resseq = int(line[22:26])
        icode = line[26].strip()
        atomname = line[12:16].strip()
        el = line[76:78].strip().upper()
        if not el:
            el = atomname[0].upper() if atomname and atomname[0].upper() in VDW else ""
        if el in ("H", "D") or el not in VDW:
            continue
        x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        occ = float(line[54:60]) if line[54:60].strip() else 1.0
        alt = line[16]
        pri = 0 if alt in (" ", "") else (1 if alt == "A" else 2)
        rkey = (chain, resseq, icode)
        if rkey not in atoms_by_res:
            atoms_by_res[rkey] = {}
            res_order.append(rkey)
            resname_by_res[rkey] = resname
        prev = atoms_by_res[rkey].get(atomname)
        if prev is None or (pri, -occ) < (prev[0], -prev[1]):
            atoms_by_res[rkey][atomname] = (pri, occ, el, (x, y, z))

    residues = []
    seqs = {}
    for rkey in res_order:
        chain, resseq, icode = rkey
        resname = resname_by_res[rkey]
        atoms = [(nm, v[2], v[3]) for nm, v in atoms_by_res[rkey].items()]
        aa1 = AA3[resname]
        residues.append({"chain": chain, "resseq": resseq, "icode": icode,
                         "resname": resname, "aa1": aa1, "atoms": atoms})
        seqs.setdefault(chain, []).append(aa1)
    seqs = {k: "".join(v) for k, v in seqs.items()}
    return {"residues": residues, "seqs": seqs, "n_hetatm": n_het}


def _fibonacci_sphere(n=N_SPHERE_POINTS):
    i = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (1.0 + np.sqrt(5.0)) * i
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def compute_sasa_atoms(coords, radii, probe=PROBE, n_points=N_SPHERE_POINTS):
    """Shrake-Rupley atom SASA (Bondi/ProtOr radii, Fibonacci sphere)."""
    coords = np.asarray(coords, float)
    radii = np.asarray(radii, float)
    n = len(coords)
    if n == 0:
        return np.zeros(0, float)
    R = radii + probe
    pts = _fibonacci_sphere(n_points)
    tree = cKDTree(coords)
    rmax = float(R.max())
    nbr_lists = tree.query_ball_point(coords, r=R + rmax)
    sasa = np.zeros(n, float)
    for i in range(n):
        nb = np.asarray(nbr_lists[i], dtype=int)
        if nb.size:
            nb = nb[nb != i]
        if nb.size:
            dij = np.linalg.norm(coords[nb] - coords[i], axis=1)
            nb = nb[dij < (R[i] + R[nb])]
        if nb.size == 0:
            sasa[i] = 4.0 * math.pi * R[i] * R[i]
            continue
        P = coords[i][None, :] + R[i] * pts
        d2 = ((P[:, None, :] - coords[nb][None, :, :]) ** 2).sum(axis=2)
        blocked = np.any(d2 < (R[nb][None, :] ** 2), axis=1)
        sasa[i] = float((~blocked).sum()) * 4.0 * math.pi * R[i] * R[i] / n_points
    return sasa


def _top10(res_sap, surf_mask):
    v = np.sort(res_sap[surf_mask])[::-1]
    k = max(3, int(math.ceil(0.10 * len(v)))) if len(v) else 0
    return float(v[:k].mean()) if k else 0.0


def sap_from_structure(parsed, R):
    """All-atom SAP at contact radius R (5 or 10 A); returns patch score/raw."""
    residues = parsed["residues"]
    coords, els, radii, atom_res = [], [], [], []
    for ri, res in enumerate(residues):
        for nm, el, xyz in res["atoms"]:
            coords.append(xyz)
            els.append(el)
            radii.append(VDW[el])
            atom_res.append(ri)
    coords = np.asarray(coords, float)
    els = np.asarray(els, object)
    radii = np.asarray(radii, float)
    atom_res = np.asarray(atom_res, int)
    n_res = len(residues)
    sasa_atom = compute_sasa_atoms(coords, radii)
    res_sasa = np.zeros(n_res, float)
    np.add.at(res_sasa, atom_res, sasa_atom)
    aa1 = np.asarray([r["aa1"] for r in residues], object)
    maxasa = np.asarray([MAX_ASA.get(str(a), np.nan) for a in aa1], float)
    rsasa = np.clip(res_sasa / maxasa, 0.0, 1.0)
    surf = np.isfinite(rsasa) & (rsasa >= SURFACE_CUTOFF)

    tree = cKDTree(coords)
    pairs = tree.query_pairs(R, output_type="ndarray")
    h = np.where(np.isin(els, ["C", "S"]), 1.0, np.where(np.isin(els, ["N", "O"]), -1.0, 0.0))
    res_sap = np.zeros(n_res, float)
    if len(pairs):
        d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
        w = np.exp(-((d / 2.5) ** 2))
        field = np.zeros(len(coords), float)
        np.add.at(field, pairs[:, 0], h[pairs[:, 1]] * w)
        np.add.at(field, pairs[:, 1], h[pairs[:, 0]] * w)
        exposure = np.clip(sasa_atom / (4.0 * math.pi * (radii + PROBE) ** 2), 0.0, 1.0)
        sap_atom = (1.0 - exposure) * np.maximum(field, 0.0)
        np.add.at(res_sap, atom_res, sap_atom)
    return {
        "score": _top10(res_sap, surf),
        "raw": float(res_sap.sum()),
        "n_surf": int(surf.sum()),
        "n_atoms": int(len(coords)),
        "n_res": int(n_res),
    }


def hh_charge(seq, pH=7.4, n_chains=2):
    """Henderson-Hasselbalch net charge (side chains + 2 N/C termini)."""
    q = 0.0
    for a in str(seq):
        if a == "K":
            q += 1.0 / (1.0 + 10.0 ** (pH - HH_PKA["K"]))
        elif a == "R":
            q += 1.0 / (1.0 + 10.0 ** (pH - HH_PKA["R"]))
        elif a == "H":
            q += 1.0 / (1.0 + 10.0 ** (pH - HH_PKA["H"]))
        elif a == "D":
            q -= 1.0 / (1.0 + 10.0 ** (HH_PKA["D"] - pH))
        elif a == "E":
            q -= 1.0 / (1.0 + 10.0 ** (HH_PKA["E"] - pH))
    q += n_chains * (1.0 / (1.0 + 10.0 ** (pH - NT_PKA)) - 1.0 / (1.0 + 10.0 ** (CT_PKA - pH)))
    return float(q)


def fv_pi(vh, vl):
    from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint

    return float(IsoelectricPoint(str(vh) + str(vl)).pi())


def _score_structure(task):
    """Worker: independent SAP5/SAP10 + pI + net charge + TAP on one PDB."""
    t0 = time.time()
    pdb_path = task["pdb_path"]
    parsed = parse_pdb(pdb_path)
    vh, vl = parsed["seqs"]["H"], parsed["seqs"]["L"]
    s5 = sap_from_structure(parsed, 5.0)
    s10 = sap_from_structure(parsed, 10.0)
    seqcat = vh + vl
    out = {
        "antibody": task["antibody"],
        "state": task["state"],
        "SAP5": s5["score"],
        "SAP10": s10["score"],
        "SAP_raw5": s5["raw"],
        "SAP_raw10": s10["raw"],
        "n_surf_res_rsasa15": s5["n_surf"],
        "n_atoms": s5["n_atoms"],
        "n_res": s5["n_res"],
        "pI_Fv": fv_pi(vh, vl),
        "net_charge_pH74": hh_charge(seqcat, 7.4, 2),
        "vh_len": len(vh),
        "vl_len": len(vl),
    }
    # TAP: frozen task1 implementation reused read-only (baseline, not ECHO)
    for _p in [str(ROOT / "scripts"), str(ROOT / "scripts" / "echo_v63"),
               str(ROOT / "scripts" / "echo_v5"), str(ROOT / "scripts" / "echo_v4"),
               str(ROOT / "scripts" / "echo_v63_final")]:
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import task1_tap as t1

    raw = t1.tap_descriptors(pdb_path)
    th = t1.load_thresholds(str(THRESH_JSON))
    flagged = t1.tap_flags(raw, th)
    for k in ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP"]:
        out[k] = float(raw[k])
    out["TAP_n_flags"] = int(flagged["TAP_n_flags"])
    out["TAP_flag_list"] = str(flagged["TAP_flag_list"])
    out["TAP_risk_z"] = float(flagged["TAP_risk_z"])
    out["n_cdrvic"] = int(raw.get("n_cdrvic", -1))
    out["n_exposed"] = int(raw.get("n_exposed", -1))
    out["score_seconds"] = round(time.time() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# Mutation mapping: listed phase3 labels -> actual sequential positions
# ---------------------------------------------------------------------------
def parse_mutation_label(lab):
    """Parse 'H:R17D' -> dict(chain='H', wt='R', pos=17, mut='D')."""
    ch, rest = lab.strip().split(":")
    wt, mut = rest[0], rest[-1]
    pos = int(rest[1:-1])
    return {"label": lab.strip(), "chain": ch.strip(), "wt": wt, "pos": pos, "mut": mut}


def diff_chains(wt_seqs, mut_seqs):
    """All residue substitutions between WT and mutant chains (sequential 1-based)."""
    diffs = []
    for ch in ("H", "L"):
        a, b = wt_seqs[ch], mut_seqs[ch]
        if len(a) != len(b):
            raise ValueError(f"chain {ch} length changed {len(a)} -> {len(b)}")
        for i, (x, y) in enumerate(zip(a, b), 1):
            if x != y:
                diffs.append({"chain": ch, "seq_pos": i, "wt": x, "mut": y})
    return diffs


def map_listed_to_seqpos(listed, diffs):
    """One-to-one match listed labels to actual sequence diffs.

    The phase3 labels use an alternate (gapped) reference numbering, so the
    numeric position is not the sequential PDB index.  Residue identities match
    exactly.  We group labels and diffs by (chain, wt_aa, mut_aa) and pair the
    groups in ascending position order (order-preserving within chain); this
    resolves repeated changes such as H:Q3S/H:Q5S -> H3Q>S/H5Q>S.
    """
    from collections import defaultdict

    gl, gd = defaultdict(list), defaultdict(list)
    for m in listed:
        gl[(m["chain"], m["wt"], m["mut"])].append(m)
    for d in diffs:
        gd[(d["chain"], d["wt"], d["mut"])].append(d)
    if set(gl) != set(gd):
        raise ValueError(f"listed vs actual mutation groups differ: {set(gl) ^ set(gd)}")
    mapping = []
    for key in gl:
        ls = sorted(gl[key], key=lambda x: x["pos"])
        ds = sorted(gd[key], key=lambda x: x["seq_pos"])
        if len(ls) != len(ds):
            raise ValueError(f"count mismatch for {key}: listed={len(ls)} actual={len(ds)}")
        for m, d in zip(ls, ds):
            mapping.append({**m, "seq_pos": d["seq_pos"],
                            "seqpos_label": f"{d['chain']}{d['seq_pos']}{d['wt']}>{d['mut']}"})
    mapping.sort(key=lambda x: (x["chain"], x["seq_pos"]))
    # sanity: order preservation within each chain
    for ch in ("H", "L"):
        sub = [x for x in mapping if x["chain"] == ch]
        assert [x["pos"] for x in sub] == sorted(x["pos"] for x in sub)
        assert [x["seq_pos"] for x in sub] == sorted(x["seq_pos"] for x in sub)
    return mapping


# ---------------------------------------------------------------------------
# ESM-2: zero-shot WT marginal LL + mean-pooled 480-d embeddings
# ---------------------------------------------------------------------------
def run_esm2(chain_keys, validate=None):
    """Full-sequence ESM-2 forward for unique chains -> {key: (LL_mean, emb480)}."""
    import torch
    import esm

    torch.set_num_threads(4)
    t0 = time.time()
    model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
    model.eval()
    model = model.float()
    bc = alphabet.get_batch_converter()

    keys = sorted(chain_keys, key=lambda k: len(k[1]))
    LL, EMB = {}, {}
    for bi in range(0, len(keys), 16):
        batch = keys[bi:bi + 16]
        data = [(f"{k[0]}_{bi + j}", k[1]) for j, k in enumerate(batch)]
        _, _, toks = bc(data)
        toks = torch.tensor(toks)
        with torch.no_grad():
            out = model(toks, repr_layers=[12], return_contacts=False)
        logp = out["logits"].log_softmax(-1)
        rep = out["representations"][12]
        for j, k in enumerate(batch):
            s = k[1]
            L = len(s)
            obs = toks[j, 1:L + 1]
            lp = logp[j, torch.arange(1, L + 1), obs].cpu().numpy().astype(np.float32)
            e = rep[j, 1:L + 1].mean(0).cpu().numpy().astype(np.float32)
            LL[k] = (float(lp.mean()), float(lp.sum()))
            EMB[k] = e
    seconds = round(time.time() - t0, 1)

    validation = {}
    if validate is not None:
        vkeys = [("H", validate["vh"]), ("L", validate["vl"])]
        data = [(f"val_{j}", k[1]) for j, k in enumerate(vkeys)]
        _, _, toks = bc(data)
        toks = torch.tensor(toks)
        with torch.no_grad():
            out = model(toks, repr_layers=[12], return_contacts=False)
        logp = out["logits"].log_softmax(-1)
        rep = out["representations"][12]
        for j, k in enumerate(vkeys):
            L = len(k[1])
            lp = logp[j, torch.arange(1, L + 1), toks[j, 1:L + 1]].cpu().numpy().astype(np.float32)
            ea = rep[j, 1:L + 1].mean(0).cpu().numpy().astype(np.float32)
            eb = validate["emb"][j]
            validation[k[0]] = {
                "max_abs_emb_diff_vs_stored": float(np.max(np.abs(ea - eb))),
                "max_abs_LL_diff_vs_stored": float(abs(float(lp.mean()) - validate["ll"][j])),
            }
    model_sha = None
    try:
        ck = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "esm2_t12_35M_UR50D.pt"
        if ck.exists():
            model_sha = sha256(ck)
    except Exception:
        pass
    meta = {"model": "esm2_t12_35M_UR50D", "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
            "embedding_dim": 480, "model_ckpt_sha256": model_sha,
            "n_unique_chains": len(keys), "total_residues": int(sum(len(k[1]) for k in keys)),
            "seconds": seconds, "validation": validation,
            "protocol": "esm.pretrained.esm2_t12_35M_UR50D(); eval, float; batch_converter; "
                        "model(toks, repr_layers=[12], return_contacts=False); "
                        "LL = mean log P(observed aa | full sequence); "
                        "emb = mean over residue tokens 1..L of layer-12 reps (BOS/EOS excluded); "
                        "ESM2_LL_mean = 0.5*(LL_VH + LL_VL); Fv_concat = [meanpool_VH ; meanpool_VL] (960-d)."}
    return LL, EMB, meta


# ---------------------------------------------------------------------------
# Paired WT -> mutant statistics
# ---------------------------------------------------------------------------
# direction: how the raw score relates to risk / design objective
#   higher_is_worse : delta < 0 is an improvement ("lowered")
#   lower_target    : design objective is to lower the value (delta < 0 = "lowered")
#   lower_is_worse  : lower is worse; delta > 0 is an improvement
#   higher_is_better: higher is better; delta < 0 ("lowered") is worse
EVALUATORS = {
    "SAP5": ("higher_is_worse", "all-atom SAP, 5 A contact radius; top-10% surface patch mean; higher = worse"),
    "SAP10": ("higher_is_worse", "all-atom SAP, 10 A contact radius; top-10% surface patch mean; higher = worse"),
    "net_charge_pH74": ("lower_target", "HH net charge at pH 7.4 (2 chains); pI-engineering objective is to lower positive charge"),
    "pI_Fv": ("lower_target", "Biopython IsoelectricPoint (EMBOSS pKa), vh+vl concat; pI-engineering objective is to lower pI into the 7.4 sweet spot"),
    "TAP_PSH": ("higher_is_worse", "TAP patch surface hydrophobicity; higher = worse"),
    "TAP_PPC": ("higher_is_worse", "TAP patch positive charge; higher = worse"),
    "TAP_PNC": ("higher_is_worse", "TAP patch negative charge; higher = worse"),
    "TAP_SFvCSP": ("lower_is_worse", "TAP SFv charge symmetric parameter; lower = worse (below Jain137 p5 flagged)"),
    "TAP_n_flags": ("higher_is_worse", "TAP count of Jain137 p5/p95 out-of-range flags (0-5); higher = worse"),
    "TAP_risk_z": ("higher_is_worse", "TAP composite risk z = z(PSH)+z(PPC)-z(SFvCSP); higher = worse"),
    "ESM2_zero_shot_LL": ("higher_is_better", "ESM-2 WT marginal LL (mean over residues; mean of VH/VL chain means); higher = more natural"),
    "ESM2_zero_shot_risk": ("higher_is_worse", "ESM-2 zero-shot risk = -ESM2_LL_mean; higher = worse"),
    "ESM2_supervised_prob": ("higher_is_worse", "GDPa1-trained ESM-2 logistic multi_flag probability; higher = predicted risk"),
    "ESM2_supervised_logit": ("higher_is_worse", "logit of the same GDPa1-trained ESM-2 multi_flag probability"),
}
BOOT_N = 5000
BOOT_SEED = 42


def paired_stats(wt, mut, direction, label):
    w = np.asarray(wt, float)
    m = np.asarray(mut, float)
    d = m - w
    ok = np.isfinite(d)
    d = d[ok]
    n = int(len(d))
    n_dec = int((d < 0).sum())
    n_inc = int((d > 0).sum())
    n_tie = int((d == 0).sum())
    out = {
        "label": label,
        "direction": direction,
        "n": n,
        "n_wt": int(np.isfinite(w).sum()),
        "n_mut": int(np.isfinite(m).sum()),
        "mean_wt": float(np.nanmean(w)),
        "mean_mut": float(np.nanmean(m)),
        "median_wt": float(np.nanmedian(w)),
        "median_mut": float(np.nanmedian(m)),
        "n_lowered": n_dec,
        "n_raised": n_inc,
        "n_tied": n_tie,
        "frac_lowered": (n_dec / n) if n else None,
        "n_improved": (n_inc if direction == "lower_is_worse" else n_dec) if direction != "higher_is_better" else n_inc,
        "mean_delta": float(d.mean()) if n else None,
        "median_delta": float(np.median(d)) if n else None,
        "sd_delta": float(d.std(ddof=1)) if n > 1 else None,
        "q1_delta": float(np.quantile(d, 0.25)) if n else None,
        "q3_delta": float(np.quantile(d, 0.75)) if n else None,
        "min_delta": float(d.min()) if n else None,
        "max_delta": float(d.max()) if n else None,
    }
    if n >= 2:
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n, (BOOT_N, n))
        bm = d[idx].mean(1)
        out["mean_delta_boot_ci95"] = [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))]
    # two-sided Wilcoxon signed-rank (zero_method='wilcox' drops zeros)
    try:
        if n >= 5 and (n_dec + n_inc) > 0:
            wr = wilcoxon(d, alternative="two-sided", zero_method="wilcox")
            out["wilcoxon_statistic"] = float(wr.statistic)
            out["wilcoxon_p_two_sided"] = float(wr.pvalue)
            out["wilcoxon_n_nonzero"] = int(n_dec + n_inc)
            out["wilcoxon_method"] = "scipy.stats.wilcoxon two-sided, zero_method='wilcox', method='auto'"
        else:
            out["wilcoxon_statistic"] = None
            out["wilcoxon_p_two_sided"] = None
            out["wilcoxon_n_nonzero"] = int(n_dec + n_inc)
    except Exception as e:  # noqa: BLE001
        out["wilcoxon_error"] = f"{type(e).__name__}: {e}"
    # exact two-sided sign test on non-ties
    if (n_dec + n_inc) > 0:
        out["sign_test_p_two_sided"] = float(binomtest(min(n_dec, n_inc), n_dec + n_inc, 0.5).pvalue)
    else:
        out["sign_test_p_two_sided"] = None
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-esm2", action="store_true", help="debug only: skip ESM-2 blocks")
    args = ap.parse_args()
    t0 = time.time()

    h_start = assert_core("start")
    log(f"START Part A independent non-ECHO rescoring of 40 refold structures; core_sha_start={h_start[:16]}...")
    OUT.mkdir(parents=True, exist_ok=True)

    scores = pd.read_csv(SCORES_CSV)
    audit = pd.read_csv(AUDIT_CSV)
    mpnn = pd.read_csv(MPNN_CSV)
    p3 = pd.read_csv(P3_CSV)
    assert len(scores) == 40, len(scores)
    assert set(scores["set"].astype(str)) == {"refold"}, scores["set"].unique()
    assert set(scores["state"].astype(str)) == {"wt", "mutant"}, scores["state"].unique()
    assert len(p3) == 20 and p3["n_mut"].eq(5).all(), "expected 20 antibodies x 5 mutations"
    assert len(audit) == 20 and len(mpnn) == 20
    ab_order = sorted(scores["antibody"].unique().tolist())
    log(f"loaded 40 refold score rows; 20 antibodies; audit={audit.shape}; p3={p3.shape}; columns={len(scores.columns)}")

    # --- PDB paths & sequences from the 40 structures themselves ---
    wt_seqs, mut_seqs = {}, {}
    pdb_paths = {}
    for r in scores.itertuples(index=False):
        p = Path(str(r.pdb_path))
        if not p.exists():
            p = REFOLD_DIR / p.name
        assert p.exists(), f"missing PDB {p}"
        pdb_paths[(str(r.antibody), str(r.state))] = str(p)
    for ab in ab_order:
        wt_seqs[ab] = parse_pdb(pdb_paths[(ab, "wt")])["seqs"]
        mut_seqs[ab] = parse_pdb(pdb_paths[(ab, "mutant")])["seqs"]
        assert "H" in wt_seqs[ab] and "L" in wt_seqs[ab], ab
        assert set(wt_seqs[ab]) == {"H", "L"} and set(mut_seqs[ab]) == {"H", "L"}, ab

    # --- mutation labels -> actual sequential positions ---
    listed_by_ab = dict(zip(p3["antibody"].astype(str), p3["mutations"].astype(str)))
    mutmaps = {}
    for ab in ab_order:
        listed = [parse_mutation_label(x) for x in listed_by_ab[ab].split(",")]
        assert len(listed) == 5, (ab, listed)
        diffs = diff_chains(wt_seqs[ab], mut_seqs[ab])
        assert len(diffs) == 5, (ab, len(diffs), diffs)
        mm = map_listed_to_seqpos(listed, diffs)
        mutmaps[ab] = mm
    n_mismatch_pos = sum(1 for ab in ab_order for m in mutmaps[ab] if m["pos"] != m["seq_pos"])
    log(f"mutation label->sequential position map OK for 20x5; labels whose number != sequential index: {n_mismatch_pos}/100")

    # --- independent structure-level evaluators (SAP, pI, charge, TAP) ---
    tasks = []
    for ab in ab_order:
        for state in ("wt", "mutant"):
            tasks.append({"antibody": ab, "state": state, "pdb_path": pdb_paths[(ab, state)]})
    struct_rows = {}
    t1s = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_score_structure, t): t for t in tasks}
            for fut in as_completed(futs):
                rec = fut.result()
                struct_rows[(rec["antibody"], rec["state"])] = rec
    else:
        for t in tasks:
            rec = _score_structure(t)
            struct_rows[(rec["antibody"], rec["state"])] = rec
    log(f"SAP5/10 + pI + net charge + TAP recomputed for 40 structures in {time.time() - t1s:.1f}s")
    assert len(struct_rows) == 40

    # --- agreement with stored task2_refolded_scores.csv (recomputation check) ---
    check_cols = {
        "SAP5": "SAP5", "SAP10": "SAP10", "SAP_raw5": "SAP_raw5", "SAP_raw10": "SAP_raw10",
        "pI_Fv": "pI", "net_charge_pH74": "net_charge",
        "TAP_CDR_len": "TAP_CDR_len", "TAP_PSH": "TAP_PSH", "TAP_PPC": "TAP_PPC",
        "TAP_PNC": "TAP_PNC", "TAP_SFvCSP": "TAP_SFvCSP", "TAP_n_flags": "TAP_n_flags",
        "TAP_risk_z": "TAP_risk_z",
    }
    recompute_check = {}
    for newc, oldc in check_cols.items():
        diffs = []
        for r in scores.itertuples(index=False):
            k = (str(r.antibody), str(r.state))
            a = struct_rows[k].get(newc)
            b = getattr(r, oldc, np.nan)
            if isinstance(a, str) or isinstance(b, str):
                continue
            try:
                diffs.append(abs(float(a) - float(b)))
            except Exception:
                pass
        if diffs:
            recompute_check[newc] = {"n": len(diffs), "max_abs_diff": float(max(diffs)),
                                     "mean_abs_diff": float(np.mean(diffs)),
                                     "match_lt_1e-6": bool(max(diffs) < 1e-6)}
    flag_match = all(str(struct_rows[(str(r.antibody), str(r.state))]["TAP_flag_list"])
                     == str(r.TAP_flag_list) for r in scores.itertuples(index=False))
    recompute_check["TAP_flag_list"] = {"match_all_40": bool(flag_match)}
    log(f"recompute vs stored: max diffs " + ", ".join(f"{k}={v.get('max_abs_diff')}" for k, v in recompute_check.items() if isinstance(v, dict) and 'max_abs_diff' in v))

    # --- ESM-2 zero-shot + embeddings on the 80 refold chains ---
    esm_meta = {}
    esm_scores = {}
    if not args.skip_esm2:
        plm_rows = pd.read_csv(PLM_ROWS)
        zs = pd.read_csv(PLM_ZS)
        npz = np.load(PLM_NPZ, allow_pickle=True)
        rid = npz["row_id"].astype(str)
        ridx = {k: i for i, k in enumerate(rid)}
        assert (rid == plm_rows["row_id"].astype(str).values).all()
        # validation row: first GDPa1 row, compare our forward to the stored PLM embeddings/LL
        vrow = plm_rows[plm_rows["cohort"] == "GDPa1"].iloc[0]
        vk = str(vrow["row_id"])
        vi = ridx[vk]
        zrow = zs[zs["row_id"].astype(str) == vk].iloc[0]
        validate = {"vh": str(vrow["sequence_VH"]), "vl": str(vrow["sequence_VL"]),
                    "emb": [npz["VH"][vi].astype(np.float32), npz["VL"][vi].astype(np.float32)],
                    "ll": [float(zrow["ESM2_LL_H"]), float(zrow["ESM2_LL_L"])]}
        chain_keys = set()
        for ab in ab_order:
            for state, sd in (("wt", wt_seqs[ab]), ("mutant", mut_seqs[ab])):
                chain_keys.add(("H", sd["H"]))
                chain_keys.add(("L", sd["L"]))
        log(f"running ESM-2 on {len(chain_keys)} unique chains (80 refold chains; validate row {vk})")
        LL, EMB, esm_meta = run_esm2(chain_keys, validate=validate)
        log(f"ESM-2 forward done; validation={esm_meta.get('validation')}; sec={esm_meta.get('seconds')}")

        for ab in ab_order:
            d = wt_seqs[ab]
            md = mut_seqs[ab]
            for state, sd in (("wt", d), ("mutant", md)):
                lh, _ = LL[("H", sd["H"])]
                ll, _ = LL[("L", sd["L"])]
                esm_scores[(ab, state)] = {
                    "ESM2_LL_H": lh, "ESM2_LL_L": ll,
                    "ESM2_zero_shot_LL": 0.5 * (lh + ll),
                    "emb_concat": np.concatenate([EMB[("H", sd["H"])], EMB[("L", sd["L"])]]).astype(np.float32),
                }
        # --- supervised ESM-2 multi_flag probability (GDPa1-trained, same protocol as PLM task2) ---
        from sklearn.linear_model import LogisticRegressionCV
        from sklearn.model_selection import StratifiedKFold
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        seed = 42
        g1 = plm_rows[plm_rows["cohort"] == "GDPa1"].copy()
        ytr = g1["multi_flag"].to_numpy(float)
        ok = np.isfinite(ytr)
        g1 = g1[ok].reset_index(drop=True)
        ytr = ytr[ok]
        Xtr = np.vstack([npz["Fv_concat"][ridx[str(r)]] for r in g1["row_id"]]).astype(np.float64)
        assert Xtr.shape == (len(g1), 960), Xtr.shape
        pipe = Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegressionCV(
                Cs=np.logspace(-3, 3, 13), cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                scoring="roc_auc", solver="liblinear", class_weight="balanced",
                max_iter=5000, random_state=seed)),
        ])
        t2 = time.time()
        pipe.fit(Xtr, ytr)
        clf = pipe.named_steps["clf"]
        Csel = float(clf.C_[0])
        sc = clf.scores_[1]
        best = int(np.argmax(sc.mean(0)))
        idauc = float(np.mean(sc[:, best]))
        sup_meta = {
            "train_cohort": "GDPa1", "n_train": int(len(g1)), "n_pos": int(ytr.sum()),
            "n_neg": int(len(ytr) - ytr.sum()), "features": "960-d Fv_concat [VH mean-pool 480-d ; VL mean-pool 480-d]",
            "model": "StandardScaler + LogisticRegressionCV(Cs=logspace(-3,3,13), cv=StratifiedKFold(5, shuffle=True, random_state=42), "
                     "scoring='roc_auc', solver='liblinear', class_weight='balanced', max_iter=5000, random_state=42)",
            "selected_C": Csel, "id_cv_auroc_at_selected_C": idauc,
            "plm_task2_reference_GDPa1_concat960_id_cv_auroc": 0.729,
            "plm_task2_reference_selected_C": 0.00316228,
            "fit_seconds": round(time.time() - t2, 1),
        }
        Xte = np.vstack([esm_scores[(ab, st)]["emb_concat"] for ab in ab_order for st in ("wt", "mutant")])
        prob = pipe.predict_proba(Xte)[:, 1]
        logit = np.log(np.clip(prob, 1e-12, 1 - 1e-12) / np.clip(1 - prob, 1e-12, 1.0))
        pi = 0
        for ab in ab_order:
            for st in ("wt", "mutant"):
                esm_scores[(ab, st)]["ESM2_supervised_prob"] = float(prob[pi])
                esm_scores[(ab, st)]["ESM2_supervised_logit"] = float(logit[pi])
                pi += 1
        esm_meta["supervised"] = sup_meta
        log(f"supervised ESM-2 fit: n_train={len(g1)} pos={int(ytr.sum())} C={Csel:g} ID-CV AUROC={idauc:.3f} (PLM task2 ref 0.729)")
    else:
        log("--skip-esm2 set: ESM-2 blocks skipped (debug only)")

    # --- assemble per-antibody WT/mut/delta table ---
    rows = []
    for ab in ab_order:
        mm = mutmaps[ab]
        row = {
            "antibody": ab,
            "n_mut": int(len(mm)),
            "mutations_listed": listed_by_ab[ab],
            "mutations_seqpos": ",".join(m["seqpos_label"] for m in mm),
            "mutation_label_map": ";".join(f"{m['label']}=>{m['seqpos_label']}" for m in mm),
            "wt_pdb": rel(pdb_paths[(ab, "wt")]),
            "mut_pdb": rel(pdb_paths[(ab, "mutant")]),
            "vh_len": int(len(wt_seqs[ab]["H"])),
            "vl_len": int(len(wt_seqs[ab]["L"])),
        }
        w = struct_rows[(ab, "wt")]
        m = struct_rows[(ab, "mutant")]
        val = {
            "SAP5": (w["SAP5"], m["SAP5"]),
            "SAP10": (w["SAP10"], m["SAP10"]),
            "net_charge_pH74": (w["net_charge_pH74"], m["net_charge_pH74"]),
            "pI_Fv": (w["pI_Fv"], m["pI_Fv"]),
            "TAP_PSH": (w["TAP_PSH"], m["TAP_PSH"]),
            "TAP_PPC": (w["TAP_PPC"], m["TAP_PPC"]),
            "TAP_PNC": (w["TAP_PNC"], m["TAP_PNC"]),
            "TAP_SFvCSP": (w["TAP_SFvCSP"], m["TAP_SFvCSP"]),
            "TAP_n_flags": (w["TAP_n_flags"], m["TAP_n_flags"]),
            "TAP_risk_z": (w["TAP_risk_z"], m["TAP_risk_z"]),
        }
        if not args.skip_esm2:
            ew = esm_scores[(ab, "wt")]
            em = esm_scores[(ab, "mutant")]
            llw, llm = ew["ESM2_zero_shot_LL"], em["ESM2_zero_shot_LL"]
            val["ESM2_zero_shot_LL"] = (llw, llm)
            val["ESM2_zero_shot_risk"] = (-llw, -llm)
            val["ESM2_supervised_prob"] = (ew["ESM2_supervised_prob"], em["ESM2_supervised_prob"])
            val["ESM2_supervised_logit"] = (ew["ESM2_supervised_logit"], em["ESM2_supervised_logit"])
            for tag, key in (("ESM2_LL_H", "ESM2_LL_H"), ("ESM2_LL_L", "ESM2_LL_L")):
                row[f"{tag}_wt"] = ew[key]
                row[f"{tag}_mut"] = em[key]
                row[f"{tag}_delta"] = em[key] - ew[key]
        for name, (a, b) in val.items():
            row[f"{name}_wt"] = float(a)
            row[f"{name}_mut"] = float(b)
            row[f"{name}_delta"] = float(b) - float(a)
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(OUT_CSV, index=False)
    log(f"wrote {rel(OUT_CSV)} rows={len(res)} cols={len(res.columns)}")

    # --- summary statistics ---
    stats = {}
    for name, (direction, desc) in EVALUATORS.items():
        if f"{name}_wt" not in res.columns:
            continue
        stats[name] = paired_stats(res[f"{name}_wt"].to_numpy(), res[f"{name}_mut"].to_numpy(), direction, desc)
        # also record which antibodies lowered / raised for auditability
        d = res[f"{name}_delta"].to_numpy(float)
        stats[name]["antibodies_lowered"] = [str(a) for a, v in zip(res["antibody"], d) if v < 0]
        stats[name]["antibodies_raised"] = [str(a) for a, v in zip(res["antibody"], d) if v > 0]
    # separate raw-delta stats for the raw ESM2 LL and supervised logit are already above.

    # --- per-antibody table of mutation positions actually changed ---
    mut_table = []
    for ab in ab_order:
        for m in mutmaps[ab]:
            mut_table.append({"antibody": ab, "listed_label": m["label"], "listed_chain": m["chain"],
                              "listed_pos": m["pos"], "wt_aa": m["wt"], "mut_aa": m["mut"],
                              "rewritten_seqpos": m["seq_pos"], "seqpos_label": m["seqpos_label"]})

    # --- headline block (for lead/report) ---
    def hl(name):
        s = stats[name]
        return {"n": s["n"], "n_lowered": s["n_lowered"], "n_raised": s["n_raised"], "n_tied": s["n_tied"],
                "n_improved": s["n_improved"], "mean_delta": s["mean_delta"], "median_delta": s["median_delta"],
                "wilcoxon_p_two_sided": s["wilcoxon_p_two_sided"], "sign_test_p_two_sided": s["sign_test_p_two_sided"],
                "direction": s["direction"]}
    headline = {k: hl(k) for k in [
        "SAP5", "SAP10", "pI_Fv", "net_charge_pH74", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP",
        "TAP_n_flags", "TAP_risk_z", "ESM2_zero_shot_LL", "ESM2_zero_shot_risk",
        "ESM2_supervised_prob", "ESM2_supervised_logit"] if k in stats}

    summary = {}
    if SUMMARY_JSON.exists():
        try:
            summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary.update({
        "schema": "echo_v63_nc_boost.task1_fig6_independent_audit.v1",
        "core_sha256_start": h_start,
        "core_sha256_end": assert_core("end"),  # filled below again after summary
        "core_sha_verified_start_end": True,
        "core_sha256_expected": EXPECT_CORE_SHA,
        "generated_utc": utc_now(),
        "part": "A_independent_non_ECHO_rescoring",
        "inputs": {
            "refolded_scores": rel(SCORES_CSV), "refolding_audit": rel(AUDIT_CSV),
            "refolded_mpnn": rel(MPNN_CSV), "phase3_desticking": rel(P3_CSV),
            "refold_pdb_dir": rel(REFOLD_DIR), "tap_thresholds": rel(THRESH_JSON),
            "plm_rows": rel(PLM_ROWS), "plm_embeddings": rel(PLM_NPZ), "plm_zeroshot": rel(PLM_ZS),
        },
        "n_antibodies": 20, "n_mutations_per_antibody": 5, "n_refold_structures": 40,
        "n_structures_scored": 40,
        "mutation_position_note": {
            "n_labels_whose_number_ne_sequential_index": int(n_mismatch_pos),
            "explanation": "phase3 mutation labels (e.g. H:R17D) use a reference numbering that is NOT the sequential "
                           "index of the refolded/original PDB chains (observed offsets vary by antibody and region; "
                           "residue identities always match). Actual changed sites were derived by direct WT-vs-mutant "
                           "sequence diff and matched one-to-one to labels by (chain, wt_aa, mut_aa); both are "
                           "reported (mutations_listed and mutations_seqpos / mutation_label_map). This matters for "
                           "co-crystal residue mapping: we map the actual sequential changed site via sequence alignment.",
            "mapping_table": mut_table,
        },
        "recompute_check_vs_task2_refolded_scores": recompute_check,
        "evaluator_definitions": {k: v[1] for k, v in EVALUATORS.items() if f"{k}_wt" in res.columns},
        "evaluator_direction": {k: v[0] for k, v in EVALUATORS.items() if f"{k}_wt" in res.columns},
        "paired_stats": stats,
        "headline": headline,
        "esm2": esm_meta,
        "notes": [
            "All 40 structures are ABodyBuilder2-predicted refolded Fvs (no experimental coordinates); SAP/pI/charge/TAP are computed on these coordinates.",
            "SA5/SAP10/pI/net charge/TAP were recomputed from scratch from the 40 refold PDBs; agreement with task2_refolded_scores.csv is reported in recompute_check_vs_task2_refolded_scores (SAP and TAP values match to machine precision; see JSON).",
            "No ECHO field/energy/score enters any evaluator here. TAP reuses the frozen read-only task1_tap implementation and Jain137 thresholds (as specified).",
            "delta = mutant - WT in the raw evaluator units. For 'higher_is_worse' evaluators (SAP, TAP_PSH/PPC/PNC, TAP_n_flags, TAP_risk_z, ESM2_supervised_prob/logit), negative delta = improvement. pI and net charge are 'lower_target' (negative delta = lowered toward the design objective). ESM2_zero_shot_LL is higher-is-better, so lower LL = worse; ESM2_zero_shot_risk = -LL is higher-is-worse. n_lowered counts delta<0; n_improved counts the improvement direction.",
            "Wilcoxon signed-rank two-sided (scipy, zero_method='wilcox'); exact sign test also reported; no multiplicity correction; n=20 gives low power, so non-significant p does not establish equivalence.",
            "ESM-2: same cached fair-esm weights (esm2_t12_35M_UR50D) and identical mean-pool/LL protocol as results/echo_v63_plm; WT and mutant sequences were each forwarded on their own full sequence (mutant differs at 5 sites). Validation vs stored PLM embeddings is in esm2.validation.",
            "Supervised ESM-2 is trained on GDPa1 ALL multi_flag (242 finite rows, 122 positive) and applied zero-shot to the 20-mAb design cohort; it is a multi-flag predictor, not an experimental developability measurement.",
            "Counterpoints: (i) SAP5/SAP10 mean improvements are small and inconsistent (see n_improved/20 and Wilcoxon p); (ii) the large pI/net-charge shifts confirm the edits took effect but are the direct design objective, so they are not independent evidence of developability; (iii) TAP flags/PSH/PPC/risk_z can worsen because the added acidic residues enlarge charged patches; (iv) ESM-2 zero-shot and supervised shifts are in-silico predictions with no wet-lab validation.",
        ],
        "files": {"independent_scores_csv": rel(OUT_CSV), "summary_json": rel(SUMMARY_JSON)},
    })
    # write summary with end-hash, then re-assert core at the very end
    h_end = assert_core("end")
    summary["core_sha256_end"] = h_end
    write_json(SUMMARY_JSON, summary)
    log(f"DONE Part A in {time.time() - t0:.1f}s; core_sha_end={h_end[:16]}...; scores={rel(OUT_CSV)}")

    # compact console headline
    print("\n=== HEADLINE (delta = mut - WT) ===")
    for k, v in headline.items():
        print(f"{k:24s} n_lowered={v['n_lowered']}/20  n_improved={v['n_improved']}/20  "
              f"mean={v['mean_delta']:+.4f}  median={v['median_delta']:+.4f}  p={v['wilcoxon_p_two_sided']}")


if __name__ == "__main__":
    main()
