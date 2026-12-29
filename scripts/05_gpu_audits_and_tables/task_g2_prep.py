"""ECHO v6.3 FINAL GPU Task G2-A: build WT / 5-mutant Fv+antigen co-crystal systems.

For each of 9 co-crystal mAbs:
  * pick the asymmetric-unit copy (heavy, light, antigen) carrying the most mapped mutations;
  * extract the Fv variable domains by global alignment to the Jain ABodyBuilder2 Fv reference
    (the reference used to define the phase-3 mutations / seqpos labels);
  * 5CSZ gantenerumab CDR-H3 (crystal residues 102-108 unresolved) is rebuilt by PDBFixer
    from the full VH SEQRES with the crystal numbering gap preserved (loop residues positioned
    by PDBFixer and relaxed together with the complex in task_g2_openmm.py);
  * missing antigen loop residues (distal to the interface) are rebuilt with PDBFixer
    (internal gaps only; terminal unresolved residues are NOT modelled);
  * mutations are threaded with PDBFixer.applyMutations + addMissingAtoms (template-built
    side chains; subsequently rotamer-relaxed by restrained/GBn2 minimization in task_g2_openmm.py);
  * bimagrumab H:Q1E is NOT applied (unmapped: crystal H lacks Q1) -> 4 mutations for bimagrumab,
    5 for the other 8 mAbs (44 mapped mutations total, matching the interface audit).

Outputs (results/echo_v63_gpu_final/):
  task_g2_structures/{ab}_wt_raw.pdb      raw crystal Fv+antigen (after Fv crop), no loops rebuilt
  task_g2_structures/{ab}_wt_heavy.pdb    WT + rebuilt missing antigen loops + all heavy atoms (no H)
  task_g2_structures/{ab}_mut_heavy.pdb   mutant, same treatment (same atom set/order as WT)
  task_g2_structures/{ab}_meta.json       per-mAb preparation metadata
  task_g2_mutation_map.csv                mapping of all 44 applied mutations to final numbering
  task_g2_prep_meta.json                  global preparation metadata
"""
from __future__ import annotations

import copy
import csv
import sys
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBIO, PDBParser
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure
from Bio.PDB.vectors import Vector
from Bio.SeqUtils import seq1
from pdbfixer import PDBFixer
from openmm.app import PDBFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g2_common as C

ROOT = C.ROOT
NC = ROOT / "results" / "echo_v63_nc_boost"
COPDIR = NC / "cocrystal_pdbs"
JAIN = ROOT / "data_cache" / "echo_ncs" / "jain" / "fv_structures"

ALIGNER = PairwiseAligner()
ALIGNER.mode = "local"
ALIGNER.match_score = 2
ALIGNER.mismatch_score = -1
ALIGNER.open_gap_score = -10
ALIGNER.extend_gap_score = -0.5


def load_residues(structure, chain_id):
    return [r for r in structure[0][chain_id] if r.id[0] == " "]


def chain_seq(residues):
    return "".join(seq1(r.resname) for r in residues)


def align_map(ref_seq, crystal_seq):
    """ref 0-based index -> crystal 0-based index"""
    a = ALIGNER.align(ref_seq, crystal_seq)[0]
    m = {}
    for (r0, r1), (c0, c1) in zip(a.aligned[0], a.aligned[1]):
        if r1 - r0 != c1 - c0:
            raise ValueError("aligned block length mismatch")
        for k in range(r1 - r0):
            m[r0 + k] = c0 + k
    return m


def kabsch(P, Q):
    """rotation/translation mapping P (N,3) onto Q (N,3): P@R + t ~ Q"""
    Pc = P.mean(axis=0)
    Qc = Q.mean(axis=0)
    P0 = P - Pc
    Q0 = Q - Qc
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    # row-vector convention: P @ R + t ~ Q
    R = U @ D @ Vt
    t = Qc - Pc @ R
    return R, t


def transform_residue(res, R, t):
    out = {"resname": res["resname"], "atoms": []}
    for (an, el, x, y, z) in res["atoms"]:
        p = np.array([x, y, z]) @ R + t
        out["atoms"].append((an, el, float(p[0]), float(p[1]), float(p[2])))
    return out


def clean_ref_residues(structure, chain_id):
    out = []
    for r in load_residues(structure, chain_id):
        out.append(C.bio_residue_to_dict(r))
    return out


def pdb_selected_residues(path):
    st = PDBParser(QUIET=True).get_structure("x", path)
    return st


def main():
    h_start = C.assert_core("prep_start")
    C.log(f"START G2-A co-crystal Fv+antigen system preparation; core_sha_start={h_start[:16]}...")
    C.STRUCT.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    per = pd.read_csv(NC / "task1_cocrystal_per_mab.csv").set_index("antibody")
    audit = pd.read_csv(NC / "task1_cocrystal_interface_audit.csv")

    parser = PDBParser(QUIET=True)
    all_meta = {}
    mut_rows = []
    prep_rows = []

    for ab in C.MABS:
        hc, lc, ac = C.SEL[ab]
        pid = per.loc[ab, "pdb_id"]
        crystal = parser.get_structure(ab, str(COPDIR / f"{pid}.pdb"))
        ref = parser.get_structure(ab + "_ref", str(JAIN / f"{ab}.pdb"))

        chain_meta = {}
        built = {}
        for label, rc, cc in [("heavy", "H", hc), ("light", "L", lc)]:
            ref_res = clean_ref_residues(ref, rc)
            ref_seq = chain_seq(load_residues(ref, rc))
            cry_res_raw = load_residues(crystal, cc)
            cry_seq = chain_seq(cry_res_raw)
            rmap = align_map(ref_seq, cry_seq)
            # verify identity of aligned residues
            for ri, ci in rmap.items():
                assert seq1(cry_res_raw[ci].resname) == ref_seq[ri], (ab, label, ri, ci)

            first, last = min(rmap), max(rmap)
            res_list = []
            ref_idx_list = []
            for ri in range(len(ref_seq)):
                if ri in rmap:
                    d = C.bio_residue_to_dict(cry_res_raw[rmap[ri]])
                    d["source"] = f"crystal:{cc}:{cry_res_raw[rmap[ri]].id[1]}"
                    # 5CSZ gantenerumab VH has an internal unresolved CDR-H3 loop (crystal 102-108).
                    # Keep original crystal numbering + full ref SEQRES so PDBFixer rebuilds the loop.
                    if ab == "gantenerumab" and label == "heavy":
                        d["resseq"] = int(cry_res_raw[rmap[ri]].id[1])
                    res_list.append(d)
                    ref_idx_list.append(ri)
                # internal gaps are left as numbering gaps and rebuilt by PDBFixer; terminal gaps not modelled
            built[label] = dict(
                residues=res_list, ref_idx=ref_idx_list, ref_seq=ref_seq,
                ref_len=len(ref_seq), crystal_chain=cc, crystal_seq=cry_seq,
                crystal_len=len(cry_seq), n_crystal_aligned=len(rmap),
                span_ref_0based=[first, last],
                missing_internal_ref_positions=[i + 1 for i in range(first, last + 1) if i not in rmap],
                missing_terminal_ref_positions=[i + 1 for i in range(len(ref_seq))
                                                if i not in rmap and not (first <= i <= last)],
                expected_model_seq=ref_seq[first:last + 1],
            )
            chain_meta[label] = built[label]

        # antigen chain: resolved crystal residues keep their original PDB numbering;
        # full construct SEQRES (from the crystal PDB file) lets PDBFixer detect internal gaps.
        def parse_seqres(pdb_path):
            seq = {}
            with open(pdb_path) as fh:
                for line in fh:
                    if line.startswith("SEQRES"):
                        ch = line[11]
                        seq.setdefault(ch, []).extend(line[19:].split())
            return seq

        seqres_all = parse_seqres(COPDIR / f"{pid}.pdb")
        ag_seqres_names = seqres_all.get(ac, [])
        ag_res_raw = load_residues(crystal, ac)
        ag_res = []
        for r in ag_res_raw:
            d = C.bio_residue_to_dict(r)
            d["source"] = f"crystal:{ac}:{r.id[1]}"
            d["resseq"] = int(r.id[1])
            ag_res.append(d)
        ag_seq = chain_seq(ag_res_raw)

        # ---- write raw PDB (SEQRES included so PDBFixer can detect gaps) ----
        h_raw = {"id": "H", "residues": built["heavy"]["residues"]}
        if ab == "gantenerumab":
            h_raw["seqres"] = [r.resname for r in load_residues(ref, "H")]
        chains_raw = [
            h_raw,
            {"id": "L", "residues": built["light"]["residues"]},
            {"id": "A", "residues": ag_res, "seqres": ag_seqres_names},
        ]
        raw_path = C.STRUCT / f"{ab}_wt_raw.pdb"
        C.write_pdb_text(raw_path, chains_raw, seqres=True)

        # ---- PDBFixer: rebuild internal missing loops only (antigen gaps), then add missing atoms ----
        fixer = PDBFixer(filename=str(raw_path))
        fixer.findMissingResidues()
        mr_raw = {str(k): v for k, v in fixer.missingResidues.items()}
        chain_sizes = [len(list(c.residues())) for c in fixer.topology.chains()]
        keep = {}
        dropped_terminal = {}
        for (ci, ri), names in fixer.missingResidues.items():
            if 0 < ri < chain_sizes[ci]:
                keep[(ci, ri)] = names
            else:
                dropped_terminal[f"{ci}:{ri}"] = list(names)
        fixer.missingResidues = keep
        fixer.findMissingAtoms()
        n_missing_atoms_before = sum(len(v) for v in fixer.missingAtoms.values())
        fixer.addMissingAtoms()
        fixed_tmp = C.STRUCT / f"{ab}_wt_fixed_tmp.pdb"
        with open(fixed_tmp, "w") as fh:
            PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)

        # renumber all chains sequentially 1..N (antigen kept crystal numbering for the gap-filling step)
        st_fix = parser.get_structure(ab + "_fix", str(fixed_tmp))
        chains_renum = []
        for ch in st_fix[0]:
            rs = [r for r in ch if r.id[0] == " "]
            chains_renum.append({"id": ch.id, "residues": [C.bio_residue_to_dict(r) for r in rs]})
        wt_heavy = C.STRUCT / f"{ab}_wt_heavy.pdb"
        C.write_pdb_text(wt_heavy, chains_renum, seqres=True)

        # ---- inspect rebuilt WT, locate mutation targets by chain sequence index ----
        st_wt = parser.get_structure(ab + "_wt", str(wt_heavy))
        wt_chains = {}
        for ch in st_wt[0]:
            rs = [r for r in ch if r.id[0] == " "]
            wt_chains[ch.id] = {
                "residues": rs,
                "seq": "".join(seq1(r.resname) for r in rs),
            }

        # For heavy/light, expected modelled sequence = reference span [first..last] (PDBFixer fills internal gaps)
        target_by_chain = {}
        for label, cid in [("heavy", "H"), ("light", "L")]:
            exp_seq = built[label]["expected_model_seq"]
            got = wt_chains[cid]["seq"]
            assert exp_seq == got, (ab, label, len(exp_seq), len(got))
            first = built[label]["span_ref_0based"][0]
            for ri in built[label]["ref_idx"]:
                target_by_chain[(label, ri)] = wt_chains[cid]["residues"][ri - first]

        muts = audit[(audit.antibody == ab) & (audit.status == "MAPPED")].copy()
        mut_specs = []
        for _, m in muts.iterrows():
            label = "heavy" if str(m.listed_label).startswith("H:") else "light"
            ref_pos = int(str(m.seqpos_label).split(">")[0][1:-1]) - 1
            res = target_by_chain.get((label, ref_pos))
            if res is None:
                raise RuntimeError(f"cannot locate mutation {m.listed_label} in {ab} {label} refpos {ref_pos}")
            assert seq1(res.resname) == m.wt_aa, (ab, m.listed_label, res.resname, m.wt_aa)
            mut_specs.append(dict(
                listed_label=str(m.listed_label), seqpos_label=str(m.seqpos_label),
                wt_aa=str(m.wt_aa), mut_aa=str(m.mut_aa),
                label=label, ref_pos=ref_pos,
                final_chain=str(res.get_parent().id), final_resseq=int(res.id[1]),
                wt3=res.resname, mut3=C.AA3[str(m.mut_aa)],
                orig_crystal_chain=str(m.cocrystal_chain), orig_crystal_resseq=int(m.cocrystal_resseq),
                classification=str(m.classification), direct_lt_4p5=bool(m.direct_lt_4p5),
                min_dist_A=float(m.min_dist_A),
            ))

        # ---- apply mutations with PDBFixer on the prepared WT heavy-atom PDB ----
        fixer_m = PDBFixer(filename=str(wt_heavy))
        fixer_m.findMissingResidues()
        fixer_m.missingResidues = {}
        by_chain = {}
        for s in mut_specs:
            by_chain.setdefault(s["final_chain"], []).append(f"{s['wt3']}-{s['final_resseq']}-{s['mut3']}")
        for cid, mlist in by_chain.items():
            fixer_m.applyMutations(mlist, cid)
        fixer_m.findMissingAtoms()
        fixer_m.addMissingAtoms()
        mut_heavy = C.STRUCT / f"{ab}_mut_heavy.pdb"
        with open(mut_heavy, "w") as fh:
            PDBFile.writeFile(fixer_m.topology, fixer_m.positions, fh, keepIds=True)

        # ---- verify mutant ----
        st_mut = parser.get_structure(ab + "_mut", str(mut_heavy))
        mut_ok = True
        for s in mut_specs:
            r = st_mut[0][s["final_chain"]][s["final_resseq"]]
            ok = (r.resname == s["mut3"]) and r.id[0] == " "
            mut_ok &= ok
        n_atoms_wt = sum(1 for a in st_wt.get_atoms())
        n_atoms_mut = sum(1 for a in st_mut.get_atoms())
        n_res_wt = sum(1 for _ in st_wt.get_residues())
        n_res_mut = sum(1 for _ in st_mut.get_residues())
        assert mut_ok and n_res_wt == n_res_mut, (ab, mut_ok, n_res_wt, n_res_mut, n_atoms_wt, n_atoms_mut)

        for s in mut_specs:
            mut_rows.append(dict(
                antibody=ab, pdb_id=pid, **{k: s[k] for k in [
                    "listed_label", "seqpos_label", "wt_aa", "mut_aa", "final_chain",
                    "final_resseq", "wt3", "mut3", "orig_crystal_chain", "orig_crystal_resseq",
                    "classification", "direct_lt_4p5", "min_dist_A"]},
                mapped_copy_equals_audit_copy=bool(
                    (s["label"] == "heavy" and str(s["orig_crystal_chain"]) == hc)
                    or (s["label"] == "light" and str(s["orig_crystal_chain"]) == lc)),
                note="native choice" if (
                    (s["label"] == "heavy" and str(s["orig_crystal_chain"]) == hc)
                    or (s["label"] == "light" and str(s["orig_crystal_chain"]) == lc))
                else "translated to chosen copy via reference alignment",
            ))

        n_mut_direct = int(sum(s["direct_lt_4p5"] for s in mut_specs))
        meta = dict(
            antibody=ab, pdb_id=pid, selected_copy=dict(heavy=hc, light=lc, antigen=ac),
            n_mutations_applied=len(mut_specs), n_direct=n_mut_direct,
            heavy=dict(ref_len=built["heavy"]["ref_len"],
                       crystal_len=built["heavy"]["crystal_len"],
                       n_crystal_modelled_residues=len(built["heavy"]["residues"]),
                       missing_internal_ref_positions=built["heavy"]["missing_internal_ref_positions"],
                       missing_terminal_ref_positions=built["heavy"]["missing_terminal_ref_positions"],
                       expected_model_len=len(built["heavy"]["expected_model_seq"])),
            light=dict(ref_len=built["light"]["ref_len"],
                       crystal_len=built["light"]["crystal_len"],
                       n_crystal_modelled_residues=len(built["light"]["residues"]),
                       missing_internal_ref_positions=built["light"]["missing_internal_ref_positions"],
                       missing_terminal_ref_positions=built["light"]["missing_terminal_ref_positions"],
                       expected_model_len=len(built["light"]["expected_model_seq"])),
            antigen=dict(chain=ac, n_crystal_residues=len(ag_res), n_after_fix=len(wt_chains["A"]["residues"]),
                         crystal_resseq_range=[int(ag_res_raw[0].id[1]), int(ag_res_raw[-1].id[1])],
                         rebuilt_missing_residues={str(k): v for k, v in keep.items()}),
            pdb_fixer=dict(missing_before_filter=mr_raw, dropped_terminal_missing=dropped_terminal,
                           n_missing_atoms_added_wt=n_missing_atoms_before,
                           mutated_heavy_pdb=str(mut_heavy.name)),
            chain_lengths_final={cid: len(v["residues"]) for cid, v in wt_chains.items()},
            n_atoms_heavy=n_atoms_wt,
            mutations=[{k: s[k] for k in ["listed_label", "seqpos_label", "wt_aa", "mut_aa",
                                           "final_chain", "final_resseq", "wt3", "mut3",
                                           "classification", "direct_lt_4p5", "min_dist_A"]}
                       for s in mut_specs],
        )
        C.write_json(C.STRUCT / f"{ab}_meta.json", meta)
        all_meta[ab] = meta
        print(f"[prep] {ab} {pid}: Fv H={len(built['heavy']['residues'])} L={len(built['light']['residues'])} "
              f"Ag={meta['antigen']['n_after_fix']} (raw {len(ag_res)}) atoms={n_atoms_wt} muts={len(mut_specs)} "
              f"missingH={built['heavy']['missing_internal_ref_positions']} rebuiltAg={meta['antigen']['rebuilt_missing_residues']}", flush=True)
        prep_rows.append(dict(antibody=ab, pdb_id=pid, heavy_copy=hc, light_copy=lc, antigen_copy=ac,
                              fv_heavy_res=len(built["heavy"]["residues"]),
                              fv_light_res=len(built["light"]["residues"]),
                              antigen_crystal_res=len(ag_res),
                              antigen_model_res=meta["antigen"]["n_after_fix"],
                              n_atoms_heavy=n_atoms_wt, n_mutations=len(mut_specs),
                              n_direct=n_mut_direct,
                              strata="direct" if n_mut_direct > 0 else "no_direct",
                              missing_internal_ref_positions=";".join(map(str, built["heavy"]["missing_internal_ref_positions"])) or "",
                              rebuilt_antigen_loops=str(meta["antigen"]["rebuilt_missing_residues"]),
                              missing_terminal_positions=str(dict(heavy=built["heavy"]["missing_terminal_ref_positions"],
                                                                  light=built["light"]["missing_terminal_ref_positions"])),
                              n_internal_missing=len(built["heavy"]["missing_internal_ref_positions"])))

    # write mutation map + prep meta
    with open(C.OUT / "task_g2_mutation_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mut_rows[0].keys()))
        w.writeheader(); w.writerows(mut_rows)
    C.write_json(C.OUT / "task_g2_prep_meta.json", dict(
        schema="echo_v63_gpu_final.task_g2_prep.v1",
        generated_utc=C.utc_now(), core_sha256_start=h_start, core_sha256_end=C.assert_core("prep_end"),
        method=dict(
            copy_selection="asymmetric-unit copy (heavy, light, antigen) with the most mapped mutations; antigen copy chosen by direct heavy-atom contact with the chosen Fv",
            fv_extraction="local (Smith-Waterman) pairwise alignment (match +2, mismatch -1, gap open -10, extend -0.5) of the Jain ABodyBuilder2 Fv reference chain to each crystal chain (local avoids spurious C-terminal extension into CH1/CL); crystal residues aligned to reference are kept, constant domains dropped",
            loop_rebuild="internal unresolved loops rebuilt by PDBFixer (addMissingAtoms fills missingResidues): 5CSZ gantenerumab VH CDR-H3 crystal 102-108 (7 res, at the interface), 9SG2 antigen loop 52-63 (12 res, distal), 7ELX antigen 63-64 (2 res), 4EDW antigen 63 and 66 (2x1 res); original crystal numbering + full SEQRES used to detect gaps; N-terminal unresolved Q1 / C-terminal unresolved residues are NOT modelled",
            mutation="PDBFixer.applyMutations (template-based side-chain rebuild after truncating to CB) + addMissingAtoms; rotamer relaxation/minimization done in task_g2_openmm.py",
            bimagrumab_Q1E="NOT applied (audit UNMAPPED H:gap_in_alignment: crystal 5NGV H starts at V2; Q1 absent); bimagrumab carries 4 mutations, 8 other mAbs carry 5 each = 44 mutations, exactly the 44 mapped sites of task1 audit",
            numbering="all chains renumbered sequentially 1..N; mapping in task_g2_mutation_map.csv",
        ),
        n_mabs=len(C.MABS), n_mutations_total=len(mut_rows),
        n_mutations_by_mab={m["antibody"]: m["n_mutations_applied"] for m in all_meta.values()},
        per_mab=all_meta,
    ))
    with open(C.OUT / "task_g2_prep_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prep_rows[0].keys())); w.writeheader(); w.writerows(prep_rows)
    C.log(f"DONE G2-A prep: {len(C.MABS)} mAbs, {len(mut_rows)} mutations; core_sha_end={C.assert_core('prep_end')[:16]}...")


if __name__ == "__main__":
    main()


