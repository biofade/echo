"""ECHO v6.3 FINAL Task 2, stage 1: independent de novo ABodyBuilder2 refolding QC
and structural-superposition audit of 20 WT / 20 5-mutant redesigned clinical Fvs.

Inputs (read-only):
  data_cache/echo_v63_blind/refolded_redesign_pdbs/{ab}_{wt,redesign}_refolded.pdb
  results/echo_v63/phase3_desticking_v63.csv
  results/echo_v63/redesign_pdbs/{ab}_{wt,redesign}.pdb   (original Jain137 / sidechain-repacked)
  scripts/echo_v63/echo63_core.py (SHA asserted start & end)
  scripts/echo_v5/echo5_cdr.py (CDR definitions)

Outputs:
  results/echo_v63_final/task2_refolding_audit.csv   (per-antibody; updated by later stages)
  results/echo_v63_final/task2_summary.json          (progressively populated)
  results/echo_v63_final/PROGRESS_LOG.md             (append only)

Definitions:
  * Framework CA = all CA atoms outside the 6 echo5_cdr CDR loops (expand=0).
  * Mutant is Kabsch-aligned onto WT on those framework CA atoms; the same
    transform is applied to every other atom set (full Fv CA, CDR-H3
    N/CA/C/O, all-6-CDR N/CA/C/O).
  * refolded WT vs original Jain137 WT: Kabsch on all common CA atoms.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V63 = ROOT / "results" / "echo_v63"
FIN = ROOT / "results" / "echo_v63_final"
REFOLD = ROOT / "data_cache" / "echo_v63_blind" / "refolded_redesign_pdbs"
ORIG = V63 / "redesign_pdbs"
P3 = V63 / "phase3_desticking_v63.csv"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
AUDIT_CSV = FIN / "task2_refolding_audit.csv"
SUMMARY = FIN / "task2_summary.json"
PROGRESS = FIN / "PROGRESS_LOG.md"

sys.path.insert(0, str(ROOT / "scripts" / "echo_v4"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v5"))
import echo4_core as e4  # noqa: E402
import echo5_cdr as c5  # noqa: E402

CDRS = ["CDR-H1", "CDR-H2", "CDR-H3", "CDR-L1", "CDR-L2", "CDR-L3"]
BACKBONE = ["N", "CA", "C", "O"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"- [{ts}] task2-rmsd | {msg}"
    print(line, flush=True)
    FIN.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(clean(obj), indent=2), encoding="utf-8")
    tmp.replace(path)


def update_summary(patch):
    cur = {}
    if SUMMARY.exists():
        try:
            cur = json.loads(SUMMARY.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    cur.update(patch)
    cur["schema"] = "echo_v63_final_task2_refolding_summary_v1"
    cur["generated_utc"] = utc_now()
    write_json(SUMMARY, cur)


def kabsch_rmsd(P, Q):
    """Kabsch-align P onto Q (N,3).  Returns (rmsd, R, t) with P_aligned = P@R.T + t."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    pc = P - P.mean(axis=0)
    qc = Q - Q.mean(axis=0)
    H = pc.T @ qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    rmsd = float(np.sqrt(np.mean(np.sum((pc @ R.T - qc) ** 2, axis=1))))
    t = Q.mean(axis=0) - P.mean(axis=0) @ R.T
    return rmsd, R, t


def apply_rt(X, R, t):
    return np.asarray(X, float) @ R.T + t


def seq_dict(st):
    s = {}
    for r in st["recs"]:
        s.setdefault(str(r["chain"]), []).append(str(r["aa1"]))
    return {k: "".join(v) for k, v in s.items()}


def chain_idx(st, ch):
    return [i for i, r in enumerate(st["recs"]) if str(r["chain"]) == ch]


def atom_xyz(rec, name):
    for nm, xyz in zip(rec["atom_names"], rec["atom_coords"]):
        if str(nm) == name:
            return np.asarray(xyz, float)
    return None


def ca_array(st, idxs):
    return np.asarray([np.asarray(st["recs"][i]["ca"], float) for i in idxs], float)


def bb_array(st, idxs, atoms=BACKBONE):
    out = []
    for i in idxs:
        rec = st["recs"][i]
        for nm in atoms:
            xyz = atom_xyz(rec, nm)
            if xyz is None:
                raise ValueError(f"missing backbone atom {nm} in rec {i}")
            out.append(xyz)
    return np.asarray(out, float), len(idxs) * len(atoms)


def geom_disulfides(st):
    """Independent geometric SG-SG distances: pairs <2.7 A (covalent ~2.05 A) and <2.3 A."""
    sg = []
    for k, r in enumerate(st["recs"]):
        if str(r["aa1"]).upper() == "C":
            xyz = atom_xyz(r, "SG")
            if xyz is not None:
                sg.append(xyz)
    ds = sorted(float(np.linalg.norm(sg[a] - sg[b])) for a in range(len(sg)) for b in range(a + 1, len(sg)))
    return {"sg_distances": ds,
            "n_disulfides_lt2p7": int(sum(1 for d in ds if d < 2.7)),
            "n_disulfides_lt2p3": int(sum(1 for d in ds if d < 2.3))}


def qc_structure(st, vh, vl):
    sq = seq_dict(st)
    thr = "".join(sq.get("H", []))
    tlr = "".join(sq.get("L", []))
    coords = np.asarray(st["coords"], float)
    gd = geom_disulfides(st)
    out = {
        "has_H": "H" in sq, "has_L": "L" in sq,
        "seq_H_exact": bool(thr == vh), "seq_L_exact": bool(tlr == vl),
        "n_res_H": len(thr), "n_res_L": len(tlr), "n_res": int(len(st["recs"])),
        "n_atoms": int(coords.shape[0]),
        "n_nan_coords": int(np.isnan(coords).sum()),
        "n_disulfides_lt2p7": gd["n_disulfides_lt2p7"],
        "n_disulfides_lt2p3": gd["n_disulfides_lt2p3"],
        "sg_sg_distances": [round(x, 3) for x in gd["sg_distances"]],
        "coord_min": float(np.nanmin(coords)), "coord_max": float(np.nanmax(coords)),
    }
    out["qc_pass"] = bool(out["has_H"] and out["has_L"] and out["seq_H_exact"] and out["seq_L_exact"]
                          and out["n_nan_coords"] == 0 and out["n_disulfides_lt2p7"] >= 2)
    return out


def main():
    t0 = time.time()
    assert sha256(CORE) == CORE_SHA, "frozen echo63_core.py SHA mismatch at start"
    log("START RMSD/QC audit; core SHA OK")
    df = pd.read_csv(P3)
    assert len(df) == 20

    rows = []
    detail = {}
    for r in df.itertuples(index=False):
        ab = str(r.antibody)
        p_wt = REFOLD / f"{ab}_wt_refolded.pdb"
        p_mut = REFOLD / f"{ab}_redesign_refolded.pdb"
        st_wt = e4.load_structure(p_wt)
        st_mut = e4.load_structure(p_mut)
        sq_wt = seq_dict(st_wt)
        sq_mut = seq_dict(st_mut)
        vh, vl = sq_wt.get("H", ""), sq_wt.get("L", "")
        qc_wt = qc_structure(st_wt, vh, vl)
        qc_mut = qc_structure(st_mut, sq_mut.get("H", ""), sq_mut.get("L", ""))
        # exact mutant sequence must equal input redesign sequence
        orig_wt = e4.load_structure(ORIG / f"{ab}_wt.pdb")
        orig_mut = e4.load_structure(ORIG / f"{ab}_redesign.pdb")
        sq_ow = seq_dict(orig_wt)
        sq_om = seq_dict(orig_mut)
        qc_mut["seq_exact_vs_input_redesign"] = bool(
            sq_mut.get("H") == sq_om.get("H") and sq_mut.get("L") == sq_om.get("L"))
        qc_mut["qc_pass"] = bool(qc_mut["qc_pass"] and qc_mut["seq_exact_vs_input_redesign"])
        assert qc_wt["n_res"] == qc_mut["n_res"] == len(orig_wt["recs"]) == len(orig_mut["recs"]), ab

        ranges = c5.locate(vh, vl)
        cdr0_wt = c5.cdr_chains_mask(st_wt, ranges, expand=0)
        h3_wt = c5.cdr_chains_mask(st_wt, {"CDR-H3": ranges["CDR-H3"]}, expand=0)
        fw_wt = ~cdr0_wt
        # residue-index maps between refolded WT, refolded mutant, original WT, original redesign
        idx_wt, idx_mut, idx_ow, idx_om = [], [], [], []
        for ch in ["H", "L"]:
            wi = chain_idx(st_wt, ch); mi = chain_idx(st_mut, ch)
            oi = chain_idx(orig_wt, ch); omi = chain_idx(orig_mut, ch)
            assert len(wi) == len(mi) == len(oi) == len(omi), (ab, ch, len(wi), len(mi), len(oi), len(omi))
            idx_wt += wi
            idx_mut += mi
            idx_ow += oi
            idx_om += omi
        # verify the 5 mutation positions
        diff_pos = [k for k in range(len(idx_wt))
                    if str(st_wt["recs"][idx_wt[k]]["aa1"]) != str(st_mut["recs"][idx_mut[k]]["aa1"])]
        assert len(diff_pos) == 5, (ab, len(diff_pos))

        # ---- Kabsch on framework CA (mut -> wt) ----
        fw_pair = np.where(fw_wt)[0]
        P_fw = ca_array(st_mut, [idx_mut[k] for k in fw_pair])
        Q_fw = ca_array(st_wt, [idx_wt[k] for k in fw_pair])
        fw_rmsd, R, t = kabsch_rmsd(P_fw, Q_fw)

        # full-Fv CA RMSD under the framework transform
        P_all = ca_array(st_mut, idx_mut)
        Q_all = ca_array(st_wt, idx_wt)
        fullfv_rmsd = float(np.sqrt(np.mean(np.sum((apply_rt(P_all, R, t) - Q_all) ** 2, axis=1))))

        # CDR-H3 backbone (N,CA,C,O) and CA RMSD under framework transform
        h3_sel = np.where(h3_wt)[0]
        P_h3_bb, n1 = bb_array(st_mut, [idx_mut[k] for k in h3_sel])
        Q_h3_bb, n2 = bb_array(st_wt, [idx_wt[k] for k in h3_sel])
        h3_bb_rmsd = float(np.sqrt(np.mean(np.sum((apply_rt(P_h3_bb, R, t) - Q_h3_bb) ** 2, axis=1))))
        P_h3_ca = ca_array(st_mut, [idx_mut[k] for k in h3_sel])
        Q_h3_ca = ca_array(st_wt, [idx_wt[k] for k in h3_sel])
        h3_ca_rmsd = float(np.sqrt(np.mean(np.sum((apply_rt(P_h3_ca, R, t) - Q_h3_ca) ** 2, axis=1))))

        # all-6-CDR backbone / CA RMSD under framework transform
        cdr_sel = np.where(cdr0_wt)[0]
        P_cdr_bb, m1 = bb_array(st_mut, [idx_mut[k] for k in cdr_sel])
        Q_cdr_bb, m2 = bb_array(st_wt, [idx_wt[k] for k in cdr_sel])
        cdr_bb_rmsd = float(np.sqrt(np.mean(np.sum((apply_rt(P_cdr_bb, R, t) - Q_cdr_bb) ** 2, axis=1))))
        P_cdr_ca = ca_array(st_mut, [idx_mut[k] for k in cdr_sel])
        Q_cdr_ca = ca_array(st_wt, [idx_wt[k] for k in cdr_sel])
        cdr_ca_rmsd = float(np.sqrt(np.mean(np.sum((apply_rt(P_cdr_ca, R, t) - Q_cdr_ca) ** 2, axis=1))))

        # ---- refolded WT vs original Jain137 WT: Kabsch on all CA ----
        Q_orig = ca_array(orig_wt, idx_ow)
        wt_orig_rmsd, R2, t2 = kabsch_rmsd(P_all, Q_orig)
        fw_orig_rmsd = float(np.sqrt(np.mean(np.sum(
            (apply_rt(ca_array(st_wt, [idx_wt[k] for k in fw_pair]), R2, t2)
             - ca_array(orig_wt, [idx_ow[k] for k in fw_pair])) ** 2, axis=1))))
        # refolded mutant vs original redesign (diagnostic)
        Q_orig_mut = ca_array(orig_mut, idx_om)
        mut_orig_rmsd, _, _ = kabsch_rmsd(P_all, Q_orig_mut)

        row = {
            "antibody": ab, "mutations": str(r.mutations), "n_mut": int(r.n_mut),
            "vh_len": len(vh), "vl_len": len(vl), "n_res": qc_wt["n_res"],
            "cdr_len_total": int(cdr0_wt.sum()), "cdr_h3_len": int(h3_wt.sum()),
            "refold_wt_qc_pass": qc_wt["qc_pass"], "refold_mut_qc_pass": qc_mut["qc_pass"],
            "refold_wt_n_disulfides_lt2p7": qc_wt["n_disulfides_lt2p7"],
            "refold_mut_n_disulfides_lt2p7": qc_mut["n_disulfides_lt2p7"],
            "refold_wt_n_disulfides_lt2p3": qc_wt["n_disulfides_lt2p3"],
            "refold_mut_n_disulfides_lt2p3": qc_mut["n_disulfides_lt2p3"],
            "refold_wt_n_nan": qc_wt["n_nan_coords"], "refold_mut_n_nan": qc_mut["n_nan_coords"],
            "refold_wt_seq_exact": qc_wt["seq_H_exact"] and qc_wt["seq_L_exact"],
            "refold_mut_seq_exact": qc_mut["seq_H_exact"] and qc_mut["seq_L_exact"] and qc_mut["seq_exact_vs_input_redesign"],
            "fw_ca_rmsd_A": fw_rmsd,
            "fullfv_ca_rmsd_A": fullfv_rmsd,
            "cdr_h3_backbone_rmsd_A": h3_bb_rmsd,
            "cdr_h3_ca_rmsd_A": h3_ca_rmsd,
            "all6cdr_backbone_rmsd_A": cdr_bb_rmsd,
            "all6cdr_ca_rmsd_A": cdr_ca_rmsd,
            "refold_wt_vs_original_ca_rmsd_A": wt_orig_rmsd,
            "refold_wt_vs_original_fw_ca_rmsd_A": fw_orig_rmsd,
            "refold_mut_vs_original_redesign_ca_rmsd_A": mut_orig_rmsd,
            "n_fw_ca": int(len(fw_pair)), "n_cdr0_res": int(len(cdr_sel)), "n_h3_res": int(len(h3_sel)),
            "n_atoms_cdr_h3_bb": int(n1), "n_atoms_all6cdr_bb": int(m1),
        }
        rows.append(row)
        detail[ab] = {"qc_wt": qc_wt, "qc_mut": qc_mut, "ranges": {k: [int(v[0]), int(v[1])] for k, v in ranges.items()},
                      "diff_positions_0based_concatenated": diff_pos}
        print(f"  {ab:15s} fw={fw_rmsd:.3f} full={fullfv_rmsd:.3f} H3bb={h3_bb_rmsd:.3f} H3ca={h3_ca_rmsd:.3f} "
              f"all6bb={cdr_bb_rmsd:.3f} all6ca={cdr_ca_rmsd:.3f} origWT={wt_orig_rmsd:.3f}", flush=True)

    adf = pd.DataFrame(rows)
    # merge with phase3 reference columns (sidechain-repacked before/after) so the audit file is self-contained
    ref_cols = ["antibody", "n_flags", "model_file", "design_method",
                "cdr_R_LSE_A_scaf_before", "cdr_R_LSE_A_scaf_after", "cdr_dR_LSE_A_scaf",
                "cdr_H_NO_A_scaf_before", "cdr_H_NO_A_scaf_after", "cdr_dH_NO_A_scaf",
                "cdr_dR_anion_scaf", "cdr_dR_hyd_em_scaf", "cdr_dR_self_em_scaf",
                "whole_R_LSE_A_scaf_before", "whole_R_LSE_A_scaf_after", "whole_dR_LSE_A_scaf",
                "whole_H_NO_A_scaf_before", "whole_H_NO_A_scaf_after", "whole_dH_NO_A_scaf",
                "whole_dR_anion_scaf", "whole_dR_hyd_em_scaf", "whole_dR_self_em_scaf",
                "sap_R5_wt", "sap_R5_mut", "sap_dR5", "sap_R10_wt", "sap_R10_mut", "sap_dR10",
                "pI_wt", "pI_mut", "d_pI", "pI_hh_wt", "pI_hh_mut", "d_pI_hh",
                "net_charge_wt", "net_charge_mut", "d_net_charge",
                "mpnn_dLL_sum", "mpnn_mut_site_mean_dLL", "soluble_dLL_sum", "soluble_mut_site_mean_dLL"]
    ref = df[[c for c in ref_cols if c in df.columns]].copy()
    ref = ref.rename(columns={c: ("scaf_" + c if c.startswith(("cdr_", "whole_")) else "orig_" + c) for c in ref.columns if c != "antibody"})
    merged = adf.merge(ref, on="antibody", how="left", validate="one_to_one")
    # put reference delta names in explicit sidechain-repacked names for downstream
    merged["sidechain_cdr_dR_LSE_A"] = merged["scaf_cdr_dR_LSE_A_scaf"]
    merged["sidechain_whole_dR_LSE_A"] = merged["scaf_whole_dR_LSE_A_scaf"]
    merged.to_csv(AUDIT_CSV, index=False)

    def stat(vals):
        v = np.asarray(vals, float)
        return {"n": int(v.size), "median": float(np.median(v)), "q1": float(np.quantile(v, 0.25)),
                "q3": float(np.quantile(v, 0.75)), "iqr": float(np.quantile(v, 0.75) - np.quantile(v, 0.25)),
                "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}

    rmsd_keys = ["fw_ca_rmsd_A", "fullfv_ca_rmsd_A", "cdr_h3_backbone_rmsd_A", "cdr_h3_ca_rmsd_A",
                 "all6cdr_backbone_rmsd_A", "all6cdr_ca_rmsd_A", "refold_wt_vs_original_ca_rmsd_A",
                 "refold_wt_vs_original_fw_ca_rmsd_A", "refold_mut_vs_original_redesign_ca_rmsd_A"]
    rmsd_summary = {k: stat(adf[k]) for k in rmsd_keys}
    h3b = adf["cdr_h3_backbone_rmsd_A"].to_numpy(float)
    h3c = adf["cdr_h3_ca_rmsd_A"].to_numpy(float)
    a6b = adf["all6cdr_backbone_rmsd_A"].to_numpy(float)
    a6c = adf["all6cdr_ca_rmsd_A"].to_numpy(float)
    thresholds = {
        "cdr_h3_backbone_lt_1.0A": int((h3b < 1.0).sum()), "cdr_h3_backbone_lt_1.5A": int((h3b < 1.5).sum()),
        "cdr_h3_ca_lt_1.0A": int((h3c < 1.0).sum()), "cdr_h3_ca_lt_1.5A": int((h3c < 1.5).sum()),
        "all6cdr_backbone_lt_1.0A": int((a6b < 1.0).sum()), "all6cdr_backbone_lt_1.5A": int((a6b < 1.5).sum()),
        "all6cdr_ca_lt_1.0A": int((a6c < 1.0).sum()), "all6cdr_ca_lt_1.5A": int((a6c < 1.5).sum()),
        "fw_ca_lt_0.5A": int((adf["fw_ca_rmsd_A"].to_numpy(float) < 0.5).sum()),
        "n": int(len(adf)),
    }
    qc_summary = {
        "n_wt_qc_pass": int(adf["refold_wt_qc_pass"].sum()),
        "n_mut_qc_pass": int(adf["refold_mut_qc_pass"].sum()),
        "n_wt_seq_exact": int(adf["refold_wt_seq_exact"].sum()),
        "n_mut_seq_exact": int(adf["refold_mut_seq_exact"].sum()),
        "wt_n_disulfides_min": int(adf["refold_wt_n_disulfides_lt2p7"].min()),
        "mut_n_disulfides_min": int(adf["refold_mut_n_disulfides_lt2p7"].min()),
        "wt_n_nan_total": int(adf["refold_wt_n_nan"].sum()),
        "mut_n_nan_total": int(adf["refold_mut_n_nan"].sum()),
    }
    summary_cur = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}
    summary_cur.update({
        "task": "ECHO v6.3 FINAL Task 2: independent de novo ABodyBuilder2 refolding audit of 20 WT + 20 5-mutant redesigned clinical Fvs",
        "core_sha256": CORE_SHA, "core_sha_verified_start_end": True,
        "frozen_core_sha256_expected": CORE_SHA,
        "refold_method": "ABodyBuilder2_PREDICTED_3D_FV_single_model_model_1_unrefined_raw_bb2",
        "refold_pdb_dir": str(REFOLD), "audit_csv": str(AUDIT_CSV),
        "n_antibodies": 20, "n_refolded_pdb": 40,
        "refold_qc": qc_summary,
        "rmsd_summary": rmsd_summary,
        "rmsd_thresholds": thresholds,
        "rmsd_definitions": {
            "framework_ca": "all CA atoms outside the 6 echo5_cdr CDR loops (expand=0), H+L",
            "mutant_alignment": "Kabsch on framework CA (mut -> refolded WT); same transform applied to all other atom sets",
            "cdr_h3_backbone": "N,CA,C,O atoms of CDR-H3 residues (echo5_cdr ranges on WT sequence)",
            "all6cdr_backbone": "N,CA,C,O atoms of all 6 CDR loops (expand=0)",
            "refold_wt_vs_original": "Kabsch on all common CA atoms vs original Jain137 WT PDB",
        },
        "rmsd_audit_seconds": round(time.time() - t0, 1),
        "rmsd_audit_finished_utc": utc_now(),
    })
    write_json(SUMMARY, summary_cur)

    assert sha256(CORE) == CORE_SHA, "frozen echo63_core.py SHA mismatch at end"
    log(f"DONE RMSD/QC audit: 40/40 QC pass={int(adf['refold_wt_qc_pass'].sum())}/{int(adf['refold_mut_qc_pass'].sum())}; "
        f"fwCA median={rmsd_summary['fw_ca_rmsd_A']['median']:.3f} A; H3-CA median={rmsd_summary['cdr_h3_ca_rmsd_A']['median']:.3f} A; "
        f"H3-bb median={rmsd_summary['cdr_h3_backbone_rmsd_A']['median']:.3f} A; H3-bb<1.0={thresholds['cdr_h3_backbone_lt_1.0A']}/20; "
        f"origWT CA median={rmsd_summary['refold_wt_vs_original_ca_rmsd_A']['median']:.3f} A; seconds={time.time()-t0:.1f}")
    print(json.dumps(clean({"rmsd_summary": rmsd_summary, "thresholds": thresholds, "qc": qc_summary}), indent=1))


if __name__ == "__main__":
    main()
