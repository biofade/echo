"""Shared helpers for ECHO v6.3 FINAL GPU Task G1 (ESM-2 650M / AbLang2 / VHH MPNN).

Writes only results/echo_v63_gpu_final/task_g1_* (+PROGRESS_LOG.md append).
Core SHA-256 asserted at start/end of every entry point.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63"
PLM = ROOT / "results" / "echo_v63_plm"
OUT = ROOT / "results" / "echo_v63_gpu_final"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
EXPECT_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
DELIV = PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES"
DELIV5 = PKG / "05_CROSS_SCAFFOLD_VHH_AND_3D_PK"
DELIV6 = PKG / "06_CLOSED_LOOP_REDESIGN_AND_REFOLDING"

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
       "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
       "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
       "MSE": "M", "SEC": "U", "PYL": "O"}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def assert_core(where: str = "") -> str:
    h = sha256(CORE)
    if h != EXPECT_SHA:
        raise SystemExit(f"CORE SHA MISMATCH at {where}: {h}")
    return h


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str, tag: str = "g1") -> None:
    s = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(s, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "PROGRESS_LOG.md", "a", encoding="utf-8") as f:
        f.write(f"- {now()} | {tag} | {msg}\n")


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pdb_seq(path):
    """First CA-model sequence per chain in PDB order (chains H/L; altloc ignored)."""
    out = {}
    for l in open(path, errors="ignore"):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            aa = AA3.get(l[17:20].strip())
            if aa:
                out.setdefault(l[21], []).append(aa)
    return {k: "".join(v) for k, v in out.items()}


def norm_seq(s) -> str:
    if s is None:
        return ""
    s = str(s).strip().upper()
    return "" if s in ("NAN", "NONE") else s


def chain_key(seq: str) -> str:
    return hashlib.sha1(seq.encode()).hexdigest()[:16]


def load_rows(include_fig6: bool = True) -> pd.DataFrame:
    """Canonical 708 cohort rows (task2_analysis_rows order) + 40 Fig6 refold rows.

    Adds harmonized baseline columns (net_charge_pH74, pI, GRAVY, SAP_R5, SAP_R10,
    TAP_PPC, TAP_PSH, MPNN_LL_mean, SolMPNN_LL_mean), lc_subtype, Tg32 CL>7.68 flag.
    """
    rows = pd.read_csv(PLM / "task2_analysis_rows.csv", low_memory=False).reset_index(drop=True)
    assert len(rows) == 708, len(rows)
    rows["state"] = "native"
    rows["sequence_VH"] = [norm_seq(x) for x in rows["sequence_VH"]]
    rows["sequence_VL"] = [norm_seq(x) for x in rows["sequence_VL"]]
    rows["len_VH"] = rows["sequence_VH"].str.len()
    rows["len_VL"] = rows["sequence_VL"].str.len()
    rows["row_id"] = rows["row_id"].astype(str)
    rows["antibody_id"] = rows["antibody_id"].astype(str)
    rows["cohort"] = rows["cohort"].astype(str)

    # ---- lc_subtype (kappa/lambda metadata from blind phase1 tables) ----
    g1 = pd.read_csv(DELIV / "phase1_gdpa1_scores.csv", low_memory=False)
    g3 = pd.read_csv(DELIV / "phase1_gdpa3_scores.csv", low_memory=False)
    lc = pd.concat([g1[["antibody_id", "lc_subtype"]], g3[["antibody_id", "lc_subtype"]]],
                   ignore_index=True).drop_duplicates("antibody_id")
    lc["antibody_id"] = lc["antibody_id"].astype(str)
    rows = rows.merge(lc, on="antibody_id", how="left")

    # ---- harmonized baseline features for 461 Fv rows (Jain137/GDPa1/GDPa3) ----
    mb = pd.read_csv(DELIV / "task1_modern_baselines_scores.csv", low_memory=False)
    mb["cohort"] = mb["dataset"].astype(str)
    mb["antibody_id"] = mb["antibody_id"].astype(str)
    mbk = mb[["cohort", "antibody_id", "net_charge_pH74", "pI", "GRAVY", "SAP_R5", "SAP_R10",
              "TAP_PPC", "MPNN_LL_mean", "SolMPNN_LL_mean"]].drop_duplicates(["cohort", "antibody_id"])
    rows = rows.merge(mbk, on=["cohort", "antibody_id"], how="left", suffixes=("", "_mb"))

    # ---- Tg32 from 3D scores ----
    tg = pd.read_csv(DELIV5 / "task3_tg32_3d_scores.csv", low_memory=False)
    tg["cohort"] = "Tg32"
    tg["antibody_id"] = tg["antibody_id"].astype(str)
    tgk = tg[["cohort", "antibody_id", "net_charge", "pI", "GRAVY", "SAP5", "SAP10", "TAP_PPC"]].copy()
    tgk = tgk.rename(columns={"net_charge": "net_charge_pH74", "SAP5": "SAP_R5", "SAP10": "SAP_R10"})
    rows = rows.merge(tgk, on=["cohort", "antibody_id"], how="left", suffixes=("", "_tg"))

    # ---- VHH from task4 scores ----
    vh = pd.read_csv(DELIV5 / "task4_vhh_scores.csv", low_memory=False)
    vh["cohort"] = np.where(vh["cohort"].astype(str) == "index48", "VHH_index48", "VHH_library160")
    vh["antibody_id"] = vh["vhh_id"].astype(str)
    vhk = vh[["cohort", "antibody_id", "net_charge_pH74", "pI", "GRAVY", "SAP_R5", "SAP_R10", "TAP_PPC"]].copy()
    rows = rows.merge(vhk, on=["cohort", "antibody_id"], how="left", suffixes=("", "_vh"))

    # fill harmonized net_charge/pI/GRAVY from _tg/_vh where base is NaN
    for c in ["net_charge_pH74", "pI", "GRAVY", "SAP_R5", "SAP_R10", "TAP_PPC"]:
        base = rows[c].astype(float)
        for suf in ("_tg", "_vh"):
            if c + suf in rows.columns:
                base = base.fillna(rows[c + suf].astype(float))
        rows[c] = base

    # ---- Tg32 rapid CL > 7.68 threshold ----
    cl = rows["cl_ml_day_kg"].astype(float)
    rows["rapid_cl_gt_7.68"] = np.where(np.isfinite(cl), (cl > 7.68).astype(float), np.nan)
    rows["rapid_cl_gt_5.4"] = np.where(np.isfinite(cl), (cl > 5.4).astype(float), np.nan)
    # per-residue 35M zero-shot LL for context
    rows["ESM2_35M_LL_mean"] = rows["ESM2_LL_mean"].astype(float)
    rows["ESM2_35M_LL_residue_weighted"] = rows["ESM2_LL_residue_weighted"].astype(float)

    if include_fig6:
        sc = pd.read_csv(DELIV6 / "task2_refolded_scores.csv", low_memory=False)
        au = pd.read_csv(DELIV6 / "task2_refolding_audit.csv", low_memory=False)
        f6 = []
        for i, r in sc.iterrows():
            pdb_name = Path(str(r["pdb_path"]).replace("\\", "/")).name
            pdb = ROOT / "data_cache" / "echo_v63_blind" / "refolded_redesign_pdbs" / pdb_name
            ss = pdb_seq(pdb)
            vhh = ss.get("H", "")
            vll = ss.get("L", "")
            assert len(vhh) == int(r["n_res"]) - len(vll), (r["antibody"], len(vhh), len(vll), r["n_res"])
            state = str(r["state"]).lower()
            ab = str(r["antibody"])
            rec = {
                "cohort": "Fig6_refold", "row_id": f"Fig6::{ab}::{state}", "antibody_id": ab,
                "antibody_name": ab, "pdb_name": pdb_name,
                "sequence_VH": vhh, "sequence_VL": vll, "len_VH": len(vhh), "len_VL": len(vll),
                "strict_unseen": False, "state": state,
                "echo_whole_R_LSE_A": float(r["whole_R_LSE_A_scaf"]),
                "echo_cdr_R_LSE_A": float(r["cdr_R_LSE_A_scaf"]),
                "echo_whole_R_hyd_em": float(r["whole_R_hyd_em_scaf"]),
                "echo_cdr_R_hyd_em": float(r["cdr_R_hyd_em_scaf"]),
                "echo_whole_R_anion": float(r["whole_R_anion_scaf"]),
                "echo_cdr_R_anion": float(r["cdr_R_anion_scaf"]),
                "TAP_PSH": float(r.get("TAP_PSH", np.nan)),
                "TAP_PPC": float(r.get("TAP_PPC", np.nan)),
                "TAP_risk_z": float(r.get("TAP_risk_z", np.nan)),
                "net_charge_pH74": float(r.get("net_charge", np.nan)),
                "pI": float(r.get("pI", np.nan)),
                "GRAVY": float(r.get("GRAVY", np.nan)),
                "SAP_R5": float(r.get("SAP5", np.nan)),
                "SAP_R10": float(r.get("SAP10", np.nan)),
            }
            f6.append(rec)
        f6 = pd.DataFrame(f6)
        # join MPNN/Sol WT/mut refold means from audit
        au_map = {}
        for _, a in au.iterrows():
            ab = str(a["antibody"])
            au_map[(ab, "wt")] = (a.get("mpnn_wt_mean_LL_refold", np.nan), a.get("soluble_wt_mean_LL_refold", np.nan))
            au_map[(ab, "mutant")] = (a.get("mpnn_mut_mean_LL_refold", np.nan), a.get("soluble_mut_mean_LL_refold", np.nan))
        f6["MPNN_LL_mean"] = [au_map[(ab, st)][0] for ab, st in zip(f6.antibody_id, f6.state)]
        f6["SolMPNN_LL_mean"] = [au_map[(ab, st)][1] for ab, st in zip(f6.antibody_id, f6.state)]
        f6["multi_flag"] = np.nan
        f6["strict_unseen"] = False
        f6["lc_subtype"] = f6["antibody_id"].map(rows.drop_duplicates("antibody_id").set_index("antibody_id")["lc_subtype"])
        # mutations string for traceability
        mut = au.set_index("antibody")["mutations"].to_dict()
        f6["mutations"] = np.where(f6["state"] == "mutant", f6["antibody_id"].map(mut), "")
        f6["n_mut"] = np.where(f6["state"] == "mutant", 5, 0)
        rows = pd.concat([rows, f6], ignore_index=True, sort=False)

    # ensure numeric
    for c in ["multi_flag", "label_binary", "biorep_average", "rapid_cl_gt_5.4", "rapid_cl_gt_7.68",
              "tier1_low_Tm2", "tier1_low_Titer", "echo_whole_R_LSE_A", "echo_cdr_R_LSE_A"]:
        if c in rows.columns:
            rows[c] = pd.to_numeric(rows[c], errors="coerce")
    return rows


def build_chains(rows: pd.DataFrame):
    """Return dict: key -> {"seq": str, "roles": [(row_idx, "H"/"L"), ...]} deduped by sequence."""
    chains = {}
    for i, r in rows.iterrows():
        for role, s in (("H", r["sequence_VH"]), ("L", r["sequence_VL"])):
            if not s:
                continue
            k = chain_key(s)
            if k not in chains:
                chains[k] = {"seq": s, "roles": []}
            chains[k]["roles"].append((int(i), role))
    return chains
