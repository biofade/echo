"""ECHO v6.3 FINAL GPU Task G5 - build Supplementary_Tables_Master.xlsx.

Single reproducible builder for the audit-proof supplementary workbook.  Reads
only authoritative local inputs under results/ECHO_MANUSCRIPT_PACKAGE_V63,
results/echo_v63_plm, results/echo_v63_nc_boost and the new GPU outputs under
results/echo_v63_gpu_final.  Writes:

  results/echo_v63_gpu_final/Supplementary_Tables_Master.xlsx
  results/echo_v63_gpu_final/master_excel_qc.json   (via the validator)

Run:  python scripts/echo_v63_gpu_final/task_g5_build_master_excel.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "echo_v63_gpu_final"
PKG = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63"
PLM = ROOT / "results" / "echo_v63_plm"
NC = ROOT / "results" / "echo_v63_nc_boost"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
OUT_XLSX = RES / "Supplementary_Tables_Master.xlsx"
OUT_QC = RES / "master_excel_qc.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g5_sheet_specs as SPECS  # noqa: E402

EXPECT_SHA = SPECS.CORE_SHA_EXPECTED


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jload(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def pick(df: pd.DataFrame, cols, rename=None) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"missing columns: {missing}")
    out = df.loc[:, cols].copy()
    if rename:
        out = out.rename(columns=rename)
    return out


def clean_text(s: str) -> str:
    s = str(s).replace("\r", " ").replace("\n", " ")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", s)
    return s


def sanitize(df: pd.DataFrame) -> pd.DataFrame:
    """Make a DataFrame Excel-safe (unique str columns, JSON-able objects)."""
    out = df.copy()
    out.columns = [clean_text(c).strip() for c in out.columns]
    # de-duplicate column names
    seen = {}
    newcols = []
    for c in out.columns:
        if c in seen:
            seen[c] += 1
            c = f"{c}__{seen[c]}"
        else:
            seen[c] = 0
        newcols.append(c)
    out.columns = newcols
    for c in out.columns:
        if out[c].dtype == object:
            def _conv(v):
                if isinstance(v, (list, dict, tuple, set, np.ndarray)):
                    return json.dumps(v, ensure_ascii=False, default=str)
                if isinstance(v, str):
                    return clean_text(v)
                return v
            out[c] = out[c].map(_conv)
    # normalise numpy bools / ints to object-friendly python types where needed
    return out


def drop_allnan(df: pd.DataFrame, keep=()) -> pd.DataFrame:
    drop = [c for c in df.columns if c not in keep and df[c].isna().all()]
    return df.drop(columns=drop) if drop else df


def make_portable(df: pd.DataFrame) -> pd.DataFrame:
    """Replace absolute local filesystem paths in object columns by basenames."""
    out = df.copy()
    ren = {}
    _abs = re.compile(r"^(?:[A-Za-z]:[\\/]|/)")
    for c in out.columns:
        if out[c].dtype == object:
            try:
                s = out[c].astype(str)
                if s.str.match(_abs).any():
                    out[c] = out[c].map(
                        lambda v: Path(str(v).replace("\\", "/")).name
                        if isinstance(v, str) and _abs.match(v) else v)
                    if str(c).endswith("_path"):
                        ren[c] = str(c)[:-5] + "_file"
            except Exception:
                pass
    if ren:
        out = out.rename(columns=ren)
    return out


# --------------------------------------------------------------------------- #
# source loaders
# --------------------------------------------------------------------------- #
def load_plm35() -> pd.DataFrame:
    d = pd.read_csv(PLM / "task1_esm2_zeroshot_scores.csv", low_memory=False)
    return d


def load_g1() -> dict:
    """Load the G1 per-antibody outputs available locally (may be empty)."""
    out = {"present": False, "combined": None, "esm650": None, "ablang2": None,
           "vhh_mpnn": None, "files": []}
    for fn in ("task_g1_per_antibody_scores.csv", "task_g1_plm_zeroshot_scores.csv"):
        p = RES / fn
        if p.exists():
            out["combined"] = pd.read_csv(p, low_memory=False)
            out["present"] = True
            out["files"].append(p.name)
            break
    for key, fn in [("esm650", "task_g1_esm650_per_antibody.csv"),
                    ("ablang2", "task_g1_ablang2_per_antibody.csv"),
                    ("vhh_mpnn", "task_g1_vhh_mpnn.csv")]:
        q = RES / fn
        if q.exists():
            out[key] = pd.read_csv(q, low_memory=False)
            out["files"].append(fn)
    if out["combined"] is None and (out["esm650"] is not None or out["ablang2"] is not None):
        # assemble a combined frame on (cohort, row_id, antibody_id)
        base = out["esm650"] if out["esm650"] is not None else out["ablang2"]
        keys = [c for c in ["cohort", "row_id", "antibody_id", "state"] if c in base.columns]
        comb = base[keys].copy()
        for part in (out["esm650"], out["ablang2"]):
            if part is None:
                continue
            kk = [c for c in keys if c in part.columns]
            valcols = [c for c in part.columns if c not in ("cohort", "row_id", "antibody_id", "state")]
            comb = comb.merge(part[kk + valcols], on=kk, how="left")
        out["combined"] = comb
    return out


def g1_model_columns(g: pd.DataFrame, want_mpnn: bool = False):
    cols = []
    for c in g.columns:
        lc = c.lower()
        if ("esm650" in lc) or ("650" in lc and "esm" in lc) or ("ablang" in lc):
            cols.append(c)
        elif want_mpnn and "mpnn" in lc:
            cols.append(c)
    return cols


def merge_g1_models(df: pd.DataFrame, g1: dict, cohort: str, id_col: str,
                    id_map=None, want_mpnn: bool = False):
    """Left-join G1 ESM-650M / AbLang2 (and optionally VHH MPNN) columns.

    Returns (new_df, added_columns).  Handles combined or separate per-antibody
    files.  cohort is the value in the G1 'cohort' column; id_col the local id.
    """
    if not g1["present"]:
        return df, []
    g = g1["combined"]
    added = []
    out = df.copy()
    if g is not None and "antibody_id" in g.columns and "cohort" in g.columns:
        gg = g[g["cohort"].astype(str) == str(cohort)].copy()
        if len(gg):
            gg["_g5key"] = gg["antibody_id"].astype(str)
            mcol = g1_model_columns(gg, want_mpnn=want_mpnn)
            if mcol:
                ren = {}
                for c in mcol:
                    rc = c.replace("ESM650_", "ESM2_650M_").replace("ESM2_650M_masked_PLL_residue_weighted",
                                                                    "ESM2_650M_masked_PLL_residue_weighted")
                    ren[c] = rc
                keep = gg[["_g5key"] + mcol].rename(columns=ren)
                keep = keep.drop_duplicates("_g5key")
                out["_g5key"] = out[id_col].astype(str).map(lambda x: str(id_map.get(x, x)) if id_map else str(x))
                out = out.merge(keep, on="_g5key", how="left").drop(columns="_g5key")
                added += [ren[c] for c in mcol]
    # VHH ProteinMPNN / SolubleMPNN are emitted separately by G1-C
    if want_mpnn and g1.get("vhh_mpnn") is not None:
        vm = g1["vhh_mpnn"]
        if "vhh_id" in vm.columns:
            mcol = [c for c in vm.columns if ("mpnn" in c.lower() or c in ("seq_ok",))]
            # per-antibody combined table may already carry the same MPNN columns
            mcol = [c for c in mcol if c not in out.columns]
            if not mcol:
                return out, added
            keep = vm[["vhh_id"] + mcol].copy()
            keep["_g5key"] = keep["vhh_id"].astype(str)
            keep = keep.drop(columns=["vhh_id"]).drop_duplicates("_g5key")
            keep = keep.rename(columns={c: f"G1_VHH_{c}" if c not in ("seq_ok",) else "G1_VHH_seq_ok" for c in mcol})
            out["_g5key"] = out[id_col].astype(str).map(lambda x: str(id_map.get(x, x)) if id_map else str(x))
            out = out.merge(keep, on="_g5key", how="left").drop(columns="_g5key")
            added += [f"G1_VHH_{c}" if c != "seq_ok" else "G1_VHH_seq_ok" for c in mcol]
    return out, added


def add_esm35(df: pd.DataFrame, plm: pd.DataFrame, id_col: str,
              cohort_col: str | None = None, cohort_value=None,
              prefix: str = "ESM2_35M_"):
    """Join ESM-2 35M zero-shot per-antibody features from echo_v63_plm task1.

    Either match on df[cohort_col] against plm.cohort, or filter to a single
    cohort_value and match on antibody id only.
    """
    keep = ["cohort", "antibody_id", "ESM2_LL_H", "ESM2_LL_L", "ESM2_LL_mean",
            "ESM2_LL_residue_weighted", "ESM2_emb_norm_H", "ESM2_emb_norm_L"]
    p = plm[keep].copy()
    p["_g5key"] = p["antibody_id"].astype(str)
    p["_g5cohort"] = p["cohort"].astype(str)
    p = p.drop(columns=["antibody_id"])
    out = df.copy()
    out["_g5key"] = out[id_col].astype(str)
    if cohort_col is not None and cohort_col in out.columns:
        out["_g5cohort"] = out[cohort_col].astype(str)
        join_on = ["_g5cohort", "_g5key"]
    else:
        if cohort_value is not None:
            p = p[p["_g5cohort"] == str(cohort_value)]
        join_on = ["_g5key"]
    p = p.drop(columns=["cohort"]).drop_duplicates(join_on)
    p = p.rename(columns={c: prefix + c.replace("ESM2_", "") for c in keep if c not in ("cohort", "antibody_id")})
    out = out.merge(p.drop(columns=["_g5cohort"] if "_g5cohort" not in join_on else []),
                    on=join_on, how="left")
    out = out.drop(columns=[c for c in ("_g5key", "_g5cohort") if c in out.columns])
    return out


# --------------------------------------------------------------------------- #
# sheet builders
# --------------------------------------------------------------------------- #
def build_s1(nat, ps, plm):
    out = []
    # ---- S1a SCOPe 710
    d = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "natural_soluble_v63.csv", low_memory=False)
    assert len(d) == 710
    cols = ["sid", "pdb", "chain", "length", "resolution_A", "status", "net_charge", "sigma_prot_hot",
            "tr_iters", "tr_converged", "Neff_median", "max_w", "mu_bar_anion",
            "R_anion", "R_hyd_em", "R_hyd_ww", "R_prot_em", "R_prot_ww", "R_self_em", "R_self_ww",
            "R_LSE_A_nat", "H_NO_A_nat", "P_fail_A_nat",
            "R_LSE_B_nat", "H_NO_B_nat", "P_fail_B_nat",
            "R_LSE_C_nat", "H_NO_C_nat", "P_fail_C_nat"]
    s1a = pick(d, cols, rename={"length": "seq_len"}).copy()
    s1a.insert(3, "seq_len_check", (s1a["seq_len"] == d["length"]).astype(int))
    out.append(dict(name="S1a_SCOPe710", df=s1a, status="OK"))

    # ---- S1b size invariance
    si = nat["size_invariance"]
    rows = []
    for k, v in si.items():
        rows.append({"score": k, "rho_with_seq_len": float(v), "abs_rho": abs(float(v)),
                     "threshold_abs_lt": 0.25,
                     "pass": bool(abs(float(v)) < 0.25),
                     "n_domains": 710,
                     "note": "Gate-4 size invariance: |Spearman rho(score, seq_len)| < 0.25"})
    s1b = pd.DataFrame(rows)
    out.append(dict(name="S1b_SizeInvariance", df=s1b, status="OK"))

    # ---- S1c size curve
    sc = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "fig1_size_curve_v63.csv")
    out.append(dict(name="S1c_SizeCurve_Sweep", df=sc, status="OK"))

    # ---- S1d perturbation 0.5A 5 seeds
    pe = ps["perturbation_0p5A_allatom"]
    seeds = list(pe["seeds"])
    rows = []
    for mode, pre in [("HH", "HH_"), ("TR", "TR_")]:
        for m in pe["primary_metrics"]:
            k = pre + m
            if k not in pe:
                continue
            rec = pe[k]
            row = {"mode": mode, "metric": m}
            for s, rho in zip(seeds, rec["seed_rho"]):
                row[f"seed_rho_{s}"] = float(rho)
            row.update({"mean_rho": float(rec["mean"]), "min_rho": float(rec["min"]),
                        "max_rho": float(rec["max"]), "n_seeds_finite": int(rec["n_seeds_finite"]),
                        "pass_mean_gt_0.980": bool(rec["pass_mean_gt_0.980"]),
                        "pass_min_gt_0.980": bool(rec["pass_min_gt_0.980"]),
                        "sigma_A": float(pe["sigma_A"]), "n_antibodies": int(pe["n_antibodies"]),
                        "n_rows": int(pe["n_rows"]),
                        "note": "Spearman rho vs unperturbed, per seed (n=137)"})
            rows.append(row)
    s1d = pd.DataFrame(rows)
    out.append(dict(name="S1d_Perturbation_0p5A", df=s1d, status="OK"))

    # ---- S1e radius sweep
    rs = ps["radius_sweep"]["correlations"]
    s1e = pd.DataFrame(rs)
    rho_cols = [c for c in s1e.columns if c.startswith("rho_")]
    s1e["min_rho_primary"] = s1e[rho_cols].min(axis=1)
    s1e["all_primary_gt_0.92"] = s1e["min_rho_primary"] > 0.92
    out.append(dict(name="S1e_RadiusSweep", df=s1e, status="OK"))
    return out


def build_s2(ps):
    out = []
    # ---- S2a SPR 64 pairs
    spr = pd.read_csv(PKG / "02_MACRO_LAPLACE_SPR_DAVIS" / "phase3_same_kd_reversal_pairs.csv")
    assert len(spr) == 64, len(spr)
    out.append(dict(name="S2a_SPR_64Pairs", df=spr, status="OK",
                    extra={"n_unique_pair_id": int(spr.pair_id.nunique()),
                           "n_unique_entry_pair": int(spr[["entry_slow_koff", "entry_fast_koff"]].drop_duplicates().shape[0])}))

    # ---- S2b Davis 201 WT primary-target rows + canonical sign audit
    dav = pd.read_csv(PKG / "02_MACRO_LAPLACE_SPR_DAVIS" / "phase4_davis_lit_results.csv", low_memory=False)
    sign = pd.read_csv(PKG / "02_MACRO_LAPLACE_SPR_DAVIS" / "task5_davis_sign_audited.csv", low_memory=False)
    w = dav[dav["scenario"] == "LIT_PRIMARY_WT_ONLY"].copy()
    assert len(w) == 201, len(w)
    sign_w = sign[sign["scenario"] == "LIT_PRIMARY_WT_ONLY"].copy()
    m = w.merge(sign_w.drop(columns=[c for c in ["fda_approved", "pan_control", "w_T", "w1", "w_tail",
                                                 "eps_open", "drug_index", "phase4_delta_naive_open_kBT",
                                                 "phase4_delta_echo_open_kBT"] if c in sign_w.columns]),
                on=["drug_name", "scenario", "c_nM"], how="left", suffixes=("", "_sign"))
    m = m.rename(columns={"delta_naive_open_kBT": "phase4_stored_delta_naive_open_kBT",
                          "delta_echo_open_kBT": "phase4_stored_delta_echo_open_kBT"})
    keep_cols = ["drug_name", "drug_index", "c_nM", "fda_approved", "pan_control", "drug_class",
                 "mutant_targeted_exception", "primary_targets", "co_primary_targets", "on_target_columns",
                 "n_on_target", "on_target_kd_min_nM", "on_target_min_kinase", "argmin_kinase_all442",
                 "argmin_kd_nM", "argmin_in_on_target", "n_off_targets", "w_T", "w_on_sum", "w1",
                 "w1_kinase", "w1_kd_nM", "w_tail", "S_total", "eps_open", "bias_exact_open_kBT",
                 "bias_neglog_open_kBT", "identity_abs_error", "phase4_stored_delta_naive_open_kBT",
                 "phase4_stored_delta_echo_open_kBT", "selectivity_fold_naive", "selectivity_fold_echo",
                 "fold_overestimation_exp_bias", "delta_echo_wonsum_kBT", "n_off_kd_lt_c",
                 "n_off_kd_lt_100nM", "best_on_target_rank_all442", "on_target_kd_min_is_argmin",
                 "eps_closed_v5", "bias_closed_v5_ln_kBT", "overestimation_factor_closed_v5",
                 "top1_selectivity_fold_v5",
                 "scenario", "Delta_naive_canon", "Delta_ECHO_canon", "P_T_naive", "P_T_ECHO",
                 "bias_exact_open", "fold_overestimation", "horizon_crossing"]
    s2b = pick(m, keep_cols).copy()
    out.append(dict(name="S2b_Davis_201WT", df=s2b, status="OK",
                    extra={"n_drugs": int(s2b.drug_name.nunique())}))

    # ---- S2c G4 censoring summary + detailed audit (optional GPU)
    out.append(load_gpu_sheet("S2c_Davis_Censoring", "task_g4_davis_censoring_aggregate.csv",
                              "G4 Davis censoring sensitivity summary"))
    out.append(load_gpu_sheet("S2c2_Davis_Censoring_Audit", "task_g4_davis_censoring_audit.csv",
                              "G4 Davis censoring sensitivity audit"))
    return out


def build_s3(nat, plm, g1):
    out = []
    # ---- S3a Jain137
    j = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "phase2_jain137_v63.csv", low_memory=False)
    assert len(j) == 137, len(j)
    mb = pd.read_csv(PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "task1_modern_baselines_scores.csv", low_memory=False)
    jmb = mb[mb["dataset"] == "Jain137"].copy()
    phases = ["R_LSE_A_scaf", "H_NO_A_scaf", "R_anion_scaf", "R_hyd_em_scaf", "R_hyd_ww_scaf",
              "R_prot_em_scaf", "R_prot_ww_scaf", "R_self_em_scaf", "R_self_ww_scaf",
              "R_LSE_B_scaf", "R_LSE_C_scaf", "H_NO_B_scaf", "H_NO_C_scaf"]
    base = ["antibody", "model_file", "n_res", "n_disulfides", "cdr_available", "cdr_n_res",
            "cdr_n_patch_centers"]
    ecols = [f"PBS_HH_{dom}_{m}" for dom in ("whole", "cdr") for m in phases]
    base2 = ["net_charge_cap", "net_charge_legacy", "pI", "GRAVY", "aromatic_frac", "SAP_R5", "SAP_R10",
             "whole_Z_stick"]
    assay = ["PSR", "BVP", "CIC", "AC_SINS", "HIC", "ELISA", "SMAC",
             "PSR_high_risk", "BVP_high_risk", "CIC_high_risk", "AC_SINS_high_risk", "HIC_high_risk",
             "ELISA_high_risk", "SMAC_high_risk", "high_risk_count", "clinical_status", "approved",
             "nonapproved", "multi_flag", "any_flag", "n_flags", "multi3"]
    s3a = pick(j, base + ecols + base2 + assay).copy()
    mcols = ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP", "TAP_n_flags", "TAP_risk_z",
             "MPNN_LL_mean", "MPNN_LL_H_mean", "MPNN_LL_L_mean", "MPNN_LL_cdr_mean",
             "SolMPNN_LL_mean", "SolMPNN_LL_H_mean", "SolMPNN_LL_L_mean", "SolMPNN_LL_cdr_mean"]
    mcols = [c for c in mcols if c in jmb.columns]
    s3a = s3a.merge(jmb[["antibody_id"] + mcols].rename(columns={"antibody_id": "antibody"}),
                    on="antibody", how="left")
    s3a = add_esm35(s3a, plm, "antibody", cohort_value="Jain137")
    s3a, g1_added = merge_g1_models(s3a, g1, "Jain137", "antibody")
    s3a = drop_allnan(s3a, keep=[c for c in s3a.columns if c.startswith("PBS_HH_") or c.startswith("ESM2_")])
    out.append(dict(name="S3a_Jain137", df=s3a, status="OK", extra={"g1_added": g1_added}))

    # ---- S3b Makowski 206 (full source table)
    mk = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "phase3_makowski_v63.csv", low_memory=False)
    assert len(mk) == 206
    out.append(dict(name="S3b_Makowski206", df=mk, status="OK"))

    # ---- S3c Paper2 1167 (full source table + explicit definitions)
    p2 = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "phase3_paper2_v63.csv", low_memory=False)
    assert len(p2) == 1167
    p2 = p2.copy()
    p2["agg_fail_low_SEC"] = (p2["twist_sec_pct_main_peak"].astype(float) < 80.0).astype(int)
    p2["low_expr_lt1"] = (p2["twist_expression_mg_per_mL"].astype(float) < 1.0).astype(int)
    p2["agg_fail_definition"] = "twist_sec_pct_main_peak < 80.0 (analytical SEC % main peak; low-SEC / agg-fail)"
    p2["low_expr_definition"] = "twist_expression_mg_per_mL < 1.0 (Twist Fc-fusion expression, mg/mL)"
    out.append(dict(name="S3c_Paper2_1167", df=p2, status="OK"))
    return out


def load_gpu_sheet(name: str, filename: str, description: str):
    """Load a new GPU output table or emit an explicit NOT_AVAILABLE placeholder."""
    p = RES / filename
    if p.exists():
        try:
            d = pd.read_csv(p, low_memory=False)
            return dict(name=name, df=sanitize(d), status="OK", extra={"gpu_file": filename})
        except Exception as exc:  # pragma: no cover
            return dict(name=name, df=pd.DataFrame({"status": ["NOT_AVAILABLE"], "note": [f"read error: {exc}"]}),
                        status="NOT_AVAILABLE", extra={"gpu_file": filename, "error": str(exc)})
    return dict(name=name, df=pd.DataFrame({"status": ["NOT_AVAILABLE"],
                                            "note": [f"{filename} was not available at build time {datetime.now().strftime('%Y-%m-%d %H:%M')}"]}),
                status="NOT_AVAILABLE", extra={"gpu_file": filename})


def build_s5(plm, g1):
    out = []
    # ---- S5a Tg32 43
    t = pd.read_csv(PKG / "05_CROSS_SCAFFOLD_VHH_AND_3D_PK" / "task3_tg32_3d_scores.csv", low_memory=False)
    assert len(t) == 43
    t = t.copy()
    t["rapid_cl_gt_7.68"] = (t["cl_ml_day_kg"].astype(float) > 7.68).astype(int)
    t["rapid_cl_gt_5.4"] = (t["cl_ml_day_kg"].astype(float) > 5.4).astype(int)
    prim = "primary_plasma_310.15K_HH"
    phases = ["R_LSE_A_scaf", "H_NO_A_scaf", "R_anion_scaf", "R_hyd_em_scaf", "R_hyd_ww_scaf",
              "R_prot_em_scaf", "R_prot_ww_scaf", "R_self_em_scaf", "R_self_ww_scaf",
              "R_LSE_B_scaf", "R_LSE_C_scaf"]
    ecols = [f"{prim}__{dom}__{m}" for dom in ("whole", "cdr") for m in phases]
    companions = ["PBS_74_298.15K_HH__whole__R_LSE_A_scaf", "PBS_74_298.15K_HH__cdr__R_LSE_A_scaf",
                  "ACSINS_LOW_298.15K_HH__whole__R_LSE_A_scaf", "ACSINS_LOW_298.15K_HH__cdr__R_LSE_A_scaf",
                  "primary_plasma_310.15K_TR__whole__R_LSE_A_scaf", "primary_plasma_310.15K_TR__cdr__R_LSE_A_scaf"]
    base = ["antibody_id", "row_id", "cl_ml_h_kg", "t12_h", "fcrn_ng_ml", "cl_ml_day_kg", "rapid_cl_gt_5.4",
            "rapid_cl_gt_7.68", "n_res", "cdr_n_res", "n_disulfides", "qc_pass", "score_seconds"]
    baselines = ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP", "TAP_n_flags", "TAP_risk_z",
                 "MPNN_LL_mean", "MPNN_LL_cdr_mean", "SolMPNN_LL_mean", "SolMPNN_LL_cdr_mean",
                 "net_charge", "pI", "GRAVY", "SAP5", "SAP10"]
    cols = base + ecols + companions + baselines
    cols = [c for c in cols if c in t.columns]
    s5a = pick(t, cols).copy()
    # Tg32 note: task3 antibody_id is tg32_00..tg32_42 while PLM/G1/analysis rows
    # are tg32_01..tg32_43.  row_id == PLM antibody_id == source PDB basename
    # (exact VH sequence match verified).  All PLM/G1 joins therefore use row_id.
    s5a = add_esm35(s5a, plm, "row_id", cohort_value="Tg32")
    s5a, g1_added = merge_g1_models(s5a, g1, "Tg32", "row_id")
    s5a = drop_allnan(s5a, keep=[c for c in s5a.columns if "R_LSE_A" in c or c.startswith("ESM2_")])
    out.append(dict(name="S5a_Tg32_43", df=s5a, status="OK", extra={"g1_added": g1_added,
                                                                    "n_cl_gt_5.4": int(s5a["rapid_cl_gt_5.4"].sum()),
                                                                    "n_cl_gt_7.68": int(s5a["rapid_cl_gt_7.68"].sum())}))

    # ---- S5b VHH 48 + 156
    v = pd.read_csv(PKG / "05_CROSS_SCAFFOLD_VHH_AND_3D_PK" / "task4_vhh_scores.csv", low_memory=False)
    assert len(v) == 204
    v = v.copy()
    v["cohort"] = v["cohort"].astype(str).map({"index48": "VHH_index48", "library160": "VHH_library160"}).fillna(v["cohort"])
    v_phases = ["R_LSE_A_nat", "H_NO_A_nat", "R_anion_nat", "R_hyd_em_nat", "R_self_em_nat",
                "R_LSE_B_nat", "R_LSE_C_nat"]
    ecols = [f"{env}_{dom}_{m}" for env in ("ACSINS_LOW", "PBS74") for dom in ("whole", "cdr") for m in v_phases]
    base = ["vhh_id", "cohort", "split", "source_id", "label_binary", "biorep_average",
            "label_polyreactivity", "exp_phenotype_binary_source", "vhh_len", "n_res", "cdr_n_res",
            "cdr3_len", "qc_ok", "net_charge_pH74", "pI", "GRAVY", "SAP_R5", "SAP_R10",
            "TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP", "TAP_n_flags", "TAP_risk_z",
            "seconds"]
    cols = [c for c in base + ecols if c in v.columns]
    s5b = pick(v, cols).copy()
    s5b = add_esm35(s5b, plm, "vhh_id", cohort_col="cohort")
    g1_added = []
    if g1["present"]:
        parts = []
        for co in ("VHH_library160", "VHH_index48"):
            part, added = merge_g1_models(s5b[s5b["cohort"] == co].copy(), g1, co, "vhh_id",
                                          want_mpnn=True)
            parts.append(part)
            g1_added += added
        s5b = pd.concat(parts, ignore_index=True, sort=False)
        g1_added = sorted(set(g1_added))
    # G1 VHH MPNN / MPNN models are keyed by vhh_id irrespective of cohort; add for all 204
    if (g1["present"] and g1.get("vhh_mpnn") is not None
            and "MPNN_LL_mean" not in s5b.columns):
        vm = g1["vhh_mpnn"]
        mcol = [c for c in vm.columns if ("mpnn" in c.lower() or c == "seq_ok")]
        keep = vm[["vhh_id"] + mcol].drop_duplicates("vhh_id").copy()
        keep["_g5key"] = keep["vhh_id"].astype(str)
        keep = keep.drop(columns=["vhh_id"])
        ren = {c: ("G1_VHH_" + c) for c in mcol}
        # avoid duplicated columns already merged above
        keep = keep.rename(columns=ren)
        already = [c for c in keep.columns if c in s5b.columns or c == "_g5key"]
        keep = keep.drop(columns=[c for c in already if c != "_g5key"])
        if len(keep.columns) > 1:
            s5b["_g5key"] = s5b["vhh_id"].astype(str)
            s5b = s5b.merge(keep, on="_g5key", how="left").drop(columns="_g5key")
            g1_added += [c for c in keep.columns if c != "_g5key"]
    s5b = drop_allnan(s5b, keep=[c for c in s5b.columns if "R_LSE_A" in c])
    out.append(dict(name="S5b_VHH_48_156", df=s5b, status="OK", extra={"g1_added": g1_added}))

    # ---- G4 optional sheets
    out.append(load_gpu_sheet("S5c_Tg32_DualThreshold", "task_g4_tg32_dual_threshold.csv",
                              "G4 Tg32 dual-threshold sensitivity"))
    out.append(load_gpu_sheet("S5d_GDPa3_ACSINS_v32", "task_g4_gdpa3_v32_acsins.csv",
                              "G4 GDPa3 v3.2 AC-SINS sensitivity"))
    return out


def build_s6_s7(g1):
    out = []
    dk = pd.read_csv(PKG / "06_CLOSED_LOOP_REDESIGN_AND_REFOLDING" / "phase3_desticking_v63.csv", low_memory=False)
    au = pd.read_csv(PKG / "06_CLOSED_LOOP_REDESIGN_AND_REFOLDING" / "task2_refolding_audit.csv", low_memory=False)
    ind = pd.read_csv(NC / "task1_fig6_independent_scores.csv", low_memory=False)
    co = pd.read_csv(NC / "task1_cocrystal_per_mab.csv", low_memory=False)
    assert len(dk) == 20 and len(au) == 20 and len(ind) == 20 and len(co) == 20

    # ---- S6 merged 20-design table
    dk_cols = ["antibody", "n_flags", "model_file", "n_mut", "mutations", "design_method", "n_mutable",
               "cdr_R_LSE_A_scaf_before", "cdr_R_LSE_A_scaf_after", "cdr_dR_LSE_A_scaf",
               "cdr_R_anion_scaf_before", "cdr_R_anion_scaf_after", "cdr_R_hyd_em_scaf_before",
               "cdr_R_hyd_em_scaf_after", "cdr_R_self_em_scaf_before", "cdr_R_self_em_scaf_after",
               "whole_R_LSE_A_scaf_before", "whole_R_LSE_A_scaf_after", "whole_dR_LSE_A_scaf",
               "pI_wt", "pI_mut", "d_pI", "pI_hh_wt", "pI_hh_mut", "d_pI_hh",
               "net_charge_wt", "net_charge_mut", "d_net_charge", "pI_final_in_sweet_spot",
               "pI_wt_in_sweet_spot", "sap_R5_wt", "sap_R5_mut", "sap_dR5", "sap_R10_wt", "sap_R10_mut",
               "sap_dR10", "clash_nonbonded_pairs_wt", "clash_nonbonded_pairs_mut",
               "clash_min_nonbonded_mut_A", "mutated_sidechain_min_distance_A",
               "mutated_sidechain_pairs_lt_2A", "tier1_soluble_dLL_site_min", "tier1_soluble_dLL_site_sum",
               "tier1_top5_only_count", "mpnn_dLL_per_res", "mpnn_dLL_sum", "mpnn_mut_site_mean_dLL",
               "mpnn_wt_mean_LL", "mpnn_mut_mean_LL", "mpnn_n_res", "mpnn_n_seeds",
               "soluble_dLL_per_res", "soluble_dLL_sum", "soluble_mut_site_mean_dLL",
               "soluble_wt_mean_LL", "soluble_mut_mean_LL", "soluble_n_res", "soluble_n_seeds"]
    s6 = pick(dk, dk_cols).copy()
    au_cols = ["antibody", "fw_ca_rmsd_A", "fullfv_ca_rmsd_A", "cdr_h3_backbone_rmsd_A", "cdr_h3_ca_rmsd_A",
               "all6cdr_backbone_rmsd_A", "all6cdr_ca_rmsd_A",
               "refold_wt_vs_original_ca_rmsd_A", "refold_wt_vs_original_fw_ca_rmsd_A",
               "refold_mut_vs_original_redesign_ca_rmsd_A",
               "refold_wt_qc_pass", "refold_mut_qc_pass",
               "refold_wt_n_disulfides_lt2p7", "refold_mut_n_disulfides_lt2p7",
               "refold_wt_seq_exact", "refold_mut_seq_exact", "refold_wt_n_nan", "refold_mut_n_nan",
               "cdr_R_LSE_A_refold_wt", "cdr_R_LSE_A_refold_mut", "cdr_dR_LSE_A_refold",
               "cdr_R_anion_refold_wt", "cdr_R_anion_refold_mut", "cdr_dR_anion_refold",
               "cdr_R_hyd_em_refold_wt", "cdr_R_hyd_em_refold_mut", "cdr_dR_hyd_em_refold",
               "cdr_R_self_em_refold_wt", "cdr_R_self_em_refold_mut", "cdr_dR_self_em_refold",
               "whole_R_LSE_A_refold_wt", "whole_R_LSE_A_refold_mut", "whole_dR_LSE_A_refold",
               "whole_R_anion_refold_wt", "whole_R_anion_refold_mut", "whole_dR_anion_refold",
               "whole_R_hyd_em_refold_wt", "whole_R_hyd_em_refold_mut", "whole_dR_hyd_em_refold",
               "whole_R_self_em_refold_wt", "whole_R_self_em_refold_mut", "whole_dR_self_em_refold",
               "sap_R5_refold_wt", "sap_R10_refold_wt", "pI_refold_wt", "pI_hh_refold_wt",
               "net_charge_refold_wt", "GRAVY_refold_wt",
               "sap_R5_refold_mut", "sap_R10_refold_mut", "pI_refold_mut", "pI_hh_refold_mut",
               "net_charge_refold_mut", "GRAVY_refold_mut", "dSAP5_refold", "dSAP10_refold",
               "d_pI_refold", "d_pI_hh_refold", "d_net_charge_refold", "d_GRAVY_refold",
               "TAP_n_flags_refold_wt", "TAP_risk_z_refold_wt", "TAP_n_flags_refold_mut",
               "TAP_risk_z_refold_mut", "dTAP_n_flags_refold", "dTAP_risk_z_refold",
               "mpnn_dLL_sum_refold", "mpnn_dLL_per_res_refold", "mpnn_mut_site_mean_dLL_refold",
               "mpnn_wt_mean_LL_refold", "mpnn_mut_mean_LL_refold",
               "soluble_dLL_sum_refold", "soluble_dLL_per_res_refold", "soluble_mut_site_mean_dLL_refold",
               "soluble_wt_mean_LL_refold", "soluble_mut_mean_LL_refold", "mpnn_n_seeds_refold"]
    au_cols = [c for c in au_cols if c in au.columns]
    s6 = s6.merge(au[au_cols], on="antibody", how="left")
    ind_cols = ["antibody", "ESM2_LL_H_wt", "ESM2_LL_H_mut", "ESM2_LL_H_delta", "ESM2_LL_L_wt",
                "ESM2_LL_L_mut", "ESM2_LL_L_delta", "SAP5_wt", "SAP5_mut", "SAP5_delta", "SAP10_wt",
                "SAP10_mut", "SAP10_delta", "net_charge_pH74_wt", "net_charge_pH74_mut",
                "net_charge_pH74_delta", "pI_Fv_wt", "pI_Fv_mut", "pI_Fv_delta",
                "TAP_PSH_wt", "TAP_PSH_mut", "TAP_PSH_delta", "TAP_PPC_wt", "TAP_PPC_mut", "TAP_PPC_delta",
                "TAP_PNC_wt", "TAP_PNC_mut", "TAP_PNC_delta", "TAP_SFvCSP_wt", "TAP_SFvCSP_mut",
                "TAP_SFvCSP_delta", "TAP_n_flags_wt", "TAP_n_flags_mut", "TAP_n_flags_delta",
                "TAP_risk_z_wt", "TAP_risk_z_mut", "TAP_risk_z_delta",
                "ESM2_zero_shot_LL_wt", "ESM2_zero_shot_LL_mut", "ESM2_zero_shot_LL_delta",
                "ESM2_supervised_prob_wt", "ESM2_supervised_prob_mut", "ESM2_supervised_prob_delta"]
    ind_cols = [c for c in ind_cols if c in ind.columns]
    s6 = s6.merge(ind[ind_cols].add_prefix("ind_").rename(columns={"ind_antibody": "antibody"}),
                  on="antibody", how="left")
    co_cols = ["antibody", "cocrystal_status", "pdb_id", "n_direct", "n_near", "n_distal", "n_ge_4p5",
               "frac_ge_4p5", "mean_min_dist_A", "min_dist_A"]
    s6 = s6.merge(co[co_cols].add_prefix("cocrystal_").rename(columns={"cocrystal_antibody": "antibody"}),
                  on="antibody", how="left")
    out.append(dict(name="S6_Fig6_20Designs", df=s6, status="OK"))
    out.append(load_gpu_sheet("S6b_G1_Fig6_Naturalness", "task_g1_fig6_naturalness.csv",
                              "G1 third-party Fig6 WT-vs-mutant naturalness"))

    # ---- S7a independent scores
    s7a = ind.copy()
    out.append(dict(name="S7a_Fig6_IndependentScores", df=s7a, status="OK"))
    # ---- S7b per-mAb cocrystal
    s7b = co.copy()
    out.append(dict(name="S7b_CoCrystal_PerMab", df=s7b, status="OK"))
    # ---- S7c interface audit
    ia = pd.read_csv(NC / "task1_cocrystal_interface_audit.csv", low_memory=False)
    assert len(ia) == 100
    out.append(dict(name="S7c_CoCrystal_Interface", df=ia, status="OK"))
    # ---- S7d paired stats from task1_summary
    ts = jload(NC / "task1_summary.json")
    ps_rows = []
    for ev, rec in ts["paired_stats"].items():
        r = {"evaluator": ev}
        r.update({k: v for k, v in rec.items()})
        ps_rows.append(r)
    s7d = pd.DataFrame(ps_rows)
    out.append(dict(name="S7d_Fig6_PairedStats", df=s7d, status="OK"))
    # ---- S7e G2 complex preservation (GPU)
    out.append(load_gpu_sheet("S7e_G2_ComplexPreservation", "task_g2_complex_preservation.csv",
                              "G2 Fig6 complex preservation (OpenMM/Boltz)"))
    return out


def build_s8_s11(ps, g1):
    out = []
    # ---- S8
    ab = pd.read_csv(NC / "task2_ablation_and_composite.csv", low_memory=False)
    assert len(ab) == 622
    out.append(dict(name="S8_Ablation_Composite", df=ab, status="OK",
                    extra={"blocks": ab["block"].value_counts().to_dict()}))
    # ---- S9
    kl = pd.read_csv(NC / "task3_kappa_lambda_stratification.csv", low_memory=False)
    out.append(dict(name="S9a_KappaLambda", df=kl, status="OK"))
    ov = pd.read_csv(NC / "task3_cross_platform_overlap.csv", low_memory=False)
    out.append(dict(name="S9b_CrossPlatform_Overlap", df=ov, status="OK"))
    out.append(load_gpu_sheet("S9c_G1_KappaLambda_PLMs", "task_g1_kappa_lambda_plms.csv",
                              "G1 kappa/lambda-stratified PLM benchmark"))
    out.append(load_gpu_sheet("S9d_G1_PLM_Correlations", "task_g1_plm_correlations.csv",
                              "G1 PLM correlation structure"))
    # ---- S10
    fb = pd.read_csv(NC / "task4_fixed_budget_metrics.csv", low_memory=False)
    out.append(dict(name="S10a_FixedBudget", df=fb, status="OK"))
    jp = pd.read_csv(NC / "task4_joint_tier1_tier2_pareto.csv", low_memory=False)
    out.append(dict(name="S10b_JointPareto", df=jp, status="OK"))
    # ---- S11
    cp = pd.read_csv(NC / "task5_cross_predictor_consistency.csv", low_memory=False)
    out.append(dict(name="S11a_CrossPredictor_Consistency", df=cp, status="OK"))
    th = pd.read_csv(NC / "task5_cpu_throughput_benchmark.csv", low_memory=False)
    out.append(dict(name="S11b_CPU_Throughput", df=th, status="OK"))
    av = pd.read_csv(NC / "task5_abb2_gdpa3_validation.csv", low_memory=False)
    out.append(dict(name="S11c_ABB2_GDPa3_Validation", df=av, status="OK"))
    out.append(load_gpu_sheet("S11d_G3_Ensemble", "task_g3_ensemble_results.csv",
                              "G3 ABodyBuilder2 4-model ensemble results"))
    # G3 ensemble headline (single-frame model_1 vs 4-model ensemble mean)
    g3s = RES / "task_g3_ensemble_summary.json"
    if g3s.exists():
        try:
            j3 = jload(g3s)
            h3 = j3.get("headline", {})
            rr = []
            for co, eps in h3.items():
                for ep, v in eps.items():
                    ci = v.get("delta_ci95", [np.nan, np.nan])
                    rr.append({
                        "cohort": co, "endpoint": ep,
                        "whole_model1_R_LSE_A": v.get("whole_R_LSE_A_model_1"),
                        "whole_ensemble_mean_R_LSE_A": v.get("whole_R_LSE_A_ensemble_mean"),
                        "whole_delta_ensemble_minus_model1": v.get("delta"),
                        "whole_delta_ci_low": ci[0] if ci is not None and len(ci) > 0 else np.nan,
                        "whole_delta_ci_high": ci[1] if ci is not None and len(ci) > 1 else np.nan,
                        "whole_p_two_sided": v.get("p_two_sided"),
                        "cdr_model1_R_LSE_A": v.get("cdr_R_LSE_A_model_1"),
                        "cdr_ensemble_mean_R_LSE_A": v.get("cdr_R_LSE_A_ensemble_mean"),
                        "cdr_delta_ensemble_minus_model1": v.get("cdr_delta"),
                        "cdr_p_two_sided": v.get("cdr_p_two_sided"),
                    })
            out.append(dict(name="S11d2_G3_Ensemble_Headline", df=pd.DataFrame(rr), status="OK" if rr else "NOT_AVAILABLE"))
        except Exception as exc:  # pragma: no cover
            out.append(dict(name="S11d2_G3_Ensemble_Headline",
                            df=pd.DataFrame({"status": ["NOT_AVAILABLE"], "note": [f"parse error: {exc}"]}),
                            status="NOT_AVAILABLE"))
    else:
        out.append(dict(name="S11d2_G3_Ensemble_Headline",
                        df=pd.DataFrame({"status": ["NOT_AVAILABLE"], "note": ["task_g3_ensemble_summary.json not available"]}),
                        status="NOT_AVAILABLE"))
    out.append(load_gpu_sheet("S11e_G4_UnifiedThroughput", "task_g4_unified_throughput.csv",
                              "G4 unified throughput table"))
    return out


# --------------------------------------------------------------------------- #
# S4: benchmark summary / paired head-to-head / G4 interaction
# --------------------------------------------------------------------------- #
def _repair_esm2_ood() -> pd.DataFrame | None:
    """Return the CI-repaired ESM-2 35M OOD metrics table if available.

    Source task2_esm2_ood_metrics.csv stored (bootstrap mean, 2.5th percentile)
    in the two CI columns because of an index off-by-one in its writer.  We
    re-derived CIs by re-running the original script with only that mapping
    fixed (see release_code/audit/).  If the repaired file is absent we fall
    back to the source rows but mark them CI_INVALID_EXCLUDED.
    """
    p = RES / "release_code" / "audit" / "esm2_35m_ood_metrics_ci_repaired.csv"
    if p.exists():
        return pd.read_csv(p, low_memory=False)
    return None


def build_s4(plm, g1):
    out = []
    mb = pd.read_csv(PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "task1_modern_baselines_scores.csv", low_memory=False)
    gd1 = pd.read_csv(PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "phase1_gdpa1_scores.csv", low_memory=False)
    gd3 = pd.read_csv(PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "phase1_gdpa3_scores.csv", low_memory=False)

    # ---------- S4a per-antibody GDPa1 + GDPa3
    s4a = mb[mb["dataset"].isin(["GDPa1", "GDPa3"])].copy().reset_index(drop=True)
    assert len(s4a) == 324
    meta_cols = ["antibody_id", "lc_subtype", "hc_subtype"]
    gdmeta = pd.concat([gd1[meta_cols], gd3[meta_cols]], ignore_index=True).drop_duplicates("antibody_id")
    s4a = s4a.merge(gdmeta, on="antibody_id", how="left")
    # extra raw assay columns present in the blind phase1 tables but not in task1_modern_baselines
    extra_assays = ["Tonset", "Tm1", "Purity", "SEC %Monomer", "HAC"]
    gdextra = pd.concat(
        [gd1[["antibody_id"] + [c for c in extra_assays if c in gd1.columns]],
         gd3[["antibody_id"] + [c for c in extra_assays if c in gd3.columns]]],
        ignore_index=True).drop_duplicates("antibody_id")
    s4a = s4a.merge(gdextra, on="antibody_id", how="left")
    cohort_cols = ["PBS_HH_whole_R_LSE_A_cohort", "PBS_HH_cdr_R_LSE_A_cohort",
                   "PBS_HH_whole_H_NO_A_cohort", "PBS_HH_cdr_H_NO_A_cohort",
                   "PBS_HH_whole_R_anion_cohort", "PBS_HH_cdr_R_anion_cohort",
                   "PBS_HH_whole_R_hyd_em_cohort", "PBS_HH_cdr_R_hyd_em_cohort",
                   "PBS_HH_whole_R_self_em_cohort", "PBS_HH_cdr_R_self_em_cohort"]
    cg = pd.concat([gd1[["antibody_id"] + cohort_cols], gd3[["antibody_id"] + cohort_cols]], ignore_index=True)
    cg = cg.drop_duplicates("antibody_id")
    s4a = s4a.merge(cg, on="antibody_id", how="left")
    s4a = add_esm35(s4a, plm, "antibody_id", cohort_col="dataset")
    # G1 columns: merge per dataset cohort so the right PLM rows are attached
    g1_added = []
    if g1["present"]:
        parts = []
        for ds in ("GDPa1", "GDPa3"):
            part, added = merge_g1_models(s4a[s4a["dataset"] == ds].copy(), g1, ds, "antibody_id")
            parts.append(part)
            g1_added += added
        s4a = pd.concat(parts, ignore_index=True, sort=False)
        g1_added = sorted(set(g1_added))
    # explicit NOT_AVAILABLE columns for GPU PLM scores when G1 is absent
    if not g1_added:
        for c in ["ESM2_650M_masked_PLL_mean", "ESM2_650M_WT_LL_mean",
                  "AbLang2_masked_PLL_paired", "AbLang2_masked_PLL_mean", "AbLang2_WT_LL_mean"]:
            s4a[c] = "NOT_AVAILABLE"
    # tidy column order: ids / labels / ECHO / baselines / PLM / assays
    front = ["dataset", "antibody_id", "antibody_name", "pdb_name", "strict_unseen", "lc_subtype", "hc_subtype",
             "n_flags", "multi_flag", "tier1_low_Tm2", "tier1_low_Titer", "tier1_any_low"]
    front = [c for c in front if c in s4a.columns]
    rest = [c for c in s4a.columns if c not in front]
    s4a = s4a[front + rest]
    s4a = drop_allnan(s4a, keep=[c for c in s4a.columns if "R_LSE_A" in c or "ESM2" in c or "AbLang" in c])
    out.append(dict(name="S4a_GDPa1_244_GDPa3_80", df=s4a, status="OK", extra={"g1_added": g1_added}))

    # ---------- S4b unified benchmark summary
    rows = []
    # (a) existing modern-baseline headline rows (clean CIs in source)
    ts = jload(PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "task1_summary.json")
    for r in ts["headline_rows"]:
        kind = r["endpoint_kind"]
        if kind == "continuous":
            rows.append({"source_table": "task1_modern_baselines", "cohort": r["dataset"],
                         "endpoint": r["endpoint"], "endpoint_group": r["endpoint_group"],
                         "endpoint_kind": kind, "domain": r["domain"], "model": r["feature"],
                         "model_family": r["score_family"], "n": r["n"], "n_pos": r.get("n_pos"),
                         "metric": "spearman", "estimate": r["rho"], "ci_low": r["rho_ci_low"],
                         "ci_high": r["rho_ci_high"], "p_two_sided": r["p_perm"],
                         "p_greater": r["p_greater"], "orientation": r["orientation"],
                         "ci_status": "SOURCE_OK",
                         "note": "risk-oriented Spearman; higher=better ranking of bad endpoint"})
        else:
            rows.append({"source_table": "task1_modern_baselines", "cohort": r["dataset"],
                         "endpoint": r["endpoint"], "endpoint_group": r["endpoint_group"],
                         "endpoint_kind": kind, "domain": r["domain"], "model": r["feature"],
                         "model_family": r["score_family"], "n": r["n"], "n_pos": r.get("n_pos"),
                         "metric": "auroc", "estimate": r["auroc"], "ci_low": r["auroc_ci_low"],
                         "ci_high": r["auroc_ci_high"], "p_two_sided": r["auroc_p_perm"],
                         "p_greater": r["auroc_p_greater"], "orientation": r["orientation"],
                         "ci_status": "SOURCE_OK",
                         "note": "risk-oriented AUROC; higher=better separation of bad endpoint"})
    # (b) ESM-2 35M OOD metrics: repaired CI table if available.
    #     S4b only takes CI-complete AUROC rows; the Spearman-only rows (no CI in
    #     source) go to S4b2 so that S4b can assert 100% estimate-in-CI.
    rep = _repair_esm2_ood()
    rows_spear = []
    if rep is not None:
        for _, r in rep.iterrows():
            kind = "binary" if pd.notna(r.get("auroc")) and pd.notna(r.get("auroc_ci_low")) else "continuous"
            if kind == "binary":
                est, lo, hi = float(r["auroc"]), float(r["auroc_ci_low"]), float(r["auroc_ci_high"])
                p, pg = np.nan, np.nan
                metric = "auroc"
                ci_status = "RECOMPUTED_CI"
            else:
                if pd.notna(r.get("spearman_oriented")):
                    rows_spear.append({"model": str(r["model"]), "family": str(r["family"]),
                                       "cohort": str(r["cohort"]), "endpoint": str(r["endpoint"]),
                                       "n": int(r["n"]) if pd.notna(r["n"]) else np.nan,
                                       "n_pos": r.get("n_pos"),
                                       "spearman_oriented": float(r["spearman_oriented"]),
                                       "ci_status": "NO_CI_IN_SOURCE",
                                       "note": str(r.get("note", ""))})
                continue
            rows.append({"source_table": "esm2_35m_ood_metrics", "cohort": str(r["cohort"]),
                         "endpoint": str(r["endpoint"]),
                         "endpoint_group": "", "endpoint_kind": kind,
                         "domain": "whole" if "whole" in str(r["model"]) else ("cdr" if "CDR" in str(r["model"]) else "na"),
                         "model": str(r["model"]), "model_family": str(r["family"]),
                         "n": int(r["n"]) if pd.notna(r["n"]) else np.nan,
                         "n_pos": r.get("n_pos"),
                         "metric": metric, "estimate": est, "ci_low": lo, "ci_high": hi,
                         "p_two_sided": np.nan, "p_greater": np.nan, "orientation": 1,
                         "ci_status": ci_status, "note": str(r.get("note", ""))})
    # (c) G1 PLM benchmark (GPU)
    gp = RES / "task_g1_plm_benchmark.csv"
    g1_added_bench = False
    if gp.exists():
        try:
            gb = pd.read_csv(gp, low_memory=False)
            g1_added_bench = True
            # G1 analysis schema: one row per (model, endpoint) with auroc* or
            # spearman* columns depending on endpoint_type.
            g1_schema = {"auroc", "auroc_ci_low", "auroc_ci_high", "spearman",
                         "spearman_ci_low", "spearman_ci_high"} <= set(gb.columns)
            if g1_schema:
                for _, r in gb.iterrows():
                    is_auc = all(pd.notna(r.get(c)) for c in ("auroc", "auroc_ci_low", "auroc_ci_high"))
                    is_rho = all(pd.notna(r.get(c)) for c in ("spearman", "spearman_ci_low", "spearman_ci_high"))
                    if is_auc:
                        est, lo, hi = float(r["auroc"]), float(r["auroc_ci_low"]), float(r["auroc_ci_high"])
                        p = r.get("auroc_perm_p", np.nan); metric, kind = "auroc", "binary"
                    elif is_rho:
                        est, lo, hi = float(r["spearman"]), float(r["spearman_ci_low"]), float(r["spearman_ci_high"])
                        p = r.get("spearman_perm_p", np.nan); metric, kind = "spearman", "continuous"
                    else:
                        continue
                    model = str(r.get("model", r.get("feature", "")))
                    gnote = (str(r.get("note", "")) + " | " + str(r.get("eval_type", ""))).strip(" |")
                    if str(r.get("family", "")) == "supervised_PLM" and "OOD" in gnote:
                        gnote = ("SUPERVISED OOD PROBE (label-supervised on Jain137/GDPa1; transfers above chance: 61/64 OOD AUROC rows >=0.5, median 0.672, range 0.428-0.743; never significantly beats ECHO in paired tests: 0/128 positive significant, 24/128 ECHO significantly better; see README) | "
                                 + gnote)
                    rows.append({"source_table": "g1_plm_benchmark",
                                 "cohort": str(r.get("cohort_family", r.get("cohort", r.get("dataset", "")))),
                                 "endpoint": str(r.get("endpoint", "")),
                                 "endpoint_group": str(r.get("eval_tier", r.get("endpoint_group", ""))),
                                 "endpoint_kind": kind,
                                 "domain": "cdr" if "CDR" in model else "whole",
                                 "model": model,
                                 "model_family": str(r.get("family", r.get("model_family", "PLM"))),
                                 "n": r.get("n", np.nan), "n_pos": r.get("n_pos", np.nan),
                                 "metric": metric, "estimate": est,
                                 "ci_low": lo, "ci_high": hi,
                                 "p_two_sided": p, "p_greater": np.nan,
                                 "orientation": 1, "ci_status": "SOURCE_OK",
                                 "note": gnote})
            else:
                # generic fallback: estimate + ci_low + ci_high
                est_col = next((c for c in ["estimate", "value", "auroc", "spearman", "rho", "metric_value"] if c in gb.columns), None)
                lo_col = next((c for c in ["ci_low", "ci_lower", "ci95_low", "auroc_ci_low", "spearman_ci_low"] if c in gb.columns), None)
                hi_col = next((c for c in ["ci_high", "ci_upper", "ci95_high", "auroc_ci_high", "spearman_ci_high"] if c in gb.columns), None)
                if est_col and lo_col and hi_col:
                    metric_col = "metric" if "metric" in gb.columns else None
                    for _, r in gb.iterrows():
                        metric = str(r[metric_col]) if metric_col else ("auroc" if ("auroc" in est_col.lower() or pd.notna(r.get("auroc", np.nan))) else "spearman")
                        if pd.isna(pd.to_numeric(pd.Series([r[est_col]]), errors="coerce").iloc[0]) or \
                           pd.isna(pd.to_numeric(pd.Series([r[lo_col]]), errors="coerce").iloc[0]) or \
                           pd.isna(pd.to_numeric(pd.Series([r[hi_col]]), errors="coerce").iloc[0]):
                            continue
                        rows.append({"source_table": "g1_plm_benchmark",
                                     "cohort": str(r.get("cohort", r.get("dataset", ""))),
                                     "endpoint": str(r.get("endpoint", "")),
                                     "endpoint_group": str(r.get("endpoint_group", "")),
                                     "endpoint_kind": str(r.get("endpoint_kind", r.get("kind", ""))),
                                     "domain": str(r.get("domain", "")),
                                     "model": str(r.get("model", r.get("feature", ""))),
                                     "model_family": str(r.get("family", r.get("model_family", "PLM"))),
                                     "n": r.get("n", np.nan), "n_pos": r.get("n_pos", np.nan),
                                     "metric": metric, "estimate": r[est_col],
                                     "ci_low": r[lo_col], "ci_high": r[hi_col],
                                     "p_two_sided": r.get("p_perm", r.get("p_two_sided", r.get("p", np.nan))),
                                     "p_greater": r.get("p_greater", np.nan),
                                     "orientation": r.get("orientation", 1),
                                     "ci_status": "SOURCE_OK",
                                     "note": str(r.get("note", ""))})
        except Exception as exc:  # pragma: no cover
            print("[warn] g1 benchmark parse failed:", exc)
    s4b = pd.DataFrame(rows)
    # canonical column order
    col_order = ["source_table", "cohort", "endpoint", "endpoint_group", "endpoint_kind", "domain",
                 "model", "model_family", "n", "n_pos", "metric", "estimate", "ci_low", "ci_high",
                 "p_two_sided", "p_greater", "orientation", "ci_status", "note"]
    for c in col_order:
        if c not in s4b.columns:
            s4b[c] = np.nan
    s4b = s4b[col_order]
    out.append(dict(name="S4b_Benchmark_Summary", df=s4b, status="OK",
                    extra={"g1_benchmark_present": g1_added_bench,
                           "n_ci_rows": int(s4b[["estimate", "ci_low", "ci_high"]].notna().all(axis=1).sum())}))

    # ---- S4b2: Spearman-only ESM-2 35M rows (no CI in source)
    if rows_spear:
        s4b2 = pd.DataFrame(rows_spear)
        out.append(dict(name="S4b2_ESM2_35M_Spearman_NoCI", df=s4b2, status="OK"))
    else:
        out.append(dict(name="S4b2_ESM2_35M_Spearman_NoCI",
                        df=pd.DataFrame({"status": ["NOT_AVAILABLE"],
                                         "note": ["repaired ESM-2 35M OOD table not available"]}),
                        status="NOT_AVAILABLE"))

    # ---------- S4c paired head-to-head
    pr = pd.read_csv(PLM / "task2_paired_comparisons.csv", low_memory=False)
    n0 = len(pr)
    pr = pr.dropna(subset=["delta", "ci_low", "ci_high", "p_two_sided"]).copy()
    pr = pr.drop_duplicates(subset=["comparison", "cohort", "endpoint", "metric"]).copy()
    pr.insert(0, "source_table", "esm2_35m_paired")
    pr["status"] = "OK"
    pr["note"] = "ECHO minus ESM2 zero-shot; paired case-bootstrap 5000; duplicates dropped; non-estimable blank rows excluded"
    n_excluded = n0 - len(pr)
    pair_frames = [pr]
    gpp = RES / "task_g1_paired_vs_echo.csv"
    g1_paired_present = False
    if gpp.exists():
        try:
            gpa = pd.read_csv(gpp, low_memory=False)
            g1_paired_present = True
            # G1 paired schema: model - comparator, estimate (delta); Fig6 rows
            # use comparator='wt_vs_mut'.  Normalise to the esm2 column names.
            if "estimate" in gpa.columns and "delta" not in gpa.columns:
                gpa["delta"] = gpa["estimate"]
            if "estimate" in gpa.columns:
                gpa = gpa.drop(columns=["estimate"])
            if "comparator" in gpa.columns:
                gpa["comparison"] = (gpa["model"].astype(str) + " - " + gpa["comparator"].astype(str))
            gpa.insert(0, "source_table", "g1_paired_vs_echo")
            if "status" not in gpa.columns:
                gpa["status"] = "OK"
            if "note" not in gpa.columns:
                gpa["note"] = "G1 paired head-to-head vs ECHO"
            pair_frames.append(gpa)
        except Exception as exc:  # pragma: no cover
            print("[warn] g1 paired parse failed:", exc)
    # union columns
    s4c = pd.concat(pair_frames, ignore_index=True, sort=False)
    # drop exact duplicate rows and dedupe on identity key
    key = ["source_table", "cohort", "endpoint", "comparison", "metric"]
    for c in key:
        if c not in s4c.columns:
            s4c[c] = ""
    s4c = s4c.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
    out.append(dict(name="S4c_Paired_HeadToHead", df=s4c, status="OK",
                    extra={"n_source_rows": n0, "n_removed_dupes_or_blank": n_excluded,
                           "g1_paired_present": g1_paired_present}))

    # ---------- S4d G4 formal interaction
    out.append(load_gpu_sheet("S4d_DoubleDissociation", "task_g4_double_dissociation_interaction.csv",
                              "G4 formal Model x Endpoint double-dissociation interaction table"))
    return out


def build_all():
    print("loading JSON summaries...", flush=True)
    nat = jload(PKG / "01_CORE_CODE_FROZEN" / "natural_prior_v63.json")
    ps = jload(PKG / "03_LOCAL_BENCHMARKS_V63" / "phase2_summary.json")
    plm = load_plm35()
    g1 = load_g1()
    print("G1 files present:", g1["files"], flush=True)

    built = []
    built += build_s1(nat, ps, plm)
    built += build_s2(ps)
    built += build_s3(nat, plm, g1)
    built += build_s4(plm, g1)
    built += build_s5(plm, g1)
    built += build_s6_s7(g1)
    built += build_s8_s11(ps, g1)

    # attach metadata from SPECS
    stats = {}
    for sp in built:
        info = SPECS.SHEET_INFO.get(sp["name"], {})
        sp["group"] = info.get("group", "S0")
        sp["source"] = info.get("source", "")
        sp["description"] = info.get("description", "")
        sp["notes"] = info.get("notes", "")
        sp.setdefault("extra", {})
        sp["df"] = make_portable(sp["df"])
        df = sanitize(sp["df"])
        df = drop_allnan(df)
        sp["df"] = df
        stats[sp["name"]] = {"rows": int(len(df)), "cols": int(len(df.columns))}
    return built, stats, g1


# --------------------------------------------------------------------------- #
# Excel writer
# --------------------------------------------------------------------------- #
try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
except Exception as exc:  # pragma: no cover
    raise SystemExit("openpyxl required") from exc

HDR_FILL = PatternFill("solid", fgColor="1F3864")
HDR_FONT = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
DATA_FONT = Font(name="Calibri", size=10)
BAND_FILL = PatternFill("solid", fgColor="F2F6FB")
THIN = Side(style="thin", color="D9D9D9")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
TAB_COLORS = {"S1": "2E7D32", "S2": "6A1B9A", "S3": "1565C0", "S4": "C62828",
              "S5": "EF6C00", "S6": "00838F", "S7": "00695C", "S8": "4527A0",
              "S9": "AD1457", "S10": "37474F", "S11": "5D4037", "QC": "212121", "0": "1F3864"}


def _cellval(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return str(v)
    if isinstance(v, str):
        return clean_text(v)
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    return v


def _col_width(name: str, series: pd.Series, n_rows: int) -> float:
    ln = len(str(name))
    try:
        s = series.astype(str)
        s = s[s != "nan"]
        if len(s):
            mx = int(min(48, s.str.len().max()))
            ln = max(ln, mx)
    except Exception:
        pass
    w = min(46.0, max(9.0, ln * 0.92 + 1.5))
    return w


def write_sheet(wb: Workbook, name: str, df: pd.DataFrame, group: str = "0",
                tab_color: str | None = None, wrap_cols=(), header_height: float = 30,
                widths: dict | None = None):
    ws = wb.create_sheet(title=name)
    cols = list(df.columns)
    ws.append(cols)
    for r in range(2, len(df) + 2):
        ws.append([_cellval(v) for v in df.iloc[r - 2].tolist()])
    # header style
    for j in range(1, len(cols) + 1):
        c = ws.cell(row=1, column=j)
        c.fill = HDR_FILL
        c.font = HDR_FONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BORDER
    ws.row_dimensions[1].height = header_height
    # widths + number formats
    t0 = time.time()
    float_fmt_cols = {}
    for j, cn in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(j)].width = (
            widths.get(cn) if (widths and cn in widths) else _col_width(cn, df[cn], len(df)))
        lc = str(cn).lower()
        is_p = ("p_" in lc or lc.startswith("p_") or lc.endswith("_p") or "pvalue" in lc or "p_two" in lc
                or "p_greater" in lc or "p_perm" in lc or "p_delta" in lc or "p_auroc" in lc)
        if pd.api.types.is_float_dtype(df[cn]):
            float_fmt_cols[j] = "0.0000E+00" if is_p else "0.0000"
    for r in range(2, len(df) + 2):
        for j in float_fmt_cols:
            ws.cell(row=r, column=j).number_format = float_fmt_cols[j]
    # data font + banding + border (light)
    nrow = len(df) + 1
    for r in range(2, nrow + 1):
        for j in range(1, len(cols) + 1):
            c = ws.cell(row=r, column=j)
            c.font = DATA_FONT
            c.border = BORDER
            if r % 2 == 0:
                c.fill = BAND_FILL
    # wrap long text columns
    wrap_idx = []
    for j, cn in enumerate(cols, start=1):
        if cn in wrap_cols or any(k in str(cn).lower() for k in ("mutation", "note", "description", "definition", "title")):
            wrap_idx.append(j)
            for r in range(2, min(nrow, 60) + 1):
                ws.cell(row=r, column=j).alignment = Alignment(wrap_text=True, vertical="top")
    # auto-ish row heights for wrapped text (so multi-line cells are not clipped/overlapped)
    if wrap_idx:
        for r in range(2, nrow + 1):
            lines = 1
            for j in wrap_idx:
                w = ws.column_dimensions[get_column_letter(j)].width or 10
                v = ws.cell(row=r, column=j).value
                if v is not None:
                    txt = str(v)
                    est = 1
                    for part in txt.split("\n"):
                        est += max(0, math.ceil(len(part) / max(w * 0.95, 6)) - 1)
                    lines = max(lines, est)
            if lines > 1:
                ws.row_dimensions[r].height = min(120.0, 13.5 * lines + 3.0)
    ws.freeze_panes = "A2"
    if len(df) > 0 and len(cols) > 0:
        ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{nrow}"
    ws.sheet_view.zoomScale = 90
    ws.sheet_properties.tabColor = tab_color or TAB_COLORS.get(group, "1F3864")
    return ws


def write_readme(wb: Workbook, built, qc_lite):
    """README, SHEET_INDEX, QC_Checklist."""
    # ---------------- SHEET_INDEX
    idx_rows = []
    for i, sp in enumerate(built, start=1):
        info = SPECS.SHEET_INFO.get(sp["name"], {})
        idx_rows.append({
            "order": i,
            "sheet": sp["name"],
            "logical_group": sp["group"],
            "group_label": SPECS.GROUP_LABELS.get(sp["group"], ""),
            "data_rows": len(sp["df"]),
            "data_cols": len(sp["df"].columns),
            "status": sp["status"],
            "source_files": sp["source"],
            "description": sp["description"],
        })
    idx = pd.DataFrame(idx_rows)
    ws = write_sheet(wb, "SHEET_INDEX", idx, group="0",
                     wrap_cols=("description", "source_files", "group_label"),
                     widths={"order": 7, "sheet": 34, "logical_group": 8, "group_label": 36,
                             "data_rows": 10, "data_cols": 9, "status": 14,
                             "source_files": 58, "description": 88})
    ws.freeze_panes = "C2"
    # ---------------- QC checklist
    qc_rows = []
    for k, v in qc_lite.get("checks", {}).items():
        qc_rows.append({"check": k, "status": v.get("status"),
                        "summary": str(v.get("summary", ""))[:2000]})
    qc_rows.append({"check": "verdict", "status": qc_lite.get("verdict"),
                    "summary": "Overall QC verdict computed from the saved workbook."})
    qcdf = pd.DataFrame(qc_rows)
    ws = write_sheet(wb, "QC_Checklist", qcdf, group="QC", wrap_cols=("summary",),
                     widths={"check": 28, "status": 16, "summary": 150})
    ws.freeze_panes = "A2"
    # ---------------- README
    R = []
    def sec(section, item, detail):
        R.append({"section": section, "item": item, "detail": detail})

    sec("COVER", "Workbook", "ECHO v6.3 - Supplementary Tables Master (audit-proof supplementary workbook)")
    sec("COVER", "Version", "v6.3 FINAL (GPU Task G5 build)")
    sec("COVER", "Generated (local)", datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z").strip())
    sec("COVER", "Generated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    sec("COVER", "Frozen core SHA-256", EXPECT_SHA + "  (asserted in builder; expected == actual)")
    sec("COVER", "Frozen core file", "results/ECHO_MANUSCRIPT_PACKAGE_V63/01_CORE_CODE_FROZEN/echo63_core.py; scripts/echo_v63/echo63_core.py")
    sec("COVER", "Frozen package", "results/ECHO_MANUSCRIPT_PACKAGE_V63 (00-07) + results/echo_v63_plm + results/echo_v63_nc_boost + results/echo_v63_gpu_final (G1-G4)")
    sec("COVER", "Builder", "scripts/echo_v63_gpu_final/task_g5_build_master_excel.py")
    sec("COVER", "Validator", "scripts/echo_v63_gpu_final/task_g5_validate_master_excel.py -> master_excel_qc.json")
    sec("COVER", "QC verdict", str(qc_lite.get("verdict")))
    sec("COVER", "Sheets", f"{len(built)} data sheets + README + SHEET_INDEX + QC_Checklist; see SHEET_INDEX for dimensions/sources")
    sec("COVER", "How to read", "Each data sheet has a single header row at row 1 (machine-readable), frozen header, autofilter and fixed column widths. Empty cells = not measured/not applicable; never silently zero-filled.")
    sec("COVER", "Gaps", str(qc_lite.get("gaps", "none"))[:1500])

    sec("CONVENTIONS", "ECHO risk orientation", "Higher R_* / R_LSE_A = more developability-risk-like (worse). Negative = safer. All benchmark correlations/AUROCs in this workbook use risk-oriented scores; sign conventions are stated per sheet.")
    sec("CONVENTIONS", "R_ECHO", "R_LSE_A = logsumexp(R_anion, R_hyd_em, R_self_em) - log(3)  [Set A; primary aggregator]. H_NO_A = sum(log(1+exp(R_c))); P_fail_A = 1-exp(-H_NO_A). Set B = {anion, prot_em, self_em}; Set C = {anion, hyd_ww, self_ww}.")
    sec("CONVENTIONS", "Phase scores", "R_anion, R_hyd_em (atomic EM-ASP primary; R_hyd_ww = WW comparator), R_prot_em, R_prot_ww (proteome), R_self_em, R_self_ww (self-association patch-to-patch).")
    sec("CONVENTIONS", "Standardisation suffixes", "_nat = natural prior v63 (SCOPe 710; mean/SD per phase): R=(stick-mean)/SD.  _scaf = scaffold-standardised: (stick - label-free cohort median)/natural SD (Jain137 cohort for _jain/_scaf; _cohort = blind-cohort median).  _jain = Jain137-median standardisation.  Scores are comparable within a standardisation only.")
    sec("CONVENTIONS", "Primary specification", "PBS_74, HH protonation, cap_c_term=True for Fv benchmarks (False for Paper2 natural-prior mini-proteins), R_foot=7.5 A, dr=2.0 A, A_bur_patch=640 A^2, tau=1.0, self=patch-to-patch homotypic. Tg32 primary = PLASMA pH7.4 I0.15 T310.15K (explicit env); companions PBS_74 298.15K and ACSINS_LOW are secondary.")
    sec("CONVENTIONS", "CI ordering", "95% percentile CIs from 5,000 paired case-bootstrap draws. In all sheets every estimate lies inside [ci_low, ci_high] (asserted in master_excel_qc.json; zero inverted CIs).")
    sec("CONVENTIONS", "ESM-2 35M CI repair", "Source results/echo_v63_plm/task2_esm2_ood_metrics.csv stored (bootstrap mean, 2.5th percentile) in the auroc_ci_low/auroc_ci_high columns (writer index off-by-one). S4b uses a re-run of the SAME script with only that index mapping fixed; point estimates are identical and every CI is ci_low<=estimate<=ci_high. See release_code/audit/esm2_35m_ci_repair_note.md.")
    sec("CONVENTIONS", "S4c repair", "task2_paired_comparisons.csv contained 3 duplicate rows and 2 non-estimable all-blank rows (VHH_index48 continuous pair, not estimable). S4c de-duplicates on (source,cohort,endpoint,comparison,metric) and excludes the 2 non-estimable rows; counts are recorded in QC.")
    sec("CONVENTIONS", "NOT_AVAILABLE", "Sheets/columns fed by new GPU tasks G1-G4 that had not landed at build time contain an explicit NOT_AVAILABLE marker (never silent blanks); the validator records them as gaps and the verdict becomes PASS_WITH_GAPS.")
    sec("CONVENTIONS", "No threshold tuning", "All ECHO features, aggregators, signs and thresholds were fixed before labels were inspected; no label-based fitting. Statistics are descriptive; no multiplicity correction.")
    sec("CONVENTIONS", "Tg32 labels", "CL>5.4 and CL>7.68 are both derived from cl_ml_day_kg (mL/day/kg): rapid_cl_gt_5.4 = cl>5.4 (n=26/43); rapid_cl_gt_7.68 = cl>7.68 (n=16/43).")
    sec("CONVENTIONS", "Tg32 ID mapping", "task3_tg32_3d_scores.antibody_id runs tg32_00..tg32_42 while the PLM/G1/analysis-row IDs run tg32_01..tg32_43. The mapping is a one-index label shift, verified by exact VH sequence and PDB path: S5a carries both antibody_id and row_id (= source PDB basename = PLM/G1 id). All ESM-2 35M/650M and AbLang2 joins use row_id; ECHO/PK/source-score checks use antibody_id.")
    sec("CONVENTIONS", "Paper2 flags", "low_SEC (agg-fail) = twist_sec_pct_main_peak < 80.0 (analytical SEC % main peak); low_expr = twist_expression_mg_per_mL < 1.0. Columns low_sec / low_expr are the source flags; agg_fail_low_SEC / low_expr_lt1 are recomputed booleans; definitions repeated per row in agg_fail_definition / low_expr_definition.")
    sec("CONVENTIONS", "Davis sign", "Canonical Delta = Phi_T - Psi_T = -(stored open-horizon delta). Use Delta_naive_canon / Delta_ECHO_canon (task5_davis_sign_audited). phase4_stored_* columns are kept only for traceability.")
    sec("CONVENTIONS", "G4 AC-SINS v3.2", "S5d_GDPa3_ACSINS_v32 records the G4 attempt to add the v3.2 AC-SINS endpoint for GDPa3 (n=80). The v3.2 dataset is gated and no token was available: acsins_v32_status = INACCESSIBLE_GATED_NO_TOKEN for all 80 rows and the acsins_v32_* values are blank. GDPa3 also never had AC-SINS pH6.0/pH7.4 in the original blind data; this endpoint is therefore honestly unavailable (not imputed), and all original-sheet conclusions are unchanged.")
    sec("CONVENTIONS", "G1 PLM metrics", "G1 adds strict masked pseudo-log-likelihood (mPLL) and WT marginal LL for ESM-2 650M and AbLang2 on all 708 cohort antibodies + 40 Fig6 refolds (VHH MPNN/SolubleMPNN added separately). ESM-2 35M zero-shot risk = -ESM2_LL_mean (WT marginal LL, not masked). Higher PLM LL/mPLL = more sequence-like; risk orientation for benchmarks uses -mPLL.")
    sec("CONVENTIONS", "G1 headline (honest)", "Zero-shot PLMs are at/near chance on these developability endpoints: median AUROC across the 11 primary AUROC endpoints = ESM-2 650M mPLL 0.474, ESM-2 650M WT-LL 0.486, AbLang2 mPLL 0.476, AbLang2 WT-LL 0.457, ESM-2 35M zero-shot 0.535 (ECHO reference median 0.708, range 0.300-0.807). Supervised PLM probes (logistic multi_flag on Jain137/GDPa1 embeddings; ridge PR_Ova on GDPa1) DO transfer out-of-domain: 64 supervised OOD AUROC rows, median 0.672, range 0.428-0.743, 61/64 >=0.5; 12 ID_CV probe rows median 0.662. They are label-supervised, not zero-shot. In S4c paired tests they never significantly beat ECHO: 17/128 deltas >0, 0/128 significant positive; 24/128 significant in ECHO's favour (e.g. ESM-2 650M GDPa1->GDPa3 probe 0.727 vs ECHO 0.781; VHH ridge 0.736 vs ECHO 0.727, delta +0.009 ns). All values reported unvarnished; supervised OOD notes carry the prefix SUPERVISED OOD PROBE.")
    sec("CONVENTIONS", "G1 per-antibody columns", "S3a/S4a/S5a/S5b merge G1 ESM-2 650M + AbLang2 per-antibody scores: zero-shot strict masked PLL (`ESM2_650M_masked_PLL_*`, `AbLang2_masked_PLL_*`), WT marginal LL (`*_WT_LL_*`), embedding norms, and (where present in the G1 per-antibody table) supervised probe/ridge predictions (`ESM650_probe_*`, `ESM650_ridge_*`, `AbLang2_probe_*`, `AbLang2_ridge_*`). Probe predictions are out-of-fold (ID_CV) for the cohort they were trained on (Jain137 or GDPa1) and OOD for other cohorts - see the G1 eval_type labels in S4b.")
    sec("CONVENTIONS", "G1 kappa/lambda + Fig6", "S9c: G1 kappa/lambda-stratified AUROCs per model (All/Kappa/Lambda, subgroup difference Kappa-Lambda with independent within-subgroup bootstrap CI and subtype-label permutation p; 184 rows). No kappa-lambda difference is significant (all permutation p>=0.34; e.g. GDPa1 ECHO Kappa 0.714 vs Lambda 0.789, delta -0.074, p=1.0). Zero-shot PLMs remain at/near chance in both strata; supervised probes are above chance in both (see S4b). S6b: G1 third-party naturalness of the 20 Fig6 designs (20 WT vs 20 5-mutant refolds; positive WT-minus-mutant delta = WT more natural): ESM-2 650M masked PLL rates WT more natural in 19/20 (delta +0.051, p=4e-6) while ECHO rates the 5-mutant redesign more natural in 20/20 (delta -0.145).")
    sec("CONVENTIONS", "Data status", "Each sheet has status OK / PARTIAL / NOT_AVAILABLE in SHEET_INDEX. See QC_Checklist for the validator verdict and master_excel_qc.json for full detail.")

    sec("SHEETS", "S1", SPECS.GROUP_LABELS["S1"] + ". Includes seq_len for every domain; size-invariance rho vs seq_len; shell/globule N sweep; 0.5 A all-atom 5-seed perturbation rho per primary metric; R_foot/dr sweep.")
    sec("SHEETS", "S2", SPECS.GROUP_LABELS["S2"] + ". S2a = 64 SPR same-KD reversal pairs; S2b = 201 LIT_PRIMARY_WT_ONLY rows (67 drugs x 3 conc); S2c = G4 censoring sensitivity.")
    sec("SHEETS", "S3", SPECS.GROUP_LABELS["S3"] + ". S3a = 137 Jain antibodies (primary PBS_HH HH: 7 phases + LSE A/B/C + H_NO A/B/C, whole + CDR; classical/TAP/MPNN/Sol/ESM-2 35M + G1 PLM; raw assays + risk flags); S3b = full Makowski 206; S3c = full Paper2 1,167 with pI and explicit low-SEC/agg-fail flags.")
    sec("SHEETS", "S4", SPECS.GROUP_LABELS["S4"] + ". S4a = GDPa1 (244) + GDPa3 (80) with dataset marker; S4b = unified benchmark summary (all CIs ordered); S4c = paired head-to-head; S4d = G4 formal interaction.")
    sec("SHEETS", "S5", SPECS.GROUP_LABELS["S5"] + ". S5a = Tg32 43 with both CL thresholds; S5b = VHH 48 + 156 with both ACSINS_LOW and PBS_74 scores; S5c/S5d = G4 dual-threshold and AC-SINS audits.")
    sec("SHEETS", "S6", SPECS.GROUP_LABELS["S6"] + ".")
    sec("SHEETS", "S7", SPECS.GROUP_LABELS["S7"] + ". S7a/S7b/S7c = Task1B independent evaluators, Task1A per-mAb co-crystal, Task1A per-mutation interface audit; S7d = Task1 paired WT-vs-mutant summary; S7e = G2 complex preservation.")
    sec("SHEETS", "S8", SPECS.GROUP_LABELS["S8"] + ". Block column: qc_reconstruction (11), phase_correlation (81), phase_ablation (260), composite_head_to_head (270).")
    sec("SHEETS", "S9", SPECS.GROUP_LABELS["S9"] + ". S9a = Task3A kappa/lambda strata; S9b = Task3B 131-antibody overlap; S9c = G1 kappa/lambda PLM benchmark.")
    sec("SHEETS", "S10", SPECS.GROUP_LABELS["S10"] + ". S10a = Task4A fixed-budget; S10b = Task4B joint Pareto.")
    sec("SHEETS", "S11", SPECS.GROUP_LABELS["S11"] + ". S11a = Task5A cross-predictor consistency; S11b = Task5B CPU throughput; S11c = ABB2 GDPa3 validation; S11d = G3 ensemble; S11e = G4 unified throughput.")

    sec("CAVEATS", "C1 predicted structures", "All Fv/VHH 3D models are PREDICTED single-frame structures (ABodyBuilder2/ABodyBuilder3 or NanoBodyBuilder2; unrefined; no MD); no experimental structures were used for ECHO scoring. Cross-family single-frame observability limits apply.")
    sec("CAVEATS", "C2 external validation", "GDPa1/GDPa3/Tg32/VHH are small descriptive external cohorts (244 / 80 / 43 / 48+156); no multiplicity adjustment; bootstrap/permutation CIs are descriptive.")
    sec("CAVEATS", "C3 Tg32", "Tg32 true-3D: n=43, predicted single-model; ECHO beats classical/TAP/MPNN on CL & t1/2 but loses top-quartile AUROC; the old 1D 0.4830 context is not used.")
    sec("CAVEATS", "C4 VHH", "Non-HF VHH: index48 continuous PSR (rho ~0.40-0.44); library160 FACS binary; ECHO at parity with net_charge; 4 H3-regex failures excluded from task4 scoring; NOT an official held-out binary panel.")
    sec("CAVEATS", "C5 co-crystal", "Only 9/20 Fig6 antibodies have a co-crystal structure; 11 are NOT_AVAILABLE (no structure is not evidence of no interface contact).")
    sec("CAVEATS", "C6 refolding", "Independent de novo refolding is predicted, not experimental; RMSDs are to the original design (framework-aligned, H3, all-CDR).")
    sec("CAVEATS", "C7 paper2", "SEC and expression are Twist Fc-fusion analytical endpoints, not binding affinity; target fixed effects; n=1,167 of 1,170 designs; low-SEC=SEC%<80, low-expression<1.0 mg/mL.")
    sec("CAVEATS", "C8 Davis", "Curated primary-target pharmacology is a judgment call; PRKCB absent -> PKC-family proxies; pan control excluded from LIT; Kd capped 10 uM; competition-binding Kd.")
    sec("CAVEATS", "C9 statistics", "Percentile bootstrap 5,000 draws; two-sided permutation p with floor 1/5001; effect sizes and CIs are reported unvarnished.")

    readme = pd.DataFrame(R)
    ws = write_sheet(wb, "README", readme, group="0", wrap_cols=("detail", "item", "section"))
    # widths for README
    ws.column_dimensions["A"].width = 18
    ws.column_dimensions["B"].width = 34
    ws.column_dimensions["C"].width = 150
    for r in range(2, len(readme) + 2):
        det = str(readme.iloc[r - 2]["detail"])
        ws.row_dimensions[r].height = max(15, min(120, 15 * (len(det) // 150 + 1)))
        ws.cell(row=r, column=3).alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(row=r, column=1).font = Font(name="Calibri", size=10, bold=True)
    return idx


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    assert sha256(CORE) == EXPECT_SHA, "core SHA mismatch at start"
    RES.mkdir(parents=True, exist_ok=True)
    built, stats, g1 = build_all()

    wb = Workbook()
    wb.remove(wb.active)
    # data sheets (order as built)
    for sp in built:
        write_sheet(wb, sp["name"], sp["df"], group=sp["group"])

    # dry-run QC from in-memory frames (for README + QC_Checklist)
    import task_g5_validate_master_excel as V
    frames = {sp["name"]: sp["df"] for sp in built}
    inv = [{"sheet": sp["name"], "group": sp["group"], "rows": len(sp["df"]),
            "cols": len(sp["df"].columns), "status": sp["status"],
            "source": sp["source"], "description": sp["description"],
            "extra": sp.get("extra", {})} for sp in built]
    qc_lite = V.evaluate_frames(frames, inventory=inv, meta={"g1_files": g1["files"]},
                                workbook_path=None)
    write_readme(wb, built, qc_lite)

    # reorder: README, SHEET_INDEX, data..., QC_Checklist
    desired = ["README", "SHEET_INDEX"] + [sp["name"] for sp in built] + ["QC_Checklist"]
    wb._sheets = [wb[n] for n in desired]
    wb.active = 0
    tmp = OUT_XLSX.with_suffix(".tmp.xlsx")
    wb.save(tmp)
    os.replace(tmp, OUT_XLSX)
    print(f"wrote {OUT_XLSX} ({OUT_XLSX.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    # standalone validator reads the saved workbook and writes master_excel_qc.json
    qc = V.validate_workbook(OUT_XLSX, OUT_QC)
    print("QC verdict:", qc["verdict"], "| checks:", {k: v["status"] for k, v in qc["checks"].items()}, flush=True)
    assert sha256(CORE) == EXPECT_SHA, "core SHA mismatch at end"
    return 0


if __name__ == "__main__":
    sys.exit(main())
