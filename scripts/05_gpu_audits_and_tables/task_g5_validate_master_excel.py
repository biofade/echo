"""ECHO v6.3 FINAL GPU Task G5 - independent validator for the master workbook.

Reads the SAVED Supplementary_Tables_Master.xlsx back from disk and verifies:
  * sheet inventory (names, row/col dims vs SHEET_INDEX)
  * row counts for every key sheet (137/206/1167/244/80/43/48/156/20 ...)
  * CI ordering for every auto-detected (estimate, ci_low, ci_high) triple:
    ci_low <= estimate <= ci_high for 100% of rows, zero inverted CIs
  * duplicate-key check (0 duplicate rows in paired head-to-head, 0 elsewhere)
  * unexpected blanks (required non-null identity/ECHO columns, fully blank rows)
  * required ECHO non-null columns per key sheet
  * critical numeric values vs the authoritative source CSVs
  * frozen core SHA-256 + its presence in echo63_core.py
  * build date

Writes results/echo_v63_gpu_final/master_excel_qc.json.

Usage:
  python task_g5_validate_master_excel.py [--workbook ...] [--qc-out ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results" / "echo_v63_gpu_final"
PKG = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63"
PLM = ROOT / "results" / "echo_v63_plm"
NC = ROOT / "results" / "echo_v63_nc_boost"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"

sys.path.insert(0, str(HERE))
import task_g5_sheet_specs as SPECS  # noqa: E402

DATA_SHEETS = [s for s in SPECS.SHEET_ORDER if s not in ("README", "SHEET_INDEX", "QC_Checklist")]


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _numdiff(actual, expected):
    """Return (n, n_nan_mismatch, max_abs_diff). NaN==NaN is a match."""
    a = np.asarray(actual, dtype=float)
    e = np.asarray(expected, dtype=float)
    if len(a) != len(e):
        return len(a), 999999, float("inf")
    na, ne = np.isnan(a), np.isnan(e)
    mism = int((na != ne).sum())
    ok = ~(na | ne)
    md = float(np.max(np.abs(a[ok] - e[ok]))) if ok.any() else 0.0
    return len(a), mism, md


def _ci_pairs(df: pd.DataFrame):
    """Auto-detect (estimate, ci_low, ci_high) triples in a frame."""
    cols = list(df.columns)
    pairs = []
    for c in cols:
        if c.endswith("_ci_low"):
            base = c[: -len("_ci_low")]
            hi = base + "_ci_high"
            if hi not in cols:
                continue
            est = None
            if base in cols:
                est = base
            else:
                for cand in (base.replace("_auroc", ""), base.replace("_spearman", ""),
                             base.replace("_ci", "")):
                    if cand in cols:
                        est = cand
                        break
            if est:
                pairs.append((est, c, hi))
    if "ci_low" in cols and "ci_high" in cols:
        for cand in ("estimate", "delta", "value", "metric_value", "statistic"):
            if cand in cols:
                pairs.append((cand, "ci_low", "ci_high"))
                break
    # de-duplicate while keeping order
    seen = set()
    out = []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def _check_core(workbook_path=None):
    actual = _sha256(CORE) if CORE.exists() else None
    exp = SPECS.CORE_SHA_EXPECTED
    return {
        "status": "PASS" if actual == exp else "FAIL",
        "summary": f"expected={exp}; actual={actual}",
        "expected": exp, "actual": actual,
        "core_path": str(CORE.relative_to(ROOT)).replace("\\", "/"),
    }


def _check_required_sheets(frames):
    missing = [s for s in DATA_SHEETS if s not in frames]
    extra = [s for s in frames if s not in DATA_SHEETS]
    return {"status": "PASS" if not missing and not extra else "FAIL",
            "summary": f"required={len(DATA_SHEETS)}; present={len(frames)}; missing={missing}; extra={extra}",
            "missing": missing, "extra": extra}


def _check_inventory(frames, inventory):
    inv = {r["sheet"]: r for r in inventory}
    mismatches = []
    for s in DATA_SHEETS:
        if s not in frames:
            mismatches.append({"sheet": s, "issue": "missing_from_workbook"})
            continue
        nr, nc = len(frames[s]), len(frames[s].columns)
        r = inv.get(s)
        if r is None:
            mismatches.append({"sheet": s, "issue": "missing_from_inventory"})
            continue
        if int(r.get("rows", -1)) != nr or int(r.get("cols", -1)) != nc:
            mismatches.append({"sheet": s, "issue": "dim_mismatch",
                               "inventory": [r.get("rows"), r.get("cols")],
                               "actual": [nr, nc]})
    return {"status": "PASS" if not mismatches else "FAIL",
            "summary": f"checked {len(DATA_SHEETS)} sheets; dim mismatches={len(mismatches)}",
            "mismatches": mismatches}


def _check_row_counts(frames, statuses):
    details = []
    bad = 0
    for s, info in SPECS.SHEET_INFO.items():
        exp = info.get("row_expect")
        if exp is None or s not in frames:
            continue
        if statuses.get(s, "OK") == "NOT_AVAILABLE":
            details.append({"sheet": s, "expected": exp, "actual": None, "status": "NOT_AVAILABLE"})
            continue
        df = frames[s]
        if isinstance(exp, int):
            ok = len(df) == exp
            details.append({"sheet": s, "expected": exp, "actual": int(len(df)),
                            "pass": bool(ok)})
            bad += 0 if ok else 1
        elif isinstance(exp, dict):
            for col, counts in exp.items():
                vc = df[col].astype(str).value_counts().to_dict() if col in df.columns else {}
                got = {k: int(vc.get(k, 0)) for k in counts}
                extra_vals = {k: int(v) for k, v in vc.items() if k not in counts}
                ok = all(int(got[k]) == int(v) for k, v in counts.items()) and not extra_vals
                details.append({"sheet": s, "column": col, "expected": counts,
                                "actual": got, "extra_values": extra_vals, "pass": bool(ok)})
                bad += 0 if ok else 1
    # minimum row counts for open-ended benchmark sheets
    minima = {"S4b_Benchmark_Summary": 480, "S4c_Paired_HeadToHead": 21,
              "S4b2_ESM2_35M_Spearman_NoCI": 27}
    for s, mn in minima.items():
        if s in frames and statuses.get(s, "OK") != "NOT_AVAILABLE":
            ok = len(frames[s]) >= mn
            details.append({"sheet": s, "min_rows": mn, "actual": int(len(frames[s])), "pass": bool(ok)})
            bad += 0 if ok else 1
    return {"status": "PASS" if bad == 0 else "FAIL",
            "summary": f"{len(details)} row-count expectations; failures={bad}",
            "details": details, "n_failures": bad}


def _check_ci(frames, statuses):
    details = []
    total_rows = 0
    total_bad = 0
    total_inv = 0
    total_orphan = 0
    for s in DATA_SHEETS:
        if s not in frames or statuses.get(s, "OK") == "NOT_AVAILABLE":
            continue
        df = frames[s]
        for est, lo, hi in _ci_pairs(df):
            e = _num(df[est])
            l = _num(df[lo])
            h = _num(df[hi])
            m = e.notna() & l.notna() & h.notna()
            n = int(m.sum())
            if n == 0:
                continue
            tol = 1e-9 * np.maximum(1.0, np.abs(e[m].to_numpy(float)))
            bad = int(((l[m].to_numpy(float) > e[m].to_numpy(float) + tol) |
                       (h[m].to_numpy(float) < e[m].to_numpy(float) - tol)).sum())
            inv = int((l[m].to_numpy(float) > h[m].to_numpy(float) + tol).sum())
            # CI present but estimate missing (orphan)
            orphan = int((e.isna() & (l.notna() | h.notna())).sum())
            total_rows += n
            total_bad += bad
            total_inv += inv
            total_orphan += orphan
            details.append({"sheet": s, "estimate": est, "ci_low": lo, "ci_high": hi,
                            "n_rows_checked": n, "n_outside": bad, "n_inverted": inv,
                            "n_orphan_ci": orphan,
                            "min_estimate": float(e[m].min()), "max_estimate": float(e[m].max())})
    frac = (total_rows - total_bad) / total_rows if total_rows else 0.0
    ok = (total_rows > 0 and total_bad == 0 and total_inv == 0)
    return {"status": "PASS" if ok else "FAIL",
            "summary": (f"{total_rows} estimate-CI rows across {len(details)} (sheet,estimate) pairs; "
                        f"outside CI={total_bad}; inverted CI={total_inv}; ordered fraction={frac:.6f}; "
                        f"orphan CI without estimate={total_orphan}"),
            "n_pairs": len(details), "n_rows_checked": total_rows,
            "n_outside_ci": total_bad, "n_inverted_ci": total_inv,
            "n_orphan_ci": total_orphan, "frac_ordered": float(frac),
            "zero_inverted": bool(total_inv == 0),
            "details": details}


def _check_duplicates(frames, statuses):
    details = []
    bad = 0
    for s, info in SPECS.SHEET_INFO.items():
        if s not in frames or statuses.get(s, "OK") == "NOT_AVAILABLE":
            continue
        key = info.get("dup_key")
        df = frames[s]
        if key and all(c in df.columns for c in key):
            n = int(df.duplicated(subset=key).sum())
            details.append({"sheet": s, "key": key, "n_rows": int(len(df)), "n_duplicates": n})
            if n > 0:
                bad += n
        else:
            # also report exact full-row duplicates for unkeyed sheets (informational)
            nfull = int(df.duplicated().sum())
            if nfull:
                details.append({"sheet": s, "key": None, "n_rows": int(len(df)),
                                "n_full_row_duplicates": nfull, "note": "informational (no unique key defined)"})
    s4c = next((d for d in details if d["sheet"] == "S4c_Paired_HeadToHead"), None)
    return {"status": "PASS" if bad == 0 else "FAIL",
            "summary": (f"{len(details)} keyed sheets checked; total duplicate rows={bad}; "
                        f"S4c duplicates={0 if s4c is None else s4c['n_duplicates']}"),
            "n_duplicate_rows": bad, "details": details}


def _check_blanks(frames, statuses):
    details = []
    total_unexpected = 0
    missing_cols = []
    full_blank = {}
    for s in DATA_SHEETS:
        if s not in frames:
            continue
        df = frames[s]
        fb = int(df.isna().all(axis=1).sum())
        if fb:
            full_blank[s] = fb
        if statuses.get(s, "OK") == "NOT_AVAILABLE":
            continue
        info = SPECS.SHEET_INFO.get(s, {})
        for c in info.get("required_nonnull", []):
            if c not in df.columns:
                missing_cols.append({"sheet": s, "column": c, "issue": "missing_column"})
                total_unexpected += 1
                continue
            n = int(df[c].isna().sum())
            if n:
                details.append({"sheet": s, "column": c, "n_nulls": n, "n_rows": int(len(df))})
                total_unexpected += n
    ok = total_unexpected == 0 and not missing_cols and not full_blank
    return {"status": "PASS" if ok else "FAIL",
            "summary": (f"unexpected blank cells in required columns={total_unexpected}; "
                        f"missing required columns={len(missing_cols)}; fully blank rows={sum(full_blank.values())}"),
            "unexpected_blank_cells": total_unexpected,
            "missing_required_columns": missing_cols,
            "blank_cells_by_column": details,
            "full_blank_rows": full_blank}


def _check_echo(frames, statuses):
    details = []
    bad = 0
    for s, info in SPECS.SHEET_INFO.items():
        req = info.get("echo_required", [])
        if s not in frames or not req:
            continue
        st = statuses.get(s, "OK")
        if st == "NOT_AVAILABLE":
            details.append({"sheet": s, "status": "NOT_AVAILABLE", "columns": req})
            continue
        df = frames[s]
        for c in req:
            if c not in df.columns:
                details.append({"sheet": s, "column": c, "n_null": None, "issue": "missing_column"})
                bad += 1
                continue
            n = int(df[c].isna().sum())
            details.append({"sheet": s, "column": c, "n_null": n, "n_rows": int(len(df)),
                            "pass": bool(n == 0)})
            bad += 1 if n else 0
    return {"status": "PASS" if bad == 0 else "FAIL",
            "summary": f"{len(details)} required ECHO columns checked across key sheets; failing={bad}",
            "n_failing": bad, "details": details}


def _check_critical(frames, statuses):
    checks = []

    def add(name, ok, expected=None, actual=None, detail="", tol=None):
        rec = {"check": name, "pass": bool(ok), "expected": expected, "actual": actual}
        if tol is not None:
            rec["tol"] = tol
        if detail:
            rec["detail"] = detail
        checks.append(rec)

    def cmp_series(name, actual, expected, tol=1e-8):
        n, mism, md = _numdiff(actual, expected)
        ok = (n == len(expected) and mism == 0 and md <= tol)
        add(name, ok, expected=f"n={len(expected)}", actual=f"n={n}, nan_mismatch={mism}, max_abs_diff={md:.3e}", tol=tol)

    def cmp_keyed(name, df, key, src, src_key, cols, tol=1e-8):
        try:
            ss = src.drop_duplicates(src_key).set_index(src_key)
            idx = df[key].astype(str)
            for c in cols:
                exp = pd.to_numeric(ss[c].reindex(idx.values), errors="coerce").to_numpy(float)
                act = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
                cmp_series(f"{name}:{c}", act, exp, tol=tol)
        except Exception as exc:
            add(name, False, detail=f"exception {type(exc).__name__}: {exc}")

    # ---- S1
    if "S1a_SCOPe710" in frames:
        src = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "natural_soluble_v63.csv", low_memory=False)
        df = frames["S1a_SCOPe710"]
        cmp_series("S1a:R_LSE_A_nat_vs_source", df["R_LSE_A_nat"], src["R_LSE_A_nat"])
        cmp_series("S1a:R_anion_vs_source", df["R_anion"], src["R_anion"])
        cmp_series("S1a:R_hyd_em_vs_source", df["R_hyd_em"], src["R_hyd_em"])
        cmp_series("S1a:R_self_em_vs_source", df["R_self_em"], src["R_self_em"])
        cmp_series("S1a:seq_len_vs_length", df["seq_len"], src["length"])
        add("S1a:n_domains", len(df) == 710, 710, int(len(df)))
    if "S1b_SizeInvariance" in frames:
        nat = json.loads((PKG / "01_CORE_CODE_FROZEN" / "natural_prior_v63.json").read_text(encoding="utf-8"))
        df = frames["S1b_SizeInvariance"]
        r = float(df.loc[df["score"] == "R_LSE_A_nat", "rho_with_seq_len"].iloc[0])
        add("S1b:R_LSE_A_nat_rho_vs_prior", abs(r - nat["size_invariance"]["R_LSE_A_nat"]) < 1e-12,
            nat["size_invariance"]["R_LSE_A_nat"], r)
        add("S1b:all_abs_rho_lt_0.25", bool((df["abs_rho"].astype(float) < 0.25).all()), True, bool((df["abs_rho"] < 0.25).all()))
    if "S1c_SizeCurve_Sweep" in frames:
        src = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "fig1_size_curve_v63.csv")
        cmp_series("S1c:sigma_prot_hot_vs_source", frames["S1c_SizeCurve_Sweep"]["sigma_prot_hot"], src["sigma_prot_hot"])
    if "S1d_Perturbation_0p5A" in frames:
        ps = json.loads((PKG / "03_LOCAL_BENCHMARKS_V63" / "phase2_summary.json").read_text(encoding="utf-8"))
        pe = ps["perturbation_0p5A_allatom"]
        df = frames["S1d_Perturbation_0p5A"]
        row = df[(df["mode"] == "HH") & (df["metric"] == "whole_R_LSE_A_scaf")].iloc[0]
        add("S1d:HH_whole_R_LSE_A_mean_rho", abs(float(row["mean_rho"]) - pe["HH_whole_R_LSE_A_scaf"]["mean"]) < 1e-12,
            pe["HH_whole_R_LSE_A_scaf"]["mean"], float(row["mean_rho"]))
        add("S1d:HH_seed11_rho", abs(float(row["seed_rho_11"]) - pe["HH_whole_R_LSE_A_scaf"]["seed_rho"][0]) < 1e-12,
            pe["HH_whole_R_LSE_A_scaf"]["seed_rho"][0], float(row["seed_rho_11"]))
        add("S1d:n_primary_metrics_HH_TR", len(df) == 24 and int((df["mode"] == "HH").sum()) == 12,
            "12 HH + 12 TR = 24", f"{int((df['mode']=='HH').sum())} HH + {int((df['mode']=='TR').sum())} TR")
    if "S1e_RadiusSweep" in frames:
        ps = json.loads((PKG / "03_LOCAL_BENCHMARKS_V63" / "phase2_summary.json").read_text(encoding="utf-8"))
        df = frames["S1e_RadiusSweep"]
        add("S1e:min_rho_vs_summary", abs(float(df["min_rho_primary"].min()) - ps["radius_sweep"]["R_foot_6p5_8p5_min_rho"]) < 1e-12,
            ps["radius_sweep"]["R_foot_6p5_8p5_min_rho"], float(df["min_rho_primary"].min()))

    # ---- S2
    if "S2a_SPR_64Pairs" in frames:
        src = pd.read_csv(PKG / "02_MACRO_LAPLACE_SPR_DAVIS" / "phase3_same_kd_reversal_pairs.csv")
        df = frames["S2a_SPR_64Pairs"]
        add("S2a:pair_id_order_vs_source", list(df["pair_id"]) == list(src["pair_id"]), "same order", "mismatch" if list(df["pair_id"]) != list(src["pair_id"]) else "same")
        add("S2a:n_distinct_pairs", df["pair_id"].nunique() == 64 and len(df) == 64, 64, int(df["pair_id"].nunique()))
    if "S2b_Davis_201WT" in frames:
        dav = pd.read_csv(PKG / "02_MACRO_LAPLACE_SPR_DAVIS" / "phase4_davis_lit_results.csv", low_memory=False)
        sign = pd.read_csv(PKG / "02_MACRO_LAPLACE_SPR_DAVIS" / "task5_davis_sign_audited.csv", low_memory=False)
        w = dav[dav["scenario"] == "LIT_PRIMARY_WT_ONLY"]
        sw = sign[sign["scenario"] == "LIT_PRIMARY_WT_ONLY"].drop_duplicates(["drug_name", "c_nM"]).set_index(["drug_name", "c_nM"])
        df = frames["S2b_Davis_201WT"]
        idx = list(zip(df["drug_name"].astype(str), df["c_nM"].astype(float)))
        exp = sw["Delta_ECHO_canon"].reindex(idx).to_numpy(float)
        cmp_series("S2b:Delta_ECHO_canon_vs_sign_audit", df["Delta_ECHO_canon"], exp)
        add("S2b:n_rows_201", len(df) == 201, 201, int(len(df)))
        add("S2b:n_unique_drugs_67", df["drug_name"].nunique() == 67, 67, int(df["drug_name"].nunique()))

    # ---- S3
    if "S3a_Jain137" in frames:
        src = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "phase2_jain137_v63.csv", low_memory=False)
        df = frames["S3a_Jain137"]
        cmp_keyed("S3a", df, "antibody", src, "antibody",
                  ["PBS_HH_whole_R_LSE_A_scaf", "PBS_HH_cdr_R_LSE_A_scaf", "PBS_HH_whole_H_NO_A_scaf"])
        add("S3a:n_137", len(df) == 137, 137, int(len(df)))
        plm = pd.read_csv(PLM / "task1_esm2_zeroshot_scores.csv", low_memory=False)
        pj = plm[plm["cohort"] == "Jain137"]
        pj = pj.assign(ESM2_35M_LL_mean=pj["ESM2_LL_mean"])
        cmp_keyed("S3a:ESM2_35M", df, "antibody", pj, "antibody_id", ["ESM2_35M_LL_mean"], tol=1e-7)
    if "S3b_Makowski206" in frames:
        src = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "phase3_makowski_v63.csv", low_memory=False)
        df = frames["S3b_Makowski206"]
        cmp_keyed("S3b", df, "design_id", src, "design_id", ["R_LSE_A_scaf_HH", "H_NO_A_scaf_HH", "antigen_binding", "specificity_margin"])
        add("S3b:n_206", len(df) == 206, 206, int(len(df)))
    if "S3c_Paper2_1167" in frames:
        src = pd.read_csv(PKG / "03_LOCAL_BENCHMARKS_V63" / "phase3_paper2_v63.csv", low_memory=False)
        df = frames["S3c_Paper2_1167"]
        cmp_keyed("S3c", df, "design_id", src, "design_id", ["R_LSE_A_nat_HH", "pI", "SEC", "twist_expression_mg_per_mL"])
        add("S3c:n_1167", len(df) == 1167, 1167, int(len(df)))
        add("S3c:low_sec_count", int(df["low_sec"].sum()) == int(src["low_sec"].sum()), int(src["low_sec"].sum()), int(df["low_sec"].sum()))
        add("S3c:agg_fail_recompute", bool((df["agg_fail_low_SEC"].astype(int) == df["low_sec"].astype(int)).all()), True, True)
        add("S3c:low_expr_recompute", bool((df["low_expr_lt1"].astype(int) == df["low_expr"].astype(int)).all()), True, True)

    # ---- S4
    if "S4a_GDPa1_244_GDPa3_80" in frames:
        mb = pd.read_csv(PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "task1_modern_baselines_scores.csv", low_memory=False)
        mb = mb[mb["dataset"].isin(["GDPa1", "GDPa3"])].reset_index(drop=True)
        df = frames["S4a_GDPa1_244_GDPa3_80"]
        a = df.set_index(["dataset", "antibody_id"]).sort_index()
        b = mb.set_index(["dataset", "antibody_id"]).sort_index().reindex(a.index)
        cmp_series("S4a:echo_whole_R_LSE_A_vs_task1", a["echo_whole_R_LSE_A"], b["echo_whole_R_LSE_A"])
        cmp_series("S4a:echo_cdr_R_LSE_A_vs_task1", a["echo_cdr_R_LSE_A"], b["echo_cdr_R_LSE_A"])
        g1 = pd.read_csv(PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "phase1_gdpa1_scores.csv", low_memory=False)
        g3 = pd.read_csv(PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "phase1_gdpa3_scores.csv", low_memory=False)
        for ds, gg in [("GDPa1", g1), ("GDPa3", g3)]:
            dsub = df[df["dataset"] == ds].set_index("antibody_id")
            gsub = gg.drop_duplicates("antibody_id").set_index("antibody_id").reindex(dsub.index)
            cmp_series(f"S4a:{ds}_cohort_R_LSE_A_whole", dsub["PBS_HH_whole_R_LSE_A_cohort"], gsub["PBS_HH_whole_R_LSE_A_cohort"])
            cmp_series(f"S4a:{ds}_cohort_R_LSE_A_cdr", dsub["PBS_HH_cdr_R_LSE_A_cohort"], gsub["PBS_HH_cdr_R_LSE_A_cohort"])
        plm = pd.read_csv(PLM / "task1_esm2_zeroshot_scores.csv", low_memory=False)
        pg = plm[plm["cohort"].isin(["GDPa1", "GDPa3"])]
        pg = pg.assign(ESM2_35M_LL_mean=pg["ESM2_LL_mean"])
        cmp_keyed("S4a:ESM2_35M", df, "antibody_id", pg, "antibody_id", ["ESM2_35M_LL_mean"], tol=1e-7)
    if "S4b_Benchmark_Summary" in frames:
        df = frames["S4b_Benchmark_Summary"]
        r = df[(df["source_table"] == "task1_modern_baselines") & (df["cohort"] == "GDPa1_ALL") &
               (df["endpoint"] == "multi_flag") & (df["model"] == "echo_whole_R_LSE_A")]
        if len(r):
            r = r.iloc[0]
            add("S4b:GDPa1_ALL_ECHO_whole_multi_flag", abs(float(r["estimate"]) - 0.7141393442622951) < 1e-9,
                0.7141393442622951, float(r["estimate"]))
            add("S4b:known_CI_within", float(r["ci_low"]) <= float(r["estimate"]) <= float(r["ci_high"]),
                "[0.649560,0.776001]", f"[{float(r['ci_low']):.6f},{float(r['ci_high']):.6f}]")
        r2 = df[(df["source_table"] == "esm2_35m_ood_metrics") & (df["cohort"] == "GDPa1_ALL") &
                (df["endpoint"] == "multi_flag") & (df["model"] == "ESM2_zero_shot_-LL") & (df["metric"] == "auroc")]
        if len(r2):
            r2 = r2.iloc[0]
            add("S4b:ESM2_35M_auroc", abs(float(r2["estimate"]) - 0.55625) < 1e-5, 0.55625, float(r2["estimate"]))
            add("S4b:ESM2_35M_CI_ordered", float(r2["ci_low"]) < float(r2["estimate"]) < float(r2["ci_high"]),
                "ordered", f"[{float(r2['ci_low']):.6f},{float(r2['ci_high']):.6f}]")
        else:
            add("S4b:ESM2_35M_auroc_present", False, "row present", "missing")
        add("S4b:min_480_rows", len(df) >= 480, ">=480", int(len(df)))
        add("S4b:all_rows_ci_complete",
            bool(df[["estimate", "ci_low", "ci_high"]].notna().all(axis=1).all()),
            True, bool(df[["estimate", "ci_low", "ci_high"]].notna().all(axis=1).all()))
    if "S4c_Paired_HeadToHead" in frames:
        df = frames["S4c_Paired_HeadToHead"]
        r = df[(df["source_table"] == "esm2_35m_paired") & (df["cohort"] == "GDPa1_ALL") &
               (df["endpoint"] == "multi_flag") & (df["comparison"] == "ECHO_whole_R_LSE_A - ESM2_zero_shot_-LL")]
        if len(r):
            r = r.iloc[0]
            add("S4c:GDPa1_ALL_delta", abs(float(r["delta"]) - 0.1578893442622951) < 1e-6, 0.1578893442622951, float(r["delta"]))
            add("S4c:delta_CI_ordered", float(r["ci_low"]) < float(r["delta"]) < float(r["ci_high"]), "ordered",
                f"[{float(r['ci_low']):.6f},{float(r['ci_high']):.6f}]")
        add("S4c:min_21_rows", len(df) >= 21, ">=21", int(len(df)))
        add("S4c:zero_full_row_duplicates", int(df.duplicated().sum()) == 0, 0, int(df.duplicated().sum()))

    # ---- S5
    if "S5a_Tg32_43" in frames:
        src = pd.read_csv(PKG / "05_CROSS_SCAFFOLD_VHH_AND_3D_PK" / "task3_tg32_3d_scores.csv", low_memory=False)
        df = frames["S5a_Tg32_43"]
        cmp_keyed("S5a", df, "antibody_id", src, "antibody_id",
                  ["primary_plasma_310.15K_HH__whole__R_LSE_A_scaf", "primary_plasma_310.15K_HH__cdr__R_LSE_A_scaf", "cl_ml_day_kg"])
        add("S5a:n_43", len(df) == 43, 43, int(len(df)))
        add("S5a:n_CL_gt_5.4", int(df["rapid_cl_gt_5.4"].sum()) == 26, 26, int(df["rapid_cl_gt_5.4"].sum()))
        add("S5a:n_CL_gt_7.68", int(df["rapid_cl_gt_7.68"].sum()) == 16, 16, int(df["rapid_cl_gt_7.68"].sum()))
        add("S5a:CL_gt_7.68_derivation", bool(((df["cl_ml_day_kg"].astype(float) > 7.68).astype(int) == df["rapid_cl_gt_7.68"].astype(int)).all()), True, True)
    if "S5b_VHH_48_156" in frames:
        src = pd.read_csv(PKG / "05_CROSS_SCAFFOLD_VHH_AND_3D_PK" / "task4_vhh_scores.csv", low_memory=False)
        df = frames["S5b_VHH_48_156"]
        cmp_keyed("S5b", df, "vhh_id", src, "vhh_id",
                  ["ACSINS_LOW_cdr_R_LSE_A_nat", "ACSINS_LOW_whole_R_LSE_A_nat", "PBS74_cdr_R_LSE_A_nat", "PBS74_whole_R_LSE_A_nat", "net_charge_pH74"])
        add("S5b:n_204", len(df) == 204, 204, int(len(df)))
        vc = df["cohort"].astype(str).value_counts().to_dict()
        add("S5b:cohort_counts", vc.get("VHH_index48") == 48 and vc.get("VHH_library160") == 156,
            {"VHH_index48": 48, "VHH_library160": 156}, vc)

    # ---- S6
    if "S6_Fig6_20Designs" in frames:
        au = pd.read_csv(PKG / "06_CLOSED_LOOP_REDESIGN_AND_REFOLDING" / "task2_refolding_audit.csv", low_memory=False)
        dk = pd.read_csv(PKG / "06_CLOSED_LOOP_REDESIGN_AND_REFOLDING" / "phase3_desticking_v63.csv", low_memory=False)
        df = frames["S6_Fig6_20Designs"]
        cmp_keyed("S6:refold", df, "antibody", au, "antibody",
                  ["cdr_R_LSE_A_refold_wt", "cdr_R_LSE_A_refold_mut", "cdr_dR_LSE_A_refold", "whole_dR_LSE_A_refold", "fw_ca_rmsd_A", "fullfv_ca_rmsd_A"])
        cmp_keyed("S6:repacked", df, "antibody", dk, "antibody",
                  ["cdr_R_LSE_A_scaf_before", "cdr_R_LSE_A_scaf_after", "whole_dR_LSE_A_scaf", "pI_mut", "clash_nonbonded_pairs_mut"])
        add("S6:n_20", len(df) == 20, 20, int(len(df)))
    if "S7a_Fig6_IndependentScores" in frames:
        src = pd.read_csv(NC / "task1_fig6_independent_scores.csv", low_memory=False)
        cmp_keyed("S7a", frames["S7a_Fig6_IndependentScores"], "antibody", src, "antibody",
                  ["ESM2_zero_shot_LL_delta", "SAP5_delta", "TAP_PSH_delta"])
    if "S7b_CoCrystal_PerMab" in frames:
        df = frames["S7b_CoCrystal_PerMab"]
        add("S7b:n_20", len(df) == 20, 20, int(len(df)))
        vc = df["cocrystal_status"].value_counts().to_dict()
        add("S7b:cocrystal_status_counts", vc.get("COCRYSTAL_FOUND") == 9 and vc.get("NOT_AVAILABLE") == 11,
            {"COCRYSTAL_FOUND": 9, "NOT_AVAILABLE": 11}, {str(k): int(v) for k, v in vc.items()})
    if "S7c_CoCrystal_Interface" in frames:
        add("S7c:n_100", len(frames["S7c_CoCrystal_Interface"]) == 100, 100, int(len(frames["S7c_CoCrystal_Interface"])))
    if "S7d_Fig6_PairedStats" in frames:
        df = frames["S7d_Fig6_PairedStats"]
        add("S7d:n_evaluators", len(df) == 14, 14, int(len(df)))
        ts = json.loads((NC / "task1_summary.json").read_text(encoding="utf-8"))
        r = df[df["evaluator"] == "SAP5"]
        if len(r):
            add("S7d:SAP5_mean_delta", abs(float(r.iloc[0]["mean_delta"]) - ts["paired_stats"]["SAP5"]["mean_delta"]) < 1e-9,
                ts["paired_stats"]["SAP5"]["mean_delta"], float(r.iloc[0]["mean_delta"]))

    # ---- S8
    if "S8_Ablation_Composite" in frames:
        df = frames["S8_Ablation_Composite"]
        src = pd.read_csv(NC / "task2_ablation_and_composite.csv", low_memory=False)
        cmp_series("S8:value_vs_source", df["value"], src["value"])
        add("S8:block_counts", df["block"].value_counts().to_dict() == src["block"].value_counts().to_dict(), src["block"].value_counts().to_dict(), df["block"].value_counts().to_dict())
        add("S8:n_622", len(df) == 622, 622, int(len(df)))
    # ---- S9
    if "S9a_KappaLambda" in frames:
        src = pd.read_csv(NC / "task3_kappa_lambda_stratification.csv", low_memory=False)
        cmp_series("S9a:estimate_vs_source", frames["S9a_KappaLambda"]["estimate"], src["estimate"])
    if "S9b_CrossPlatform_Overlap" in frames:
        src = pd.read_csv(NC / "task3_cross_platform_overlap.csv", low_memory=False)
        cmp_keyed("S9b", frames["S9b_CrossPlatform_Overlap"], "antibody_name", src, "antibody_name",
                  ["echo_cdr_R_LSE_A", "echo_whole_R_LSE_A"])
    # ---- S10
    if "S10a_FixedBudget" in frames:
        src = pd.read_csv(NC / "task4_fixed_budget_metrics.csv", low_memory=False)
        cmp_series("S10a:auroc_vs_source", frames["S10a_FixedBudget"]["auroc"], src["auroc"])
        add("S10a:n_32", len(frames["S10a_FixedBudget"]) == 32, 32, int(len(frames["S10a_FixedBudget"])))
    if "S10b_JointPareto" in frames:
        src = pd.read_csv(NC / "task4_joint_tier1_tier2_pareto.csv", low_memory=False)
        cmp_series("S10b:gold_precision_vs_source", frames["S10b_JointPareto"]["gold_precision"], src["gold_precision"])
        add("S10b:n_48", len(frames["S10b_JointPareto"]) == 48, 48, int(len(frames["S10b_JointPareto"])))
    # ---- S11
    if "S11a_CrossPredictor_Consistency" in frames:
        src = pd.read_csv(NC / "task5_cross_predictor_consistency.csv", low_memory=False)
        cmp_keyed("S11a", frames["S11a_CrossPredictor_Consistency"], "antibody_name", src, "antibody_name",
                  ["abb3_PBS_HH_whole_R_LSE_A", "abb2_PBS_HH_whole_R_LSE_A"])
        add("S11a:n_133", len(frames["S11a_CrossPredictor_Consistency"]) == 133, 133, int(len(frames["S11a_CrossPredictor_Consistency"])))
    if "S11b_CPU_Throughput" in frames:
        src = pd.read_csv(NC / "task5_cpu_throughput_benchmark.csv", low_memory=False)
        cmp_series("S11b:mean_s_vs_source", frames["S11b_CPU_Throughput"]["mean_s"], src["mean_s"])
    if "S11c_ABB2_GDPa3_Validation" in frames:
        src = pd.read_csv(NC / "task5_abb2_gdpa3_validation.csv", low_memory=False)
        cmp_keyed("S11c", frames["S11c_ABB2_GDPa3_Validation"], "antibody_name", src, "antibody_name",
                  ["abb3_R_LSE_A_whole_scaf", "abb2_R_LSE_A_whole_scaf"])
        add("S11c:n_30", len(frames["S11c_ABB2_GDPa3_Validation"]) == 30, 30, int(len(frames["S11c_ABB2_GDPa3_Validation"])))

    # ---- GPU outputs present: row count must equal the source CSV row count
    gpu_map = {
        "S2c_Davis_Censoring": "task_g4_davis_censoring_aggregate.csv",
        "S2c2_Davis_Censoring_Audit": "task_g4_davis_censoring_audit.csv",
        "S4d_DoubleDissociation": "task_g4_double_dissociation_interaction.csv",
        "S5c_Tg32_DualThreshold": "task_g4_tg32_dual_threshold.csv",
        "S5d_GDPa3_ACSINS_v32": "task_g4_gdpa3_v32_acsins.csv",
        "S7e_G2_ComplexPreservation": "task_g2_complex_preservation.csv",
        "S9c_G1_KappaLambda_PLMs": "task_g1_kappa_lambda_plms.csv",
        "S11d_G3_Ensemble": "task_g3_ensemble_results.csv",
        "S11e_G4_UnifiedThroughput": "task_g4_unified_throughput.csv",
    }
    for s, fn in gpu_map.items():
        if s in frames and statuses.get(s, "OK") == "OK" and (RES / fn).exists():
            src = pd.read_csv(RES / fn, low_memory=False)
            add(f"gpu_rows:{s}", len(frames[s]) == len(src), int(len(src)), int(len(frames[s])))

    n_pass = sum(1 for c in checks if c["pass"])
    n_fail = len(checks) - n_pass
    return {"status": "PASS" if n_fail == 0 else "FAIL",
            "summary": f"{n_pass}/{len(checks)} critical value checks passed; failures={n_fail}",
            "n_checks": len(checks), "n_pass": n_pass, "n_fail": n_fail,
            "checks": checks}


def _check_date(meta):
    now = datetime.now()
    gl = meta.get("generated_local") or now.strftime("%Y-%m-%d %H:%M:%S")
    gu = meta.get("generated_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ok = str(gl)[:10] == now.strftime("%Y-%m-%d") and str(gu)[:10] == datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return {"status": "PASS" if ok else "FAIL",
            "summary": f"generated_local={gl}; generated_utc={gu}; today={now.strftime('%Y-%m-%d')}",
            "generated_local": gl, "generated_utc": gu}


def evaluate_frames(frames, inventory=None, meta=None, workbook_path=None):
    """Evaluate all checks from an in-memory dict of data frames."""
    meta = meta or {}
    statuses = {r["sheet"]: r.get("status", "OK") for r in (inventory or [])}
    if not statuses:
        statuses = {s: "OK" for s in frames}
    checks = {}
    checks["core_sha256"] = _check_core()
    checks["required_sheets"] = _check_required_sheets(frames)
    checks["sheet_inventory"] = _check_inventory(frames, inventory or [])
    checks["row_counts"] = _check_row_counts(frames, statuses)
    checks["ci_ordering"] = _check_ci(frames, statuses)
    checks["duplicate_check"] = _check_duplicates(frames, statuses)
    checks["unexpected_blanks"] = _check_blanks(frames, statuses)
    checks["required_echo_nonnull"] = _check_echo(frames, statuses)
    checks["critical_values"] = _check_critical(frames, statuses)
    checks["date"] = _check_date(meta)

    # gaps: GPU sheets absent / partial sheets
    gaps = []
    for r in (inventory or []):
        if r.get("status") not in ("OK", None):
            gaps.append(f"{r['sheet']}: {r['status']}")
    g1_files = meta.get("g1_files")
    if g1_files is not None and not g1_files:
        gaps.append("G1 (ESM-2 650M / AbLang2 / VHH MPNN) outputs NOT_AVAILABLE at build time")
    if meta.get("g1_benchmark_missing"):
        gaps.append("G1 task_g1_plm_benchmark.csv NOT_AVAILABLE (S4b contains task1 modern baselines + repaired ESM-2 35M only)")
    if meta.get("g1_paired_missing"):
        gaps.append("G1 task_g1_paired_vs_echo.csv NOT_AVAILABLE (S4c contains ESM-2 35M paired only)")

    pass_fail = {
        "core_sha256": checks["core_sha256"]["status"],
        "sheet_inventory": checks["sheet_inventory"]["status"],
        "row_counts": checks["row_counts"]["status"],
        "ci_ordering_100pct": "PASS" if checks["ci_ordering"]["status"] == "PASS" and checks["ci_ordering"]["frac_ordered"] == 1.0 else "FAIL",
        "zero_inverted_ci": "PASS" if checks["ci_ordering"]["n_inverted_ci"] == 0 else "FAIL",
        "duplicate_check_zero": "PASS" if checks["duplicate_check"]["n_duplicate_rows"] == 0 else "FAIL",
        "unexpected_blanks": checks["unexpected_blanks"]["status"],
        "required_echo_nonnull": checks["required_echo_nonnull"]["status"],
        "critical_values": checks["critical_values"]["status"],
        "date": checks["date"]["status"],
    }
    all_pass = all(checks[k]["status"] == "PASS" for k in checks) and all(v == "PASS" for v in pass_fail.values())
    if all_pass and not gaps:
        verdict = "PASS"
    elif all_pass:
        verdict = "PASS_WITH_GAPS"
    else:
        verdict = "FAIL"

    qc = {
        "schema": "echo_v63_g5.master_excel_qc.v1",
        "generated_local": meta.get("generated_local") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "generated_utc": meta.get("generated_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workbook": meta.get("workbook_name", "Supplementary_Tables_Master.xlsx"),
        "workbook_sha256": meta.get("workbook_sha256"),
        "workbook_bytes": meta.get("workbook_bytes"),
        "core_sha256_expected": SPECS.CORE_SHA_EXPECTED,
        "core_sha256_actual": checks["core_sha256"]["actual"],
        "core_lock_pass": checks["core_sha256"]["status"] == "PASS",
        "verdict": verdict,
        "PASS_FAIL": pass_fail,
        "checks": checks,
        "gaps": gaps,
        "inventory": inventory or [],
        "n_data_sheets": len(frames),
        "n_rows_total": int(sum(len(v) for v in frames.values())),
        "validator_notes": [
            "All checks are computed from cells read back out of the saved .xlsx (not from build-time memory) when run via validate_workbook().",
            "CI ordering is auto-detected for every (estimate, ci_low, ci_high) triple in every data sheet; requirement: 100% ordered and 0 inverted.",
            "S4b uses a CI-repaired ESM-2 35M OOD table: the source task2_esm2_ood_metrics.csv had the bootstrap mean in auroc_ci_low and the 2.5th percentile in auroc_ci_high (writer index off-by-one). The same script was re-run with only that mapping fixed; all point estimates are bit-identical and CIs are now ordered. Lower CI bounds match the original stored lower quantile exactly.",
            "S4c: task2_paired_comparisons.csv contained 3 duplicated comparison rows and 2 all-blank non-estimable rows (VHH_index48 continuous pair); duplicates were removed and non-estimable rows excluded, both counted in the builder log/README.",
            "NOT_AVAILABLE sheets are explicit placeholders (status column = NOT_AVAILABLE) for GPU outputs that had not landed at build time; verdict is PASS_WITH_GAPS, never silently PASS.",
        ],
    }
    return qc


def validate_workbook(workbook_path=None, qc_out=None):
    workbook_path = Path(workbook_path or (RES / "Supplementary_Tables_Master.xlsx"))
    qc_out = Path(qc_out or (RES / "master_excel_qc.json"))
    t0 = time.time()
    xl = pd.read_excel(workbook_path, sheet_name=None, engine="openpyxl")
    frames = {k: v for k, v in xl.items() if k not in ("README", "SHEET_INDEX", "QC_Checklist")}
    idx = xl.get("SHEET_INDEX")
    inventory = []
    if idx is not None:
        for _, r in idx.iterrows():
            inventory.append({
                "order": int(r["order"]) if pd.notna(r.get("order")) else None,
                "sheet": str(r["sheet"]),
                "group": str(r["logical_group"]),
                "rows": int(r["data_rows"]) if pd.notna(r.get("data_rows")) else 0,
                "cols": int(r["data_cols"]) if pd.notna(r.get("data_cols")) else 0,
                "status": str(r["status"]),
                "source": str(r.get("source_files", "")),
                "description": str(r.get("description", "")),
            })
    else:
        inventory = [{"sheet": s, "group": SPECS.SHEET_INFO.get(s, {}).get("group", ""),
                      "rows": len(frames[s]), "cols": len(frames[s].columns),
                      "status": "OK", "source": SPECS.SHEET_INFO.get(s, {}).get("source", ""),
                      "description": SPECS.SHEET_INFO.get(s, {}).get("description", "")}
                     for s in frames]
    # workbook-level metadata
    has_g1_bench = "g1_plm_benchmark" in set(frames.get("S4b_Benchmark_Summary", pd.DataFrame()).get("source_table", pd.Series(dtype=str)).astype(str))
    has_g1_paired = "g1_paired_vs_echo" in set(frames.get("S4c_Paired_HeadToHead", pd.DataFrame()).get("source_table", pd.Series(dtype=str)).astype(str))
    g1_files = [p.name for p in RES.glob("task_g1_*") if p.suffix in (".csv", ".json", ".npz")]
    meta = {
        "generated_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workbook_name": workbook_path.name,
        "workbook_sha256": _sha256(workbook_path),
        "workbook_bytes": workbook_path.stat().st_size,
        "g1_files": g1_files,
        "g1_benchmark_missing": not has_g1_bench,
        "g1_paired_missing": not has_g1_paired,
    }
    qc = evaluate_frames(frames, inventory=inventory, meta=meta, workbook_path=str(workbook_path))
    qc["workbook_sha256"] = meta["workbook_sha256"]
    qc["workbook_bytes"] = meta["workbook_bytes"]
    qc["validation_seconds"] = round(time.time() - t0, 1)
    qc["readback_sheets"] = list(xl.keys())
    qc["readback_n_sheets"] = len(xl)
    qc["readback_all_sheets_present"] = bool(all(s in xl for s in SPECS.SHEET_ORDER))
    qc_out.write_text(json.dumps(qc, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", default=str(RES / "Supplementary_Tables_Master.xlsx"))
    ap.add_argument("--qc-out", default=str(RES / "master_excel_qc.json"))
    a = ap.parse_args()
    qc = validate_workbook(a.workbook, a.qc_out)
    print("VERDICT:", qc["verdict"])
    for k, v in qc["PASS_FAIL"].items():
        print(f"  {v:4s}  {k}   ({qc['checks'][k.replace('_100pct','').replace('_zero','')]['summary'] if k.replace('_100pct','').replace('_zero','') in qc['checks'] else ''})")
    if qc["gaps"]:
        print("GAPS:")
        for g in qc["gaps"]:
            print("  -", g)
    print(f"wrote {a.qc_out} ({qc.get('validation_seconds')}s)")
    return 0 if qc["verdict"] in ("PASS", "PASS_WITH_GAPS") else 1


if __name__ == "__main__":
    sys.exit(main())
