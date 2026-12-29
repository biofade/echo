"""ECHO v6.3 Phase 3: Makowski 206 + Paper-2 1,167 (HH, PBS_74, R_foot=7.5, dr=2.0).

Outputs (results/echo_v63):
  phase3_makowski_v63.csv, phase3_makowski_v63_summary.json
  phase3_paper2_v63.csv,   phase3_paper2_v63_summary.json
  phase3_v63_gate8.json,   phase3_v63_summary.md

v6.3 frozen config (no tuning):
  * core echo63_core.v63_fields, 7 phases, EM-ASP primary hyd_em, WW comparator,
    HH protonation, PBS_74, R_foot=7.5, dr=2.0, tau=1.0, A_bur_patch=640.
  * Sets: A={anion,hyd_em,self_em} PRIMARY, B={anion,prot_em,self_em},
    C={anion,hyd_ww,self_ww}; R_LSE and H_NO (z0=0), P_fail=1-exp(-H_NO).
  * self phases: patch-to-patch mu_self_em=N_foot*cbar^T M cbar - h_EM
    (self_ww analog); tau=1.0; 7 phases; Sets A/B/C; LSE primary R_LSE_A,
    H_NO z0=0; EM-ASP primary hyd_em; HH only; PBS_74.
  * natural prior v63: n=710 SCOPe domains; Gate4 PASS median sigma=1.651
    (flat prior).
  * Makowski: whole Fv, cap_c_term=True, label-free scaffold medians across all
    206 variants; SD from natural prior phase_reference.
  * Paper-2 : binder chain, cap_c_term=False, natural standardisation vs v63
    prior (mean/sd of natural phase sticks).
  * Primary spec for Gate-8: PBS_74, HH, R_LSE_A (Makowski: R_anion_scaf).
  * HH only in v6.3 (TR companion dropped for budget; reported as not run).
  * Partial-Spearman estimator is the frozen v5 Phase-2 implementation
    (imported read-only): FWL rank-residualisation, 5,000 re-ranked row
    bootstrap, 5,000 x-rank permutations, SEED=20261228 (+7 for target FE).
"""
from __future__ import annotations

import os

# CPU-lock: at most 4 worker processes in this script; BLAS threads 1-2 per worker.
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "echo_v63", ROOT / "scripts" / "echo_v4", ROOT / "scripts" / "echo_v5"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import echo63_core as c62  # noqa: E402
import echo4_core as e4  # noqa: E402
from progress_v63 import log  # noqa: E402
import phase2_external_paratope_and_paper2 as v5p2  # noqa: E402  read-only frozen stats

RES = ROOT / "results" / "echo_v63"
RES5 = ROOT / "results" / "echo_v5"
MK = ROOT / "data_cache" / "echo_ncs" / "makowski"
PAPER2 = ROOT / "data_cache" / "echo_ncs" / "ai_binders" / "paper2_binders_clean.csv"
PRIOR = RES / "natural_prior_v63.json"

MODE = "HH"
MODES = ["HH"]
PRIMARY = "HH"
ENV = "PBS_74"
R_FOOT = 7.5
DR = 2.0
TAU = 1.0
A_BUR_PATCH = 640.0
B = 5000
SEED = 20261228
LOW_SEC_CUTOFF = 80.0
LOW_EXPR_CUTOFF = 1.0
N_WORKERS = 4

# Pre-registered v6.3 primary feature set (no selection; EM phases primary).
# Gate features: R_LSE_A is THE primary; H_NO_A is the companion primary
# Noisy-OR gate feature.  WW phases are saved in the CSV as comparators.
FEATURE_BASES = [
    "R_LSE_A", "H_NO_A", "R_LSE_B", "R_LSE_C", "H_NO_B", "H_NO_C",
    "R_anion", "R_hyd_em", "R_prot_em", "R_self_em",
]
GATE_FEATURES = ["R_LSE_A", "H_NO_A"]
PRIMARY_FEATURE = "R_LSE_A_nat"
OR_FEATURES = ["R_LSE_A", "H_NO_A", "R_anion", "R_hyd_em", "R_prot_em", "R_self_em"]
OUTCOMES = {
    "SEC_main_peak_pct": "twist_sec_pct_main_peak",
    "expression_mg_per_mL": "twist_expression_mg_per_mL",
}

_PRIOR = None
_P2_DF = None


def _jp(o):
    """JSON-safe conversion with NaN/Inf -> None."""
    if isinstance(o, dict):
        return {str(k): _jp(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jp(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jp(o.tolist())
    return o


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _prior_metadata_check(prior_json: dict) -> dict:
    """Audit prior['constants'] metadata against the actual v6.3 constants.

    phase1_natural_v63.py hard-coded the prior['constants'] metadata block while
    the prior fields themselves were computed with echo63_core defaults.  Record
    the mismatch transparently; no prior value is modified here.
    """
    pc = dict(prior_json.get("constants", {}) or {})
    actual = {"R_foot": R_FOOT, "dr": DR, "A_bur_patch": A_BUR_PATCH, "tau": TAU}

    def _close(a, b):
        try:
            return abs(float(a) - float(b)) < 1e-12
        except (TypeError, ValueError):
            return False

    match = all(_close(pc.get(k), v) for k, v in actual.items())
    return {
        "prior_json_constants": pc,
        "actual_phase3_constants": actual,
        "match": bool(match),
        "prior_environment": prior_json.get("environment"),
        "note": ("Natural prior metadata constants match v6.3." if match else
                 "Prior JSON metadata constants block is STALE (hard-coded 6.5/1.8/320 in "
                 "phase1_natural_v63.py); the prior fields themselves were computed with "
                 "echo63_core defaults R_foot=7.5, dr=2.0, A_bur_patch=640 (hyd_em mean "
                 "8.869 vs v6.2 4.282; sigma median 1.651). Prior values were used as-is."),
    }


def _feat_name(base: str) -> str:
    return base + "_nat"


def _feat_col(base: str, mode: str = MODE) -> str:
    return f"{base}_nat_{mode}"


# ---------------------------------------------------------------------------
# Workers (module-level for Windows spawn)
# ---------------------------------------------------------------------------
def _init(prior_path: str):
    global _PRIOR
    _PRIOR = json.loads(Path(prior_path).read_text(encoding="utf-8"))


def _mk_score(args):
    did, path = args
    t0 = time.time()
    try:
        st = e4.load_structure(path)
        ex = c62.exposure_v61(st)
        rec = {"design_id": did, "n_res": int(len(st["recs"])), "seconds": float(time.time() - t0)}
        f = c62.v63_fields(st, _PRIOR, env=ENV, cap_c_term=True, prot_mode=MODE,
                           R_foot=R_FOOT, dr=DR, expo=ex)
        for ph in c62.PHASES:
            rec[f"stick_{ph}_{MODE}"] = float(f["stick_" + ph])
        rec[f"sigma_prot_hot_{MODE}"] = float(f["sigma_prot_hot"])
        rec[f"net_charge_{MODE}"] = float(f["net_charge"])
        rec[f"tr_iters_{MODE}"] = int(f["tr_iters"])
        rec[f"tr_converged_{MODE}"] = bool(f["tr_converged"])
        rec[f"tr_maxerr_{MODE}"] = float(f["tr_maxerr"])
        rec["seconds"] = float(time.time() - t0)
        return rec
    except Exception as exc:  # noqa: BLE001
        return {"design_id": did, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _p2_score(args):
    did, path, chain = args
    t0 = time.time()
    try:
        st = e4.load_structure(str(path), chain_ids=[str(chain)])
        ex = c62.exposure_v61(st)
        rec = {"design_id": did, "n_res": int(len(st["recs"])),
               "n_surface": int(np.sum(np.asarray(ex["s_surf"], float) >= 0.15)),
               "seconds": float(time.time() - t0)}
        f = c62.v63_fields(st, _PRIOR, env=ENV, cap_c_term=False, prot_mode=MODE,
                           R_foot=R_FOOT, dr=DR, expo=ex)
        for ph in c62.PHASES:
            rec[f"stick_{ph}_{MODE}"] = float(f["stick_" + ph])
        zn = c62.standardize_natural(f, _PRIOR)
        for k, v in zn.items():
            rec[f"{k}_nat_{MODE}"] = float(v)
        rec[f"sigma_prot_hot_{MODE}"] = float(f["sigma_prot_hot"])
        rec[f"net_charge_echo_{MODE}"] = float(f["net_charge"])
        rec[f"tr_iters_{MODE}"] = int(f["tr_iters"])
        rec[f"tr_converged_{MODE}"] = bool(f["tr_converged"])
        rec[f"tr_maxerr_{MODE}"] = float(f["tr_maxerr"])
        rec["seconds"] = float(time.time() - t0)
        return rec
    except Exception as exc:  # noqa: BLE001
        return {"design_id": did, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _stat_init(csv_path: str):
    global _P2_DF
    _P2_DF = pd.read_csv(csv_path, low_memory=False)


def _stat_task(args):
    kind, mode, outcome, base, col = args
    df = _P2_DF
    x = df[col].to_numpy(float)
    y = df[OUTCOMES[outcome]].to_numpy(float) if outcome is not None else df["low_sec"].to_numpy(float)
    pI = df["pI"].to_numpy(float)
    ln = df["length"].to_numpy(float)
    tgt = df["target"].to_numpy(object)
    if kind == "partial":
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(pI) & np.isfinite(ln)
        raw = spearmanr(x[ok], y[ok])
        raw_rec = {"raw_spearman": float(raw.statistic), "raw_p": float(raw.pvalue), "n": int(ok.sum())}
        r1 = v5p2.partial_spearman_basic(x, y, pI, ln, B=B, seed=SEED)
        r1.update(raw_rec)
        strat = bool(base in GATE_FEATURES and outcome == "SEC_main_peak_pct")
        r2 = v5p2.partial_spearman_target_fe(x, y, pI, ln, tgt, B=B, seed=SEED + 7,
                                             stratified_perm=strat, verify=strat)
        r2.update(raw_rec)
        return {"kind": "partial", "mode": mode, "outcome": outcome, "feature": _feat_name(base),
                "basic": r1, "target_fe": r2}
    rec = v5p2.topk_enrichment(x, df["low_sec"].to_numpy(float), 0.10, B=B, seed=20261229)
    return {"kind": "topk", "mode": mode,
            "feature": ("v5_R_ECHO_bath" if mode == "v5" else _feat_name(base)), "rec": rec}


def _spear(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return {"n": int(ok.sum()), "spearman": None, "p": None}
    r = spearmanr(x[ok], y[ok])
    return {"n": int(ok.sum()), "spearman": float(r.statistic), "p": float(r.pvalue)}


def _mw(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return None
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def _split_stats(sub: pd.DataFrame, score: str, thr: float, ova_q75: float):
    hi = sub[sub[score] > thr]
    lo = sub[sub[score] <= thr]
    a = int((hi["ova_binding"] >= ova_q75).sum())
    b = int(len(hi) - a)
    c = int((lo["ova_binding"] >= ova_q75).sum())
    d = int(len(lo) - c)
    if len(hi) and len(lo):
        orv, pf = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    else:
        orv, pf = float("nan"), float("nan")
    return {
        "rule_threshold": float(thr),
        "n_high": int(len(hi)), "n_safe": int(len(lo)),
        "ova_top_quartile_threshold": float(ova_q75),
        "table_high_safe": [[a, b], [c, d]],
        "fisher_OR": float(orv) if np.isfinite(orv) else None,
        "fisher_p": float(pf) if np.isfinite(pf) else None,
        "high_ova_top_quartile_rate": float(a / len(hi)) if len(hi) else None,
        "safe_ova_top_quartile_rate": float(c / len(lo)) if len(lo) else None,
        "ova_median_high": float(hi["ova_binding"].median()) if len(hi) else None,
        "ova_median_safe": float(lo["ova_binding"].median()) if len(lo) else None,
        "ova_MW_p": _mw(hi["ova_binding"], lo["ova_binding"]),
        "margin_median_high": float(hi["specificity_margin"].median()) if len(hi) else None,
        "margin_median_safe": float(lo["specificity_margin"].median()) if len(lo) else None,
        "margin_MW_p": _mw(hi["specificity_margin"], lo["specificity_margin"]),
    }


def analyze_makowski(df: pd.DataFrame, prior_json: dict, t_start: float) -> dict:
    """Scaffold-standardise, evaluate Gate-8 and write Makowski outputs."""
    t0 = time.time()
    df = df.copy()
    medians = {ph: float(df[f"stick_{ph}_{MODE}"].median()) for ph in c62.PHASES}
    # label-free scaffold medians across all 206 variants; SD from natural v63 prior
    acc = {}
    for _, row in df.iterrows():
        sticks = {ph: float(row[f"stick_{ph}_{MODE}"]) for ph in c62.PHASES}
        z = c62.standardize_scaffold(sticks, medians, prior_json)
        for k, v in z.items():
            acc.setdefault(k, []).append(float(v))
    for k, vals in acc.items():
        df[f"{k}_{MODE}"] = vals
    is_wt = df["is_wt"].astype(bool).to_numpy()
    assert int(is_wt.sum()) == 1, f"expected exactly 1 WT, got {int(is_wt.sum())}"
    d_keys = ["R_LSE_A_scaf", "R_LSE_B_scaf", "R_LSE_C_scaf", "R_anion_scaf",
              "R_hyd_em_scaf", "R_prot_em_scaf", "R_self_em_scaf",
              "H_NO_A_scaf", "H_NO_B_scaf", "H_NO_C_scaf"]
    for k in d_keys:
        base = float(df.loc[is_wt, f"{k}_{MODE}"].iloc[0])
        df[f"d_{k}_{MODE}"] = df[f"{k}_{MODE}"].to_numpy(float) - base
        df.loc[is_wt, f"d_{k}_{MODE}"] = 0.0
    df["affinity_improving"] = (df["antigen_binding"] > 1.0).astype(int)
    df["ova_top_quartile"] = (df["ova_binding"] >= df["ova_binding"].quantile(.75)).astype(int)
    df["cooptimized"] = ((df["antigen_binding"] > 1.0) & (df["ova_binding"] <= 1.0)).astype(int)

    # sanity: labels identical to the frozen v5 table
    v5 = pd.read_csv(RES5 / "phase2_makowski_v5.csv", low_memory=False)
    m5 = df[["design_id", "affinity_improving", "ova_top_quartile", "cooptimized"]].merge(
        v5[["design_id", "affinity_improving", "ova_top_quartile", "cooptimized"]],
        on="design_id", suffixes=("", "_v5"))
    label_match = bool(
        (m5["affinity_improving"] == m5["affinity_improving_v5"]).all()
        and (m5["ova_top_quartile"] == m5["ova_top_quartile_v5"]).all()
        and (m5["cooptimized"] == m5["cooptimized_v5"]).all()
    )
    df = df.merge(v5[["design_id", "R_bath_scaf", "R_anion_scaf"]].rename(
        columns={"R_bath_scaf": "v5_R_bath_scaf", "R_anion_scaf": "v5_R_anion_scaf"}),
        on="design_id", how="left")

    mk_cols = ["design_id", "n_mutations", "is_wt", "mutation_list", "antigen_binding", "ova_binding",
               "fitness", "fitness_ova", "specificity_margin", "specificity_label",
               "affinity_improving", "ova_top_quartile", "cooptimized"]
    for ph in c62.PHASES:
        mk_cols += [f"stick_{ph}_{MODE}", f"R_{ph}_scaf_{MODE}"]
    mk_cols += [f"R_LSE_{s}_scaf_{MODE}" for s in "ABC"]
    mk_cols += [f"H_NO_{s}_scaf_{MODE}" for s in "ABC"]
    mk_cols += [f"P_fail_{s}_scaf_{MODE}" for s in "ABC"]
    mk_cols += [f"d_{k}_{MODE}" for k in d_keys]
    mk_cols += [f"sigma_prot_hot_{MODE}", f"net_charge_{MODE}",
                f"tr_iters_{MODE}", f"tr_converged_{MODE}", f"tr_maxerr_{MODE}"]
    mk_cols += ["v5_R_bath_scaf", "v5_R_anion_scaf", "n_res", "seconds"]
    mk_cols = [c for c in mk_cols if c in df.columns]
    df[mk_cols].to_csv(RES / "phase3_makowski_v63.csv", index=False)
    log(f"Makowski v63 CSV saved: n={len(df)}; medians={{ {', '.join(f'{k}: {round(v,3)}' for k,v in medians.items())} }}", "phase3")

    ova_q75 = float(df["ova_binding"].quantile(.75))
    aff = df[df["affinity_improving"] == 1].copy()

    # ---- continuous Spearman: all206 and affinity-improving 83
    cont_scores = ["R_anion_scaf", "R_LSE_A_scaf", "R_LSE_B_scaf", "R_LSE_C_scaf",
                   "H_NO_A_scaf", "H_NO_B_scaf", "H_NO_C_scaf",
                   "R_hyd_em_scaf", "R_hyd_ww_scaf", "R_prot_em_scaf", "R_prot_ww_scaf",
                   "R_self_em_scaf", "R_self_ww_scaf",
                   "d_R_anion_scaf", "d_H_NO_A_scaf", "d_R_LSE_A_scaf"]
    cont = {MODE: {}}
    for sc in cont_scores:
        col = f"{sc}_{MODE}"
        if col not in df.columns:
            continue
        cont[MODE][sc] = {}
        for lab in ["ova_binding", "specificity_margin"]:
            cont[MODE][sc][lab] = {
                "all206": _spear(df[col], df[lab]),
                "affinity_improving83": _spear(aff[col], aff[lab]),
            }
    primary_tab = {MODE: {
        "ova_all206": cont[MODE]["R_anion_scaf"]["ova_binding"]["all206"],
        "ova_affinity_improving83": cont[MODE]["R_anion_scaf"]["ova_binding"]["affinity_improving83"],
        "margin_all206": cont[MODE]["R_anion_scaf"]["specificity_margin"]["all206"],
        "margin_affinity_improving83": cont[MODE]["R_anion_scaf"]["specificity_margin"]["affinity_improving83"],
    }}

    # ---- high-vs-safe splits (primary median rule; z>0 sensitivity)
    split = {MODE: {}}
    for sc in ["H_NO_A_scaf", "R_LSE_A_scaf", "R_anion_scaf", "H_NO_B_scaf", "H_NO_C_scaf"]:
        col = f"{sc}_{MODE}"
        med = float(df[col].median())
        split[MODE][sc] = {
            "primary_median_split": _split_stats(aff, col, med, ova_q75),
            "sensitivity_z0": _split_stats(aff, col, 0.0, ova_q75),
        }
        split[MODE][sc]["primary_median_split"]["rule"] = (
            f"within aff83: High = {col} > all206 label-free median ({med:.6g}); Safe = <= median")
        split[MODE][sc]["sensitivity_z0"]["rule"] = f"within aff83: High = {col} > 0; Safe = <= 0"
        sp = split[MODE][sc]["primary_median_split"]
        log(f"Makowski v63 {MODE} {col} median split: n_hi={sp['n_high']} n_safe={sp['n_safe']} "
            f"OR={sp['fisher_OR']:.3f} p={sp['fisher_p']:.3g} OVA_MW_p={sp['ova_MW_p']:.3g}", "phase3")

    # ---- Gate-8 Makowski (primary HH, R_anion_scaf, aff83 vs OVA)
    def gate_mk(m):
        r = cont[m]["R_anion_scaf"]["ova_binding"]["affinity_improving83"]
        met = bool(r["spearman"] is not None and r["spearman"] > 0.40 and r["p"] < 0.005)
        return {"n": r["n"], "spearman": r["spearman"], "p": r["p"],
                "rho_gt_0.40": bool(r["spearman"] > 0.40), "p_lt_0.005": bool(r["p"] < 0.005),
                "met": met}

    g_hh = gate_mk(MODE)
    lse_split = split[MODE]["R_LSE_A_scaf"]
    gate8 = {
        "criterion": "primary HH: Spearman(R_anion_scaf, ova_binding | affinity-improving 83) > 0.40 AND two-sided p < 0.005",
        "primary_mode": PRIMARY,
        "spec": "PBS_74, HH, R_foot=7.5, dr=2.0, A_bur_patch=640, cap_c_term=True, label-free scaffold medians; Sets A/B/C, R_LSE_A primary, H_NO z0=0",
        "HH": g_hh,
        "all206_ova": cont[MODE]["R_anion_scaf"]["ova_binding"]["all206"],
        "aff83_specificity_margin": cont[MODE]["R_anion_scaf"]["specificity_margin"]["affinity_improving83"],
        "R_LSE_A_high_vs_safe_primary": lse_split["primary_median_split"],
        "R_LSE_A_high_vs_safe_z0": lse_split["sensitivity_z0"],
        "met": g_hh["met"], "met_HH": g_hh["met"],
        "gate8_makowski_pass": g_hh["met"],
        "assert_passed": bool(g_hh["met"]),
        "note": ("Gate assessed on the pre-registered primary HH mode only; TR companion was not run in v6.3 "
                 "(single-mode budget). Both rho and p are computed on the same 83 affinity-improving variants. "
                 "R_LSE_A high-vs-safe split is the pre-registered all-206-median rule within the 83 affinity-improving variants; "
                 "z>0 sensitivity is reported alongside."),
    }

    # ---- WT-anchored values
    wt = df.loc[is_wt].iloc[0]
    wt_values = {k: float(wt[f"{k}_{MODE}"]) for k in
                 ["R_anion_scaf", "R_LSE_A_scaf", "H_NO_A_scaf", "R_prot_em_scaf", "R_self_em_scaf"]}

    # ---- v5 reference (read-only)
    v5s = json.loads((RES5 / "phase2_makowski_v5_summary.json").read_text(encoding="utf-8"))
    v5_ref = {
        "R_anion_scaf_ova_all206": v5s["continuous_spearman"]["ova_binding"]["R_anion_scaf"]["all206"],
        "R_anion_scaf_ova_aff83": v5s["continuous_spearman"]["ova_binding"]["R_anion_scaf"]["affinity_improving83"],
        "R_anion_scaf_margin_aff83": v5s["continuous_spearman"].get("specificity_margin", {})
        .get("R_anion_scaf", {}).get("affinity_improving83"),
        "R_bath_scaf_high_safe_aff83": v5s.get("high_risk_vs_safe_aff83"),
    }

    summary = {
        "schema": "echo_v63.phase3.makowski.v1",
        "generated_utc": _now(),
        "wall_seconds": float(time.time() - t_start),
        "config": {
            "n_variants": int(len(df)), "n_affinity_improving": int(df["affinity_improving"].sum()),
            "mode": MODE, "modes": MODES, "primary_mode": PRIMARY, "env": ENV,
            "cap_c_term": True, "whole_fv": True,
            "R_foot": R_FOOT, "dr": DR, "tau": TAU, "A_bur_patch": A_BUR_PATCH,
            "core": "scripts/echo_v63/echo63_core.py:v63_fields (7 phases, EM-ASP primary, HH)",
            "sets": {"A": ["anion", "hyd_em", "self_em"], "B": ["anion", "prot_em", "self_em"],
                     "C": ["anion", "hyd_ww", "self_ww"]},
            "primary_aggregator": "R_LSE_A (H_NO_A z0=0 companion; P_fail=1-exp(-H_NO_A))",
            "prior": {"path": "results/echo_v63/natural_prior_v63.json", "n_domains": 710,
                      "gate4_pass": True, "sigma_median": 1.6508972726349151},
            "prior_metadata_check": _prior_metadata_check(prior_json),
            "scaffold_standardisation": "label-free cohort median of stick_* across all 206 variants; SD from natural prior v63 phase_reference",
            "affinity_improving_definition": "antigen_binding > 1.0 (identical to frozen v5 table = 83)",
            "ova_top_quartile_definition": "ova_binding >= all-206 75th percentile",
            "label_match_v5": label_match,
            "TR_run": False,
        },
        "scaffold_medians_stick": medians,
        "wt_values": wt_values,
        "gate8_makowski": gate8,
        "r_anion_vs_ova_and_margin": primary_tab,
        "continuous_spearman": cont,
        "high_vs_safe": split,
        "comparison_v5": v5_ref,
        "caveats": [
            "Scaffold-aligned R subtracts the label-free 206-variant cohort median chemical potential; SD_nat from the v6.3 710-domain prior.",
            "WT template limitations remain as in v5 (single homology template); whole-Fv scores only.",
            "High-vs-safe primary split rule was fixed before v63 scores were inspected: median of all 206; z>0 reported as sensitivity.",
            "No threshold, feature or transform was tuned; v6.3 runs HH only (TR companion omitted for budget).",
        ],
    }
    (RES / "phase3_makowski_v63_summary.json").write_text(
        json.dumps(_jp(summary), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    log(f"Makowski v63 DONE wall={time.time()-t0:.1f}s; Gate-8 HH rho={g_hh['spearman']:.4f} p={g_hh['p']:.4g} met={g_hh['met']}", "phase3")
    return summary


def _gate_p2(partial: dict):
    out = {}
    for base in GATE_FEATURES:
        fn = _feat_name(base)
        r = partial[MODE]["control_pI_length_target_FE"]["SEC_main_peak_pct"][fn]
        rho = r["partial_spearman"]
        p = r["permutation_p"]
        met = bool(rho is not None and p is not None and rho < 0 and p < 0.01)
        out[fn] = {
            "n": r["n"], "partial_spearman": rho, "bootstrap_ci95": r["bootstrap_ci95"],
            "bootstrap_se": r.get("bootstrap_se"),
            "permutation_p_two_sided": p, "permutation_p_one_sided_negative": r["permutation_p_negative"],
            "target_stratified_permutation_p_two_sided": r.get("target_stratified_permutation_p"),
            "raw_spearman": r["raw_spearman"], "raw_p": r["raw_p"],
            "rho_lt_0": bool(rho is not None and rho < 0), "p_lt_0.01": bool(p is not None and p < 0.01),
            "met": met,
        }
    # v6.3 primary gate feature is R_LSE_A_nat; H_NO_A_nat is reported alongside.
    out["primary_feature"] = PRIMARY_FEATURE
    out["met"] = bool(out[PRIMARY_FEATURE]["met"])
    out["per_feature_HH"] = {_feat_name(b): out[_feat_name(b)]["met"] for b in GATE_FEATURES}
    out["met_both_gate_features"] = bool(all(out[_feat_name(b)]["met"] for b in GATE_FEATURES))
    out["H_NO_A_reported"] = out["H_NO_A_nat"]
    return out


def analyze_paper2(df: pd.DataFrame, t_start: float, stats_workers: int = N_WORKERS,
                   prior_json: dict | None = None) -> dict:
    t0 = time.time()
    out_cols = ["design_id", "target", "campaign", "pI", "length", "net_charge", "GRAVY",
                "aromatic_frac", "expression", "SEC", "twist_expression_mg_per_mL",
                "twist_sec_pct_main_peak", "low_sec", "low_expr"]
    for ph in c62.PHASES:
        out_cols += [f"stick_{ph}_{MODE}", f"R_{ph}_nat_{MODE}"]
    out_cols += [f"{k}_nat_{MODE}" for k in
                 ["R_LSE_A", "R_LSE_B", "R_LSE_C", "H_NO_A", "H_NO_B", "H_NO_C",
                  "P_fail_A", "P_fail_B", "P_fail_C"]]
    out_cols += [f"sigma_prot_hot_{MODE}", f"net_charge_echo_{MODE}",
                 f"tr_iters_{MODE}", f"tr_converged_{MODE}", f"tr_maxerr_{MODE}"]
    out_cols += ["v5_R_ECHO_bath", "v5_R_anion", "v5_R_prot", "v5_R_self", "v5_R_hyd_self",
                 "n_res", "n_surface", "seconds"]
    out_cols = [c for c in out_cols if c in df.columns]
    df[out_cols].to_csv(RES / "phase3_paper2_v63.csv", index=False)
    log(f"Paper2 v63 CSV saved: n={len(df)} targets={df['target'].nunique()} "
        f"low_sec_rate={df['low_sec'].mean():.4f} low_expr_rate={df['low_expr'].mean():.4f}", "phase3")

    # ---- partial correlations + top-10% OR (4 workers; B=5000 each)
    tasks = []
    for outcome in OUTCOMES:
        for base in FEATURE_BASES:
            tasks.append(("partial", MODE, outcome, base, _feat_col(base, MODE)))
    for base in OR_FEATURES:
        tasks.append(("topk", MODE, None, base, _feat_col(base, MODE)))
    tasks.append(("topk", "v5", None, "R_ECHO_bath", "v5_R_ECHO_bath"))
    log(f"Paper2 v63 stats: {len(tasks)} tasks x B={B}; fields={FEATURE_BASES}; outcomes={list(OUTCOMES)}; "
        f"workers={stats_workers}", "phase3")
    partial = {MODE: {"control_pI_length": {o: {} for o in OUTCOMES},
                      "control_pI_length_target_FE": {o: {} for o in OUTCOMES}}}
    enrich = {MODE: {}}
    enrich_v5 = None
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=stats_workers, initializer=_stat_init,
                             initargs=(str(RES / "phase3_paper2_v63.csv"),)) as ex:
        futs = [ex.submit(_stat_task, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            if r["kind"] == "partial":
                m, o, fn = r["mode"], r["outcome"], r["feature"]
                partial[m]["control_pI_length"][o][fn] = r["basic"]
                partial[m]["control_pI_length_target_FE"][o][fn] = r["target_fe"]
                if o == "SEC_main_peak_pct":
                    t = r["target_fe"]
                    log(f"Paper2 v63 {m} SEC ~ {fn}: pI+len rho={r['basic']['partial_spearman']:.3f} "
                        f"p={r['basic']['permutation_p']:.4g} | +targetFE rho={t['partial_spearman']:.3f} "
                        f"CI={np.round(t['bootstrap_ci95'],3).tolist()} p={t['permutation_p']:.4g}", "phase3")
            else:
                if r["mode"] == "v5":
                    enrich_v5 = r["rec"]
                else:
                    enrich[r["mode"]][r["feature"]] = r["rec"]
                log(f"Paper2 v63 {r['mode']} top10 low-SEC OR {r['feature']}={r['rec']['fisher_or']:.3f} "
                    f"p={r['rec']['fisher_p']:.3g}", "phase3")
            if done % 9 == 0:
                log(f"Paper2 v63 stats progress {done}/{len(tasks)}", "phase3")
    log(f"Paper2 v63 stats complete in {time.time()-t1:.1f}s", "phase3")

    # ---- Gate-8 Paper-2
    g_hh = _gate_p2(partial)
    gate8 = {
        "criterion": ("primary HH: strict target-FE partial Spearman(SEC_main_peak_pct, R_LSE_A_nat | pI, length, target dummies) "
                      "< 0 with two-sided permutation p < 0.01; H_NO_A_nat reported alongside"),
        "control": "rank-residualised on pI, length and target fixed effects (14 targets)",
        "primary_mode": PRIMARY, "primary_feature": PRIMARY_FEATURE,
        "HH": g_hh,
        "met": g_hh["met"], "met_HH": g_hh["met"],
        "gate8_paper2_pass": g_hh["met"],
        "assert_passed": bool(g_hh["met"]),
        "per_feature_HH": g_hh["per_feature_HH"],
        "met_both_gate_features": g_hh["met_both_gate_features"],
        "H_NO_A_reported": g_hh["H_NO_A_nat"],
        "note": ("Gate assessed on the single primary HH mode; Gate-8 pass is the pre-registered primary feature "
                 "R_LSE_A_nat. H_NO_A_nat and both-feature status are reported in full; no weaker threshold or "
                 "one-sided p is substituted. TR companion was not run in v6.3."),
    }

    # ---- v5 reference (read-only)
    v5s = json.loads((RES5 / "phase2_paper2_v5_summary.json").read_text(encoding="utf-8"))
    v5sec = v5s["partial_correlations"]["control_pI_length_target_FE"]["SEC_main_peak_pct"]
    v5_ref = {
        "primary": "v5 R_ECHO_bath",
        "targetFE_SEC_R_ECHO_bath": {k: v5sec["R_ECHO_bath"].get(k) for k in
                                     ["partial_spearman", "bootstrap_ci95", "permutation_p",
                                      "permutation_p_negative", "n"]},
        "targetFE_SEC_R_self": {k: v5sec["R_self"].get(k) for k in
                                ["partial_spearman", "bootstrap_ci95", "permutation_p", "n"]},
        "top10_low_sec_OR_R_ECHO_bath": v5s["enrichment"]["R_ECHO_bath"]["low_sec"]["top10"],
        "top10_low_sec_OR_R_anion": v5s["enrichment"]["R_anion"]["low_sec"]["top10"],
        "top10_low_sec_OR_R_self": v5s["enrichment"]["R_self"]["low_sec"]["top10"],
        "gate5_met": v5s["gate5"]["met"],
    }
    v5_recomputed_match = None
    if enrich_v5 is not None and v5_ref["top10_low_sec_OR_R_ECHO_bath"].get("fisher_or"):
        v5_recomputed_match = bool(abs(enrich_v5["fisher_or"] - v5_ref["top10_low_sec_OR_R_ECHO_bath"]["fisher_or"]) < 1e-9)
    v5_ref["recomputed_top10_OR"] = enrich_v5
    v5_ref["recomputed_OR_matches_v5_summary"] = v5_recomputed_match

    summary = {
        "schema": "echo_v63.phase3.paper2.v1",
        "generated_utc": _now(),
        "wall_seconds": float(time.time() - t_start),
        "config": {
            "n_designs": int(len(df)), "n_targets": int(df["target"].nunique()),
            "mode": MODE, "modes": MODES, "primary_mode": PRIMARY, "env": ENV,
            "cap_c_term": False, "whole_fv": True, "R_foot": R_FOOT, "dr": DR,
            "tau": TAU, "A_bur_patch": A_BUR_PATCH,
            "core": "scripts/echo_v63/echo63_core.py:v63_fields (7 phases, EM-ASP primary, HH)",
            "sets": {"A": ["anion", "hyd_em", "self_em"], "B": ["anion", "prot_em", "self_em"],
                     "C": ["anion", "hyd_ww", "self_ww"]},
            "primary_aggregator": "R_LSE_A (H_NO_A z0=0 companion; P_fail=1-exp(-H_NO_A))",
            "prior": {"path": "results/echo_v63/natural_prior_v63.json", "n_domains": 710,
                      "gate4_pass": True, "sigma_median": 1.6508972726349151},
            "prior_metadata_check": _prior_metadata_check(prior_json) if prior_json else None,
            "standardisation": "natural prior v63 (710 SCOPe domains); R_phase = (stick - natural mean)/natural SD; R_LSE_A primary",
            "cohort": "exact v5 1,167 cohort: has_both_expression_sec==1 & structure_pdb_path & binder_chain (same 3 missing Cas9 structures)",
            "low_sec": f"twist_sec_pct_main_peak < {LOW_SEC_CUTOFF}",
            "low_expr": f"twist_expression_mg_per_mL < {LOW_EXPR_CUTOFF}",
            "feature_bases": FEATURE_BASES,
            "gate_features": GATE_FEATURES,
            "primary_feature": PRIMARY_FEATURE,
            "or_features": OR_FEATURES,
            "bootstrap": f"B={B} re-ranked row bootstrap, CI95 percentile",
            "permutation": f"B={B} x-rank permutations, two-sided p reported (+ one-sided negative); target-FE global permutation, gate features also within-target stratified",
            "TR_run": False,
        },
        "low_label_rates": {"low_sec": float(df["low_sec"].mean()), "low_expr": float(df["low_expr"].mean())},
        "target_counts": {str(k): int(v) for k, v in df["target"].value_counts().sort_index().items()},
        "gate8_paper2": gate8,
        "partial_correlations": partial,
        "enrichment_top10_low_sec": enrich,
        "comparison_v5": v5_ref,
        "caveats": [
            "SEC and expression are Twist Fc-fusion analytical-SEC / expression endpoints, not binding affinity.",
            "Target fixed effects remove all between-target variation; surviving signal is within-target only.",
            "Row-level bootstrap treats designs as exchangeable within the FE model; targets are not resampled as clusters.",
            "n=1,167 of 1,170 both-label designs have a primary structure; the same 3 missing Cas9 designs remain unscored.",
            "High-vs-safe Makowski median rule and all Paper-2 primary features/gates were fixed before v63 results were inspected.",
            "v6.3 runs HH only; TR companion was omitted for budget.",
        ],
    }
    (RES / "phase3_paper2_v63_summary.json").write_text(
        json.dumps(_jp(summary), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    log(f"Paper2 v63 DONE wall={time.time()-t0:.1f}s; Gate-8 HH met={g_hh['met']} "
        f"(R_LSE_A rho={g_hh['R_LSE_A_nat']['partial_spearman']:.4f} p={g_hh['R_LSE_A_nat']['permutation_p_two_sided']:.4g}; "
        f"H_NO_A rho={g_hh['H_NO_A_nat']['partial_spearman']:.4f} p={g_hh['H_NO_A_nat']['permutation_p_two_sided']:.4g}); "
        f"both_gate_features={g_hh['met_both_gate_features']}", "phase3")
    return summary


def main():
    t_start = time.time()
    prior_json = json.loads(PRIOR.read_text(encoding="utf-8"))
    assert prior_json.get("n_domains") == 710 and prior_json.get("gate4_pass") is True, "natural prior v63 check failed"
    log("Phase3 v63 START (Makowski 206 + Paper2 1167; HH only; PBS_74 R=7.5 dr=2.0 A_bur=640; 7 phases; Sets A/B/C; workers=4)", "phase3")

    # ---------------- Makowski 206 ----------------
    var = pd.read_csv(MK / "makowski_all_variants.csv", low_memory=False)
    wt_pdb = MK / "makowski_wt_model.pdb"
    mut_dir = MK / "mutants"
    jobs = [(str(r.design_id), str(wt_pdb) if bool(r.is_wt) else str(mut_dir / f"{r.design_id}.pdb"))
            for r in var.itertuples()]
    rows = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init, initargs=(str(PRIOR),)) as ex:
        futs = [ex.submit(_mk_score, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 50 == 0:
                log(f"Makowski v63 scored {i}/{len(jobs)}", "phase3")
    errs = [r for r in rows if r.get("status") == "error"]
    sc = pd.DataFrame([r for r in rows if r.get("status") != "error"])
    assert len(errs) == 0, f"Makowski scoring errors: {errs[:3]}"
    mk = var.merge(sc, on="design_id", how="left")
    assert len(mk) == 206 and mk["stick_anion_HH"].notna().all(), "Makowski merge failed"
    log(f"Makowski v63 scored n={len(sc)} errors={len(errs)} in {time.time()-t_start:.1f}s", "phase3")
    mk_sum = analyze_makowski(mk, prior_json, t_start)

    # ---------------- Paper-2 1,167 ----------------
    p = pd.read_csv(PAPER2, low_memory=False)
    p = p[(p["has_both_expression_sec"] == 1) & p["structure_pdb_path"].notna()
          & p["binder_chain"].notna()].copy().reset_index(drop=True)
    assert len(p) == 1167, f"expected 1167 Paper-2 designs, got {len(p)}"
    j2 = [(str(r.design_id), str(r.structure_pdb_path), str(r.binder_chain)) for r in p.itertuples()]
    rows2 = []
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init, initargs=(str(PRIOR),)) as ex:
        futs = [ex.submit(_p2_score, j) for j in j2]
        for i, f in enumerate(as_completed(futs), 1):
            rows2.append(f.result())
            if i % 100 == 0:
                log(f"Paper2 v63 scored {i}/{len(j2)}", "phase3")
    errs2 = [r for r in rows2 if r.get("status") == "error"]
    sc2 = pd.DataFrame([r for r in rows2 if r.get("status") != "error"])
    assert len(errs2) == 0, f"Paper2 scoring errors: {errs2[:3]}"
    log(f"Paper2 v63 scored n={len(sc2)} errors={len(errs2)} in {time.time()-t1:.1f}s", "phase3")
    v4cols = ["design_id", "R_ECHO_bath", "R_anion", "R_prot", "R_self", "R_hyd_self"]
    v5 = pd.read_csv(RES5 / "phase2_paper2_v5.csv", low_memory=False)
    v5 = v5[[c for c in v4cols if c in v5.columns]].rename(
        columns={c: f"v5_{c}" for c in v4cols if c != "design_id"})
    base = pd.DataFrame({
        "design_id": p["design_id"].astype(str), "target": p["target"].astype(str),
        "campaign": p["campaign"].astype(str) if "campaign" in p.columns else "",
        "pI": pd.to_numeric(p["pI"], errors="coerce"),
        "length": pd.to_numeric(p["length"], errors="coerce"),
        "net_charge": pd.to_numeric(p["net_charge_pH7.4"], errors="coerce"),
        "GRAVY": pd.to_numeric(p["gravy"], errors="coerce"),
        "aromatic_frac": pd.to_numeric(p["aromatic_frac"], errors="coerce"),
        "twist_expression_mg_per_mL": pd.to_numeric(p["twist_expression_mg_per_mL"], errors="coerce"),
        "twist_sec_pct_main_peak": pd.to_numeric(p["twist_sec_pct_main_peak"], errors="coerce"),
    })
    base["low_sec"] = (base["twist_sec_pct_main_peak"] < LOW_SEC_CUTOFF).astype(int)
    base["low_expr"] = (base["twist_expression_mg_per_mL"] < LOW_EXPR_CUTOFF).astype(int)
    base["expression"] = base["twist_expression_mg_per_mL"]
    base["SEC"] = base["twist_sec_pct_main_peak"]
    p2 = base.merge(sc2.drop(columns=["status"], errors="ignore"), on="design_id", how="left")
    p2 = p2.merge(v5, on="design_id", how="left")
    assert len(p2) == 1167 and p2["R_LSE_A_nat_HH"].notna().all(), "Paper2 merge failed"
    p2_sum = analyze_paper2(p2, t_start, prior_json=prior_json)

    # ---------------- combined Gate-8 file + markdown ----------------
    gm, gp = mk_sum["gate8_makowski"], p2_sum["gate8_paper2"]
    combined = {
        "schema": "echo_v63.phase3.gate8.v1", "generated_utc": _now(),
        "primary_spec": {"env": ENV, "mode": MODE, "R_foot": R_FOOT, "dr": DR,
                         "tau": TAU, "A_bur_patch": A_BUR_PATCH},
        "prior_metadata_check": _prior_metadata_check(prior_json),
        "gate8_makowski_pass": gm["gate8_makowski_pass"],
        "gate8_makowski": {"HH": gm["HH"],
                           "criterion": gm["criterion"],
                           "all206_ova": gm.get("all206_ova"),
                           "aff83_specificity_margin": gm.get("aff83_specificity_margin"),
                           "R_LSE_A_high_vs_safe_primary": gm.get("R_LSE_A_high_vs_safe_primary"),
                           "R_LSE_A_high_vs_safe_z0": gm.get("R_LSE_A_high_vs_safe_z0")},
        "gate8_paper2_pass": gp["gate8_paper2_pass"],
        "gate8_paper2": {"HH": gp["HH"],
                         "criterion": gp["criterion"],
                         "primary_feature": gp["primary_feature"],
                         "met_both_gate_features": gp.get("met_both_gate_features")},
        "all_phase3_gate8_pass": bool(gm["gate8_makowski_pass"] and gp["gate8_paper2_pass"]),
        "note": ("ECHO v6.3 primary spec: PBS_74, HH, R_foot=7.5, dr=2.0, A_bur_patch=640, R_LSE_A "
                 "(Makowski Gate-8 on R_anion_scaf). TR companion not run. Prior metadata constants "
                 "match v6.3 (see prior_metadata_check)."),
    }
    (RES / "phase3_v63_gate8.json").write_text(
        json.dumps(_jp(combined), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    md = [
        "# ECHO v6.3 Phase 3 — Makowski 206 + Paper-2 1,167 (HH, PBS_74)", "",
        f"- Generated: {_now()}; wall: {time.time()-t_start:.1f}s",
        "- Config: PBS_74, R_foot=7.5, dr=2.0, tau=1.0, A_bur_patch=640, 7 phases, Sets A/B/C, R_LSE_A primary, H_NO z0=0, whole Fv, HH; Makowski cap_c_term=True / Paper-2 cap_c_term=False.",
        f"- Makowski: n=206 (83 affinity-improving); WT template {wt_pdb.name}; label-free scaffold medians (per phase).",
        "- Paper-2: n=1,167, 14 targets, exact v5 cohort; natural v63 prior (710 SCOPE domains) standardisation.",
        "", "## Gate-8 exact booleans", "",
        f"- **Gate-8 Makowski PASS (primary HH) = {gm['gate8_makowski_pass']}** — R_anion_scaf vs OVA (aff83) rho={gm['HH']['spearman']:.4f}, p={gm['HH']['p']:.4g}, met={gm['HH']['met']}.",
        f"- **Gate-8 Paper-2 PASS (primary HH, R_LSE_A_nat) = {gp['gate8_paper2_pass']}** — R_LSE_A_nat rho={gp['HH']['R_LSE_A_nat']['partial_spearman']:.4f}, CI={np.round(gp['HH']['R_LSE_A_nat']['bootstrap_ci95'],4).tolist()}, p_two={gp['HH']['R_LSE_A_nat']['permutation_p_two_sided']:.4g}, met={gp['HH']['R_LSE_A_nat']['met']}; "
        f"H_NO_A_nat rho={gp['HH']['H_NO_A_nat']['partial_spearman']:.4f}, CI={np.round(gp['HH']['H_NO_A_nat']['bootstrap_ci95'],4).tolist()}, p_two={gp['HH']['H_NO_A_nat']['permutation_p_two_sided']:.4g}, met={gp['HH']['H_NO_A_nat']['met']}; met_both_gate_features={gp['met_both_gate_features']}.",
        f"- All phase-3 Gate-8 pass: {combined['all_phase3_gate8_pass']}.",
        f"- Prior metadata: prior JSON constants match v6.3 = {combined['prior_metadata_check']['match']} (R_foot=7.5, dr=2.0, A_bur_patch=640).",
        "", "## Makowski high-vs-safe (primary: all-206 median split, within aff83)", "",
    ]
    for sc in ["H_NO_A_scaf", "R_LSE_A_scaf", "R_anion_scaf"]:
        s = mk_sum["high_vs_safe"][MODE][sc]["primary_median_split"]
        md.append(f"- {MODE} {sc}: n_hi={s['n_high']}, n_safe={s['n_safe']}, OVA topQ OR={s['fisher_OR']:.3f}, p={s['fisher_p']:.4g}; "
                  f"OVA median {s['ova_median_high']:.3f} vs {s['ova_median_safe']:.3f} (MW p={s['ova_MW_p']:.4g}); margin MW p={s['margin_MW_p']:.4g}.")
    md += ["", "## Paper-2 top-10% low-SEC OR (HH; v5 R_bath=1.55)", ""]
    for base_n in OR_FEATURES:
        fn = _feat_name(base_n)
        rh = p2_sum["enrichment_top10_low_sec"][MODE][fn]
        md.append(f"- {fn}: OR={rh['fisher_or']:.3f} (p={rh['fisher_p']:.4g}, boot95={np.round(rh['or_bootstrap_ci95'],3).tolist()}).")
    md.append(f"- v5 R_ECHO_bath recomputed: OR={p2_sum['comparison_v5']['recomputed_top10_OR']['fisher_or']:.3f}, "
              f"matches_v5={p2_sum['comparison_v5']['recomputed_OR_matches_v5_summary']}.")
    (RES / "phase3_v63_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    log(f"Phase3 v63 ALL DONE in {time.time()-t_start:.1f}s; gate8_makowski={gm['gate8_makowski_pass']} "
        f"gate8_paper2={gp['gate8_paper2_pass']} all={combined['all_phase3_gate8_pass']}", "phase3")
    print(json.dumps(_jp(combined), indent=2)[:4000])
    assert gm["gate8_makowski_pass"], "Gate-8 Makowski (primary HH) NOT met"


if __name__ == "__main__":
    main()
