#!/usr/bin/env python3
"""ECHO v6.3 FINAL Task 3 -- Tg32 43 true-3D PK metrics: ECHO vs TAP / MPNN / Soluble / classical.

Inputs (read-only):
  results/echo_v63_blind/completion/task2_tg32_3d_scores.csv  (43 rows; merged by task3 script)
  results/echo_v63_final/task3_tg32_3d_scores.csv             (43 rows; ECHO + classical + TAP + MPNN)
  results/echo_v63_blind/completion/task2_tg32_3d_metrics.csv (for exact reproduction check)
  results/echo_v63_blind/completion/task2_tg32_3d_summary.json

Outputs (only):
  results/echo_v63_final/task3_tg32_3d_metrics.csv
  results/echo_v63_final/task3_summary.json
  results/echo_v63_final/PROGRESS_LOG.md (append)

Evaluation (identical to task2 / phase3 3D PK):
  * 5,000 paired case-bootstrap (resample 43 antibodies with replacement) for
    Spearman CL/t1/2/FcRn, rapid-clearance AUROC, top-quartile AUROC;
  * 5,000 label-permutation two-sided p-values;
  * Fisher OR at pre-specified median score split and top-quartile-vs-rest;
  * rapid = CL > 5.4 mL/day/kg (= 0.225 mL/h/kg), 26/43 positive;
  * top quartile = score >= 75th percentile (n=11);
  * v5 1D companion is all-43 sequence context only (not a 3D-matched feature).
Frozen core SHA-256 asserted at start/end.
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
from scipy.stats import fisher_exact, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results" / "echo_v63_final"
COMP = ROOT / "results" / "echo_v63_blind" / "completion"
SCRIPTS = ROOT / "scripts"
CORE = SCRIPTS / "echo_v63" / "echo63_core.py"
CORE_EXPECTED_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"

SCORES = FINAL / "task3_tg32_3d_scores.csv"
T2_SCORES = COMP / "task2_tg32_3d_scores.csv"
T2_METRICS = COMP / "task2_tg32_3d_metrics.csv"
T2_SUMMARY = COMP / "task2_tg32_3d_summary.json"
OUT_METRICS = FINAL / "task3_tg32_3d_metrics.csv"
OUT_SUMMARY = FINAL / "task3_summary.json"
PROGRESS = FINAL / "PROGRESS_LOG.md"

B_BOOT = 5000
B_PERM = 5000
SEED = 20261228
KEY_ENV = "primary_plasma_310.15K_HH"
OLD_ENV = "OLD_V5_1D_CTX_ALL43"

ECHO_FEATURES = ["R_LSE_A_scaf", "H_NO_A_scaf", "R_anion_scaf", "R_hyd_em_scaf", "R_self_em_scaf"]
BASELINES = ["net_charge", "pI", "GRAVY", "SAP5", "SAP10"]
TAP_FEATURES = ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP", "TAP_n_flags", "TAP_risk_z"]
MPNN_FEATURES = ["MPNN_LL_mean", "MPNN_LL_cdr_mean", "SolMPNN_LL_mean", "SolMPNN_LL_cdr_mean"]
CONT_ENDPOINTS = [("CL_ml_h_kg", "cl_ml_h_kg"), ("CL_ml_day_kg", "cl_ml_day_kg"),
                  ("t12_h", "t12_h"), ("fcrn_ng_ml", "fcrn_ng_ml")]
CONT_ENDPOINTS = [("CL_ml_h_kg", "cl_ml_h_kg"), ("CL_ml_day_kg", "cl_ml_day_kg"),
                  ("t12_h", "t12_h"), ("fcrn_ng_ml", "fcrn_ng_ml")]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    with open(PROGRESS, "a", encoding="utf-8") as fh:
        fh.write(f"- {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S')} | task3 | {msg}\n")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if o is None or isinstance(o, (str, int, bool)):
        return o
    if pd.isna(o):
        return None
    return str(o)


# ------------------------- evaluation engine (verbatim task2) -------------------------
def _auroc(y, x):
    y = np.asarray(y, int)
    x = np.asarray(x, float)
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(x)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _row_corr(xb, yb):
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    den = np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))
    return np.divide((xc * yc).sum(axis=1), den, out=np.full(len(xb), np.nan), where=den > 1e-12)


def eval_continuous(x, y, B=B_BOOT, seed=SEED, mi=0, tgt_len=0):
    ok = np.isfinite(x) & np.isfinite(y)
    nn = int(ok.sum())
    if nn < 3:
        return {"n": nn, "status": "NOT_ESTIMABLE_n<3"}
    xx, yy = np.asarray(x, float)[ok], np.asarray(y, float)[ok]
    if np.std(xx) == 0 or np.std(yy) == 0:
        return {"n": nn, "status": "NOT_ESTIMABLE_constant"}
    obs = float(spearmanr(xx, yy).statistic)
    rng = np.random.default_rng(seed + 1009 * mi + 17 * tgt_len)
    boot = rng.integers(0, nn, size=(B, nn))
    rx = rankdata(xx)
    ry = rankdata(yy)
    rxb = rankdata(xx[boot], axis=1)
    ryb = rankdata(yy[boot], axis=1)
    bs = _row_corr(rxb, ryb)
    bs = bs[np.isfinite(bs)]
    perm = np.stack([rng.permutation(nn) for _ in range(B)])
    ryp = rankdata(yy[perm], axis=1)
    ps = _row_corr(np.broadcast_to(rx[None, :], ryp.shape), ryp)
    ps = ps[np.isfinite(ps)]
    return {
        "n": nn, "spearman": obs,
        "bootstrap_spearman_ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
        "permutation_p_two_sided": float((np.sum(np.abs(ps) >= abs(obs)) + 1) / (len(ps) + 1)),
        "permutation_p_greater": float((np.sum(ps >= obs) + 1) / (len(ps) + 1)),
        "permutation_p_less": float((np.sum(ps <= obs) + 1) / (len(ps) + 1)),
        "n_boot": int(len(bs)), "n_perm": int(len(ps)),
    }


def eval_binary(x, y, B=B_BOOT, seed=SEED, mi=0, tgt_len=0):
    ok = np.isfinite(x) & np.isfinite(y)
    nn = int(ok.sum())
    if nn < 3:
        return {"n": nn, "status": "NOT_ESTIMABLE_n<3"}
    xx, yy = np.asarray(x, float)[ok], np.asarray(y, float)[ok]
    yb = yy.astype(int)
    n1 = int(yb.sum())
    n0 = nn - n1
    if n1 == 0 or n0 == 0:
        return {"n": nn, "n_pos": n1, "status": "NOT_ESTIMABLE_single_class"}
    obs = _auroc(yb, xx)
    rng = np.random.default_rng(seed + 1009 * mi + 17 * tgt_len + 7)
    rx = rankdata(xx)
    boot = rng.integers(0, nn, size=(B, nn))
    rb = rankdata(xx[boot], axis=1)
    ybs = yb[boot]
    n1b = ybs.sum(axis=1).astype(float)
    n0b = nn - n1b
    okb = (n1b > 0) & (n0b > 0)
    bsv = ((rb * ybs).sum(axis=1) - n1b * (n1b + 1) / 2.0) / np.where(okb, n1b * n0b, 1.0)
    bs = bsv[okb & np.isfinite(bsv)]
    perm = np.argsort(rng.random((B, nn)), axis=1)
    yp = yb[perm]
    n1p = yp.sum(axis=1).astype(float)
    okp = (n1p > 0) & (n1p < nn)
    psv = ((yp * rx[None, :]).sum(axis=1) - n1p * (n1p + 1) / 2.0) / np.where(okp, n1p * (nn - n1p), 1.0)
    ps = psv[okp & np.isfinite(psv)]
    res = {
        "n": nn, "n_pos": n1, "auroc": obs,
        "bootstrap_auroc_ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
        "permutation_p_two_sided": float((np.sum(np.abs(ps - 0.5) >= abs(obs - 0.5)) + 1) / (len(ps) + 1)),
        "permutation_p_greater": float((np.sum(ps >= obs) + 1) / (len(ps) + 1)),
        "n_boot": int(len(bs)), "n_perm": int(len(ps)), "bootstrap_auroc_mean": float(np.mean(bs)),
    }
    med = float(np.median(xx))
    hi = xx > med
    a = int(np.sum(hi & (yb == 1)))
    b = int(np.sum(hi & (yb == 0)))
    c = int(np.sum(~hi & (yb == 1)))
    d = int(np.sum(~hi & (yb == 0)))
    try:
        orv, fp = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    except Exception:
        orv, fp = float("nan"), float("nan")
    res["fisher_median_split"] = {
        "median_cut": med, "table_high_rapid": a, "table_high_normal": b,
        "table_low_rapid": c, "table_low_normal": d,
        "odds_ratio": float(orv) if np.isfinite(orv) else None,
        "fisher_p_two_sided": float(fp) if np.isfinite(fp) else None,
    }
    return res


def eval_topq(x, y, B=B_BOOT, seed=SEED, mi=0, tgt_len=0, q=0.75):
    ok = np.isfinite(x) & np.isfinite(y)
    nn = int(ok.sum())
    if nn < 8:
        return {"n": nn, "status": "NOT_ESTIMABLE_n<8"}
    xx, yy = np.asarray(x, float)[ok], np.asarray(y, float)[ok]
    yb = yy.astype(int)
    cut = float(np.quantile(xx, q))
    sel = xx >= cut
    n = int(sel.sum())
    xs, ys = xx[sel], yb[sel]
    n1 = int(ys.sum())
    if n < 4 or n1 == 0 or n1 == n:
        return {"n": n, "n_pos": n1, "quartile_cut": cut,
                "status": "NOT_ESTIMABLE_top_quartile_single_class"}
    obs = _auroc(ys, xs)
    rng = np.random.default_rng(seed + 1009 * mi + 17 * tgt_len + 31)
    rx = rankdata(xs)
    boot = rng.integers(0, n, size=(B, n))
    rb = rankdata(xs[boot], axis=1)
    ybs = ys[boot]
    n1b = ybs.sum(axis=1).astype(float)
    n0b = n - n1b
    okb = (n1b > 0) & (n0b > 0)
    bsv = ((rb * ybs).sum(axis=1) - n1b * (n1b + 1) / 2.0) / np.where(okb, n1b * n0b, 1.0)
    bs = bsv[okb & np.isfinite(bsv)]
    perm = np.argsort(rng.random((B, n)), axis=1)
    yp = ys[perm]
    n1p = yp.sum(axis=1).astype(float)
    okp = (n1p > 0) & (n1p < n)
    psv = ((yp * rx[None, :]).sum(axis=1) - n1p * (n1p + 1) / 2.0) / np.where(okp, n1p * (n - n1p), 1.0)
    ps = psv[okp & np.isfinite(psv)]
    a = int(np.sum(sel & (yb == 1)))
    b_ = int(np.sum(sel & (yb == 0)))
    c = int(np.sum(~sel & (yb == 1)))
    d = int(np.sum(~sel & (yb == 0)))
    try:
        orv, fp = fisher_exact([[a, b_], [c, d]], alternative="two-sided")
    except Exception:
        orv, fp = float("nan"), float("nan")
    return {
        "n": n, "n_pos": n1, "quartile_cut": cut, "auroc": obs,
        "bootstrap_auroc_ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
        "permutation_p_two_sided": float((np.sum(np.abs(ps - 0.5) >= abs(obs - 0.5)) + 1) / (len(ps) + 1)),
        "permutation_p_greater": float((np.sum(ps >= obs) + 1) / (len(ps) + 1)),
        "n_boot": int(len(bs)), "n_perm": int(len(ps)),
        "fisher_top_quartile_vs_rest": {
            "quartile_cut": cut, "table_top_rapid": a, "table_top_normal": b_,
            "table_rest_rapid": c, "table_rest_normal": d,
            "odds_ratio": float(orv) if np.isfinite(orv) else None,
            "fisher_p_two_sided": float(fp) if np.isfinite(fp) else None,
        },
    }


def compact_ev(ev):
    out = {}
    for ep, _ in CONT_ENDPOINTS:
        e = ev.get(ep, {})
        out[ep] = {"n": e.get("n"), "spearman": e.get("spearman"),
                   "ci95": e.get("bootstrap_spearman_ci95"),
                   "p_two_sided": e.get("permutation_p_two_sided"),
                   "p_greater": e.get("permutation_p_greater"),
                   "p_less": e.get("permutation_p_less"),
                   "status": e.get("status", "ok")}
    e = ev.get("rapid_cl_gt_5.4", {})
    fo = e.get("fisher_median_split", {})
    out["rapid_cl_gt_5.4"] = {"n": e.get("n"), "n_pos": e.get("n_pos"), "auroc": e.get("auroc"),
                              "ci95": e.get("bootstrap_auroc_ci95"),
                              "p_two_sided": e.get("permutation_p_two_sided"),
                              "p_greater": e.get("permutation_p_greater"),
                              "fisher_or_median_split": fo.get("odds_ratio"),
                              "fisher_p_two_sided": fo.get("fisher_p_two_sided"),
                              "table": [fo.get("table_high_rapid"), fo.get("table_high_normal"),
                                        fo.get("table_low_rapid"), fo.get("table_low_normal")],
                              "status": e.get("status", "ok")}
    tq = ev.get("top_quartile_rapid_cl", {})
    ft = tq.get("fisher_top_quartile_vs_rest", {})
    out["top_quartile_rapid_cl"] = {"n": tq.get("n"), "n_pos": tq.get("n_pos"),
                                    "quartile_cut": tq.get("quartile_cut"),
                                    "auroc": tq.get("auroc"), "ci95": tq.get("bootstrap_auroc_ci95"),
                                    "p_two_sided": tq.get("permutation_p_two_sided"),
                                    "p_greater": tq.get("permutation_p_greater"),
                                    "fisher_or_topq_vs_rest": ft.get("odds_ratio"),
                                    "fisher_p_two_sided": ft.get("fisher_p_two_sided"),
                                    "status": tq.get("status", "ok")}
    return out


def build_feature_specs():
    specs = []
    for f in ECHO_FEATURES:
        specs.append((KEY_ENV, f"whole_{f}", f"{KEY_ENV}__whole__{f}", "ECHO_v63_WHOLE"))
        specs.append((KEY_ENV, f"cdr_{f}", f"{KEY_ENV}__cdr__{f}", "ECHO_v63_CDR"))
    for f in TAP_FEATURES:
        specs.append((KEY_ENV, f, f, "TAP_MODERN_BASELINE_3D"))
    for f in MPNN_FEATURES:
        specs.append((KEY_ENV, f, f, "MPNN_LL_BASELINE_3D"))
    for b in BASELINES:
        specs.append((KEY_ENV, b, b, "CLASSICAL_BASELINE_3D"))
    specs.append((OLD_ENV, "v5_1D_SEQ_COMPANION", "v5_1D_SEQ_COMPANION",
                  "V5_1D_SEQUENCE_COMPANION_CONTEXT_ALL43"))
    return specs


def evaluate_all(m, specs):
    rows = []
    nested = {}
    for env_tag, feat, col, family in specs:
        x = m[col].to_numpy(float)
        ev = {}
        for ep, ep_col in CONT_ENDPOINTS:
            ev[ep] = eval_continuous(x, m[ep_col].to_numpy(float), mi=1, tgt_len=7)
        ev["rapid_cl_gt_5.4"] = eval_binary(x, m["rapid_cl_gt_5.4"].to_numpy(float), mi=4, tgt_len=13)
        ev["top_quartile_rapid_cl"] = eval_topq(x, m["rapid_cl_gt_5.4"].to_numpy(float), mi=5, tgt_len=11)
        nested.setdefault(env_tag, {})[feat] = ev
        for ep, _ in CONT_ENDPOINTS:
            e = ev[ep]
            ci = e.get("bootstrap_spearman_ci95")
            rows.append({
                "env": env_tag, "feature": feat, "family": family,
                "endpoint": ep, "endpoint_kind": "continuous", "metric": "spearman",
                "n": e.get("n"), "n_pos": None, "n_matched": e.get("n"),
                "value": e.get("spearman"), "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None,
                "permutation_p_two_sided": e.get("permutation_p_two_sided"),
                "permutation_p_greater": e.get("permutation_p_greater"),
                "fisher_or": None, "fisher_p": None,
                "status": e.get("status", "ok" if e.get("spearman") is not None else "NOT_ESTIMABLE"),
                "note": "spearman; 5000 paired bootstrap; 5000 label permutation",
            })
        e = ev["rapid_cl_gt_5.4"]
        ci = e.get("bootstrap_auroc_ci95")
        fo = e.get("fisher_median_split", {})
        rows.append({
            "env": env_tag, "feature": feat, "family": family,
            "endpoint": "rapid_cl_gt_5.4", "endpoint_kind": "binary", "metric": "auroc",
            "n": e.get("n"), "n_pos": e.get("n_pos"), "n_matched": e.get("n"),
            "value": e.get("auroc"), "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None,
            "permutation_p_two_sided": e.get("permutation_p_two_sided"),
            "permutation_p_greater": e.get("permutation_p_greater"),
            "fisher_or": fo.get("odds_ratio"), "fisher_p": fo.get("fisher_p_two_sided"),
            "status": e.get("status", "ok" if e.get("auroc") is not None else "NOT_ESTIMABLE"),
            "note": "AUROC rapid = CL > 5.4 mL/day/kg (raw > 0.225 mL/h/kg); 5000 paired bootstrap; 5000 permutation",
        })
        rows.append({
            "env": env_tag, "feature": feat, "family": family,
            "endpoint": "rapid_cl_gt_5.4", "endpoint_kind": "binary", "metric": "fisher_or_median_split",
            "n": e.get("n"), "n_pos": e.get("n_pos"), "n_matched": e.get("n"),
            "value": fo.get("odds_ratio"), "ci_low": None, "ci_high": None,
            "permutation_p_two_sided": None, "permutation_p_greater": None,
            "fisher_or": fo.get("odds_ratio"), "fisher_p": fo.get("fisher_p_two_sided"),
            "status": e.get("status", "ok" if fo.get("odds_ratio") is not None else "NOT_ESTIMABLE"),
            "note": (f"2x2 high score (>median) x rapid: a={fo.get('table_high_rapid')}, "
                     f"b={fo.get('table_high_normal')}, c={fo.get('table_low_rapid')}, d={fo.get('table_low_normal')}"),
        })
        tq = ev["top_quartile_rapid_cl"]
        ci = tq.get("bootstrap_auroc_ci95")
        ft = tq.get("fisher_top_quartile_vs_rest", {})
        rows.append({
            "env": env_tag, "feature": feat, "family": family,
            "endpoint": "rapid_cl_gt_5.4", "endpoint_kind": "binary", "metric": "top_quartile_auroc",
            "n": tq.get("n"), "n_pos": tq.get("n_pos"), "n_matched": tq.get("n"),
            "value": tq.get("auroc"), "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None,
            "permutation_p_two_sided": tq.get("permutation_p_two_sided"),
            "permutation_p_greater": tq.get("permutation_p_greater"),
            "fisher_or": None, "fisher_p": None,
            "status": tq.get("status", "ok" if tq.get("auroc") is not None else "NOT_ESTIMABLE"),
            "note": "AUROC within top quartile of score (score >= 75th percentile); 5000 bootstrap; 5000 permutation",
        })
        rows.append({
            "env": env_tag, "feature": feat, "family": family,
            "endpoint": "rapid_cl_gt_5.4", "endpoint_kind": "binary", "metric": "fisher_or_top_quartile_vs_rest",
            "n": tq.get("n"), "n_pos": tq.get("n_pos"), "n_matched": tq.get("n"),
            "value": ft.get("odds_ratio"), "ci_low": None, "ci_high": None,
            "permutation_p_two_sided": None, "permutation_p_greater": None,
            "fisher_or": ft.get("odds_ratio"), "fisher_p": ft.get("fisher_p_two_sided"),
            "status": tq.get("status", "ok" if ft.get("odds_ratio") is not None else "NOT_ESTIMABLE"),
            "note": (f"2x2 top quartile x rapid: a={ft.get('table_top_rapid')}, b={ft.get('table_top_normal')}, "
                     f"c={ft.get('table_rest_rapid')}, d={ft.get('table_rest_normal')}; "
                     f"cut={ft.get('quartile_cut')}"),
        })
    return rows, nested


def main() -> int:
    t_start = time.time()
    core_start = sha256(CORE)
    assert core_start == CORE_EXPECTED_SHA, f"CORE SHA mismatch: {core_start}"
    for p in [SCORES, T2_SCORES, T2_METRICS, T2_SUMMARY]:
        assert p.exists(), p

    s = pd.read_csv(SCORES)
    assert len(s) == 43, len(s)
    for c in TAP_FEATURES + MPNN_FEATURES + BASELINES + ["v5_1D_SEQ_COMPANION"]:
        assert c in s.columns, c
        assert s[c].notna().all(), c
    assert int(s["rapid_cl_gt_5.4"].sum()) == 26

    specs = build_feature_specs()
    rows, nested = evaluate_all(s, specs)
    met = pd.DataFrame(rows)
    cols = ["env", "feature", "family", "endpoint", "endpoint_kind", "metric", "n", "n_pos",
            "n_matched", "value", "ci_low", "ci_high", "permutation_p_two_sided",
            "permutation_p_greater", "fisher_or", "fisher_p", "status", "note"]
    met = met[cols]
    assert len(met) == 27 * 8, len(met)
    met.to_csv(OUT_METRICS, index=False)

    # ---------------- exact reproduction of task2 for shared features ----------------
    t2 = pd.read_csv(T2_METRICS)
    shared = set([f"whole_{f}" for f in ECHO_FEATURES] + [f"cdr_{f}" for f in ECHO_FEATURES]
                 + BASELINES + ["v5_1D_SEQ_COMPANION"])
    a = met[met["feature"].isin(shared)].copy()
    b = t2[t2["feature"].isin(shared) & t2["env"].isin([KEY_ENV, OLD_ENV])].copy()
    key = ["env", "feature", "endpoint", "metric"]
    mrg = a.merge(b, on=key, suffixes=("_new", "_t2"), how="outer", indicator=True)
    assert (mrg["_merge"] == "both").all(), mrg["_merge"].value_counts().to_dict()
    assert len(mrg) == 128, len(mrg)
    repro = {}
    for c in ["value", "ci_low", "ci_high", "permutation_p_two_sided", "permutation_p_greater", "fisher_or", "fisher_p"]:
        aa = pd.to_numeric(mrg[c + "_new"], errors="coerce").to_numpy(float)
        bb = pd.to_numeric(mrg[c + "_t2"], errors="coerce").to_numpy(float)
        ok = np.isfinite(aa) & np.isfinite(bb)
        if ok.any():
            repro[c] = float(np.max(np.abs(aa[ok] - bb[ok])))
        else:
            repro[c] = 0.0
    max_repro = max(repro.values())
    assert max_repro < 1e-12, repro
    assert (mrg["status_new"].astype(str) == mrg["status_t2"].astype(str)).all()
    # horizon / count columns
    n_checked = int(len(mrg))
    # explicitly compare headline numbers
    t2s = json.loads(T2_SUMMARY.read_text(encoding="utf-8"))
    hw = t2s["key_results_primary_env"]["whole_R_LSE_A_scaf"]
    hc = t2s["key_results_primary_env"]["cdr_R_LSE_A_scaf"]
    assert abs(float(hw["rapid_cl_gt_5.4"]["auroc"]) - float(nested[KEY_ENV]["whole_R_LSE_A_scaf"]["rapid_cl_gt_5.4"]["auroc"])) < 1e-12
    assert abs(float(hc["rapid_cl_gt_5.4"]["auroc"]) - float(nested[KEY_ENV]["cdr_R_LSE_A_scaf"]["rapid_cl_gt_5.4"]["auroc"])) < 1e-12
    log(f"metrics: {len(met)} rows, 27 features x 8 metrics; task2 reproduction n={n_checked}, max abs diff={max_repro:.2e}")

    # ---------------- comparisons / fig5 table ----------------
    n_ = nested[KEY_ENV]
    n_all = {**nested[KEY_ENV], **nested[OLD_ENV]}
    ordered = ([f"whole_{f}" for f in ["R_LSE_A_scaf", "R_anion_scaf", "R_hyd_em_scaf", "H_NO_A_scaf", "R_self_em_scaf"]]
               + [f"cdr_{f}" for f in ["R_LSE_A_scaf", "R_anion_scaf", "R_hyd_em_scaf", "H_NO_A_scaf", "R_self_em_scaf"]]
               + TAP_FEATURES + MPNN_FEATURES + BASELINES + ["v5_1D_SEQ_COMPANION"])
    family_map = {f: fam for _, f, _, fam in specs}
    fig5 = []
    for f in ordered:
        e = compact_ev(n_all[f])
        tq = e["top_quartile_rapid_cl"]
        rapid = e["rapid_cl_gt_5.4"]
        fig5.append({
            "feature": f, "family": family_map[f],
            "CL_spearman": e["CL_ml_day_kg"]["spearman"],
            "CL_ci95": e["CL_ml_day_kg"]["ci95"],
            "CL_perm_p_two_sided": e["CL_ml_day_kg"]["p_two_sided"],
            "t12_spearman": e["t12_h"]["spearman"],
            "t12_ci95": e["t12_h"]["ci95"],
            "t12_perm_p_two_sided": e["t12_h"]["p_two_sided"],
            "FcRn_spearman": e["fcrn_ng_ml"]["spearman"],
            "FcRn_ci95": e["fcrn_ng_ml"]["ci95"],
            "FcRn_perm_p_two_sided": e["fcrn_ng_ml"]["p_two_sided"],
            "rapid_AUROC": rapid["auroc"], "rapid_ci95": rapid["ci95"],
            "rapid_perm_p_two_sided": rapid["p_two_sided"],
            "rapid_fisher_or_median_split": rapid["fisher_or_median_split"],
            "rapid_fisher_p": rapid["fisher_p_two_sided"],
            "rapid_table": rapid["table"],
            "topQ_AUROC": tq["auroc"], "topQ_ci95": tq["ci95"],
            "topQ_perm_p_two_sided": tq["p_two_sided"],
            "topQ_n": tq["n"], "topQ_n_pos": tq["n_pos"],
            "topQ_fisher_or_vs_rest": tq["fisher_or_topq_vs_rest"],
            "topQ_fisher_p": tq["fisher_p_two_sided"],
        })

    def row_of(name):
        return next(r for r in fig5 if r["feature"] == name)

    comp = {
        "CL_spearman": {r["feature"]: r["CL_spearman"] for r in fig5},
        "t12_spearman": {r["feature"]: r["t12_spearman"] for r in fig5},
        "FcRn_spearman": {r["feature"]: r["FcRn_spearman"] for r in fig5},
        "rapid_AUROC": {r["feature"]: r["rapid_AUROC"] for r in fig5},
        "topQ_AUROC": {r["feature"]: r["topQ_AUROC"] for r in fig5},
        "rapid_fisher_or_median_split": {r["feature"]: r["rapid_fisher_or_median_split"] for r in fig5},
        "rapid_fisher_p": {r["feature"]: r["rapid_fisher_p"] for r in fig5},
        "CL_perm_p_two_sided": {r["feature"]: r["CL_perm_p_two_sided"] for r in fig5},
        "rapid_perm_p_two_sided": {r["feature"]: r["rapid_perm_p_two_sided"] for r in fig5},
    }

    old = n_all["v5_1D_SEQ_COMPANION"]
    old_1d = compact_ev(old)
    echo_w = row_of("whole_R_LSE_A_scaf")
    echo_c = row_of("cdr_R_LSE_A_scaf")
    # best non-ECHO rapid AUROC among TAP, MPNN, classical (excluding ECHO and old 1D context)
    cand = [r for r in fig5 if r["family"] in ("TAP_MODERN_BASELINE_3D", "MPNN_LL_BASELINE_3D", "CLASSICAL_BASELINE_3D")]
    best_base = max(cand, key=lambda r: r["rapid_AUROC"])
    tap_best = max([r for r in fig5 if r["family"] == "TAP_MODERN_BASELINE_3D"], key=lambda r: r["rapid_AUROC"])
    mpnn_best = max([r for r in fig5 if r["family"] == "MPNN_LL_BASELINE_3D"], key=lambda r: r["rapid_AUROC"])
    classical_best = max([r for r in fig5 if r["family"] == "CLASSICAL_BASELINE_3D"], key=lambda r: r["rapid_AUROC"])
    echo_rank = sorted([r["rapid_AUROC"] for r in fig5], reverse=True).index(echo_w["rapid_AUROC"]) + 1
    echo_new_rank = sorted([r["rapid_AUROC"] for r in cand + [echo_w, echo_c]],
                           reverse=True).index(echo_w["rapid_AUROC"]) + 1

    headline = {
        "primary_echo_whole_R_LSE_A_scaf": echo_w,
        "primary_echo_cdr_R_LSE_A_scaf": echo_c,
        "primary_echo_whole_R_anion_scaf": row_of("whole_R_anion_scaf"),
        "primary_echo_cdr_R_anion_scaf": row_of("cdr_R_anion_scaf"),
        "primary_echo_whole_R_hyd_em_scaf": row_of("whole_R_hyd_em_scaf"),
        "primary_echo_cdr_R_hyd_em_scaf": row_of("cdr_R_hyd_em_scaf"),
        "best_modern_or_classical_baseline_rapid_AUROC": best_base,
        "best_TAP_rapid_AUROC": tap_best,
        "best_MPNN_rapid_AUROC": mpnn_best,
        "best_classical_rapid_AUROC": classical_best,
        "old_v5_1d_companion_all43_rapid_AUROC": old["rapid_cl_gt_5.4"]["auroc"],
        "old_v5_1d_companion_all43_CL_spearman": old["CL_ml_day_kg"]["spearman"],
        "old_v5_1d_companion_all43_t12_spearman": old["t12_h"]["spearman"],
        "delta_rapid_AUROC_echo_whole_minus_1d": echo_w["rapid_AUROC"] - old["rapid_cl_gt_5.4"]["auroc"],
        "delta_rapid_AUROC_echo_cdr_minus_1d": echo_c["rapid_AUROC"] - old["rapid_cl_gt_5.4"]["auroc"],
        "delta_CL_spearman_echo_whole_minus_1d": echo_w["CL_spearman"] - old["CL_ml_day_kg"]["spearman"],
        "delta_CL_spearman_echo_cdr_minus_1d": echo_c["CL_spearman"] - old["CL_ml_day_kg"]["spearman"],
        "echo_whole_rank_among_27_features_by_rapid_AUROC": echo_rank,
        "echo_whole_rank_among_27_features_by_rapid_AUROC_note": "includes ECHO variants and v5 1D context; among 16 non-ECHO/1D baselines rank is 3 if 2 ECHO variants count above it",
        "echo_whole_rank_among_new_baselines_plus_echo_whole_cdr_by_rapid_AUROC": echo_new_rank,
        "n_features": len(fig5),
    }
    # rank among the 16 non-ECHO baselines (TAP 7 + MPNN 4 + classical 5): ECHO is
    # not one of them, so report the insertion rank (1 = would top the baseline table).
    base_vals = sorted([r["rapid_AUROC"] for r in cand], reverse=True)
    base_rank = 1 + sum(1 for v in base_vals if v > echo_w["rapid_AUROC"]) if base_vals else None
    headline["echo_whole_rank_among_16_baselines_by_rapid_AUROC"] = base_rank
    headline["echo_whole_rank_among_16_baselines_note"] = (
        "Insertion rank of ECHO whole R_LSE_A among the 16 non-ECHO baselines (higher AUROC better); "
        "ECHO is not itself one of the 16. Rank 4 of all 27 features because three ECHO companion "
        "variants (cdr_R_hyd_em, cdr_R_self_em, cdr_H_NO_A) are higher.")

    t2_model = t2s.get("model", {})
    t2_prov = t2s.get("provenance", {})
    t2_pk = t2s.get("pk_endpoints", {})
    t2_env = t2s.get("scoring_environment", {})

    def file_info(p: Path):
        return {"path": p.relative_to(ROOT).as_posix(), "sha256": sha256(p), "bytes": p.stat().st_size}

    summary = {
        "schema": "echo_v63_final.task3_tg32_3d_pk_baselines.v1",
        "generated_utc": utc_now(),
        "task": "Task 3 -- Tg32 (Jain 2024) 43 true-3D PK: ECHO v6.3 vs TAP, ProteinMPNN/SolubleMPNN, 5 classical baselines",
        "status": "COMPLETE",
        "status_meaning": "43/43 ABodyBuilder2 predicted PDBs scored (same models as task2) with ECHO v6.3, TAP, vanilla/Soluble MPNN native-sequence LL and 5 classical descriptors; all 5,000-bootstrap/permutation evaluations complete.",
        "n_expected": 43, "n_pdbs_predicted": 43, "n_qc_pass": 43, "n_scored": 43,
        "methodology_label": "predicted_3d_ABodyBuilder2_model_1_unrefined_TRUE3D",
        "methodology_class": "true_3d_predicted_structures_zero_shot",
        "true_3d": True, "is_predicted_3d_new": True, "no_1d_substitution": True,
        "model": t2_model,
        "versions": {"echo_core_sha256": CORE_EXPECTED_SHA, "task3_script": "scripts/echo_v63_final/task3_tg32_pk_metrics.py",
                     "baseline_score_script": "scripts/echo_v63_final/task3_tg32_baseline_scores.py"},
        "provenance": {
            "task2_scores": file_info(T2_SCORES), "task2_metrics": file_info(T2_METRICS), "task2_summary": file_info(T2_SUMMARY),
            "task3_scores": file_info(SCORES),
            "tap_helper": file_info(SCRIPTS / "echo_v63_final" / "task1_tap.py"),
            "tap_thresholds": file_info(FINAL / "task1_tap_thresholds.json"),
            "mpnn_helper": file_info(SCRIPTS / "echo_v63_final" / "task1_mpnn.py"),
            "mpnn_weights_vanilla": file_info(ROOT / "echo_v50_exp" / "external" / "ProteinMPNN" / "vanilla_model_weights" / "v_48_020.pt"),
            "mpnn_weights_soluble": file_info(ROOT / "echo_v50_exp" / "external" / "ProteinMPNN" / "soluble_model_weights" / "v_48_020.80.pt") if (ROOT / "echo_v50_exp" / "external" / "ProteinMPNN" / "soluble_model_weights" / "v_48_020.80.pt").exists() else file_info(ROOT / "echo_v50_exp" / "external" / "ProteinMPNN" / "soluble_model_weights" / "v_48_020.pt"),
            "core": file_info(CORE),
            "pdb_dir": (ROOT / "data_cache" / "echo_v63_blind" / "tg32_abb2_pdbs").relative_to(ROOT).as_posix(),
            "n_pdbs": 43,
            "pdb_paths_source": "task2_tg32_3d_scores.csv :: pdb_path (tg32_01..43.pdb)",
            "baseline_score_script": "scripts/echo_v63_final/task3_tg32_baseline_scores.py",
            "core_sha256_start": core_start,
        },
        "pk_endpoints": t2_pk,
        "scoring_environment": t2_env,
        "modern_baselines": {
            "TAP": {
                "source": "scripts/echo_v63_final/task1_tap.py (Task1; same implementation/thresholds as task1 modern baselines)",
                "descriptors": ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP"],
                "derived": ["TAP_n_flags (0..5)", "TAP_risk_z = z_Jain(PSH)+z_Jain(PPC)-z_Jain(SFvCSP)"],
                "thresholds": "results/echo_v63_final/task1_tap_thresholds.json :: Jain137 (n=137) p5/p95 frozen; label-free",
                "caveat": "TAP-style structural implementation: exposure via frozen echo63_core exposure_v63 s_surf>=0.30 (no ASArel available), CDR via echo5_cdr + L3-motif fallback; CDR vicinity expanded +-2 and <=4.5 A heavy-atom neighbours; PSH pairs <=7.5 A CA-CA; SFvCSP over exposed side-chain charges at pH7.4 HH. Not the official oxpig/TAP software; descriptor semantics follow Raybould et al. 2019 PNAS.",
                "n_flags_distribution": {str(k): int(v) for k, v in s["TAP_n_flags"].value_counts().sort_index().items()},
            },
            "MPNN": {
                "source": "scripts/echo_v63_final/task1_mpnn.py (Task1); weights echo_v50_exp/external/ProteinMPNN/{vanilla,soluble}_model_weights/v_48_020.pt; protocol matches scripts/echo_v63/phase3_mpnn_audit_v63.py",
                "features": ["MPNN_LL_mean", "MPNN_LL_cdr_mean", "SolMPNN_LL_mean", "SolMPNN_LL_cdr_mean"],
                "protocol": "one forward per model per PDB on the predicted backbone; native PDB sequence; decoder noise seed 101; mean over all residues or CDR+/-1 residues of log p(native AA | backbone, native seq); higher LL = more native-like. Risk direction = -LL; raw LL reported so sign is explicit in Spearman.",
                "n_seq_exact": int(s["seq_ok"].sum()) if "seq_ok" in s.columns else None,
            },
            "classical": {"features": BASELINES, "note": "same 5 columns computed on the same 43 predicted PDBs as task2; reproduced exactly."},
        },
        "old_v5_1d_companion_context_all43": old_1d,
        "old_v5_1d_context_note": "Archived v5 1D_SEQ_COMPANION (all 43; not a 3D-matched feature) reported strictly as context; identical to task2.",
        "key_results_primary_env": {KEY_ENV: {f: compact_ev(n_[f]) for f in ordered if f in n_}},
        "comparisons_primary_env": comp,
        "fig5_table": fig5,
        "headline": headline,
        "verification_against_task2": {
            "n_rows_compared": n_checked,
            "shared_features": sorted(shared),
            "max_abs_diff_by_column": repro,
            "max_abs_diff_overall": max_repro,
            "status": "PASS_identical_to_task2_1e-12",
            "note": "ECHO v6.3 (10 features), 5 classical and v5 1D context rows reproduce completion/task2_tg32_3d_metrics.csv exactly (max abs diff <= 1e-12) using identical 5,000-bootstrap/permutation seeds and resampling.",
        },
        "evaluation": {
            "bootstrap": "5000 paired case-bootstrap (resample 43 antibodies with replacement)",
            "permutation": "5000 label permutations, two-sided",
            "spearman": "Spearman(score, CL ml/day/kg; CL ml/h/kg; t1/2 h; FcRn ng/mL)",
            "rapid_binary": "CL > 5.4 mL/day/kg (0.225 mL/h/kg); 26/43 positive",
            "auroc": "Mann-Whitney AUROC; bootstrap CI and permutation p",
            "fisher_or": "pre-specified median score split (score > median) and top-quartile-vs-rest; two-sided Fisher exact",
            "top_quartile": "AUROC of rapid clearance within top quartile of score (score >= 75th percentile); n=11; bootstrap+permutation",
            "top_quartile_tie_note": ("Top-quartile selection is score >= 75th percentile (task2 rule). TAP_PPC, TAP_PNC "
                                      "and TAP_n_flags are zero-inflated: 75th percentile = 0.0, so the selected top quartile "
                                      "contains all 43 antibodies (n=43, n_pos=26), their top_quartile_auroc equals the full-cohort "
                                      "AUROC, and fisher_or_top_quartile_vs_rest is NOT_ESTIMABLE (rest group empty; 3 "
                                      "NOT_ESTIMABLE rows in metrics CSV). All other 24 features have topQ n=11."),
            "seed": SEED, "B_boot": B_BOOT, "B_perm": B_PERM,
        },
        "top_quartile_tie_audit": {
            "features": ["TAP_PPC", "TAP_PNC", "TAP_n_flags"],
            "quartile_cut": 0.0, "n": 43, "n_pos": 26,
            "note": "75th percentile tie -> top quartile = all 43; topQ AUROC == full AUROC; topQ-vs-rest Fisher OR undefined",
        },
        "limitations": [
            "Structures are single ABodyBuilder2 model_1 predictions (unrefined), not experimental; same limitation as task2.",
            "TAP is a structural re-implementation using frozen core exposure/charges (no ASArel, no salt-bridge neutralisation, no terminal charges); not official oxpig/TAP output. Thresholds are Jain137 p5/p95 calibrated (label-free).",
            "ProteinMPNN/SolubleMPNN LL use one deterministic forward (noise seed 101) of the native sequence on the predicted backbone; mean LL and CDR+/-1 mean LL. Higher LL = more native-like; raw values reported (no sign flipping).",
            "Top-quartile n=11 (9 rapid for ECHO whole) gives wide CIs and low power; all CIs/permutation p are provided.",
            "v5 1D companion is all-43 sequence context, not a 3D-matched baseline; never mixed into the 3D feature comparisons.",
            "TAP_PPC/TAP_PNC/TAP_n_flags are zero-inflated and their 75th percentile is 0.0, so the pre-specified "
            "top-quartile rule (score >= p75) selects all 43 rows; their top-quartile AUROC therefore equals the "
            "full-cohort AUROC and Fisher OR top-quartile-vs-rest is NOT_ESTIMABLE. See top_quartile_tie_audit.",
        ],
        "metrics_csv": OUT_METRICS.relative_to(ROOT).as_posix(),
        "scores_csv": SCORES.relative_to(ROOT).as_posix(),
        "timing_utc": {"start": utc_now(), "end": None},
        "elapsed_seconds": None,
        "core_sha256_start": core_start,
        "core_sha256_end": None,
    }

    core_end = sha256(CORE)
    assert core_end == CORE_EXPECTED_SHA, f"CORE SHA mismatch end: {core_end}"
    summary["core_sha256_end"] = core_end
    summary["timing_utc"]["end"] = utc_now()
    summary["elapsed_seconds"] = round(time.time() - t_start, 2)
    # JSON-safe
    summary = _clean(summary)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ---------------- progress log + console headline ----------------
    print("HEADLINE rapid AUROC / CL rho / t12 rho / FcRn rho:")
    for r in fig5:
        if r["feature"].startswith(("whole_R_", "cdr_R_LSE", "TAP_", "MPNN_", "SolMPNN_", "net_charge", "pI", "GRAVY", "SAP5", "SAP10", "v5_")):
            print(f"  {r['feature']:26s} AUROC={r['rapid_AUROC']:.4f} CL={r['CL_spearman']:+.4f} "
                  f"t12={r['t12_spearman']:+.4f} FcRn={r['FcRn_spearman']:+.4f} "
                  f"topQ={r['topQ_AUROC'] if r['topQ_AUROC'] is not None else float('nan'):.4f}")
    print(f"best non-ECHO baseline: {best_base['feature']} AUROC={best_base['rapid_AUROC']:.4f}; "
          f"old 1D={old['rapid_cl_gt_5.4']['auroc']:.4f}; ECHO whole={echo_w['rapid_AUROC']:.4f}, cdr={echo_c['rapid_AUROC']:.4f}")
    log("SUMMARY: " + json.dumps({
        "n": 43, "status": "COMPLETE",
        "echo_whole_rapid_AUROC": echo_w["rapid_AUROC"], "echo_cdr_rapid_AUROC": echo_c["rapid_AUROC"],
        "echo_whole_CL": echo_w["CL_spearman"], "echo_cdr_CL": echo_c["CL_spearman"],
        "best_baseline": [best_base["feature"], best_base["rapid_AUROC"]],
        "old_1d_rapid_AUROC": old["rapid_cl_gt_5.4"]["auroc"],
        "max_diff_vs_task2": max_repro,
        "core_sha_ok": True,
    }))
    print(f"wrote {OUT_METRICS} ({len(met)} rows), {OUT_SUMMARY}; task2 reproduction max diff={max_repro:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
