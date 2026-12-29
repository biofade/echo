#!/usr/bin/env python3
"""ECHO v6.3 FINAL GPU Task G3-A: ABodyBuilder2 ensemble aggregation & endpoint metrics.

Reads  results/echo_v63_gpu_final/task_g3_per_model_scores.csv  (one row per
cohort x antibody x model, frozen ECHO v6.3 PBS_74/HH/capC/POOL_FREE_JAIN_REF
scores), forms per-antibody ensemble frames (mean primary; median/lse/max/min
sensitivity) and compares single-frame model_1 against the ensemble mean with
5000 paired bootstrap resamples for every endpoint.

Endpoints
  Tg32 n=43 : CL (cl_ml_day_kg), t1/2 (t12_h), rapid CL>5.4 (26/43),
              CL>7.68 (16/43), extreme top-quartile CL >=10.8 (11/43)
  GDPa3 n=80: HIC (n=79), PR_Ova, PR_CHO, SMAC, multi_flag (26/80)

Outputs
  task_g3_ensemble_results.csv   per antibody x frame (models + ensemble mean/median)
  task_g3_ensemble_summary.json  all metrics, bootstrap CIs/deltas/p, disagreement,
                                 per-frame table, aggregator sensitivity, sanity checks
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import hypergeom, mannwhitneyu, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "echo_v63_gpu_final"
PKG = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63"
TG32_CSV = PKG / "05_CROSS_SCAFFOLD_VHH_AND_3D_PK" / "task3_tg32_3d_scores.csv"
GDPA3_CSV = PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "phase1_gdpa3_scores.csv"
SCORES_CSV = OUT / "task_g3_per_model_scores.csv"
PRED_LOG = OUT / "task_g3_predict_log.json"
PRED_MAN = OUT / "task_g3_predict_manifest.json"
OUT_CSV = OUT / "task_g3_ensemble_results.csv"
OUT_JSON = OUT / "task_g3_ensemble_summary.json"

AXES = ["R_LSE_A", "R_anion", "R_hyd_em", "R_self_em"]
DOMAINS = ["whole", "cdr"]
SEED = 20261229
N_BOOT = 5000

TG32_ENDPOINTS = [
    {"key": "CL_ml_day_kg", "col": "cl_ml_day_kg", "kind": "cont",
     "label": "clearance CL (mL/day/kg; higher = worse risk)"},
    {"key": "t12_h", "col": "t12_h", "kind": "cont",
     "label": "terminal half-life t1/2 (h; higher = better, expected rho < 0)"},
    {"key": "rapid_CL_gt_5.4", "col": "rapid_cl_gt_5.4", "kind": "bin",
     "label": "rapid CL > 5.4 mL/day/kg (26/43 positive; higher = worse)"},
    {"key": "CL_gt_7.68", "col": "cl_gt_7.68", "kind": "bin",
     "label": "CL > 7.68 mL/day/kg (16/43 positive; higher = worse)"},
    {"key": "top_quartile_CL", "col": "top_quartile_CL", "kind": "bin",
     "label": "extreme top-quartile CL >= 10.8 mL/day/kg (11/43 positive; higher = worse)",
     "capture": True},
]
GDPA3_ENDPOINTS = [
    {"key": "HIC", "col": "HIC", "kind": "cont",
     "label": "HIC hydrophobic-interaction score (higher = worse; n=79 non-missing)"},
    {"key": "PR_Ova", "col": "PR_Ova", "kind": "cont",
     "label": "PR_Ova polyreactivity (higher = worse)"},
    {"key": "PR_CHO", "col": "PR_CHO", "kind": "cont",
     "label": "PR_CHO polyreactivity (higher = worse; companion)"},
    {"key": "SMAC", "col": "SMAC", "kind": "cont",
     "label": "SMAC self-interaction (higher = worse; companion)"},
    {"key": "multi_flag", "col": "multi_flag", "kind": "bin",
     "label": "multi-flag developability (26/80 positive; higher = worse)"},
]


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(m):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] g3-ens | {m}", flush=True)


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


# ------------------------------------------------------------------ stats ---
def pearson(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    xm = x - x.mean(); ym = y - y.mean()
    den = math.sqrt(float((xm * xm).sum()) * float((ym * ym).sum()))
    if den == 0:
        return float("nan")
    return float((xm * ym).sum() / den)


def _rank(x):
    """Fast average-rank (ties share the mean rank), ~20x faster than scipy.rankdata."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return np.empty(0, float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(n, float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    return pearson(_rank(x), _rank(y))


def auroc(y, s):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rank(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_pair(y, a, b, kind, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap over antibodies: stat(a), stat(b), delta=b-a."""
    y = np.asarray(y, float); a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y, a, b = y[ok], a[ok], b[ok]
    n = int(len(y))
    stat = (lambda yy, ss: spearman(ss, yy)) if kind == "cont" else auroc
    sa = stat(y, a); sb = stat(y, b)
    out = {
        "n": n, "n_pos": int((y == 1).sum()) if kind == "bin" else None,
        "statistic": "spearman_rho" if kind == "cont" else "auroc",
        "model_1": float(sa), "ensemble_mean": float(sb),
        "delta_ensemble_minus_model_1": float(sb - sa),
    }
    if kind == "cont":
        out["model_1_p_asym"] = float(spearmanr(a, y).pvalue)
        out["ensemble_mean_p_asym"] = float(spearmanr(b, y).pvalue)
    if n_boot <= 0:
        out["bootstrap"] = "not_run (observed only; bootstrap reserved for R_LSE_A)"
        return out
    rng = np.random.default_rng(seed)
    ba, bb, bd = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if kind == "cont":
            if yy.min() == yy.max():
                continue
        else:
            if yy.min() == yy.max():
                continue
        aa = a[idx]; bb_ = b[idx]
        if aa.min() == aa.max() or bb_.min() == bb_.max():
            continue
        va = stat(yy, aa); vb = stat(yy, bb_)
        if np.isfinite(va) and np.isfinite(vb):
            ba.append(va); bb.append(vb); bd.append(va - vb)
    ba = np.asarray(ba); bb = np.asarray(bb); bd = np.asarray(bd)
    out.update({
        "model_1_ci95": [float(np.quantile(ba, 0.025)), float(np.quantile(ba, 0.975))],
        "ensemble_mean_ci95": [float(np.quantile(bb, 0.025)), float(np.quantile(bb, 0.975))],
        "delta_ci95": [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        "p_two_sided_bootstrap": float(min(1.0, 2.0 * min((bd <= 0).mean(), (bd >= 0).mean()))),
        "p_model_1_vs_0_bootstrap": float(min(1.0, 2.0 * min((ba <= 0).mean(), (ba >= 0).mean()))),
        "p_ensemble_vs_0_bootstrap": float(min(1.0, 2.0 * min((bb <= 0).mean(), (bb >= 0).mean()))),
        "n_boot_valid": int(len(bd)), "n_boot_requested": int(n_boot), "seed": int(seed),
    })
    return out


def topq_capture(score, y):
    """Top-k ECHO (k = number of top-quartile CL antibodies) capture statistics."""
    score = np.asarray(score, float); y = np.asarray(y, float)
    ok = np.isfinite(score) & np.isfinite(y)
    score, y = score[ok], y[ok]
    n = int(len(y)); k = int((y == 1).sum())
    order = np.argsort(-score, kind="mergesort")
    top = order[:k]
    hit = int(y[top].sum())
    rest = order[k:]
    try:
        mw = mannwhitneyu(score[y == 1], score[y == 0], alternative="greater").pvalue
    except Exception:  # noqa: BLE001
        mw = None
    return {
        "n": n, "k": k, "hits_in_top_k": hit,
        "precision_at_k": float(hit / k) if k else None,
        "recall_at_k": float(hit / k) if k else None,
        "lift": float((hit / k) / (k / n)) if k else None,
        "hypergeom_p": float(hypergeom.sf(hit - 1, n, k, k)),
        "mean_label_in_top_k": float(y[top].mean()) if k else None,
        "mean_label_rest": float(y[rest].mean()) if len(rest) else None,
        "mannwhitney_p": float(mw) if mw is not None else None,
    }


# ------------------------------------------------------------------ build ---
def build_cohort(cohort, sc, models):
    sub = sc[sc.cohort == cohort].copy()
    if cohort == "tg32":
        lab = pd.read_csv(TG32_CSV)
        lab = lab.rename(columns={"row_id": "id"})
        lab["cl_gt_7.68"] = (lab["cl_ml_day_kg"] > 7.68).astype(int)
        q75 = float(lab["cl_ml_day_kg"].quantile(0.75))
        lab["top_quartile_CL"] = (lab["cl_ml_day_kg"] >= q75).astype(int)
        lab["CL_q75"] = q75
        lab = lab[["id", "cl_ml_day_kg", "cl_ml_h_kg", "t12_h", "fcrn_ng_ml",
                   "rapid_cl_gt_5.4", "cl_gt_7.68", "top_quartile_CL", "CL_q75"]]
        endpoints = TG32_ENDPOINTS
    else:
        lab = pd.read_csv(GDPA3_CSV)
        lab = lab.rename(columns={"antibody_name": "id"})
        lab = lab[["id", "HIC", "PR_Ova", "PR_CHO", "SMAC", "multi_flag", "n_flags"]]
        endpoints = GDPA3_ENDPOINTS
    lab = lab.reset_index(drop=True)
    ids = list(lab["id"])
    w = lab.set_index("id").copy()
    # model coverage
    piv = {}
    for dom in DOMAINS:
        for ax in AXES:
            pv = sub.pivot_table(index="id", columns="model",
                                 values=f"{dom}_{ax}_scaf", aggfunc="first")
            pv = pv.reindex(index=ids, columns=models)
            piv[(dom, ax)] = pv
            for m in models:
                w[f"m{m}__{dom}__{ax}"] = pv[m].astype(float).to_numpy()
            with np.errstate(invalid="ignore"):
                arr = pv.to_numpy(dtype=float)
                mask = ~np.isnan(arr)
                n_ok = mask.sum(axis=1)
                w[f"ens__{dom}__{ax}"] = np.nanmean(arr, axis=1)
                w[f"med__{dom}__{ax}"] = np.nanmedian(arr, axis=1)
                w[f"lse__{dom}__{ax}"] = (logsumexp(np.where(mask, arr, -np.inf), axis=1)
                                          - np.log(np.maximum(1, n_ok)))
                w[f"max__{dom}__{ax}"] = np.nanmax(arr, axis=1)
                w[f"min__{dom}__{ax}"] = np.nanmin(arr, axis=1)
                if len(models) > 1:
                    w[f"sd__{dom}__{ax}"] = np.nanstd(arr, axis=1, ddof=1)
                else:
                    w[f"sd__{dom}__{ax}"] = np.nan
    return w, endpoints, sub


def resolve_axis(col):
    """'whole__R_LSE_A' -> frame column for a frame spec."""
    return col


def get_frame_vec(w, frame, dom, ax):
    if frame.startswith("m") and frame[1:].isdigit():
        k = frame[1:]
        return w[f"m{k}__{dom}__{ax}"].to_numpy(dtype=float)
    return w[f"{frame}__{dom}__{ax}"].to_numpy(dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(SCORES_CSV))
    ap.add_argument("--out-csv", default=str(OUT_CSV))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--boot-seed", type=int, default=SEED)
    args = ap.parse_args()

    t0 = time.time()
    sc = pd.read_csv(args.scores)
    sc = sc[sc["status"] == "ok"].copy()
    models = sorted(int(x) for x in sc["model"].unique())
    cohorts = [c for c in ("tg32", "gdpa3") if c in set(sc["cohort"])]
    log(f"loaded {len(sc)} score rows; models={models}; cohorts={cohorts}")
    assert len(models) >= 1

    wide = {}
    ep_by_cohort = {}
    for c in cohorts:
        w, eps, sub = build_cohort(c, sc, models)
        wide[c] = w
        ep_by_cohort[c] = eps
        log(f"{c}: n_antibodies={len(w)} n_models={models} "
            f"complete_all_models={int(w[[f'm{m}__whole__R_LSE_A' for m in models]].notna().all(axis=1).sum())}")

    # ---------------------------------------------------------------- frames
    frames = [f"m{m}" for m in models] + ["ens", "med"]
    frame_labels = {f"m{m}": f"model_{m}" for m in models}
    frame_labels.update({"ens": "ensemble_mean", "med": "ensemble_median"})

    # ------------------------------------------------- results csv (long)
    out_rows = []
    for c in cohorts:
        w = wide[c]
        n = len(w)
        sdw = w["sd__whole__R_LSE_A"].to_numpy(float) if "sd__whole__R_LSE_A" in w else np.full(n, np.nan)
        sdc = w["sd__cdr__R_LSE_A"].to_numpy(float) if "sd__cdr__R_LSE_A" in w else np.full(n, np.nan)
        for i, (aid, row) in enumerate(w.iterrows()):
            for fr in frames:
                rec = {"cohort": c, "id": aid, "frame": frame_labels[fr],
                       "model": (int(fr[1:]) if fr.startswith("m") and fr[1:].isdigit() else None),
                       "is_ensemble": bool(fr in ("ens", "med"))}
                for dom in DOMAINS:
                    for ax in AXES:
                        rec[f"{dom}_{ax}"] = float(row[f"{fr}__{dom}__{ax}"])
                rec["whole_R_LSE_A_sd_across_frames"] = float(sdw[i])
                rec["cdr_R_LSE_A_sd_across_frames"] = float(sdc[i])
                rec["n_frames"] = int(len(models))
                if c == "tg32":
                    rec.update({
                        "label_CL_ml_day_kg": float(row["cl_ml_day_kg"]),
                        "label_t12_h": float(row["t12_h"]),
                        "label_rapid_cl_gt_5.4": float(row["rapid_cl_gt_5.4"]),
                        "label_cl_gt_7.68": float(row["cl_gt_7.68"]),
                        "label_top_quartile_CL": float(row["top_quartile_CL"]),
                    })
                else:
                    rec.update({
                        "label_HIC": (float(row["HIC"]) if pd.notna(row["HIC"]) else np.nan),
                        "label_PR_Ova": float(row["PR_Ova"]),
                        "label_PR_CHO": float(row["PR_CHO"]),
                        "label_SMAC": float(row["SMAC"]),
                        "label_multi_flag": float(row["multi_flag"]),
                        "label_n_flags": float(row["n_flags"]),
                    })
                out_rows.append(rec)
    rdf = pd.DataFrame(out_rows)
    rdf.to_csv(args.out_csv, index=False)
    log(f"wrote {args.out_csv} rows={len(rdf)} cols={len(rdf.columns)}")

    # -------------------------------------------------- ensemble disagreement
    disagree = {}
    inter_spearman = {}
    for c in cohorts:
        w = wide[c]
        dd = {}
        for dom in DOMAINS:
            for ax in AXES:
                sd = w[f"sd__{dom}__{ax}"].dropna().to_numpy(float)
                dd[f"{dom}_{ax}"] = {
                    "n": int(len(sd)),
                    "mean_within_antibody_sd": float(sd.mean()) if len(sd) else None,
                    "median": float(np.median(sd)) if len(sd) else None,
                    "q25": float(np.quantile(sd, 0.25)) if len(sd) else None,
                    "q75": float(np.quantile(sd, 0.75)) if len(sd) else None,
                    "max": float(sd.max()) if len(sd) else None,
                }
        disagree[c] = dd
        if len(models) > 1:
            isp = {}
            for dom in DOMAINS:
                for ax in AXES:
                    mat = np.column_stack([w[f"m{m}__{dom}__{ax}"].to_numpy(float) for m in models])
                    vals = []
                    for i in range(len(models)):
                        for j in range(i + 1, len(models)):
                            ok = np.isfinite(mat[:, i]) & np.isfinite(mat[:, j])
                            vals.append(spearman(mat[ok, i], mat[ok, j]))
                    isp[f"{dom}_{ax}"] = {
                        "mean_pairwise_spearman": float(np.nanmean(vals)),
                        "min_pairwise_spearman": float(np.nanmin(vals)),
                        "max_pairwise_spearman": float(np.nanmax(vals)),
                        "pairs": {f"model_{models[i]}_vs_model_{models[j]}": float(vals[k])
                                  for k, (i, j) in enumerate([(i, j) for i in range(len(models))
                                                               for j in range(i + 1, len(models))])},
                    }
            inter_spearman[c] = isp

    # ----------------------------------------------------------- comparisons
    comparisons = {}
    per_frame = {}
    agg_sens = {}
    topq = {}
    for c in cohorts:
        w = wide[c]
        eps = ep_by_cohort[c]
        comparisons[c] = {}
        per_frame[c] = {}
        agg_sens[c] = {}
        topq[c] = {}
        for ep in eps:
            y = w[ep["col"]].to_numpy(float)
            comparisons[c][ep["key"]] = {"label": ep["label"], "kind": ep["kind"], "by_domain": {}}
            per_frame[c][ep["key"]] = {}
            agg_sens[c][ep["key"]] = {}
            for dom in DOMAINS:
                comparisons[c][ep["key"]]["by_domain"][dom] = {}
                per_frame[c][ep["key"]][dom] = {}
                agg_sens[c][ep["key"]][dom] = {}
                for ax in AXES:
                    a = get_frame_vec(w, "m1", dom, ax)
                    b = get_frame_vec(w, "ens", dom, ax)
                    seed_k = SEED + int(zlib.crc32(f"{c}|{ep['key']}|{dom}|{ax}".encode())) % 100000
                    # full 5000-resample paired bootstrap for the primary R_LSE_A
                    # aggregate; components get observed values + delta only.
                    nb = args.n_boot if ax == "R_LSE_A" else 0
                    cmp = boot_pair(y, a, b, ep["kind"], n_boot=nb, seed=seed_k)
                    cmp["frame_1"] = "model_1"
                    cmp["frame_2"] = "ensemble_mean"
                    comparisons[c][ep["key"]]["by_domain"][dom][ax] = cmp
                # per-frame observed statistics
                for fr in frames:
                    v = get_frame_vec(w, fr, dom, "R_LSE_A")
                    if ep["kind"] == "cont":
                        stat = spearman(v, y)
                    else:
                        stat = auroc(y, v)
                    per_frame[c][ep["key"]][dom][frame_labels[fr]] = float(stat) if np.isfinite(stat) else None
                # aggregator sensitivity on R_LSE_A
                for ag in ("ens", "med", "lse", "max", "min"):
                    v = get_frame_vec(w, ag, dom, "R_LSE_A")
                    stat = spearman(v, y) if ep["kind"] == "cont" else auroc(y, v)
                    agg_sens[c][ep["key"]][dom][{"ens": "mean", "med": "median", "lse": "logsumexp",
                                                  "max": "max", "min": "min"}[ag]] = (
                        float(stat) if np.isfinite(stat) else None)
                # extreme top-quartile capture
                if ep.get("capture"):
                    td = topq[c].setdefault(dom, {})
                    td["ensemble_mean"] = topq_capture(get_frame_vec(w, "ens", dom, "R_LSE_A"), y)
                    td["model_1"] = topq_capture(get_frame_vec(w, "m1", dom, "R_LSE_A"), y)
                    for m in models:
                        td[f"model_{m}"] = topq_capture(get_frame_vec(w, f"m{m}", dom, "R_LSE_A"), y)

    # ----------------------------------------------------------- sanity checks
    sanity = {}
    try:
        tg = pd.read_csv(TG32_CSV).rename(columns={"row_id": "id"}).set_index("id")
        w = wide["tg32"]
        chk = {}
        for dom in DOMAINS:
            for ax in AXES:
                pub = tg.loc[w.index, f"PBS_74_298.15K_HH__{dom}__{ax}_scaf"].to_numpy(float)
                ours = w[f"m1__{dom}__{ax}"].to_numpy(float)
                ok = np.isfinite(pub) & np.isfinite(ours)
                chk[f"{dom}_{ax}"] = {
                    "n": int(ok.sum()),
                    "spearman_vs_published_PBS74_model1": float(spearman(pub[ok], ours[ok])),
                    "max_abs_delta": float(np.max(np.abs(pub[ok] - ours[ok]))),
                    "mean_delta": float(np.mean(ours[ok] - pub[ok])),
                }
        sanity["tg32_model_1_vs_published_task3_PBS74"] = chk
    except Exception as e:  # noqa: BLE001
        sanity["tg32_error"] = f"{type(e).__name__}: {e}"
    try:
        pv = pd.read_csv(ROOT / "results" / "echo_v63_nc_boost" / "task5_abb2_gdpa3_validation.csv")
        w = wide["gdpa3"]
        chk = {}
        for dom in DOMAINS:
            x = pv[["antibody_name", f"abb2_R_LSE_A_{dom}_scaf"]].dropna().set_index("antibody_name")
            common = [i for i in w.index if i in x.index]
            ours = w.loc[common, f"m1__{dom}__R_LSE_A"].to_numpy(float)
            prev = x.loc[common, f"abb2_R_LSE_A_{dom}_scaf"].to_numpy(float)
            chk[f"{dom}_R_LSE_A"] = {"n": len(common),
                                     "spearman_vs_prior_CPU_model1_30subset": float(spearman(prev, ours)),
                                     "max_abs_delta": float(np.max(np.abs(ours - prev)))}
        sanity["gdpa3_model_1_vs_prior_task5_CPU_model1_30subset"] = chk
        # ours vs published ABB3 z-scores
        g3 = pd.read_csv(GDPA3_CSV).set_index("antibody_name")
        chk2 = {}
        for dom in DOMAINS:
            pub = g3.loc[w.index, f"PBS_HH_{dom}_R_LSE_A_jain"].to_numpy(float)
            ours = w[f"m1__{dom}__R_LSE_A"].to_numpy(float)
            chk2[f"{dom}_R_LSE_A"] = {"spearman_vs_published_ABB3": float(spearman(pub, ours))}
        sanity["gdpa3_model_1_vs_published_ABB3_jain"] = chk2
    except Exception as e:  # noqa: BLE001
        sanity["gdpa3_error"] = f"{type(e).__name__}: {e}"

    # ------------------------------------------------------------ manifest/weights
    weights = {}
    if PRED_MAN.exists():
        try:
            man = json.loads(PRED_MAN.read_text(encoding="utf-8"))
            weights = {"weights": man.get("weights"), "runs": man.get("runs")}
        except Exception:  # noqa: BLE001
            pass

    # ---------------------------------------------------------------- headline
    headline = {}
    try:
        for c in cohorts:
            headline[c] = {}
            for ep in ep_by_cohort[c]:
                if c == "tg32" or ep["key"] in ("HIC", "PR_Ova", "multi_flag"):
                    cmp = comparisons[c][ep["key"]]["by_domain"]["whole"]["R_LSE_A"]
                    headline[c][ep["key"]] = {
                        "whole_R_LSE_A_model_1": round(cmp["model_1"], 4),
                        "whole_R_LSE_A_ensemble_mean": round(cmp["ensemble_mean"], 4),
                        "delta": round(cmp["delta_ensemble_minus_model_1"], 4),
                        "delta_ci95": [round(x, 4) for x in cmp["delta_ci95"]],
                        "p_two_sided": round(cmp["p_two_sided_bootstrap"], 4),
                        "cdr_R_LSE_A_model_1": round(comparisons[c][ep["key"]]["by_domain"]["cdr"]["R_LSE_A"]["model_1"], 4),
                        "cdr_R_LSE_A_ensemble_mean": round(comparisons[c][ep["key"]]["by_domain"]["cdr"]["R_LSE_A"]["ensemble_mean"], 4),
                        "cdr_delta": round(comparisons[c][ep["key"]]["by_domain"]["cdr"]["R_LSE_A"]["delta_ensemble_minus_model_1"], 4),
                        "cdr_p_two_sided": round(comparisons[c][ep["key"]]["by_domain"]["cdr"]["R_LSE_A"]["p_two_sided_bootstrap"], 4),
                    }
    except Exception as e:  # noqa: BLE001
        headline["error"] = f"{type(e).__name__}: {e}"

    summary = {
        "task": "ECHO v6.3 FINAL GPU Task G3-A: ABodyBuilder2 4-model structural ensemble vs single-frame model_1",
        "generated_utc": utc_now(),
        "inputs": {"scores_csv": str(args.scores), "n_score_rows": int(len(sc)),
                   "models": models, "cohorts": cohorts,
                   "n_tg32": int(len(wide.get("tg32", []))),
                   "n_gdpa3": int(len(wide.get("gdpa3", [])))},
        "method": {
            "scoring": "frozen echo63_core v6.3; PBS_74 / HH / cap_c_term=True; POOL_FREE_JAIN_REF "
                       "per-domain scaffold medians (whole, cdr); CDR mask expand=1",
            "metrics": "R_LSE_A = logsumexp(Set A=[R_anion,R_hyd_em,R_self_em]) - log(3); "
                       "components R_anion, R_hyd_em, R_self_em; whole and CDR domains",
            "ensemble": "per-antibody arithmetic mean over available model frames (primary); "
                        "median / logsumexp / max / min reported as aggregator sensitivity",
            "bootstrap": f"paired nonparametric bootstrap over antibodies, {args.n_boot} resamples, "
                         f"seed base {args.boot_seed}; delta = ensemble_mean - model_1; "
                         "two-sided p = min(1, 2*min(P(delta<=0), P(delta>=0)))",
            "direction": "ECHO higher = worse risk; CL/HIC/PR_Ova/SMAC/multi-flag expected rho>0; t1/2 expected rho<0",
        },
        "weights_and_runs": weights,
        "ensemble_disagreement": disagree,
        "inter_model_spearman": inter_spearman,
        "comparisons_model_1_vs_ensemble_mean": comparisons,
        "per_frame_metrics_R_LSE_A": per_frame,
        "aggregator_sensitivity_R_LSE_A": agg_sens,
        "extreme_top_quartile_CL_capture": topq,
        "sanity_checks": sanity,
        "headline": headline,
        "files": {"ensemble_results_csv": str(OUT_CSV), "summary_json": str(OUT_JSON)},
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out_json).write_text(json.dumps(clean(summary), indent=2), encoding="utf-8")
    log(f"wrote {args.out_json} ({Path(args.out_json).stat().st_size} B) in {time.time()-t0:.1f}s")
    print("HEADLINE:", json.dumps(clean(headline), indent=1), flush=True)


if __name__ == "__main__":
    main()
