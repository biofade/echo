"""ECHO v6.3 FINAL GPU Task G1 analysis: supervised OOD probes, 5000-bootstrap/permutation
benchmark, paired comparisons vs ECHO & baselines, kappa/lambda stress test, Fig6
naturalness, and final deliverables.

Outputs (results/echo_v63_gpu_final/):
  task_g1_per_antibody_scores.csv   all per-antibody predictions (708 cohort + 40 Fig6)
  task_g1_plm_benchmark.csv         AUROC/Spearman + 5000-bootstrap CI + 5000-perm p
  task_g1_paired_vs_echo.csv        paired bootstrap delta vs ECHO & baselines (+ Fig6)
  task_g1_kappa_lambda_plms.csv     kappa/lambda subgroup stress test (ESM650 & AbLang2)
  task_g1_fig6_naturalness.csv      Fig6 WT vs 5-mutant naturalness (20 paired)
  task_g1_plm_correlations.csv      masked PLL vs WT LL correlations
  task_g1_summary.json              headline numbers, methods, provenance, caveats
  PROGRESS_LOG.md append
Core SHA-256 asserted at start and end.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_g1_common as C

NB = 5000
SEED = 20261229
T0 = time.time()


# ============================================================================ stats helpers
def _clean(x, y=None):
    x = np.asarray(x, float)
    if y is None:
        m = np.isfinite(x)
        return x[m], m
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m], m


def _auc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    m = np.isfinite(y) & np.isfinite(s)
    y = y[m]
    s = s[m]
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _rho(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    rx = rankdata(x)
    ry = rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def boot_ci_auc(y, s, nb=NB, seed=SEED):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    m = np.isfinite(y) & np.isfinite(s)
    y = y[m]
    s = s[m]
    n = len(y)
    if n < 5 or len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (nb, n))
    Y = y[idx]
    S = s[idx]
    n1 = Y.sum(1)
    n0 = n - n1
    ok = (n1 > 0) & (n0 > 0)
    R = rankdata(S, axis=1)
    num = (R * Y).sum(1) - n1 * (n1 + 1) / 2
    au = np.full(nb, np.nan)
    au[ok] = num[ok] / (n1[ok] * n0[ok])
    v = au[np.isfinite(au)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    return float(np.mean(v)), float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)), int(len(v))


def perm_p_auc(y, s, nb=NB, seed=SEED):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    m = np.isfinite(y) & np.isfinite(s)
    y = y[m]
    s = s[m]
    n = len(y)
    if n < 5 or len(np.unique(y)) < 2:
        return np.nan, 0
    obs = _auc(y, s)
    r = rankdata(s)
    rng = np.random.default_rng(seed)
    P = np.argsort(rng.random((nb, n)), axis=1)
    Yp = y[P]
    n1 = Yp.sum(1)
    n0 = n - n1
    ok = (n1 > 0) & (n0 > 0)
    num = (Yp * r).sum(1) - n1 * (n1 + 1) / 2
    au = np.full(nb, np.nan)
    au[ok] = num[ok] / (n1[ok] * n0[ok])
    v = au[np.isfinite(au)]
    if len(v) == 0:
        return np.nan, 0
    p = (1 + int((np.abs(v - 0.5) >= abs(obs - 0.5) - 1e-12).sum())) / (1 + len(v))
    return float(p), int(len(v))


def boot_ci_rho(x, y, nb=NB, seed=SEED):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    n = len(x)
    if n < 5:
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (nb, n))
    RX = rankdata(x[idx], axis=1)
    RY = rankdata(y[idx], axis=1)
    RX -= RX.mean(1, keepdims=True)
    RY -= RY.mean(1, keepdims=True)
    den = np.sqrt((RX * RX).sum(1) * (RY * RY).sum(1))
    ok = den > 0
    v = (RX * RY).sum(1)[ok] / den[ok]
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    return float(np.mean(v)), float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)), int(len(v))


def perm_p_rho(x, y, nb=NB, seed=SEED):
    x, y, _ = _clean(x, y)
    n = len(x)
    if n < 5:
        return np.nan, 0
    obs = _rho(x, y)
    rs = rankdata(x)
    rs = rs - rs.mean()
    ry = rankdata(y)
    rng = np.random.default_rng(seed)
    P = np.argsort(rng.random((nb, n)), axis=1)
    RY = ry[P]
    RY = RY - RY.mean(1, keepdims=True)
    den = np.sqrt((RY * RY).sum(1) * (rs * rs).sum())
    v = (RY * rs).sum(1) / den
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, 0
    p = (1 + int((np.abs(v) >= abs(obs) - 1e-12).sum())) / (1 + len(v))
    return float(p), int(len(v))


def _auc_vec(Y, S, n1, n0):
    R = rankdata(S, axis=1)
    num = (R * Y).sum(1) - n1 * (n1 + 1) / 2
    out = np.full(Y.shape[0], np.nan)
    ok = (n1 > 0) & (n0 > 0)
    out[ok] = num[ok] / (n1[ok] * n0[ok])
    return out


def paired_auc(y, a, b, nb=NB, seed=SEED):
    """Paired bootstrap delta = AUC(a)-AUC(b), two-sided sign p (task2 convention)."""
    y = np.asarray(y, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y = y[m]
    a = a[m]
    b = b[m]
    n = len(y)
    if n < 5 or len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan, np.nan, 0
    obs = _auc(y, a) - _auc(y, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (nb, n))
    Y = y[idx]
    n1 = Y.sum(1)
    n0 = n - n1
    da = _auc_vec(Y, a[idx], n1, n0)
    db = _auc_vec(Y, b[idx], n1, n0)
    ds = da - db
    v = ds[np.isfinite(ds)]
    if len(v) == 0:
        return float(obs), np.nan, np.nan, np.nan, 0
    p = min(1.0, float(2 * min(np.mean(v <= 0), np.mean(v >= 0))))
    return float(obs), float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)), float(p), int(len(v))


def paired_rho(x, a, b, nb=NB, seed=SEED):
    x = np.asarray(x, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(x) & np.isfinite(a) & np.isfinite(b)
    x = x[m]
    a = a[m]
    b = b[m]
    n = len(x)
    if n < 5:
        return np.nan, np.nan, np.nan, np.nan, 0
    obs = _rho(x, a) - _rho(x, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (nb, n))
    RX = rankdata(x[idx], axis=1)
    RX -= RX.mean(1, keepdims=True)
    RA = rankdata(a[idx], axis=1)
    RA -= RA.mean(1, keepdims=True)
    RB = rankdata(b[idx], axis=1)
    RB -= RB.mean(1, keepdims=True)
    den = np.sqrt((RX * RX).sum(1))
    da = (RX * RA).sum(1) / (den * np.sqrt((RA * RA).sum(1)))
    db = (RX * RB).sum(1) / (den * np.sqrt((RB * RB).sum(1)))
    ds = da - db
    v = ds[np.isfinite(ds)]
    if len(v) == 0:
        return float(obs), np.nan, np.nan, np.nan, 0
    p = min(1.0, float(2 * min(np.mean(v <= 0), np.mean(v >= 0))))
    return float(obs), float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)), float(p), int(len(v))


def paired_delta_mean(wt, mut, nb=NB, seed=SEED):
    """Fig6 paired naturalness: delta = wt - mut (20 antibodies), bootstrap CI, sign p, Wilcoxon."""
    wt = np.asarray(wt, float)
    mut = np.asarray(mut, float)
    m = np.isfinite(wt) & np.isfinite(mut)
    wt = wt[m]
    mut = mut[m]
    n = len(wt)
    if n < 3:
        return dict(n=int(n), mean_wt=np.nan, mean_mut=np.nan, mean_delta=np.nan, ci_low=np.nan,
                    ci_high=np.nan, p_boot=np.nan, p_wilcoxon=np.nan, n_wt_more=np.nan)
    d = wt - mut
    rng = np.random.default_rng(seed)
    ds = d[rng.integers(0, n, (nb, n))].mean(1)
    p_boot = min(1.0, float(2 * min(np.mean(ds <= 0), np.mean(ds >= 0))))
    try:
        p_w = float(wilcoxon(d, alternative="two-sided").pvalue)
    except Exception:
        p_w = np.nan
    return dict(n=int(n), mean_wt=float(wt.mean()), mean_mut=float(mut.mean()), mean_delta=float(d.mean()),
                ci_low=float(np.quantile(ds, 0.025)), ci_high=float(np.quantile(ds, 0.975)),
                p_boot=float(p_boot), p_wilcoxon=p_w, n_wt_more=int((d > 0).sum()))


# ============================================================================ supervised models
def logit_pipe(seed=42):
    return Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegressionCV(Cs=np.logspace(-4, 2, 13),
                                     cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                     class_weight="balanced", solver="liblinear",
                                     scoring="roc_auc", max_iter=5000, random_state=seed)),
    ])


def nested_logit(X, y, Xapply, seed=42, tag=""):
    """Outer 5-fold stratified CV (fold-internal LogisticRegressionCV, 13 Cs) -> OOF AUROC;
    then final refit on all training rows -> predictions for Xapply."""
    t = time.time()
    outer = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for tr, te in outer.split(X, y):
        p = logit_pipe(seed)
        p.fit(X[tr], y[tr])
        oof[te] = p.predict_proba(X[te])[:, 1]
    id_auc = _auc(y, oof)
    p = logit_pipe(seed)
    p.fit(X, y)
    clf = p.named_steps["clf"]
    try:
        Csel = float(np.ravel(clf.C_)[0])
    except Exception:
        Csel = float("nan")
    pred = p.predict_proba(Xapply)[:, 1]
    print(f"[probe] {tag} n_train={len(y)} id_cv_auroc={id_auc:.4f} C={Csel:g} sec={time.time()-t:.1f}", flush=True)
    return oof, pred, float(id_auc), Csel


def nested_ridge(X, y, Xapply, seed=42, tag=""):
    t = time.time()
    outer = KFold(5, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    alphas = np.logspace(-4, 2, 13)
    for tr, te in outer.split(X):
        p = Pipeline([("sc", StandardScaler()),
                      ("reg", RidgeCV(alphas=alphas, cv=KFold(5, shuffle=True, random_state=seed)))])
        p.fit(X[tr], y[tr])
        oof[te] = p.predict(X[te])
    id_rho = _rho(oof, y)
    p = Pipeline([("sc", StandardScaler()),
                  ("reg", RidgeCV(alphas=alphas, cv=KFold(5, shuffle=True, random_state=seed)))])
    p.fit(X, y)
    pred = p.predict(Xapply)
    alpha = float(p.named_steps["reg"].alpha_)
    print(f"[ridge] {tag} n_train={len(y)} id_cv_rho={id_rho:.4f} alpha={alpha:g} sec={time.time()-t:.1f}", flush=True)
    return oof, pred, float(id_rho), alpha


def run_supervised(df, embs):
    """Fit Jain137- and GDPa1-trained probes for ESM650 & AbLang2, concat & mean reps."""
    meta = []
    coh = df.cohort.values
    mf = df.multi_flag.values.astype(float)
    m_j = (coh == "Jain137") & np.isfinite(mf)
    m_1 = (coh == "GDPa1") & np.isfinite(mf)
    m_p = (coh == "GDPa1") & np.isfinite(df.PR_Ova.values.astype(float))
    for model in ["ESM650", "AbLang2"]:
        for rep in ["concat", "mean"]:
            X = embs[model][rep]
            assert X.shape[0] == len(df)
            for train_name, mask in [("Jain", m_j), ("GDPa1", m_1)]:
                col = f"{model}_probe_{train_name}_{rep}"
                ytr = mf[mask]
                oof, pred, id_auc, Csel = nested_logit(X[mask], ytr, X, tag=col)
                val = pred.copy()
                val[mask] = oof
                df[col] = val
                meta.append({"model": col, "family": "supervised_PLM", "probe_type": "logistic_multi_flag",
                             "base_model": model, "rep": rep, "train_cohort": "Jain137" if train_name == "Jain" else "GDPa1",
                             "target": "multi_flag", "n_train": int(mask.sum()), "id_cv_metric": "auroc",
                             "id_cv_value": id_auc, "selected_C": Csel})
            # RidgeCV on GDPa1 PR-Ova
            col = f"{model}_ridge_GDPa1_PRova_{rep}"
            ytr = df.PR_Ova.values.astype(float)[m_p]
            oof, pred, id_rho, alpha = nested_ridge(X[m_p], ytr, X, tag=col)
            val = pred.copy()
            val[m_p] = oof
            df[col] = val
            meta.append({"model": col, "family": "supervised_PLM", "probe_type": "ridge_PR_Ova",
                         "base_model": model, "rep": rep, "train_cohort": "GDPa1",
                         "target": "PR_Ova", "n_train": int(m_p.sum()), "id_cv_metric": "spearman",
                         "id_cv_value": id_rho, "selected_alpha": alpha})
    return df, meta


# ============================================================================ main
def main():
    h0 = C.assert_core("start")
    C.log("G1 analysis START (supervised probes + benchmarks + kappa/lambda + Fig6)")
    rows = C.load_rows(include_fig6=True)
    esm = pd.read_csv(C.OUT / "task_g1_esm650_per_antibody.csv")
    abl = pd.read_csv(C.OUT / "task_g1_ablang2_per_antibody.csv")
    vm = pd.read_csv(C.OUT / "task_g1_vhh_mpnn.csv")
    assert (esm.row_id.values == rows.row_id.values).all() and (abl.row_id.values == rows.row_id.values).all()
    df = rows.copy()
    for c in esm.columns:
        if c not in ("cohort", "row_id", "antibody_id", "state"):
            df[c] = esm[c].values
    for c in abl.columns:
        if c not in ("cohort", "row_id", "antibody_id", "state"):
            df[c] = abl[c].values
    # VHH MPNN/Sol fill (204 scored VHH rows; 208 PDBs incl 4 excluded)
    vmap = vm.set_index("vhh_id")
    isv = df.cohort.isin(["VHH_index48", "VHH_library160"]).values
    for c in ["MPNN_LL_mean", "MPNN_LL_H_mean", "MPNN_LL_cdr_mean", "MPNN_LL_cdr_pm1_mean",
              "SolMPNN_LL_mean", "SolMPNN_LL_H_mean", "SolMPNN_LL_cdr_mean", "SolMPNN_LL_cdr_pm1_mean"]:
        if c not in df.columns:
            df[c] = np.nan
        vals = df["antibody_id"].map(vmap[c])
        df.loc[isv, c] = vals[isv].values
    print(f"[data] rows={len(df)} vhh_mpnn filled={int(df.loc[isv,'MPNN_LL_mean'].notna().sum())}", flush=True)

    # ---- ECHO harmonized columns ----
    coh = df.cohort.values
    df["ECHO_primary"] = np.where(isv, df.echo_ACSINS_cdr_R_LSE_A.values, df.echo_whole_R_LSE_A.values)
    df["ECHO_whole"] = np.where(isv, df.echo_ACSINS_whole_R_LSE_A.values, df.echo_whole_R_LSE_A.values)
    df["ECHO_CDR"] = np.where(isv, df.echo_ACSINS_cdr_R_LSE_A.values, df.echo_cdr_R_LSE_A.values)
    df["ECHO_PBS74_CDR"] = df.echo_PBS74_cdr_R_LSE_A.values
    df["ECHO_PBS74_whole"] = df.echo_PBS74_whole_R_LSE_A.values

    # ---- embeddings ----
    e650 = np.load(C.OUT / "task_g1_esm650_embeddings.npz", allow_pickle=True)
    eabl = np.load(C.OUT / "task_g1_ablang2_embeddings.npz", allow_pickle=True)
    for z in (e650, eabl):
        assert (z["row_id"].astype(str) == df.row_id.values).all()
    embs = {"ESM650": {"concat": e650["Fv_concat"].astype(np.float32), "mean": e650["Fv_mean"].astype(np.float32)},
            "AbLang2": {"concat": eabl["Fv_concat"].astype(np.float32), "mean": eabl["Fv_mean"].astype(np.float32)}}

    # ---- supervised probes ----
    probe_meta = None
    if os.environ.get("G1_REUSE_PROBES") == "1" and (C.OUT / "task_g1_per_antibody_scores.csv").exists() and (C.OUT / "task_g1_summary.json").exists():
        try:
            per = pd.read_csv(C.OUT / "task_g1_per_antibody_scores.csv", low_memory=False)
            old_sum = json.loads((C.OUT / "task_g1_summary.json").read_text(encoding="utf-8"))
            pm = old_sum.get("supervised_probe_fits", [])
            cols = [m["model"] for m in pm]
            if cols and all(c in per.columns for c in cols) and len(per) == len(df) and (per.row_id.values == df.row_id.values).all():
                for c in cols:
                    df[c] = per[c].values
                probe_meta = pm
                print(f"[reuse] loaded {len(cols)} probe columns from existing per-antibody table", flush=True)
        except Exception as e:
            print("[reuse] failed:", repr(e), flush=True)
    if probe_meta is None:
        df, probe_meta = run_supervised(df, embs)

    # ---- score registry (all risk-oriented: higher = worse) ----
    SCORES = {
        "ECHO_primary": df.ECHO_primary.values,
        "ECHO_whole": df.ECHO_whole.values,
        "ECHO_CDR": df.ECHO_CDR.values,
        "ECHO_PBS74_CDR": df.ECHO_PBS74_CDR.values,
        "ESM2_35M_zero_shot": -df.ESM2_35M_LL_mean.values,
        "ESM650_masked_PLL": -df.ESM650_masked_PLL_mean.values,
        "ESM650_WT_LL": -df.ESM650_WT_LL_mean.values,
        "AbLang2_masked_PLL": -df.AbLang2_masked_PLL_mean.values,
        "AbLang2_WT_LL": -df.AbLang2_WT_LL_mean.values,
        "ProteinMPNN": -df.MPNN_LL_mean.values,
        "SolubleMPNN": -df.SolMPNN_LL_mean.values,
        "TAP_PSH": df.TAP_PSH.values,
        "net_charge_pH74": df.net_charge_pH74.values,
        "pI": df.pI.values,
        "GRAVY": df.GRAVY.values,
        "SAP_R5": df.SAP_R5.values,
    }
    PROBE_COLS = [m["model"] for m in probe_meta]
    # supervised probes are already risk-oriented: P(multi_flag) / predicted PR_Ova, higher = worse
    for c in PROBE_COLS:
        SCORES[c] = df[c].values

    def is_sup(m):
        return ("_probe_" in m) or ("_ridge_" in m)

    def train_of(m):
        if "_probe_Jain_" in m:
            return "Jain137"
        return "GDPa1"

    def family_of(m):
        if m.startswith("ECHO"):
            return "ECHO"
        if is_sup(m):
            return "supervised_PLM"
        if m in ("ESM2_35M_zero_shot",) or m.startswith(("ESM650_", "AbLang2_")):
            return "zero_shot_PLM"
        return "baseline"

    # ---- endpoint definitions ----
    strict = (df.strict_unseen.astype(str).str.lower() == "true").values
    mf = df.multi_flag.values.astype(float)
    eps = []

    def add_ep(cohort_family, endpoint, kind, mask, y, eval_tier="primary"):
        eps.append(dict(cohort_family=cohort_family, endpoint=endpoint, kind=kind,
                        mask=np.asarray(mask), y=np.asarray(y, float), eval_tier=eval_tier))

    add_ep("GDPa1", "GDPa1_ALL_multi_flag", "auroc", (coh == "GDPa1") & np.isfinite(mf), mf)
    add_ep("GDPa1", "GDPa1_STRICT_UNSEEN_multi_flag", "auroc", (coh == "GDPa1") & strict & np.isfinite(mf), mf)
    add_ep("GDPa3", "GDPa3_multi_flag", "auroc", (coh == "GDPa3") & np.isfinite(mf), mf)
    add_ep("Jain137", "Jain137_multi_flag", "auroc", (coh == "Jain137") & np.isfinite(mf), mf)
    add_ep("Tg32", "Tg32_rapid_cl_gt_5.4", "auroc", (coh == "Tg32") & np.isfinite(df["rapid_cl_gt_5.4"].values), df["rapid_cl_gt_5.4"].values)
    add_ep("Tg32", "Tg32_rapid_cl_gt_7.68", "auroc", (coh == "Tg32") & np.isfinite(df["rapid_cl_gt_7.68"].values), df["rapid_cl_gt_7.68"].values)
    add_ep("VHH_library160", "VHH_library160_FACS_label_binary", "auroc",
           (coh == "VHH_library160") & np.isfinite(df.label_binary.values), df.label_binary.values)
    # Tier-1 zero-shot / baseline replication endpoints
    for co in ["GDPa1", "GDPa3"]:
        for nm, col in [("Titer_low", "tier1_low_Titer"), ("Tm2_low", "tier1_low_Tm2")]:
            add_ep(co, f"{co}_{nm}", "auroc", (coh == co) & np.isfinite(df[col].values), df[col].values, "tier1")
    # continuous endpoints
    add_ep("Tg32", "Tg32_CL_oriented_rho", "rho", (coh == "Tg32") & np.isfinite(df.cl_ml_day_kg.values), df.cl_ml_day_kg.values, "continuous")
    add_ep("Tg32", "Tg32_t12_oriented_rho", "rho", (coh == "Tg32") & np.isfinite(df.t12_h.values), -df.t12_h.values, "continuous")
    add_ep("VHH_index48", "VHH_index48_biorep_oriented_rho", "rho",
           (coh == "VHH_index48") & np.isfinite(df.biorep_average.values), df.biorep_average.values, "continuous")

    def eval_allowed(model, ep):
        """Return (allowed, eval_type, note)."""
        if not is_sup(model):
            return True, ("zero_shot" if family_of(model) == "zero_shot_PLM" else ("baseline" if family_of(model) == "baseline" else "reference")), ""
        if ep["eval_tier"] in ("tier1", "continuous"):
            return False, None, "supervised probes not evaluated on tier1/continuous endpoints"
        tr = train_of(model)
        cf = ep["cohort_family"]
        if tr == cf:
            if ep["endpoint"] in ("GDPa1_ALL_multi_flag", "Jain137_multi_flag"):
                return True, "ID_CV", f"outer-5fold OOF predictions (trained on {tr})"
            return False, None, f"trained on {tr}; excluded from {ep['endpoint']}"
        return True, "OOD", f"trained on {tr}; OOD here"

    # ---- benchmark metrics ----
    bench_rows = []
    paired_rows = []
    for ep in eps:
        mask = ep["mask"]
        y = ep["y"][mask]
        kind = ep["kind"]
        for model, s_all in SCORES.items():
            ok, ev, ev_note = eval_allowed(model, ep)
            if not ok:
                continue
            s = s_all[mask]
            m = np.isfinite(y) & np.isfinite(s)
            if m.sum() < 5:
                continue
            yy = y[m]
            ss = s[m]
            rec = {"model": model, "family": family_of(model), "cohort_family": ep["cohort_family"],
                   "endpoint": ep["endpoint"], "endpoint_type": kind, "eval_tier": ep["eval_tier"],
                   "eval_type": ev, "n": int(m.sum()),
                   "n_pos": int((yy == 1).sum()) if kind == "auroc" else None,
                   "auroc": None, "auroc_ci_low": None, "auroc_ci_high": None, "auroc_perm_p": None,
                   "spearman": None, "spearman_ci_low": None, "spearman_ci_high": None, "spearman_perm_p": None,
                   "note": ev_note}
            if kind == "auroc":
                est = _auc(yy, ss)
                _, lo, hi, nbv = boot_ci_auc(yy, ss)
                pp, _ = perm_p_auc(yy, ss)
                rec.update({"auroc": est, "auroc_ci_low": lo, "auroc_ci_high": hi, "auroc_perm_p": pp})
            else:
                est = _rho(ss, yy)
                _, lo, hi, nbv = boot_ci_rho(ss, yy)
                pp, _ = perm_p_rho(ss, yy)
                rec.update({"spearman": est, "spearman_ci_low": lo, "spearman_ci_high": hi, "spearman_perm_p": pp})
            rec["n_boot_valid"] = int(nbv)
            bench_rows.append(rec)
        if ep["eval_tier"] != "primary":
            continue
        # ---- paired comparisons vs ECHO & baselines for primary endpoints ----
        comparators = ["ECHO_primary", "ECHO_CDR", "ProteinMPNN", "SolubleMPNN", "TAP_PSH",
                       "ESM2_35M_zero_shot", "net_charge_pH74"]
        plm_models = ["ESM650_masked_PLL", "ESM650_WT_LL", "AbLang2_masked_PLL", "AbLang2_WT_LL",
                      "ESM650_probe_Jain_concat", "ESM650_probe_Jain_mean",
                      "ESM650_probe_GDPa1_concat", "ESM650_probe_GDPa1_mean",
                      "AbLang2_probe_Jain_concat", "AbLang2_probe_Jain_mean",
                      "AbLang2_probe_GDPa1_concat", "AbLang2_probe_GDPa1_mean",
                      "ESM650_ridge_GDPa1_PRova_concat", "AbLang2_ridge_GDPa1_PRova_concat"]
        for model in plm_models:
            ok, ev, ev_note = eval_allowed(model, ep)
            if not ok:
                continue
            a_all = SCORES[model]
            for comp in comparators:
                if comp == model:
                    continue
                b_all = SCORES[comp]
                a = a_all[mask]
                b = b_all[mask]
                m = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
                if m.sum() < 5:
                    continue
                yy = y[m]
                if kind == "auroc":
                    est, lo, hi, p, nbv = paired_auc(yy, a[m], b[m])
                    metric = "auroc_delta"
                else:
                    est, lo, hi, p, nbv = paired_rho(yy, a[m], b[m])
                    metric = "spearman_delta"
                if not np.isfinite(est):
                    continue
                paired_rows.append({
                    "analysis": "paired_ood", "cohort": ep["cohort_family"], "endpoint": ep["endpoint"],
                    "metric": metric, "model": model, "comparator": comp, "eval_type": ev,
                    "estimate": est, "ci_low": lo, "ci_high": hi, "p_two_sided": p,
                    "n": int(m.sum()), "n_boot_valid": int(nbv),
                    "note": "delta = model - comparator; positive => PLM ranks risk better" if metric == "auroc_delta" else "delta = model - comparator Spearman(risk, oriented outcome); positive => PLM better",
                })
        if (len(bench_rows) % 50) < 10:
            print(f"[bench] endpoint={ep['endpoint']} rows={len(bench_rows)} elapsed={time.time()-T0:.0f}s", flush=True)

    # ======================================================================== Fig6 naturalness
    f6 = df[df.cohort == "Fig6_refold"].copy()
    f6["antibody_id"] = f6["antibody_id"].astype(str)
    f6s = f6.sort_values(["antibody_id", "state"])
    f6_idx = f6s.index.values  # positional labels in df (0..747)
    f6_state = f6s.state.values
    is_wt = f6_state == "wt"
    is_mut = f6_state == "mutant"
    assert int(is_wt.sum()) == 20 and int(is_mut.sum()) == 20
    # antibody alignment: sorted order has, per antibody, mutant then wt
    assert (f6s.antibody_id.values[is_wt] == f6s.antibody_id.values[is_mut]).all()

    NAT = {
        "ESM650_masked_PLL": df.ESM650_masked_PLL_mean,
        "ESM650_masked_PLL_residue_weighted": df.ESM650_masked_PLL_residue_weighted,
        "ESM650_WT_LL": df.ESM650_WT_LL_mean,
        "AbLang2_masked_PLL": df.AbLang2_masked_PLL_mean,
        "AbLang2_masked_PLL_paired": df.AbLang2_masked_PLL_paired,
        "AbLang2_WT_LL": df.AbLang2_WT_LL_mean,
        "ECHO_whole_R_LSE_A": -df.echo_whole_R_LSE_A,
        "ECHO_CDR_R_LSE_A": -df.echo_cdr_R_LSE_A,
        "ProteinMPNN": df.MPNN_LL_mean,
        "SolubleMPNN": df.SolMPNN_LL_mean,
        "TAP_PSH": -df.TAP_PSH,
    }
    for c in PROBE_COLS:
        NAT[c] = -df[c]
    fig6_rows = []
    for name, nat in NAT.items():
        vals = nat.iloc[f6_idx].values.astype(float)
        w = vals[is_wt]
        m = vals[is_mut]
        st = paired_delta_mean(w, m)
        fig6_rows.append({"model": name, "family": family_of(name), "n_pairs": st["n"],
                          "mean_wt": st["mean_wt"], "mean_mut": st["mean_mut"],
                          "mean_delta_wt_minus_mut": st["mean_delta"],
                          "ci_low": st["ci_low"], "ci_high": st["ci_high"],
                          "p_boot": st["p_boot"], "p_wilcoxon": st["p_wilcoxon"],
                          "n_wt_more_natural": st["n_wt_more"],
                          "frac_wt_more_natural": (st["n_wt_more"] / st["n"]) if st["n"] else np.nan,
                          "note": ("naturalness = -risk (ECHO, TAP_PSH, probes) or +LL (PLM/MPNN); positive delta = WT rated more natural than 5-mutant; negative = redesign rated more natural" )})
        paired_rows.append({"analysis": "fig6_wt_vs_mut", "cohort": "Fig6_refold",
                            "endpoint": "WT_vs_5mut_naturalness", "metric": "naturalness_delta_wt_minus_mut",
                            "model": name, "comparator": "wt_vs_mut", "eval_type": "paired_refold",
                            "estimate": st["mean_delta"], "ci_low": st["ci_low"], "ci_high": st["ci_high"],
                            "p_two_sided": st["p_boot"], "n": st["n"], "n_boot_valid": NB,
                            "note": "positive = WT more natural; negative = 5-mutant redesign more natural"})
    fig6 = pd.DataFrame(fig6_rows)

    # delta concordance across 20 antibodies: ESM650 naturalness delta vs ECHO naturalness delta
    v650 = NAT["ESM650_masked_PLL"].iloc[f6_idx].values
    vecho = NAT["ECHO_whole_R_LSE_A"].iloc[f6_idx].values
    vabl = NAT["AbLang2_masked_PLL"].iloc[f6_idx].values
    d650 = v650[is_wt] - v650[is_mut]
    decho = vecho[is_wt] - vecho[is_mut]
    dabl = vabl[is_wt] - vabl[is_mut]
    fig6_concord = {
        "ESM650_vs_ECHO_whole_delta_spearman": {"rho": _rho(d650, decho), "p": perm_p_rho(d650, decho)[0], "n": 20},
        "AbLang2_vs_ECHO_whole_delta_spearman": {"rho": _rho(dabl, decho), "p": perm_p_rho(dabl, decho)[0], "n": 20},
        "ESM650_vs_AbLang2_delta_spearman": {"rho": _rho(d650, dabl), "p": perm_p_rho(d650, dabl)[0], "n": 20},
    }

    # ======================================================================== kappa/lambda stress test
    lc = df.lc_subtype.astype(str).values
    KL_MODELS = ["ECHO_primary", "ECHO_whole", "ECHO_CDR", "ESM2_35M_zero_shot",
                 "ESM650_masked_PLL", "ESM650_WT_LL", "AbLang2_masked_PLL", "AbLang2_WT_LL",
                 "ProteinMPNN", "SolubleMPNN", "TAP_PSH",
                 "ESM650_probe_Jain_concat", "ESM650_probe_Jain_mean",
                 "ESM650_probe_GDPa1_concat", "ESM650_probe_GDPa1_mean",
                 "AbLang2_probe_Jain_concat", "AbLang2_probe_Jain_mean",
                 "AbLang2_probe_GDPa1_concat", "AbLang2_probe_GDPa1_mean",
                 "ESM650_ridge_GDPa1_PRova_concat", "ESM650_ridge_GDPa1_PRova_mean",
                 "AbLang2_ridge_GDPa1_PRova_concat", "AbLang2_ridge_GDPa1_PRova_mean"]
    kl_rows = []
    rng = np.random.default_rng(SEED)
    for co in ["GDPa1", "GDPa3"]:
        base = (coh == co) & np.isfinite(mf)
        sub = {"All": base, "Kappa": base & (lc == "Kappa"), "Lambda": base & (lc == "Lambda")}
        y = mf
        for model in KL_MODELS:
            s_all = SCORES[model]
            for sg in ["All", "Kappa", "Lambda"]:
                m = sub[sg] & np.isfinite(s_all)
                yy = y[m]
                ss = s_all[m]
                au = _auc(yy, ss)
                _, lo, hi, nbv = boot_ci_auc(yy, ss)
                kl_rows.append({"analysis": "subgroup_auroc", "cohort": co, "subgroup": sg,
                                "statistic": "auroc", "endpoint": "multi_flag", "model": model,
                                "n": int(m.sum()), "n_pos": int(yy.sum()), "n_neg": int((yy == 0).sum()),
                                "prevalence": float(yy.mean()) if len(yy) else np.nan,
                                "estimate": au, "ci_low": lo, "ci_high": hi,
                                "p_perm": np.nan, "p_perm_kind": "", "n_boot": NB,
                                "n_boot_valid": int(nbv), "n_kappa": None, "n_pos_kappa": None,
                                "n_lambda": None, "n_pos_lambda": None,
                                "note": ""})
            # subgroup difference Kappa - Lambda
            mk = base & (lc == "Kappa") & np.isfinite(s_all)
            ml = base & (lc == "Lambda") & np.isfinite(s_all)
            yk = y[mk]; yl = y[ml]
            if len(yk) >= 5 and len(yl) >= 5 and 0 < yk.sum() < len(yk) and 0 < yl.sum() < len(yl):
                ak = _auc(yk, s_all[mk]); al = _auc(yl, s_all[ml])
                obs = ak - al
                # independent within-subgroup bootstrap
                nk, nl = len(yk), len(yl)
                ik = rng.integers(0, nk, (NB, nk))
                il = rng.integers(0, nl, (NB, nl))
                bk = s_all[mk][ik]
                bl = s_all[ml][il]
                yk_b = yk[ik]
                yl_b = yl[il]
                n1k = yk_b.sum(1); n0k = nk - n1k
                n1l = yl_b.sum(1); n0l = nl - n1l
                da = _auc_vec(yk_b, bk, n1k, n0k)
                db = _auc_vec(yl_b, bl, n1l, n0l)
                ds = (da - db)
                v = ds[np.isfinite(ds)]
                lo, hi = (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) else (np.nan, np.nan)
                # subtype-label permutation within base
                ib = np.where(base & np.isfinite(s_all))[0]
                yb = y[ib]; sb = s_all[ib]
                r = rankdata(sb)
                kb = (lc[ib] == "Kappa").astype(float)
                perms = np.argsort(rng.random((NB, len(ib))), axis=1)
                Kp = kb[perms]  # (NB, nb)
                ny = yb[None, :]
                sr = r[None, :] * ny
                sum_r_y_k = (Kp * sr).sum(1)
                n1K = (Kp * ny).sum(1)
                nK = kb.sum()
                n0K = nK - n1K
                auc_k_p = np.full(NB, np.nan)
                okk = (n1K > 0) & (n0K > 0)
                auc_k_p[okk] = (sum_r_y_k[okk] - n1K[okk] * (n1K[okk] + 1) / 2) / (n1K[okk] * n0K[okk])
                Kc = 1.0 - Kp
                n1L = (Kc * ny).sum(1)
                nL = len(ib) - nK
                n0L = nL - n1L
                auc_l_p = np.full(NB, np.nan)
                okl = (n1L > 0) & (n0L > 0)
                auc_l_p[okl] = ((Kc * sr).sum(1)[okl] - n1L[okl] * (n1L[okl] + 1) / 2) / (n1L[okl] * n0L[okl])
                dd = auc_k_p - auc_l_p
                vv = dd[np.isfinite(dd)]
                p_perm = (1 + int((np.abs(vv) >= abs(obs) - 1e-12).sum())) / (1 + len(vv)) if len(vv) else np.nan
                kl_rows.append({"analysis": "subgroup_difference", "cohort": co, "subgroup": "Kappa-Lambda",
                                "statistic": "auroc_difference_kappa_minus_lambda", "endpoint": "multi_flag",
                                "model": model, "n": int(len(ib)), "n_pos": int(yb.sum()),
                                "n_neg": int((yb == 0).sum()), "prevalence": float(yb.mean()),
                                "estimate": float(obs), "ci_low": lo, "ci_high": hi,
                                "p_perm": float(p_perm), "p_perm_kind": "subtype_label_permutation_5000",
                                "n_boot": NB, "n_boot_valid": int(len(v)),
                                "n_kappa": int(nk), "n_pos_kappa": int(yk.sum()),
                                "n_lambda": int(nl), "n_pos_lambda": int(yl.sum()),
                                "note": "positive = Kappa AUROC > Lambda AUROC; independent within-subgroup bootstrap CI; two-sided subtype-label permutation p"})
    kl = pd.DataFrame(kl_rows)

    # ======================================================================== correlations
    corr_rows = []
    pairs = [
        ("ESM650_masked_PLL_mean", "ESM650_WT_LL_mean"),
        ("AbLang2_masked_PLL_mean", "AbLang2_WT_LL_mean"),
        ("ESM650_masked_PLL_mean", "AbLang2_masked_PLL_mean"),
        ("ESM650_masked_PLL_mean", "ESM2_35M_LL_mean"),
        ("ESM650_WT_LL_mean", "ESM2_35M_LL_mean"),
        ("AbLang2_masked_PLL_mean", "ESM2_35M_LL_mean"),
        ("ESM650_WT_LL_mean", "AbLang2_WT_LL_mean"),
    ]
    cdf = df[df.cohort != "Fig6_refold"]
    for a, b in pairs:
        for scope, m in [("all_708", cdf.index), ("Jain137", cdf.index[cdf.cohort == "Jain137"]),
                         ("GDPa1", cdf.index[cdf.cohort == "GDPa1"]), ("GDPa3", cdf.index[cdf.cohort == "GDPa3"]),
                         ("Tg32", cdf.index[cdf.cohort == "Tg32"]),
                         ("VHH_library160", cdf.index[cdf.cohort == "VHH_library160"]),
                         ("VHH_index48", cdf.index[cdf.cohort == "VHH_index48"])]:
            x = df.loc[m, a].values.astype(float)
            y = df.loc[m, b].values.astype(float)
            mm = np.isfinite(x) & np.isfinite(y)
            x = x[mm]; y = y[mm]
            if len(x) < 5:
                continue
            pr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else np.nan
            corr_rows.append({"pair": f"{a} vs {b}", "score_a": a, "score_b": b, "scope": scope,
                              "n": int(len(x)), "pearson": pr, "spearman": _rho(x, y)})
    corr = pd.DataFrame(corr_rows)

    # ======================================================================== write deliverables
    bench = pd.DataFrame(bench_rows)
    bench.to_csv(C.OUT / "task_g1_plm_benchmark.csv", index=False, float_format="%.8g")
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(C.OUT / "task_g1_paired_vs_echo.csv", index=False, float_format="%.8g")
    kl.to_csv(C.OUT / "task_g1_kappa_lambda_plms.csv", index=False, float_format="%.8g")
    fig6.to_csv(C.OUT / "task_g1_fig6_naturalness.csv", index=False, float_format="%.8g")
    corr.to_csv(C.OUT / "task_g1_plm_correlations.csv", index=False, float_format="%.8g")

    # ---- per-antibody scores CSV (all predictions incl probes + MPNN/Sol + ECHO) ----
    out_cols = ["cohort", "row_id", "antibody_id", "state", "antibody_name", "pdb_name",
                "sequence_VH", "sequence_VL", "len_VH", "len_VL", "strict_unseen", "lc_subtype", "mutations", "n_mut",
                "multi_flag", "label_binary", "biorep_average", "rapid_cl_gt_5.4", "rapid_cl_gt_7.68",
                "cl_ml_day_kg", "t12_h", "tier1_low_Tm2", "tier1_low_Titer", "PR_Ova", "PR_CHO", "HIC",
                "AC-SINS_pH6.0", "AC-SINS_pH7.4", "Tm2", "Titer",
                "echo_whole_R_LSE_A", "echo_cdr_R_LSE_A", "echo_whole_R_hyd_em", "echo_cdr_R_hyd_em",
                "echo_whole_R_anion", "echo_cdr_R_anion",
                "echo_PBS74_whole_R_LSE_A", "echo_PBS74_cdr_R_LSE_A",
                "echo_ACSINS_whole_R_LSE_A", "echo_ACSINS_cdr_R_LSE_A",
                "echo_HIC_whole_R_LSE_A", "echo_HIC_cdr_R_LSE_A",
                "ECHO_primary", "ECHO_whole", "ECHO_CDR", "ECHO_PBS74_CDR", "ECHO_PBS74_whole",
                "ESM650_masked_PLL_H", "ESM650_masked_PLL_L", "ESM650_masked_PLL_mean",
                "ESM650_masked_PLL_residue_weighted", "ESM650_WT_LL_H", "ESM650_WT_LL_L",
                "ESM650_WT_LL_mean", "ESM650_WT_LL_residue_weighted", "ESM650_emb_norm_H", "ESM650_emb_norm_L",
                "AbLang2_masked_PLL_paired", "AbLang2_masked_PLL_VH", "AbLang2_masked_PLL_VL",
                "AbLang2_masked_PLL_mean", "AbLang2_masked_PLL_residue_weighted",
                "AbLang2_WT_LL_paired", "AbLang2_WT_LL_VH", "AbLang2_WT_LL_VL",
                "AbLang2_WT_LL_mean", "AbLang2_WT_LL_residue_weighted", "AbLang2_emb_norm_H", "AbLang2_emb_norm_L",
                "ESM2_35M_LL_mean", "ESM2_35M_LL_residue_weighted"]
    out_cols += PROBE_COLS
    out_cols += ["TAP_PSH", "TAP_n_flags", "TAP_PPC", "MPNN_LL_mean", "MPNN_LL_H_mean", "MPNN_LL_cdr_mean",
                 "MPNN_LL_cdr_pm1_mean", "SolMPNN_LL_mean", "SolMPNN_LL_H_mean", "SolMPNN_LL_cdr_mean",
                 "SolMPNN_LL_cdr_pm1_mean", "net_charge_pH74", "pI", "GRAVY", "SAP_R5", "SAP_R10",
                 "MPNN_LL_cdr_mean", "SolMPNN_LL_cdr_mean"]
    out_cols = list(dict.fromkeys([c for c in out_cols if c in df.columns]))
    per = df[out_cols].copy()
    per.to_csv(C.OUT / "task_g1_per_antibody_scores.csv", index=False, float_format="%.8g")

    # ======================================================================== summary JSON
    def mrow(model, endpoint):
        q = bench[(bench.model == model) & (bench.endpoint == endpoint)]
        if len(q) == 0:
            return None
        r = q.iloc[0]
        d = {"n": int(r.n), "n_pos": None if pd.isna(r.n_pos) else int(r.n_pos),
             "auroc": None if pd.isna(r.auroc) else round(float(r.auroc), 4),
             "auroc_ci": None if pd.isna(r.auroc_ci_low) else [round(float(r.auroc_ci_low), 4), round(float(r.auroc_ci_high), 4)],
             "auroc_perm_p": None if pd.isna(r.auroc_perm_p) else float(r.auroc_perm_p),
             "spearman": None if pd.isna(r.spearman) else round(float(r.spearman), 4),
             "spearman_ci": None if pd.isna(r.spearman_ci_low) else [round(float(r.spearman_ci_low), 4), round(float(r.spearman_ci_high), 4)],
             "spearman_perm_p": None if pd.isna(r.spearman_perm_p) else float(r.spearman_perm_p),
             "eval_type": r.eval_type}
        return d

    primary_eps = ["GDPa1_ALL_multi_flag", "GDPa1_STRICT_UNSEEN_multi_flag", "GDPa3_multi_flag",
                   "Jain137_multi_flag", "Tg32_rapid_cl_gt_5.4", "Tg32_rapid_cl_gt_7.68",
                   "VHH_library160_FACS_label_binary"]
    headline_models = ["ECHO_primary", "ECHO_CDR", "ESM2_35M_zero_shot", "ESM650_masked_PLL", "ESM650_WT_LL",
                       "AbLang2_masked_PLL", "AbLang2_WT_LL", "ProteinMPNN", "SolubleMPNN", "TAP_PSH",
                       "net_charge_pH74", "ESM650_probe_Jain_concat", "ESM650_probe_GDPa1_concat",
                       "AbLang2_probe_Jain_concat", "AbLang2_probe_GDPa1_concat",
                       "ESM650_ridge_GDPa1_PRova_concat", "AbLang2_ridge_GDPa1_PRova_concat"]
    headline_zero = {}
    for ep in primary_eps:
        headline_zero[ep] = {m: mrow(m, ep) for m in headline_models if mrow(m, ep) is not None}
    tier1_rows = [r for r in bench_rows if r["eval_tier"] == "tier1"]
    cont_rows = [r for r in bench_rows if r["eval_tier"] == "continuous"]

    # paired vs ECHO highlights
    def prow(model, endpoint, comp):
        q = paired[(paired.model == model) & (paired.endpoint == endpoint) & (paired.comparator == comp)]
        if len(q) == 0:
            return None
        r = q.iloc[0]
        return {"delta": round(float(r.estimate), 4),
                "ci": [round(float(r.ci_low), 4), round(float(r.ci_high), 4)],
                "p_two_sided": float(r.p_two_sided), "n": int(r.n), "metric": r.metric}

    paired_head = {}
    for ep in ["GDPa1_ALL_multi_flag", "GDPa1_STRICT_UNSEEN_multi_flag", "GDPa3_multi_flag",
               "Jain137_multi_flag", "Tg32_rapid_cl_gt_5.4", "Tg32_rapid_cl_gt_7.68", "VHH_library160_FACS_label_binary"]:
        models = [m for m in ["ESM650_masked_PLL", "ESM650_WT_LL", "AbLang2_masked_PLL", "AbLang2_WT_LL"] if (paired.model == m).any()]
        paired_head[ep] = {m: {"vs_ECHO_primary": prow(m, ep, "ECHO_primary"), "vs_ECHO_CDR": prow(m, ep, "ECHO_CDR"),
                               "vs_ProteinMPNN": prow(m, ep, "ProteinMPNN"), "vs_ESM2_35M": prow(m, ep, "ESM2_35M_zero_shot")}
                           for m in models}

    # kappa/lambda headline
    kl_head = {}
    for co in ["GDPa1", "GDPa3"]:
        kl_head[co] = {}
        for model in ["ECHO_primary", "ECHO_CDR", "ESM650_masked_PLL", "AbLang2_masked_PLL", "ESM650_probe_Jain_concat",
                      "ESM650_probe_GDPa1_concat", "AbLang2_probe_Jain_concat", "AbLang2_probe_GDPa1_concat"]:
            q = kl[(kl.cohort == co) & (kl.model == model)]
            if len(q) == 0:
                continue
            d = {}
            for sg in ["Kappa", "Lambda"]:
                r = q[(q.analysis == "subgroup_auroc") & (q.subgroup == sg)]
                if len(r):
                    r = r.iloc[0]
                    d[sg] = {"n": int(r.n), "n_pos": int(r.n_pos), "auroc": round(float(r.estimate), 4),
                             "ci": [round(float(r.ci_low), 4), round(float(r.ci_high), 4)]}
            r = q[q.analysis == "subgroup_difference"]
            if len(r):
                r = r.iloc[0]
                d["delta_kappa_minus_lambda"] = round(float(r.estimate), 4)
                d["delta_ci"] = [round(float(r.ci_low), 4), round(float(r.ci_high), 4)]
                d["p_perm_subtype"] = float(r.p_perm)
                d["n_kappa_pos"] = [int(r.n_kappa), int(r.n_pos_kappa)]
                d["n_lambda_pos"] = [int(r.n_lambda), int(r.n_pos_lambda)]
            kl_head[co][model] = d

    # check concat-vs-mean probe agreement
    probe_agreement = {}
    for a, b in [("ESM650_probe_Jain_concat", "ESM650_probe_Jain_mean"),
                 ("ESM650_probe_GDPa1_concat", "ESM650_probe_GDPa1_mean"),
                 ("AbLang2_probe_Jain_concat", "AbLang2_probe_Jain_mean"),
                 ("AbLang2_probe_GDPa1_concat", "AbLang2_probe_GDPa1_mean")]:
        probe_agreement[f"{a} vs {b}"] = {"spearman_all708": round(float(_rho(df[a].values, df[b].values)), 4)}

    summary = {
        "schema": "echo_v63_gpu_final.task_g1_summary.v1",
        "task": "ECHO v6.3 FINAL GPU Task G1: ESM-2 650M strict masked PLL + AbLang2 paired strict masked PLL + embeddings/supervised OOD probes + VHH ProteinMPNN/SolubleMPNN fill + kappa/lambda stress test + Fig6 refold naturalness",
        "generated_utc": C.utcnow(), "core_sha256_start": h0, "core_sha256_end": C.sha256(C.CORE),
        "core_sha_expected": C.EXPECT_SHA, "seconds": round(time.time() - T0, 1),
        "data": {
            "n_rows_total": int(len(df)), "n_rows_708_cohorts": 708, "n_rows_fig6": 40,
            "cohorts": {k: int(v) for k, v in df[df.cohort != "Fig6_refold"].cohort.value_counts().items()},
            "fig6_states": {k: int(v) for k, v in df[df.cohort == "Fig6_refold"].state.value_counts().items()},
            "n_unique_chains_esm650": 979, "n_residues_esm650_masked": 113274,
            "n_unique_pairs_ablang2": None,
            "vhh_mpnn_pdb_scored": 208, "vhh_mpnn_joined_204": int(df.loc[isv, "MPNN_LL_mean"].notna().sum()),
            "fig6_refold_pdb_dir": "data_cache/echo_v63_blind/refolded_redesign_pdbs (sequences extracted from refolded PDBs; seq_exact 20/20 WT and 20/20 mut per task2_refolding_audit)",
        },
        "models": {
            "ESM650": {"name": "esm2_t33_650M_UR50D", "layer": 33, "embedding_dim": 1280, "dtype": "fp16",
                       "checkpoint": "fair-esm esm2_t33_650M_UR50D.pt (2,604,537,549 B, dl.fbaipublicfiles.com); SHA-256 in task_g1_esm650_run.json",
                       "masked_pll": "strict: one forward per residue with only that residue masked; mean over positions",
                       "wt_ll": "single unmasked pass; mean over residues"},
            "AbLang2": {"name": "ablang2-paired", "blocks": 12, "hidden": 480, "embedding_dim": 480, "dtype": "fp32",
                        "weights": "HF-mirror Delower/ablang2-paired-weights model.pt 179,314,477 B (official Zenodo 403-blocked; same pinned size as ablang2-paired)",
                        "input": "native paired encoding <VH>|<VL> (VHH <VH>|); special-token logits set -inf",
                        "masked_pll": "strict: one forward per residue with only that residue masked; mean over positions",
                        "wt_ll": "single unmasked pass; mean over residues"},
            "ProteinMPNN": {"weights": "echo_v50_exp/external/ProteinMPNN/vanilla_model_weights/v_48_020.pt", "seed": 101},
            "SolubleMPNN": {"weights": "echo_v50_exp/external/ProteinMPNN/soluble_model_weights/v_48_020.pt", "seed": 101},
        },
        "methods": {
            "zero_shot_risk_orientation": "risk = -masked_PLL or -WT_LL or -MPNN_LL; higher = worse. ECHO risk = whole R_LSE_A (non-VHH) / ACSINS_LOW CDR R_LSE_A (VHH primary); positive AUROC = correctly ranks risk high.",
            "masked_pll_vs_wt": "ESM650: VH and VL scored separately; Fv mean = 0.5*(VH_mean+VL_mean); residue-weighted = sum/sum(len). AbLang2: paired VH|VL context; _mean = 0.5*(VH_mean+VL_mean); _paired = mean over all VH+VL residues.",
            "supervised_protocol": "Pipeline(StandardScaler + LogisticRegressionCV(Cs=logspace(-4,2,13), cv=StratifiedKFold(5,shuffle,seed42), class_weight='balanced', solver='liblinear', scoring='roc_auc', max_iter=5000)). Outer 5-fold stratified CV (fold-internal LogisticRegressionCV) -> OOF predictions and ID CV AUROC (nested/semi-nested: C selected inside each outer training fold; disclosed); final refit on all training rows -> OOD predictions. Jain137 train n=137 (50 pos), GDPa1 train n=242 (122 pos). Embedding reps: concat (Fv_concat: ESM650 2560-d [VH;VL], AbLang2 960-d; VHH VL padded zeros) primary; mean (Fv_mean: ESM650 1280-d, AbLang2 480-d; VHH=VH) secondary. RidgeCV(alphas=logspace(-4,2,13), cv=5-fold) on GDPa1 PR-Ova (n=197): outer 5-fold OOF ID rho, final refit -> OOD prediction; evaluated against VHH FACS binary AUROC and Fig6.",
            "endpoints": {"primary_auroc": primary_eps,
                          "tier1_auroc": ["GDPa1_Titer_low", "GDPa1_Tm2_low", "GDPa3_Titer_low", "GDPa3_Tm2_low"],
                          "continuous_rho": ["Tg32_CL_oriented_rho", "Tg32_t12_oriented_rho", "VHH_index48_biorep_oriented_rho"]},
            "bootstrap": "5000 case-bootstrap resamples (percentile 95% CI) and 5000 label-permutation two-sided p per metric; paired comparisons use 5000 paired case-bootstrap delta CI and two-sided sign p (task2 convention); seed 20261229.",
            "kappa_lambda": "lc_subtype from blind phase1 score tables (motif-verified 324/324 in echo_v63_nc_boost task3): GDPa1 labeled 213 kappa/29 lambda (pos 102/20), GDPa3 40/40 (pos 16/10). Subgroup AUROC + 5000 bootstrap CI; Kappa-Lambda delta with independent within-subgroup bootstrap CI and 5000 subtype-label permutation p. For GDPa1-trained supervised probes, GDPa1 subgroup uses outer-CV OOF predictions; GDPa3 uses OOD predictions.",
            "fig6": "20 antibodies x (refolded WT, refolded 5-mutant). naturalness = +PLL/+LL for PLM/MPNN, -ECHO_R_LSE_A/-TAP_PSH/-probe for risk scores; delta = naturalness(WT) - naturalness(mut); positive => WT more natural, negative => 5-mutant redesign more natural. Paired bootstrap CI over 20 antibodies and Wilcoxon signed-rank p.",
        },
        "headline_zero_shot_and_supervised": headline_zero,
        "paired_vs_echo_and_baselines": paired_head,
        "masked_vs_wt_correlations": [r for r in corr_rows if r["scope"] == "all_708"] + [r for r in corr_rows if r["scope"] in ("Jain137", "GDPa1", "GDPa3", "Tg32", "VHH_library160")],
        "supervised_probe_fits": probe_meta,
        "supervised_probe_concat_vs_mean_agreement": probe_agreement,
        "kappa_lambda_headline": kl_head,
        "fig6_naturalness": fig6.to_dict("records"),
        "fig6_delta_concordance": fig6_concord,
        "vhh_mpnn": {"filled": 204, "pdb_scored": 208,
                     "AUROC_FACS": {m: mrow(m, "VHH_library160_FACS_label_binary") for m in ["ProteinMPNN", "SolubleMPNN", "ECHO_primary", "TAP_PSH", "net_charge_pH74"]},
                     "rho_index48": {m: mrow(m, "VHH_index48_biorep_oriented_rho") for m in ["ProteinMPNN", "SolubleMPNN", "ECHO_primary", "net_charge_pH74"]}},
        "tier1_zero_shot_rows": [{k: r[k] for k in ["model", "endpoint", "n", "n_pos", "auroc", "auroc_ci_low", "auroc_ci_high", "auroc_perm_p"]} for r in tier1_rows if r["model"] in
                                 ("ECHO_primary", "ECHO_CDR", "ESM2_35M_zero_shot", "ESM650_masked_PLL", "ESM650_WT_LL", "AbLang2_masked_PLL", "AbLang2_WT_LL")],
        "continuous_zero_shot_rows": [{k: r[k] for k in ["model", "endpoint", "n", "spearman", "spearman_ci_low", "spearman_ci_high", "spearman_perm_p"]} for r in cont_rows if r["model"] in
                                      ("ECHO_primary", "ECHO_CDR", "ESM2_35M_zero_shot", "ESM650_masked_PLL", "ESM650_WT_LL", "AbLang2_masked_PLL", "AbLang2_WT_LL")],
        "files": {"per_antibody_scores": "task_g1_per_antibody_scores.csv",
                  "tidy_zeroshot_scores": "task_g1_plm_zeroshot_scores.csv",
                  "benchmark": "task_g1_plm_benchmark.csv", "paired": "task_g1_paired_vs_echo.csv",
                  "kappa_lambda": "task_g1_kappa_lambda_plms.csv", "fig6_naturalness": "task_g1_fig6_naturalness.csv",
                  "correlations": "task_g1_plm_correlations.csv",
                  "esm650_cache": "task_g1_esm650_chain_cache.npz", "esm650_embeddings": "task_g1_esm650_embeddings.npz",
                  "esm650_run": "task_g1_esm650_run.json", "ablang2_cache": "task_g1_ablang2_chain_cache.npz",
                  "ablang2_embeddings": "task_g1_ablang2_embeddings.npz", "ablang2_run": "task_g1_ablang2_run.json",
                  "vhh_mpnn": "task_g1_vhh_mpnn.csv", "vhh_mpnn_summary": "task_g1_vhh_mpnn_summary.json"},
        "caveats": [
            "Masked PLL is strict (all positions individually masked) and is NOT the same quantity as WT marginal LL; both are reported. ESM-2 650M ran fp16 (benchmark vs fp32 mean diff 3.0e-3, max per-position 6.7e-2); AbLang2 fp32.",
            "Supervised protocol is nested outer-5fold with inner LogisticRegressionCV C selection; ID CV = OOF AUROC. C is re-selected per outer fold; final refit uses C selected on full training set. Not a fully independent outer test (time-boxed; disclosed).",
            "GDPa1-trained probes: GDPa1_ALL references are ID-CV OOF, not OOD; GDPa1_STRICT_UNSEEN is excluded for GDPa1-trained models (in training). Jain-trained: GDPa1_STRICT_UNSEEN is OOD.",
            "VHH_library160 is a label-blind random sample of a FACS library (not an official held-out panel); index48 has no binary label (continuous PSR only). VHH MPNN/Sol filled for 204 scored VHH (208 PDBs incl 4 H3-regex-excluded).",
            "Kappa/lambda: GDPa1 lambda n=29 (20 pos), GDPa3 lambda n=40 (10 pos); subgroup CIs wide and delta p-values descriptive, no multiplicity correction.",
            "Fig6: n=20 paired antibodies; WT/5-mut refolds are ABodyBuilder2 single-model predictions; naturalness delta is a sequence-level LM preference, not an experimental stability measurement.",
            "Bootstrap/permutation p-values are descriptive; minimum nonzero permutation p = 1/5001; paired sign p may be 0 (reported as 0, means < 2/5000).",
            "VHH MPNN fill: 4 H3-regex-excluded VHH (LIB_030/111/130/152) scored in task_g1_vhh_mpnn.csv but have no ECHO/label row and are not in the 204-row analysis table.",
        ],
    }
    C.OUT.mkdir(parents=True, exist_ok=True)
    runinfo = {}
    for k in ["task_g1_esm650_run.json", "task_g1_ablang2_run.json", "task_g1_vhh_mpnn_summary.json"]:
        p = C.OUT / k
        if p.exists():
            try:
                runinfo[k] = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                runinfo[k] = {"load_error": str(e)}
    summary["provenance_run_jsons"] = runinfo
    if "task_g1_ablang2_run.json" in runinfo:
        summary["data"]["n_unique_pairs_ablang2"] = runinfo["task_g1_ablang2_run.json"].get("n_unique_pairs")

    def _jsonable(o):
        if isinstance(o, dict):
            return {str(k): _jsonable(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_jsonable(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, float):
            return None if not np.isfinite(o) else o
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, pd.Timestamp):
            return str(o)
        return o

    (C.OUT / "task_g1_summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    C.assert_core("end")
    C.log(f"G1 analysis COMPLETE bench={len(bench)} paired={len(paired)} kl={len(kl)} fig6={len(fig6)} corr={len(corr)} seconds={time.time()-T0:.1f}")


if __name__ == "__main__":
    main()
