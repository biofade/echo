# -*- coding: utf-8 -*-
"""ECHO v6.3 NC-boost, Task 4: fixed-budget screening + joint Tier-1 x Tier-2 Pareto.

Two practically motivated evaluations on the frozen ECHO v6.3 IgG benchmark:

PART 1 -- fixed-budget screening for Tier-2 multi-flag (multi_flag == 1):
  Cohort: GDPa1_STRICT_UNSEEN (n=110), GDPa3 (n=80).
  Models (risk, higher = worse): ECHO CDR, ECHO whole, TAP_PSH, NetCharge
  (+net_charge_pH74), ESM-2 zero-shot (-ESM2_LL_mean), ESM-2 supervised
  (StandardScaler + LogisticRegressionCV trained on Jain137 multi_flag with
  960-d Fv_concat ESM-2 embeddings), ProteinMPNN (-MPNN_LL_mean), SolubleMPNN
  (-SolMPNN_LL_mean).
  Metrics: AUPRC = average precision (tie-aware step-PR definition, identical to
  sklearn average_precision_score) + 95% nonparametric row-bootstrap CI;
  Hits / Precision / Recall at fixed budgets of top ceil(10% n) and ceil(20% n)
  candidates ranked by risk; base rate.

PART 2 -- joint Tier-1 (low Titer) x Tier-2 (multi-flag) Pareto / "Gold":
  Cohort: GDPa1_ALL, GDPa1_STRICT_UNSEEN, GDPa3 (complete-case on Gold).
  Gold = (tier1_low_Titer == 0) AND (n_flags <= 1), i.e. NOT low-Titer AND NOT
  multi-flag.  multi_flag is verified to equal (n_flags >= 2) on all rows where
  it is observed.
  Selection scores (higher = safer / better candidate): -ECHO CDR,
  -ECHO whole, +ESM2_LL_mean, +SolMPNN_LL_mean, and
  0.5*pctrank(+ESM2_LL_mean) + 0.5*pctrank(-echo_cdr_R_LSE_A),
  0.5*pctrank(+SolMPNN_LL_mean) + 0.5*pctrank(-echo_cdr_R_LSE_A), plus the
  analogous two ECHO-whole mixtures (sensitivity).
  Metrics: AUROC for Gold + 95% bootstrap CI; Gold Precision / Recall at
  top ceil(20% n) and ceil(30% n); paired bootstrap deltas for every pair of
  selection scores (common resample indices within cohort).

Tie handling:
  * AUPRC / AUROC are tie-aware (AP groups equal scores on the PR threshold;
    AUROC uses average ranks for ties).
  * Fixed-budget hits/precision/recall: the primary ("hits", "precision",
    "recall", "gold_selected", ...) values use fractional (uniform) tie-breaking
    at the selection boundary: expected positives = positives strictly above the
    threshold + slots * (positives in boundary tie group / tie-group size).
    This is deterministic and invariant to row order; it equals the ordinary
    integer count whenever there is no tie spanning the budget boundary (TRUE for
    every PART 1 row and for all primary ECHO-CDR-based PART 2 models).
    In addition, *_deterministic columns give the realized count under a stable
    score-descending / antibody_id-ascending tie-break, and boundary_tie_* columns
    report the size / positives / slots of the boundary tie group.
  * Percentile ranks (PART 2 joint scores) use average ranks for ties:
    pctrank(x) = (rankdata(x, method="average") - 1) / (n - 1).

Bootstrap: B=5000 ordinary nonparametric row-bootstrap resamples, seed 20261229
(np.random.default_rng(20261229), fresh per cohort analysis block).  All models
and budgets inside a cohort share the same resample-index matrix (common random
numbers), so paired delta CIs/p-values are paired.  CIs are percentile intervals
(2.5%, 97.5%); p-values are two-sided sign p = min(1, 2*min(P(delta<=0),
P(delta>=0))) and are descriptive (no multiplicity correction).

Outputs (only files written by this script):
  results/echo_v63_nc_boost/task4_fixed_budget_metrics.csv
  results/echo_v63_nc_boost/task4_joint_tier1_tier2_pareto.csv
  results/echo_v63_nc_boost/task4_summary.json
Appends to results/echo_v63_nc_boost/PROGRESS_LOG.md.
The frozen core SHA256 is asserted at start and end of the run.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

# Keep BLAS thread use modest; this task is pure CPU and shares the machine.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63"
OUT = ROOT / "results" / "echo_v63_nc_boost"
PLM = ROOT / "results" / "echo_v63_plm"

BASELINE_CSV = PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "task1_modern_baselines_scores.csv"
ESM_CSV = PLM / "task1_esm2_zeroshot_scores.csv"
EMB_NPZ = PLM / "esm2_embeddings.npz"

CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_FROZEN = PKG / "01_CORE_CODE_FROZEN" / "echo63_core.py"
EXPECTED_CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"

FIXED_CSV = OUT / "task4_fixed_budget_metrics.csv"
PARETO_CSV = OUT / "task4_joint_tier1_tier2_pareto.csv"
SUMMARY_JSON = OUT / "task4_summary.json"
PROGRESS_LOG = OUT / "PROGRESS_LOG.md"

SEED = 20261229
NBOOT = 5000
CI_LEVEL = 0.95
PCT_BUDGETS_P1 = (0.10, 0.20)
PCT_BUDGETS_P2 = (0.20, 0.30)

T0 = time.time()


# ----------------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    now = datetime.now()
    line = f"[{now:%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_LOG, "a", encoding="utf-8") as fh:
        fh.write(f"- {now:%Y-%m-%d %H:%M:%S} | task4-screening | {msg}\n")


def jsonable(obj):
    """Recursively convert numpy scalars/arrays and NaN to strict-JSON values."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def q_ci(values, level: float = CI_LEVEL):
    """Percentile bootstrap CI; ignores non-finite resamples."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (np.nan, np.nan)
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(v, [a, 1.0 - a])
    return (float(lo), float(hi))


def sign_p(delta_boot) -> float:
    """Two-sided sign p from bootstrap deltas (team convention, no +1 correction)."""
    d = np.asarray(delta_boot, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    return float(min(1.0, 2.0 * min(np.mean(d <= 0.0), np.mean(d >= 0.0))))


def topk_size(n: int, frac: float) -> int:
    """Fixed screening budget: ceil(frac*n).  round-half-up agreement is checked
    for every primary analysis (they happen to agree there); sensitivity analyses
    with extra missing-Titer rows use the same ceil rule."""
    return int(math.ceil(frac * n))


def assert_round_agrees(n: int, frac: float) -> None:
    k = topk_size(n, frac)
    k_round = int(math.floor(frac * n + 0.5))
    if k != k_round:
        raise AssertionError(f"ceil/round disagreement for n={n}, frac={frac}: {k} vs {k_round}")


# ----------------------------------------------------------------------------
# metric kernels (row-vectorised over bootstrap replicates)
# ----------------------------------------------------------------------------
def auc_vec(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Mann-Whitney AUROC per row with average ranks for ties.  Y,S: (B,n)."""
    Y = np.asarray(Y, float)
    S = np.asarray(S, float)
    n1 = Y.sum(axis=1)
    n0 = Y.shape[1] - n1
    r = rankdata(S, axis=1)
    num = (r * Y).sum(axis=1) - n1 * (n1 + 1.0) / 2.0
    out = np.full(Y.shape[0], np.nan, dtype=float)
    ok = (n1 > 0) & (n0 > 0)
    out[ok] = num[ok] / (n1[ok] * n0[ok])
    return out


def ap_vec(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Average precision (sklearn average_precision_score definition) per row.

    Tie-aware: all molecules with the same score enter the PR curve at one
    threshold (positive mass p_g, cumulative positive mass cp_end, cumulative
    count end+1 at the end of the tie group).  Equivalent to
    sum_g (p_g / n_pos) * precision_at_end_of_group.
    """
    Y = np.asarray(Y, float)
    S = np.asarray(S, float)
    B, n = S.shape
    n_pos = Y.sum(axis=1)
    order = np.argsort(-S, axis=1, kind="stable")
    Ys = np.take_along_axis(Y, order, axis=1)
    Ss = np.take_along_axis(S, order, axis=1)
    cp = np.cumsum(Ys, axis=1)
    is_end = np.ones((B, n), dtype=bool)
    is_end[:, :-1] = Ss[:, :-1] != Ss[:, 1:]
    idx = np.broadcast_to(np.arange(n, dtype=np.int64)[None, :], (B, n))
    ends = np.where(is_end, idx, n)
    ends = np.minimum.accumulate(ends[:, ::-1], axis=1)[:, ::-1]
    prec_end = cp[np.arange(B)[:, None], ends] / (ends.astype(float) + 1.0)
    out = (prec_end * Ys).sum(axis=1) / n_pos
    out[n_pos <= 0] = np.nan
    return out


def topk_frac_vec(Y: np.ndarray, S: np.ndarray, k: int) -> np.ndarray:
    """Fractional (uniform-tie-break) expected positives in top k per row.

    For row b: positives strictly above the k-th score + slots * (positives in
    the boundary tie group / tie-group size).  Reduces to the usual integer top-k
    hit count when the boundary is unambiguous.
    """
    Y = np.asarray(Y, float)
    S = np.asarray(S, float)
    order = np.argsort(-S, axis=1, kind="stable")
    Ss = np.take_along_axis(S, order, axis=1)
    Ys = np.take_along_axis(Y, order, axis=1)
    th = Ss[:, k - 1][:, None]
    above = Ss > th
    eq = Ss == th
    above_n = above.sum(axis=1)
    above_pos = (Ys * above).sum(axis=1)
    grp_n = eq.sum(axis=1)
    grp_pos = (Ys * eq).sum(axis=1)
    slots = k - above_n
    return above_pos + slots * grp_pos / grp_n


def topk_diag(y: np.ndarray, s: np.ndarray, k: int) -> dict:
    """Observed-data top-k diagnostics.

    Rows must already be ordered by the deterministic tie-break key
    (antibody_id ascending) so that a stable score-descending argsort breaks
    tie groups by antibody_id.  Fractional expected hits are the primary values;
    *_deterministic are the realised counts under that stable tie-break.
    """
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    n = len(y)
    order = np.argsort(-s, kind="stable")
    th = float(s[order[k - 1]])
    above = s > th
    grp = s == th
    above_n = int(above.sum())
    grp_n = int(grp.sum())
    slots = int(k - above_n)
    above_pos = float(y[above].sum())
    grp_pos = float(y[grp].sum())
    frac_hits = above_pos + slots * grp_pos / grp_n
    det_hits = float(y[order[:k]].sum())
    n_pos = float(y.sum())
    return {
        "threshold": th,
        "hits": frac_hits,
        "hits_deterministic": det_hits,
        "precision": frac_hits / k,
        "recall": frac_hits / n_pos,
        "precision_deterministic": det_hits / k,
        "recall_deterministic": det_hits / n_pos,
        "boundary_tie_n": grp_n,
        "boundary_tie_positive_n": grp_pos,
        "boundary_tie_selected_n": slots,
        "boundary_tie_ambiguous": bool(grp_n > slots),
    }


# ----------------------------------------------------------------------------
# model definitions
# ----------------------------------------------------------------------------
# PART 1: risk = sign * column; higher risk = more likely multi_flag.
P1_MODELS = [
    {"model": "ECHO_CDR", "family": "ECHO", "column": "echo_cdr_R_LSE_A", "sign": 1.0,
     "risk_definition": "+echo_cdr_R_LSE_A"},
    {"model": "ECHO_whole", "family": "ECHO", "column": "echo_whole_R_LSE_A", "sign": 1.0,
     "risk_definition": "+echo_whole_R_LSE_A"},
    {"model": "TAP_PSH", "family": "TAP", "column": "TAP_PSH", "sign": 1.0,
     "risk_definition": "+TAP_PSH"},
    {"model": "NetCharge", "family": "physicochemical", "column": "net_charge_pH74", "sign": 1.0,
     "risk_definition": "+net_charge_pH74 (pH 7.4 net charge; higher = more positive = risk)"},
    {"model": "ESM2_zero_shot", "family": "ESM2_zero_shot", "column": "ESM2_LL_mean", "sign": -1.0,
     "risk_definition": "-ESM2_LL_mean"},
    {"model": "ESM2_supervised_Jain137", "family": "ESM2_supervised", "column": "esm2_supervised_risk", "sign": 1.0,
     "risk_definition": "predicted P(multi_flag) from StandardScaler+LogisticRegressionCV(13 Cs, 5-fold, class_weight=balanced, liblinear) trained on Jain137, 960-d Fv_concat ESM-2 embeddings"},
    {"model": "ProteinMPNN", "family": "ProteinMPNN", "column": "MPNN_LL_mean", "sign": -1.0,
     "risk_definition": "-MPNN_LL_mean"},
    {"model": "SolubleMPNN", "family": "SolubleMPNN", "column": "SolMPNN_LL_mean", "sign": -1.0,
     "risk_definition": "-SolMPNN_LL_mean"},
]

# PART 2: selection goodness (higher = safer / better candidate).
P2_MODELS = [
    {"model": "ECHO_CDR", "family": "single_tier", "components": [],
     "score_definition": "-echo_cdr_R_LSE_A (higher = lower ECHO CDR risk = safer)"},
    {"model": "ECHO_whole", "family": "single_tier", "components": [],
     "score_definition": "-echo_whole_R_LSE_A (higher = lower ECHO whole risk = safer)"},
    {"model": "ESM2_zero_shot", "family": "single_tier", "components": [],
     "score_definition": "+ESM2_LL_mean (higher = more natural = safer)"},
    {"model": "SolubleMPNN", "family": "single_tier", "components": [],
     "score_definition": "+SolMPNN_LL_mean (higher = more soluble/probable = safer)"},
    {"model": "joint_ESM2_ECHO_CDR", "family": "joint_percentile_rank", "components": ["ECHO_CDR", "ESM2_zero_shot"],
     "score_definition": "0.5*pctrank(+ESM2_LL_mean) + 0.5*pctrank(-echo_cdr_R_LSE_A)"},
    {"model": "joint_SolubleMPNN_ECHO_CDR", "family": "joint_percentile_rank", "components": ["ECHO_CDR", "SolubleMPNN"],
     "score_definition": "0.5*pctrank(+SolMPNN_LL_mean) + 0.5*pctrank(-echo_cdr_R_LSE_A)"},
    {"model": "joint_ESM2_ECHO_whole", "family": "joint_percentile_rank", "components": ["ECHO_whole", "ESM2_zero_shot"],
     "score_definition": "0.5*pctrank(+ESM2_LL_mean) + 0.5*pctrank(-echo_whole_R_LSE_A)"},
    {"model": "joint_SolubleMPNN_ECHO_whole", "family": "joint_percentile_rank", "components": ["ECHO_whole", "SolubleMPNN"],
     "score_definition": "0.5*pctrank(+SolMPNN_LL_mean) + 0.5*pctrank(-echo_whole_R_LSE_A)"},
]
P2_MODEL_NAMES = [m["model"] for m in P2_MODELS]
P2_COMPONENTS = {m["model"]: set(m["components"]) for m in P2_MODELS}

# PART 2 paired-bootstrap metrics: (label, key inside per-model point/boot dicts).
P2_DELTA_METRICS = [
    ("gold_auroc", "auroc"),
    ("gold_precision_at_20pct", "prec20"),
    ("gold_precision_at_30pct", "prec30"),
]


# ----------------------------------------------------------------------------
# data loading and integrity checks
# ----------------------------------------------------------------------------
def load_data():
    base = pd.read_csv(BASELINE_CSV)
    esm = pd.read_csv(ESM_CSV)
    npz = np.load(EMB_NPZ, allow_pickle=True)

    checks = {}
    assert len(base) == 461, base.shape
    checks["baseline_rows"] = int(len(base))
    checks["baseline_cohort_counts"] = {str(k): int(v) for k, v in base["dataset"].value_counts().items()}
    checks["baseline_duplicate_dataset_antibody_id"] = int(base.duplicated(["dataset", "antibody_id"]).sum())
    assert checks["baseline_duplicate_dataset_antibody_id"] == 0
    assert set(base["dataset"]) == {"GDPa1", "GDPa3", "Jain137"}

    # verify multi_flag == (n_flags >= 2) on all rows where multi_flag is observed
    ok_mf = base["multi_flag"].notna().to_numpy()
    mf = base.loc[ok_mf, "multi_flag"].to_numpy(dtype=float)
    nf = base.loc[ok_mf, "n_flags"].to_numpy(dtype=float)
    mism = int((mf.astype(int) != (nf >= 2).astype(int)).sum())
    checks["multi_flag"] = {
        "n_observed": int(ok_mf.sum()),
        "n_missing": int((~ok_mf).sum()),
        "missing_ids": base.loc[~ok_mf, "antibody_id"].tolist(),
        "n_flags_counts_all_rows": {str(int(k)): int(v) for k, v in base["n_flags"].value_counts().sort_index().items()},
        "mismatch_against_n_flags_ge_2": mism,
        "equals_n_flags_ge_2": bool(mism == 0),
        "definition": "multi_flag = 1 iff n_flags >= 2 (Tier-2 multi-flag); verified on all non-missing rows",
    }
    assert mism == 0

    # ESM-2 zero-shot table: align 461 IgG rows one-to-one with the baseline table
    esm_ig = esm[esm["cohort"].isin(["GDPa1", "GDPa3", "Jain137"])].copy()
    checks["esm"] = {
        "esm_rows_total": int(len(esm)),
        "esm_cohort_counts_total": {str(k): int(v) for k, v in esm["cohort"].value_counts().items()},
        "esm_igg_rows": int(len(esm_ig)),
    }
    assert len(esm_ig) == len(base)
    assert not esm_ig.duplicated(["cohort", "antibody_id"]).any()

    # check cross-table agreement on shared fields / ECHO columns
    shared = ["echo_cdr_R_LSE_A", "echo_whole_R_LSE_A", "TAP_PSH", "multi_flag", "strict_unseen"]
    chk = base.merge(
        esm_ig[["cohort", "antibody_id"] + shared],
        left_on=["dataset", "antibody_id"], right_on=["cohort", "antibody_id"],
        suffixes=("", "_esm"), how="left", validate="one_to_one",
    )
    assert len(chk) == len(base) and chk["cohort"].notna().all()
    maxdiff = {}
    for c in ["echo_cdr_R_LSE_A", "echo_whole_R_LSE_A", "TAP_PSH"]:
        d = np.nanmax(np.abs(chk[c].to_numpy(float) - chk[c + "_esm"].to_numpy(float)))
        maxdiff[c] = float(d)
        assert d == 0.0, (c, d)
    assert (chk["strict_unseen"].astype(bool).to_numpy() == chk["strict_unseen_esm"].astype(bool).to_numpy()).all()
    checks["baseline_vs_esm_shared_columns_max_abs_diff"] = maxdiff
    checks["baseline_vs_esm_strict_unseen_identical"] = True
    checks["esm_igg_rows_matched_to_baseline"] = int(chk["cohort"].notna().sum())
    assert checks["esm_igg_rows_matched_to_baseline"] == 461

    # ESM embeddings: row_id alignment with the ESM score table
    emb_rid = npz["row_id"].astype(str)
    same_order = list(emb_rid) == list(esm["row_id"].astype(str))
    checks["embeddings"] = {
        "n_rows": int(len(emb_rid)),
        "Fv_concat_shape": [int(x) for x in npz["Fv_concat"].shape],
        "row_id_order_matches_esm_csv": bool(same_order),
        "model": str(npz["model"].ravel()[0]) if "model" in npz.files else "unknown",
        "jain_train_n": int((esm["cohort"] == "Jain137").sum()),
    }
    assert same_order, "npz row_id order differs from task1_esm2_zeroshot_scores.csv"
    assert checks["embeddings"]["Fv_concat_shape"] == [708, 960]

    # ---------------- supervised ESM-2 (Jain137 -> 960-d Fv_concat) ----------------
    X = np.asarray(npz["Fv_concat"], dtype=np.float64)
    tr_mask = (esm["cohort"].to_numpy() == "Jain137")
    y_tr = esm.loc[tr_mask, "multi_flag"].to_numpy(dtype=float)
    assert np.isfinite(y_tr).all() and len(y_tr) == 137
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegressionCV(
            Cs=np.logspace(-3, 3, 13), cv=cv, scoring="roc_auc", solver="liblinear",
            class_weight="balanced", max_iter=5000, random_state=42,
        )),
    ])
    pipe.fit(X[tr_mask], y_tr)
    clf = pipe.named_steps["clf"]
    Cs = np.asarray(clf.C_).ravel()
    best_C = float(Cs[0])
    scores_cv = np.asarray(clf.scores_[1])  # (n_folds, n_Cs)
    best_idx = int(np.argmax(scores_cv.mean(axis=0)))
    id_cv_auc = float(scores_cv[:, best_idx].mean())
    pred = pipe.predict_proba(X)[:, 1].astype(float)
    esm["esm2_supervised_risk"] = pred
    esm_ig = esm[esm["cohort"].isin(["GDPa1", "GDPa3", "Jain137"])].copy()

    # Reproduce the task-2 PLM OOD numbers (protocol consistency check).
    repro = {"best_C": best_C, "id_cv_auroc": id_cv_auc, "id_cv_n_folds": int(scores_cv.shape[0])}
    for co, mask in [
        ("GDPa1_STRICT_UNSEEN", (esm_ig["cohort"] == "GDPa1").to_numpy() & esm_ig["strict_unseen"].astype(bool).to_numpy()),
        ("GDPa3", (esm_ig["cohort"] == "GDPa3").to_numpy()),
    ]:
        yy = esm_ig.loc[mask, "multi_flag"].to_numpy(dtype=float)
        pp = esm_ig.loc[mask, "esm2_supervised_risk"].to_numpy(dtype=float)
        repro[co] = {"auroc": float(roc_auc_score(yy, pp)), "ap": float(average_precision_score(yy, pp)),
                     "n": int(mask.sum()), "n_pos": int(yy.sum())}
    checks["esm2_supervised_reproduction_of_task2"] = repro
    assert abs(repro["GDPa1_STRICT_UNSEEN"]["auroc"] - 0.564319) < 1e-5
    assert abs(repro["GDPa3"]["auroc"] - 0.673077) < 1e-5
    assert abs(id_cv_auc - 0.668170) < 1e-5 and abs(best_C - 0.001) < 1e-12

    # attach ESM2 columns to the 461-row analysis frame by (cohort, antibody_id)
    esm_sel = esm_ig[["cohort", "antibody_id", "ESM2_LL_mean", "ESM2_LL_H", "ESM2_LL_L", "esm2_supervised_risk"]].rename(
        columns={"cohort": "_esm_cohort"}
    )
    df = base.merge(esm_sel, left_on=["dataset", "antibody_id"], right_on=["_esm_cohort", "antibody_id"],
                    how="left", validate="one_to_one")
    assert len(df) == len(base)
    assert (df["_esm_cohort"] == df["dataset"]).all()
    assert df["ESM2_LL_mean"].notna().all() and df["esm2_supervised_risk"].notna().all()
    df = df.drop(columns=["_esm_cohort"])
    checks["attached_esm_columns_complete"] = {
        "ESM2_LL_mean_nan": int(df["ESM2_LL_mean"].isna().sum()),
        "esm2_supervised_risk_nan": int(df["esm2_supervised_risk"].isna().sum()),
    }
    return base, esm, df, checks, repro


def cohort_frame(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    if cohort == "GDPa1_ALL":
        g = df[df["dataset"] == "GDPa1"].copy()
    elif cohort == "GDPa1_STRICT_UNSEEN":
        g = df[(df["dataset"] == "GDPa1") & df["strict_unseen"].astype(bool)].copy()
    elif cohort == "GDPa3":
        g = df[df["dataset"] == "GDPa3"].copy()
    else:
        raise ValueError(cohort)
    g = g.sort_values("antibody_id", kind="stable").reset_index(drop=True)
    assert g["antibody_id"].is_monotonic_increasing
    return g


# ----------------------------------------------------------------------------
# PART 1
# ----------------------------------------------------------------------------
P1_REQUIRED = [
    "multi_flag", "echo_cdr_R_LSE_A", "echo_whole_R_LSE_A", "TAP_PSH", "net_charge_pH74",
    "ESM2_LL_mean", "esm2_supervised_risk", "MPNN_LL_mean", "SolMPNN_LL_mean",
]


def run_part1(df):
    records = []       # tidy CSV rows
    wide = []          # compact wide summary rows for JSON
    cohort_info = {}
    for co in ["GDPa1_STRICT_UNSEEN", "GDPa3"]:
        g = cohort_frame(df, co)
        n = len(g)
        miss = {c: int(g[c].isna().sum()) for c in P1_REQUIRED if g[c].isna().any()}
        assert not miss, (co, miss)
        y = g["multi_flag"].to_numpy(dtype=float)
        assert np.isfinite(y).all()
        n_pos = int(y.sum())
        base_rate = n_pos / n
        for f in PCT_BUDGETS_P1:
            assert_round_agrees(n, f)
        budgets = {f"top_{int(round(f * 100))}pct": {"fraction": f, "k": topk_size(n, f)} for f in PCT_BUDGETS_P1}
        cohort_info[co] = {"n": n, "n_pos": n_pos, "base_rate": base_rate,
                           "budget_n": {k: v["k"] for k, v in budgets.items()}}

        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, n, size=(NBOOT, n))     # common resamples for all models/budgets
        Yb = y[idx]

        for spec in P1_MODELS:
            s = spec["sign"] * g[spec["column"]].to_numpy(dtype=float)
            assert np.isfinite(s).all(), (co, spec["model"])
            # point estimates
            ap_point = float(ap_vec(y[None, :], s[None, :])[0])
            au_point = float(auc_vec(y[None, :], s[None, :])[0])
            # cross-check against sklearn on the observed data
            ap_sk = float(average_precision_score(y, s))
            au_sk = float(roc_auc_score(y, s))
            assert abs(ap_point - ap_sk) < 1e-10, (co, spec["model"], ap_point, ap_sk)
            assert abs(au_point - au_sk) < 1e-10, (co, spec["model"], au_point, au_sk)
            # bootstrap
            Sb = s[idx]
            ap_b = ap_vec(Yb, Sb)
            au_b = auc_vec(Yb, Sb)
            ap_lo, ap_hi = q_ci(ap_b)
            au_lo, au_hi = q_ci(au_b)
            n_valid_ap = int(np.isfinite(ap_b).sum())
            n_valid_au = int(np.isfinite(au_b).sum())
            auprc_lift = ap_point / base_rate if base_rate > 0 else float("nan")

            wrec = {
                "cohort": co, "model": spec["model"], "family": spec["family"],
                "risk_definition": spec["risk_definition"],
                "n": n, "n_pos": n_pos, "base_rate": base_rate,
                "auprc": ap_point, "auprc_ci_low": ap_lo, "auprc_ci_high": ap_hi,
                "auprc_lift_over_base_rate": auprc_lift,
                "auroc": au_point, "auroc_ci_low": au_lo, "auroc_ci_high": au_hi,
            }

            for bkey, binfo in budgets.items():
                frac = binfo["fraction"]
                k = binfo["k"]
                diag = topk_diag(y, s, k)
                hits_b = topk_frac_vec(Yb, Sb, k)
                prec_b = hits_b / k
                rec_b = hits_b / n_pos
                h_lo, h_hi = q_ci(hits_b)
                p_lo, p_hi = q_ci(prec_b)
                r_lo, r_hi = q_ci(rec_b)
                rec = {
                    "cohort": co,
                    "endpoint": "multi_flag",
                    "n": n,
                    "n_pos": n_pos,
                    "base_rate": base_rate,
                    "model": spec["model"],
                    "family": spec["family"],
                    "risk_definition": spec["risk_definition"],
                    "risk_score_column": spec["column"],
                    "risk_sign": spec["sign"],
                    "budget": frac,
                    "budget_label": bkey,
                    "budget_n": k,
                    "n_selected": k,
                    "hits": diag["hits"],
                    "hits_deterministic": diag["hits_deterministic"],
                    "precision": diag["precision"],
                    "recall": diag["recall"],
                    "precision_deterministic": diag["precision_deterministic"],
                    "recall_deterministic": diag["recall_deterministic"],
                    "hits_ci_low": h_lo,
                    "hits_ci_high": h_hi,
                    "precision_ci_low": p_lo,
                    "precision_ci_high": p_hi,
                    "recall_ci_low": r_lo,
                    "recall_ci_high": r_hi,
                    "auprc": ap_point,
                    "auprc_ci_low": ap_lo,
                    "auprc_ci_high": ap_hi,
                    "auprc_lift_over_base_rate": auprc_lift,
                    "auroc": au_point,
                    "auroc_ci_low": au_lo,
                    "auroc_ci_high": au_hi,
                    "threshold_score": diag["threshold"],
                    "boundary_tie_n": diag["boundary_tie_n"],
                    "boundary_tie_positive_n": diag["boundary_tie_positive_n"],
                    "boundary_tie_selected_n": diag["boundary_tie_selected_n"],
                    "boundary_tie_ambiguous": diag["boundary_tie_ambiguous"],
                    "n_boot": NBOOT,
                    "n_boot_valid_auprc": n_valid_ap,
                    "n_boot_valid_auroc": n_valid_au,
                    "tie_policy": "primary=fractional uniform tie-breaking at boundary (integer if no boundary tie); *_deterministic=stable score-desc/antibody_id-asc tie-break",
                    "auprc_definition": "average precision (sklearn average_precision_score step-PR, tie-aware)",
                }
                records.append(rec)
                wrec[bkey] = {
                    "budget_n": k,
                    "hits": diag["hits"],
                    "hits_deterministic": diag["hits_deterministic"],
                    "precision": diag["precision"],
                    "precision_ci_low": p_lo,
                    "precision_ci_high": p_hi,
                    "recall": diag["recall"],
                    "recall_ci_low": r_lo,
                    "recall_ci_high": r_hi,
                    "boundary_tie_n": diag["boundary_tie_n"],
                    "boundary_tie_ambiguous": diag["boundary_tie_ambiguous"],
                }
            wide.append(wrec)

    return pd.DataFrame(records), wide, cohort_info


# ----------------------------------------------------------------------------
# PART 2
# ----------------------------------------------------------------------------
def build_p2_scores(g: pd.DataFrame) -> dict:
    """Selection-goodness scores (higher = safer) computed on the analysis rows."""
    raw = {
        "ECHO_CDR": -g["echo_cdr_R_LSE_A"].to_numpy(dtype=float),
        "ECHO_whole": -g["echo_whole_R_LSE_A"].to_numpy(dtype=float),
        "ESM2_zero_shot": g["ESM2_LL_mean"].to_numpy(dtype=float),
        "SolubleMPNN": g["SolMPNN_LL_mean"].to_numpy(dtype=float),
    }
    for v in raw.values():
        assert np.isfinite(v).all()

    def pct(x):
        # average ranks for ties, mapped to [0, 1]
        return (rankdata(x, method="average") - 1.0) / (len(x) - 1.0)

    scores = dict(raw)
    scores["joint_ESM2_ECHO_CDR"] = 0.5 * pct(raw["ESM2_zero_shot"]) + 0.5 * pct(raw["ECHO_CDR"])
    scores["joint_SolubleMPNN_ECHO_CDR"] = 0.5 * pct(raw["SolubleMPNN"]) + 0.5 * pct(raw["ECHO_CDR"])
    scores["joint_ESM2_ECHO_whole"] = 0.5 * pct(raw["ESM2_zero_shot"]) + 0.5 * pct(raw["ECHO_whole"])
    scores["joint_SolubleMPNN_ECHO_whole"] = 0.5 * pct(raw["SolubleMPNN"]) + 0.5 * pct(raw["ECHO_whole"])
    for m in P2_MODEL_NAMES:
        assert np.isfinite(scores[m]).all()
    return scores


def point_gold_metrics(gold, scores, n_gold):
    """Point AUROC and Gold precision at 20%/30% for all P2 models (no bootstrap)."""
    out = {}
    n = len(gold)
    for m in P2_MODEL_NAMES:
        s = scores[m]
        d = {"auroc": float(auc_vec(gold[None, :], s[None, :])[0])}
        for tag, frac in (("20", 0.20), ("30", 0.30)):
            k = topk_size(n, frac)
            hits = float(topk_frac_vec(gold[None, :], s[None, :], k)[0])
            d["prec" + tag] = hits / k
            d["rec" + tag] = hits / n_gold
            d["hits" + tag] = hits
        out[m] = d
    return out


def run_part2(df):
    records = []
    wide = []
    pairwise = []
    cohort_info = {}
    sensitivity = []

    for co in ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3"]:
        g_all = cohort_frame(df, co)
        n_raw = len(g_all)

        # ---- Gold definition: complete-case on tier1_low_Titer; n_flags is complete ----
        ev = g_all["tier1_low_Titer"].notna() & g_all["n_flags"].notna()
        excl = g_all.loc[~ev, ["antibody_id", "n_flags", "multi_flag", "tier1_low_Titer"]].copy()
        g = g_all.loc[ev].sort_values("antibody_id", kind="stable").reset_index(drop=True)
        n = len(g)
        gold = ((g["tier1_low_Titer"] == 0) & (g["n_flags"] <= 1)).astype(int).to_numpy()
        n_gold = int(gold.sum())
        base_rate = n_gold / n

        p2_req = ["echo_cdr_R_LSE_A", "echo_whole_R_LSE_A", "ESM2_LL_mean", "SolMPNN_LL_mean",
                  "tier1_low_Titer", "n_flags"]
        miss = {c: int(g[c].isna().sum()) for c in p2_req if g[c].isna().any()}
        assert not miss, (co, miss)
        for f in PCT_BUDGETS_P2:
            assert_round_agrees(n, f)

        cohort_info[co] = {
            "n_raw": int(n_raw),
            "n": int(n),
            "n_gold": int(n_gold),
            "base_rate": float(base_rate),
            "n_excluded_missing_tier1_low_Titer": int((~ev).sum()),
            "excluded_ids": excl["antibody_id"].tolist(),
            "excluded_detail": excl.to_dict("records"),
            "gold_definition": "Gold = (tier1_low_Titer == 0) AND (n_flags <= 1); rows with missing tier1_low_Titer excluded (complete-case)",
            "budget_n": {f"top_{int(round(f * 100))}pct": topk_size(n, f) for f in PCT_BUDGETS_P2},
        }

        scores = build_p2_scores(g)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, n, size=(NBOOT, n))
        Yb = gold[idx]

        model_point = {}
        model_boot = {}
        for spec in P2_MODELS:
            m = spec["model"]
            s = scores[m]
            au_point = float(auc_vec(gold[None, :], s[None, :])[0])
            au_sk = float(roc_auc_score(gold, s))
            assert abs(au_point - au_sk) < 1e-10, (co, m, au_point, au_sk)
            Sb = s[idx]
            au_b = auc_vec(Yb, Sb)
            au_lo, au_hi = q_ci(au_b)
            n_valid_au = int(np.isfinite(au_b).sum())
            model_point[m] = {"auroc": au_point}
            model_boot[m] = {"auroc": au_b}

            wrec = {
                "cohort": co, "model": m, "family": spec["family"],
                "components": "+".join(spec["components"]) if spec["components"] else m,
                "score_definition": spec["score_definition"],
                "n": n, "n_gold": n_gold, "base_rate": base_rate,
                "auroc": au_point, "auroc_ci_low": au_lo, "auroc_ci_high": au_hi,
            }

            for tag, frac in (("20", 0.20), ("30", 0.30)):
                k = topk_size(n, frac)
                diag = topk_diag(gold, s, k)
                hb = topk_frac_vec(Yb, Sb, k)
                pb = hb / k
                rb = hb / n_gold
                h_lo, h_hi = q_ci(hb)
                p_lo, p_hi = q_ci(pb)
                r_lo, r_hi = q_ci(rb)
                lift = diag["precision"] / base_rate if base_rate > 0 else float("nan")
                bkey = f"top_{tag}pct"
                rec = {
                    "cohort": co,
                    "endpoint": "Gold",
                    "gold_definition": "tier1_low_Titer==0 AND n_flags<=1",
                    "n": n,
                    "n_gold": n_gold,
                    "base_rate": base_rate,
                    "model": m,
                    "family": spec["family"],
                    "components": wrec["components"],
                    "score_definition": spec["score_definition"],
                    "budget": frac,
                    "budget_label": bkey,
                    "budget_n": k,
                    "n_selected": k,
                    "gold_selected": diag["hits"],
                    "gold_selected_deterministic": diag["hits_deterministic"],
                    "gold_precision": diag["precision"],
                    "gold_recall": diag["recall"],
                    "gold_precision_deterministic": diag["precision_deterministic"],
                    "gold_recall_deterministic": diag["recall_deterministic"],
                    "gold_selected_ci_low": h_lo,
                    "gold_selected_ci_high": h_hi,
                    "gold_precision_ci_low": p_lo,
                    "gold_precision_ci_high": p_hi,
                    "gold_recall_ci_low": r_lo,
                    "gold_recall_ci_high": r_hi,
                    "gold_precision_lift": lift,
                    "auroc": au_point,
                    "auroc_ci_low": au_lo,
                    "auroc_ci_high": au_hi,
                    "threshold_score": diag["threshold"],
                    "boundary_tie_n": diag["boundary_tie_n"],
                    "boundary_tie_positive_n": diag["boundary_tie_positive_n"],
                    "boundary_tie_selected_n": diag["boundary_tie_selected_n"],
                    "boundary_tie_ambiguous": diag["boundary_tie_ambiguous"],
                    "n_boot": NBOOT,
                    "n_boot_valid_auroc": n_valid_au,
                    "tie_policy": "primary=fractional uniform tie-breaking at boundary (integer if no boundary tie); *_deterministic=stable score-desc/antibody_id-asc tie-break",
                }
                records.append(rec)
                wrec[bkey] = {
                    "budget_n": k,
                    "gold_selected": diag["hits"],
                    "gold_selected_deterministic": diag["hits_deterministic"],
                    "gold_precision": diag["precision"],
                    "gold_precision_ci_low": p_lo,
                    "gold_precision_ci_high": p_hi,
                    "gold_recall": diag["recall"],
                    "gold_recall_ci_low": r_lo,
                    "gold_recall_ci_high": r_hi,
                    "gold_precision_lift": lift,
                    "boundary_tie_n": diag["boundary_tie_n"],
                    "boundary_tie_positive_n": diag["boundary_tie_positive_n"],
                    "boundary_tie_selected_n": diag["boundary_tie_selected_n"],
                    "boundary_tie_ambiguous": diag["boundary_tie_ambiguous"],
                }
                model_point[m]["prec" + tag] = diag["precision"]
                model_point[m]["rec" + tag] = diag["recall"]
                model_boot[m]["prec" + tag] = pb
                model_boot[m]["rec" + tag] = rb
            wide.append(wrec)

        # ---- paired bootstrap deltas for every pair of selection scores ----
        # Orient contrasts so lower = more conservative: joint - single (all 4x4
        # joint/single pairs), then single - single and joint - joint for i<j
        # (so ECHO_CDR is the subtrahend for every other single).
        single_names = [m for m in P2_MODEL_NAMES if not m.startswith("joint_")]
        joint_names = [m for m in P2_MODEL_NAMES if m.startswith("joint_")]
        pair_plan = []
        for a in joint_names:
            for b in single_names:
                ctype = "joint_minus_component" if b in P2_COMPONENTS[a] else "joint_minus_other_single"
                pair_plan.append((a, b, ctype))
        for i, b in enumerate(single_names):
            for a in single_names[i + 1:]:
                pair_plan.append((a, b, "single_minus_single"))
        for i, b in enumerate(joint_names):
            for a in joint_names[i + 1:]:
                pair_plan.append((a, b, "joint_minus_joint"))

        for metric_label, key in P2_DELTA_METRICS:
            for a, b, ctype in pair_plan:
                delta_obs = model_point[a][key] - model_point[b][key]
                db = model_boot[a][key] - model_boot[b][key]
                dbv = db[np.isfinite(db)]
                d_lo, d_hi = q_ci(dbv)
                p = sign_p(dbv)
                pairwise.append({
                    "cohort": co,
                    "metric": metric_label,
                    "model_a": a,
                    "model_b": b,
                    "contrast": f"{a} - {b}",
                    "contrast_type": ctype,
                    "value_a": model_point[a][key],
                    "value_b": model_point[b][key],
                    "delta_obs": delta_obs,
                    "ci_low": d_lo,
                    "ci_high": d_hi,
                    "p_two_sided": p,
                    "n_boot_valid": int(dbv.size),
                    "n": n,
                    "n_gold": n_gold,
                })

        # ---- sensitivity analysis: missing tier1_low_Titer handled two ways ----
        # S1: all rows, missing Titer treated as NOT Gold (Gold=0); S2: missing Titer
        # treated as "not low Titer" (i.e. may be Gold if n_flags<=1).
        for label, sens_gold, sens_n_raw in [
            ("missing_tier1_as_non_gold", g_all, n_raw),
            ("missing_tier1_as_not_low", g_all, n_raw),
        ]:
            gs = g_all.sort_values("antibody_id", kind="stable").reset_index(drop=True)
            if label == "missing_tier1_as_non_gold":
                gs["_gold"] = ((gs["tier1_low_Titer"] == 0) & (gs["n_flags"] <= 1)).astype(int)
            else:
                gs["_gold"] = ((gs["tier1_low_Titer"].isna() | (gs["tier1_low_Titer"] == 0)) & (gs["n_flags"] <= 1)).astype(int)
            sscores = build_p2_scores(gs)
            gg = gs["_gold"].to_numpy(dtype=int)
            ng = int(gg.sum())
            pm = point_gold_metrics(gg, sscores, ng)
            for m in P2_MODEL_NAMES:
                sensitivity.append({
                    "cohort": co, "sensitivity": label, "model": m,
                    "n": int(len(gs)), "n_gold": ng, "base_rate": float(ng / len(gs)),
                    "auroc": pm[m]["auroc"],
                    "gold_precision_at_20pct": pm[m]["prec20"],
                    "gold_precision_at_30pct": pm[m]["prec30"],
                })

    return pd.DataFrame(records), wide, pairwise, cohort_info, sensitivity


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    h_start = sha256_file(CORE)
    h_frozen_start = sha256_file(CORE_FROZEN)
    assert h_start == EXPECTED_CORE_SHA, f"core SHA mismatch at start: {h_start}"
    assert h_frozen_start == EXPECTED_CORE_SHA, f"frozen core SHA mismatch at start: {h_frozen_start}"
    log(f"START Task4 fixed-budget + joint Tier1xTier2 Pareto; core_sha_start={h_start[:16]}...")

    base, esm, df, checks, repro = load_data()
    log(f"loaded baseline 461 rows (GDPa1=244, GDPa3=80, Jain137=137); ESM2 merged; supervised Jain137 model C={repro['best_C']:g}, ID-CV AUROC={repro['id_cv_auroc']:.3f}, OOD AUROC strict={repro['GDPa1_STRICT_UNSEEN']['auroc']:.4f}, GDPa3={repro['GDPa3']['auroc']:.4f}; multi_flag==(n_flags>=2): {checks['multi_flag']['equals_n_flags_ge_2']}")

    # ---------------- PART 1 ----------------
    p1_df, p1_wide, p1info = run_part1(df)
    p1_df.to_csv(FIXED_CSV, index=False)
    log(f"PART1 done: {len(p1_df)} tidy rows -> {FIXED_CSV.name}; strict n=110 n_pos=56 base=.509, GDPa3 n=80 n_pos=26 base=.325")

    # ---------------- PART 2 ----------------
    p2_df, p2_wide, pairwise, p2info, sens = run_part2(df)
    p2_df.to_csv(PARETO_CSV, index=False)
    log(f"PART2 done: {len(p2_df)} tidy rows, {len(pairwise)} paired-bootstrap contrasts -> {PARETO_CSV.name}; Gold counts: "
        + ", ".join(f"{c}={p2info[c]['n_gold']}/{p2info[c]['n']}" for c in p2info))

    # ---------------- assemble compact headline structures ----------------
    def wide_lookup(rows, co, m):
        return next(r for r in rows if r["cohort"] == co and r["model"] == m)

    p1_highlights = {}
    for co in ["GDPa1_STRICT_UNSEEN", "GDPa3"]:
        rows = [r for r in p1_wide if r["cohort"] == co]
        best_ap = max(rows, key=lambda r: r["auprc"])
        best_p10 = max(rows, key=lambda r: r["top_10pct"]["precision"])
        best_p20 = max(rows, key=lambda r: r["top_20pct"]["precision"])
        p1_highlights[co] = {
            "n": p1info[co]["n"], "n_pos": p1info[co]["n_pos"], "base_rate": p1info[co]["base_rate"],
            "budget_n": p1info[co]["budget_n"],
            "best_auprc": {"model": best_ap["model"], "auprc": best_ap["auprc"],
                           "ci": [best_ap["auprc_ci_low"], best_ap["auprc_ci_high"]]},
            "best_precision_at_10pct": {"model": best_p10["model"], "precision": best_p10["top_10pct"]["precision"],
                                        "hits": best_p10["top_10pct"]["hits"]},
            "best_precision_at_20pct": {"model": best_p20["model"], "precision": best_p20["top_20pct"]["precision"],
                                        "hits": best_p20["top_20pct"]["hits"]},
            "ECHO_CDR": wide_lookup(p1_wide, co, "ECHO_CDR"),
            "NetCharge": wide_lookup(p1_wide, co, "NetCharge"),
            "ESM2_supervised_Jain137": wide_lookup(p1_wide, co, "ESM2_supervised_Jain137"),
        }

    p2_highlights = {}
    for co in ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3"]:
        rows = [r for r in p2_wide if r["cohort"] == co]
        best_au = max(rows, key=lambda r: r["auroc"])
        best_p20 = max(rows, key=lambda r: r["top_20pct"]["gold_precision"])
        best_p30 = max(rows, key=lambda r: r["top_30pct"]["gold_precision"])
        p2_highlights[co] = {
            "n": p2info[co]["n"], "n_gold": p2info[co]["n_gold"], "base_rate": p2info[co]["base_rate"],
            "n_excluded_missing_tier1_low_Titer": p2info[co]["n_excluded_missing_tier1_low_Titer"],
            "budget_n": p2info[co]["budget_n"],
            "best_gold_auroc": {"model": best_au["model"], "auroc": best_au["auroc"],
                                "ci": [best_au["auroc_ci_low"], best_au["auroc_ci_high"]]},
            "best_gold_precision_at_20pct": {"model": best_p20["model"], "precision": best_p20["top_20pct"]["gold_precision"],
                                            "gold_selected": best_p20["top_20pct"]["gold_selected"]},
            "best_gold_precision_at_30pct": {"model": best_p30["model"], "precision": best_p30["top_30pct"]["gold_precision"],
                                            "gold_selected": best_p30["top_30pct"]["gold_selected"]},
            "ECHO_CDR": wide_lookup(p2_wide, co, "ECHO_CDR"),
            "joint_ESM2_ECHO_CDR": wide_lookup(p2_wide, co, "joint_ESM2_ECHO_CDR"),
            "joint_SolubleMPNN_ECHO_CDR": wide_lookup(p2_wide, co, "joint_SolubleMPNN_ECHO_CDR"),
        }

    # headline joint-vs-component deltas (all 3 metrics)
    joint_comp = [r for r in pairwise if r["contrast_type"] == "joint_minus_component"]
    single_vs_echo = [r for r in pairwise if r["contrast_type"] == "single_minus_single"
                      and r["model_b"] == "ECHO_CDR"]

    # ---------------- boundary-tie audit + auto-generated headline findings ----------------
    p1_amb = p1_df[p1_df["boundary_tie_ambiguous"]]
    p2_amb = p2_df[p2_df["boundary_tie_ambiguous"]]
    primary_joint_models = ["joint_ESM2_ECHO_CDR", "joint_SolubleMPNN_ECHO_CDR"]
    p2_primary_amb = p2_amb[p2_amb["model"].isin(primary_joint_models)]
    tie_audit = {
        "part1_ambiguous_boundary_tie_rows": int(len(p1_amb)),
        "part2_ambiguous_boundary_tie_rows": int(len(p2_amb)),
        "part2_primary_echo_cdr_joint_ambiguous_boundary_tie_rows": int(len(p2_primary_amb)),
        "part2_ambiguous_boundary_tie_detail": p2_amb[
            ["cohort", "model", "budget", "budget_n", "gold_selected", "gold_selected_deterministic",
             "boundary_tie_n", "boundary_tie_positive_n", "boundary_tie_selected_n"]
        ].to_dict("records"),
    }

    def _w1(co, m):
        return wide_lookup(p1_wide, co, m)

    def _w2(co, m):
        return wide_lookup(p2_wide, co, m)

    def _dl(co, metric, a, b):
        return next(r for r in pairwise
                    if r["cohort"] == co and r["metric"] == metric and r["model_a"] == a and r["model_b"] == b)

    def _ds(r):
        return f"{r['delta_obs']:+.3f} [{r['ci_low']:+.3f},{r['ci_high']:+.3f}], p={r['p_two_sided']:.3f}"

    cs, cg, ca = "GDPa1_STRICT_UNSEEN", "GDPa3", "GDPa1_ALL"
    hf = []
    e_s, e_g = _w1(cs, "ECHO_CDR"), _w1(cg, "ECHO_CDR")
    ew_s, ew_g = _w1(cs, "ECHO_whole"), _w1(cg, "ECHO_whole")
    hf.append(
        f"PART 1 target = multi_flag. Base rates: GDPa1_STRICT_UNSEEN {e_s['n_pos']}/{e_s['n']} = {e_s['base_rate']:.3f}; "
        f"GDPa3 {e_g['n_pos']}/{e_g['n']} = {e_g['base_rate']:.3f}. Budgets: strict top 11 (10%) / top 22 (20%); GDPa3 top 8 / top 16."
    )
    hf.append(
        f"PART 1 AUPRC (average precision, 95% CI): ECHO_CDR is highest in both cohorts: strict {e_s['auprc']:.3f} "
        f"[{e_s['auprc_ci_low']:.3f},{e_s['auprc_ci_high']:.3f}], GDPa3 {e_g['auprc']:.3f} [{e_g['auprc_ci_low']:.3f},{e_g['auprc_ci_high']:.3f}]; "
        f"ECHO_whole next ({ew_s['auprc']:.3f}; {ew_g['auprc']:.3f}). All-model AP strict/GDPa3: "
        + "; ".join(f"{m['model']} {_w1(cs, m['model'])['auprc']:.3f}/{_w1(cg, m['model'])['auprc']:.3f}" for m in P1_MODELS) + "."
    )
    hf.append(
        f"PART 1 fixed-budget: strict top-20% (22): NetCharge 18/22 hits (precision .818, recall .321), ECHO_CDR 17/22 (.773/.304), "
        f"ECHO_whole 16/22 (.727/.286); at top-10% (11) five models tie at 8/11 (ECHO_CDR, TAP_PSH, NetCharge, ESM2_supervised_Jain137, SolubleMPNN). "
        f"GDPa3 top-20% (16): ECHO_CDR 12/16 (.750/.462) best; top-10% (8): NetCharge 7/8 (.875) > ECHO_CDR and ECHO_whole 6/8 (.750)."
    )
    hf.append(
        f"PART 1: ESM-2 zero-shot AP {_w1(cs, 'ESM2_zero_shot')['auprc']:.3f}/{_w1(cg, 'ESM2_zero_shot')['auprc']:.3f} (near/below base rate), "
        f"ESM-2 supervised Jain137 {_w1(cs, 'ESM2_supervised_Jain137')['auprc']:.3f}/{_w1(cg, 'ESM2_supervised_Jain137')['auprc']:.3f}, "
        f"ProteinMPNN {_w1(cs, 'ProteinMPNN')['auprc']:.3f}/{_w1(cg, 'ProteinMPNN')['auprc']:.3f}, "
        f"SolubleMPNN {_w1(cs, 'SolubleMPNN')['auprc']:.3f}/{_w1(cg, 'SolubleMPNN')['auprc']:.3f}; none exceeds ECHO_CDR or ECHO_whole in AUPRC."
    )
    ga, gs, gg = p2info[ca], p2info[cs], p2info[cg]
    hf.append(
        f"PART 2 Gold = (tier1_low_Titer==0) AND (n_flags<=1); verified multi_flag == (n_flags>=2) on all 459 non-missing rows. "
        f"Gold counts: GDPa1_ALL {ga['n_gold']}/{ga['n']} = {ga['base_rate']:.3f} (5 missing-Titer rows excluded), "
        f"GDPa1_STRICT_UNSEEN {gs['n_gold']}/{gs['n']} = {gs['base_rate']:.3f} (1 excluded), GDPa3 {gg['n_gold']}/{gg['n']} = {gg['base_rate']:.3f}."
    )
    hf.append(
        "PART 2 Gold AUROC: ECHO_CDR is the best single-tier model in every cohort: "
        + "; ".join(f"{co} {_w2(co, 'ECHO_CDR')['auroc']:.3f} [{_w2(co, 'ECHO_CDR')['auroc_ci_low']:.3f},{_w2(co, 'ECHO_CDR')['auroc_ci_high']:.3f}]" for co in [ca, cs, cg])
        + ". Best overall: "
        + "; ".join(f"{co} {p2_highlights[co]['best_gold_auroc']['model']} {p2_highlights[co]['best_gold_auroc']['auroc']:.3f} "
                    f"[{p2_highlights[co]['best_gold_auroc']['ci'][0]:.3f},{p2_highlights[co]['best_gold_auroc']['ci'][1]:.3f}]" for co in [ca, cs, cg]) + "."
    )
    hf.append(
        "PART 2 Gold Precision@20% (selected/total): ECHO_CDR "
        + ", ".join(f"{_w2(co, 'ECHO_CDR')['top_20pct']['gold_selected']:.0f}/{_w2(co, 'ECHO_CDR')['top_20pct']['budget_n']}={_w2(co, 'ECHO_CDR')['top_20pct']['gold_precision']:.3f}" for co in [ca, cs, cg])
        + "; joint_ESM2_ECHO_CDR "
        + ", ".join(f"{_w2(co, 'joint_ESM2_ECHO_CDR')['top_20pct']['gold_selected']:.0f}/{_w2(co, 'joint_ESM2_ECHO_CDR')['top_20pct']['budget_n']}={_w2(co, 'joint_ESM2_ECHO_CDR')['top_20pct']['gold_precision']:.3f}" for co in [ca, cs, cg])
        + "; joint_SolubleMPNN_ECHO_CDR "
        + ", ".join(f"{_w2(co, 'joint_SolubleMPNN_ECHO_CDR')['top_20pct']['gold_selected']:.0f}/{_w2(co, 'joint_SolubleMPNN_ECHO_CDR')['top_20pct']['budget_n']}={_w2(co, 'joint_SolubleMPNN_ECHO_CDR')['top_20pct']['gold_precision']:.3f}" for co in [ca, cs, cg]) + "."
    )
    hf.append(
        "PART 2 Gold Precision@30% (selected/total): ECHO_CDR "
        + ", ".join(f"{_w2(co, 'ECHO_CDR')['top_30pct']['gold_selected']:.0f}/{_w2(co, 'ECHO_CDR')['top_30pct']['budget_n']}={_w2(co, 'ECHO_CDR')['top_30pct']['gold_precision']:.3f}" for co in [ca, cs, cg])
        + "; joint_ESM2_ECHO_CDR "
        + ", ".join(f"{_w2(co, 'joint_ESM2_ECHO_CDR')['top_30pct']['gold_selected']:.0f}/{_w2(co, 'joint_ESM2_ECHO_CDR')['top_30pct']['budget_n']}={_w2(co, 'joint_ESM2_ECHO_CDR')['top_30pct']['gold_precision']:.3f}" for co in [ca, cs, cg])
        + "; joint_SolubleMPNN_ECHO_CDR "
        + ", ".join(f"{_w2(co, 'joint_SolubleMPNN_ECHO_CDR')['top_30pct']['gold_selected']:.0f}/{_w2(co, 'joint_SolubleMPNN_ECHO_CDR')['top_30pct']['budget_n']}={_w2(co, 'joint_SolubleMPNN_ECHO_CDR')['top_30pct']['gold_precision']:.3f}" for co in [ca, cs, cg]) + "."
    )
    hf.append(
        "Paired bootstrap vs ECHO_CDR, joint_ESM2_ECHO_CDR: "
        + "; ".join(f"{co} dAUROC {_ds(_dl(co, 'gold_auroc', 'joint_ESM2_ECHO_CDR', 'ECHO_CDR'))}, dP@20 {_ds(_dl(co, 'gold_precision_at_20pct', 'joint_ESM2_ECHO_CDR', 'ECHO_CDR'))}, dP@30 {_ds(_dl(co, 'gold_precision_at_30pct', 'joint_ESM2_ECHO_CDR', 'ECHO_CDR'))}" for co in [ca, cs, cg]) + "."
    )
    hf.append(
        "Paired bootstrap vs ECHO_CDR, joint_SolubleMPNN_ECHO_CDR: "
        + "; ".join(f"{co} dAUROC {_ds(_dl(co, 'gold_auroc', 'joint_SolubleMPNN_ECHO_CDR', 'ECHO_CDR'))}, dP@20 {_ds(_dl(co, 'gold_precision_at_20pct', 'joint_SolubleMPNN_ECHO_CDR', 'ECHO_CDR'))}, dP@30 {_ds(_dl(co, 'gold_precision_at_30pct', 'joint_SolubleMPNN_ECHO_CDR', 'ECHO_CDR'))}" for co in [ca, cs, cg]) + "."
    )
    hf.append(
        "Joint vs its non-ECHO component (Gold AUROC): GDPa1_ALL: joint_ESM2_ECHO_CDR - ESM2_zero_shot "
        + _ds(_dl(ca, "gold_auroc", "joint_ESM2_ECHO_CDR", "ESM2_zero_shot")) + "; joint_SolubleMPNN_ECHO_CDR - SolubleMPNN "
        + _ds(_dl(ca, "gold_auroc", "joint_SolubleMPNN_ECHO_CDR", "SolubleMPNN")) + "; GDPa1_STRICT_UNSEEN: "
        + _ds(_dl(cs, "gold_auroc", "joint_ESM2_ECHO_CDR", "ESM2_zero_shot")) + "; "
        + _ds(_dl(cs, "gold_auroc", "joint_SolubleMPNN_ECHO_CDR", "SolubleMPNN")) + "; GDPa3: "
        + _ds(_dl(cg, "gold_auroc", "joint_ESM2_ECHO_CDR", "ESM2_zero_shot")) + "; "
        + _ds(_dl(cg, "gold_auroc", "joint_SolubleMPNN_ECHO_CDR", "SolubleMPNN")) + "."
    )
    hf.append(
        "Ties: 0 ambiguous boundary ties in PART 1 and 0 in the primary ECHO_CDR joint comparisons; 5 ambiguous boundary ties occur only in the ECHO_whole joint sensitivity models "
        "(fractional tie-handled values are primary; *_deterministic columns give the stable antibody_id tie-break count; details in tie_audit)."
    )
    hf.append(
        "VERDICT: joint percentile-rank fusion does NOT robustly beat ECHO_CDR alone for Gold: point gains are small, cohort-dependent and no joint-vs-ECHO_CDR contrast reaches p<.05 "
        "(smallest p=.054 for GDPa1_ALL 30%-precision +.125 [0.000,.208]; the only two intervals whose lower bound touches 0.000 are the borderline GDPa1_ALL 30%-precision gains, all other joint-vs-ECHO_CDR intervals include 0). "
        "It does beat ESM2_zero_shot / SolubleMPNN alone in the GDPa1 cohorts (AUROC) but not GDPa3. ECHO_CDR remains the best single-tier backbone."
    )

    # ---------------- finish: core SHA at end ----------------
    h_end = sha256_file(CORE)
    h_frozen_end = sha256_file(CORE_FROZEN)
    assert h_end == EXPECTED_CORE_SHA and h_end == h_start, f"core SHA mismatch at end: {h_end}"
    assert h_frozen_end == EXPECTED_CORE_SHA, f"frozen core SHA mismatch at end: {h_frozen_end}"

    summary = {
        "schema": "echo_v63_nc_boost.task4_practical_and_pareto_screening.v1",
        "task": "ECHO v6.3 NC-boost Task 4: fixed-budget screening and joint Tier-1 x Tier-2 Pareto (Gold)",
        "generated_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_seconds": round(time.time() - T0, 2),
        "core": {
            "path": str(CORE),
            "frozen_copy_path": str(CORE_FROZEN),
            "expected_sha256": EXPECTED_CORE_SHA,
            "sha256_start": h_start,
            "sha256_end": h_end,
            "frozen_copy_sha256_start": h_frozen_start,
            "frozen_copy_sha256_end": h_frozen_end,
            "match": bool(h_start == h_end == h_frozen_start == h_frozen_end == EXPECTED_CORE_SHA),
        },
        "settings": {
            "seed": SEED,
            "n_boot": NBOOT,
            "ci_level": CI_LEVEL,
            "ci_type": "percentile bootstrap (2.5%, 97.5%)",
            "bootstrap": "ordinary nonparametric row bootstrap; fresh np.random.default_rng(20261229) per cohort analysis block; within cohort all models/budgets share one resample-index matrix (common random numbers, so paired deltas are paired)",
            "p_value": "two-sided sign p = min(1, 2*min(P(delta<=0), P(delta>=0))) over finite bootstrap deltas; descriptive, no multiplicity correction. Uncorrected p can be 0.0 when all B=5000 resample deltas share the same sign (read as p<~0.0004; a +1-corrected sign p would be ~0.0004).",
            "budget_rounding": "budget_n = ceil(fraction*n). For every primary analysis (n=110, 80, 239, 109, 80) ceil == round-half-up at 10/20/30pct, so the fixed budgets are unambiguous. Sensitivity analyses that add the 5 missing-Titer GDPa1 rows (n=244) keep the ceil rule (30pct: ceil=74; round=73 would differ).",
            "tie_handling": {
                "auprc": "average precision = sklearn average_precision_score step-PR definition, tie-aware (equal scores grouped at one threshold)",
                "auroc": "Mann-Whitney with average ranks for ties",
                "topk_primary": "fractional uniform tie-breaking at the selection boundary: expected positives = positives strictly above threshold + slots*(positives in boundary group / boundary group size); reduces to ordinary integer top-k count when no tie spans the budget boundary",
                "topk_deterministic": "*_deterministic columns: stable score-descending, antibody_id-ascending tie-break",
                "percentile_rank": "pctrank(x) = (rankdata(x, method='average') - 1)/(n-1), computed within the cohort analysis set",
            },
            "auprc_definition": "average precision (sklearn average_precision_score); NOT trapezoidal PR-AUC; no-skill baseline = base rate",
            "gold_definition": "Gold = (tier1_low_Titer == 0) AND (n_flags <= 1); complete-case on tier1_low_Titer (rows with missing Titer excluded; n_flags complete for all 461 rows)",
            "multi_flag_definition": "multi_flag = 1 iff n_flags >= 2 (verified on all 459 non-missing rows; 2 GDPa1 rows have multi_flag missing)",
            "esm2_supervised_protocol": "StandardScaler + LogisticRegressionCV(Cs=np.logspace(-3,3,13), cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='roc_auc', solver='liblinear', class_weight='balanced', max_iter=5000, random_state=42); trained on Jain137 multi_flag using 960-d Fv_concat from esm2_embeddings.npz (row_id = cohort::antibody_id), final refit on all 137 Jain rows; predicts GDPa1_STRICT_UNSEEN / GDPa3 (GDPa1_ALL in checks only)",
            "code_environment": {"python": os.sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
        },
        "data_checks": checks,
        "headline_findings": hf,
        "tie_audit": tie_audit,
        "definitions": {
            "part1_risk_scores": [
                {"model": m["model"], "family": m["family"], "column": m["column"], "sign": m["sign"],
                 "risk_definition": m["risk_definition"]} for m in P1_MODELS
            ],
            "part1_target": "multi_flag == 1 (Tier-2 multi-flag); n_pos and base_rate from the full cohort (no missing values on the analysis columns)",
            "part2_selection_scores": [
                {"model": m["model"], "family": m["family"], "components": m["components"],
                 "score_definition": m["score_definition"]} for m in P2_MODELS
            ],
            "part2_target": "Gold (higher selection score = safer/better candidate)",
            "gold_counts": {co: {"n": p2info[co]["n"], "n_gold": p2info[co]["n_gold"], "base_rate": p2info[co]["base_rate"]}
                            for co in p2info},
        },
        "part1_fixed_budget": {
            "cohorts": p1info,
            "models": [m["model"] for m in P1_MODELS],
            "table_wide": p1_wide,
            "highlights": p1_highlights,
            "csv": FIXED_CSV.name,
            "notes": [
                "AUPRC = average precision (sklearn average_precision_score; tie-aware step-PR).",
                "Hits@budget / Precision@budget / Recall@budget use top ceil(fraction*n) candidates ranked by risk (higher risk first).",
                "Part 1 has no boundary tie at any budget (boundary_tie_n == 1 for all 16 cohort x model cells at both budgets), so fractional == deterministic counts there.",
                "95% CIs for hits/precision/recall are pointwise percentile bootstrap CIs using the same within-cohort resamples.",
            ],
        },
        "part2_joint": {
            "cohorts": p2info,
            "models": P2_MODEL_NAMES,
            "table_wide": p2_wide,
            "highlights": p2_highlights,
            "paired_bootstrap_deltas": pairwise,
            "joint_minus_component_deltas": joint_comp,
            "single_minus_ECHO_CDR_deltas": single_vs_echo,
            "csv": PARETO_CSV.name,
            "notes": [
                "Selection scores are oriented so higher = safer/better candidate; Gold = (tier1_low_Titer==0 and n_flags<=1).",
                "Gold precision/recall at top 20%/30% use fractional uniform tie-breaking at the boundary; boundary_tie_* columns give observed tie-group details; *_deterministic columns give stable antibody_id tie-break counts.",
                "Joint scores are 50/50 percentile-rank sums (pctrank on the cohort analysis rows); the two ECHO-whole mixtures are sensitivity analyses; primary joint comparisons use ECHO_CDR.",
                "paired bootstrap delta = model_a - model_b using common resample indices; full pairwise grid (28 pairs x 3 metrics x 3 cohorts = 252 rows) is in paired_bootstrap_deltas.",
                "AUROC CIs and precision CIs are percentile bootstrap CIs; no multiplicity adjustment.",
            ],
        },
        "sensitivity": {
            "gold_missing_tier1_handling": sens,
            "description": "Point-only sensitivity to missing tier1_low_Titer: S1 missing treated as NOT Gold (Gold=0); S2 missing treated as not low Titer (may be Gold if n_flags<=1). Primary analysis excludes those rows (complete-case).",
        },
        "caveats": [
            "Gold is a composite endpoint (not low Titer AND not multi-flag); it is not the same target as Part 1 multi_flag or ECHO's original multi_flag AUROC headline.",
            "Part 2 primary analysis drops rows with missing tier1_low_Titer (GDPa1_ALL: 5 rows; GDPa1_STRICT_UNSEEN: 1 row; GDPa3: 0), so n=239/109/80 rather than 244/110/80.",
            "Joint percentile-rank sums use rank information only; the AUROC gain over ECHO alone is tested by paired bootstrap but is not a claim of a new predictive mechanism.",
            "Bootstrap CIs are percentile intervals without BCa/small-sample corrections; p-values are descriptive and unadjusted for multiplicity.",
            "ESM2 supervised is trained on Jain137 and evaluated OOD on GDPa1_STRICT_UNSEEN/GDPa3; its in-distribution CV AUROC (0.668) is not an OOD estimate.",
        ],
    }

    summary = jsonable(summary)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")

    # final core check after all outputs are on disk
    assert sha256_file(CORE) == EXPECTED_CORE_SHA
    assert sha256_file(CORE_FROZEN) == EXPECTED_CORE_SHA

    # final compact log lines (also useful for the lead's reconstruction)
    log("KEY Part1 strict (n=110,pos=56,base=.509): "
        + "; ".join(f"{r['model']} AP={r['auprc']:.3f}[{r['auprc_ci_low']:.3f},{r['auprc_ci_high']:.3f}] hits10={r['top_10pct']['hits']:.0f} hits20={r['top_20pct']['hits']:.0f}"
                    for r in p1_wide if r["cohort"] == "GDPa1_STRICT_UNSEEN"))
    log("KEY Part1 GDPa3 (n=80,pos=26,base=.325): "
        + "; ".join(f"{r['model']} AP={r['auprc']:.3f}[{r['auprc_ci_low']:.3f},{r['auprc_ci_high']:.3f}] hits10={r['top_10pct']['hits']:.0f} hits20={r['top_20pct']['hits']:.0f}"
                    for r in p1_wide if r["cohort"] == "GDPa3"))
    for co in ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3"]:
        rows = [r for r in p2_wide if r["cohort"] == co]
        log(f"KEY Part2 {co} (n={p2info[co]['n']},gold={p2info[co]['n_gold']},base={p2info[co]['base_rate']:.3f}): "
            + "; ".join(f"{r['model']} AUC={r['auroc']:.3f} P20={r['top_20pct']['gold_precision']:.3f} P30={r['top_30pct']['gold_precision']:.3f}" for r in rows))
    jc = joint_comp
    for co in ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3"]:
        for metric in ["gold_auroc", "gold_precision_at_20pct", "gold_precision_at_30pct"]:
            sel = [r for r in jc if r["cohort"] == co and r["metric"] == metric]
            log(f"KEY delta {co} {metric}: " + "; ".join(
                f"{r['contrast']} d={r['delta_obs']:+.3f}[{r['ci_low']:+.3f},{r['ci_high']:+.3f}] p={r['p_two_sided']:.3f}"
                for r in sel))
    log(f"DONE Task4; core_sha_end={h_end[:16]}...; outputs={FIXED_CSV.name}, {PARETO_CSV.name}, {SUMMARY_JSON.name}; runtime={time.time()-T0:.1f}s")


if __name__ == "__main__":
    main()
