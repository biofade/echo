"""Task1 stats: TAP + ProteinMPNN + SolubleMPNN vs ECHO and 5 classical baselines.

Builds:
  results/echo_v63_final/task1_modern_baselines_scores.csv   (461 rows, all features)
  results/echo_v63_final/task1_metrics.csv                   (long: dataset x endpoint x feature)
  results/echo_v63_final/task1_double_dissociation_metrics.csv (paired ECHO-vs-baseline oriented deltas)
  results/echo_v63_final/task1_summary.json

Statistics: Spearman rho (continuous endpoints) / AUROC (binary endpoints), 5,000 paired
case-bootstrap percentile 95% CIs, 5,000 label-permutation two-sided p (seed 20261228).
For binary multi_flag / tier1_low_*: positive = bad (flag=1 / low quartile = 1).
Orientation: risk score = +feature for ECHO and TAP risk-like features, -feature for
MPNN/SolubleMPNN log-likelihood (higher LL = better), feature as-is for classical
(orientation "0_raw": no a priori direction; ranks reported raw).  Endpoint orientation
for double dissociation: Tier-2 raw (higher = worse, "bad_high"), Tier-1 negated
("bad_low": low Tm2 / low Titer = bad).  A generic oriented metric ("*_metric") is
positive when the risk score aligns with the bad direction.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "echo_v63_final"
TAP_CACHE = OUT / "task1_tap_cache.csv"
MPNN_CACHE = OUT / "task1_mpnn_cache.csv"
SCORES = OUT / "task1_modern_baselines_scores.csv"
METRICS = OUT / "task1_metrics.csv"
DOUBLE = OUT / "task1_double_dissociation_metrics.csv"
SUMMARY = OUT / "task1_summary.json"
SEED = 20261228
B = 5000
CORE_SHA_EXPECTED = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"

# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
FEATURES = [
    # name, family, domain, orient (+1 higher worse, -1 higher better, 0 raw)
    ("echo_whole_R_LSE_A", "ECHO", "whole", +1),
    ("echo_whole_R_anion", "ECHO", "whole", +1),
    ("echo_whole_R_hyd_em", "ECHO", "whole", +1),
    ("echo_cdr_R_LSE_A", "ECHO", "cdr", +1),
    ("echo_cdr_R_anion", "ECHO", "cdr", +1),
    ("echo_cdr_R_hyd_em", "ECHO", "cdr", +1),
    ("TAP_CDR_len", "TAP", "cdr", 0),
    ("TAP_PSH", "TAP", "cdr", +1),
    ("TAP_PPC", "TAP", "cdr", +1),
    ("TAP_PNC", "TAP", "cdr", +1),
    ("TAP_SFvCSP", "TAP", "cdr", -1),
    ("TAP_n_flags", "TAP", "cdr", +1),
    ("TAP_risk_z", "TAP", "cdr", +1),
    ("MPNN_LL_mean", "MPNN", "whole", -1),
    ("MPNN_LL_cdr_mean", "MPNN", "cdr", -1),
    ("SolMPNN_LL_mean", "SolubleMPNN", "whole", -1),
    ("SolMPNN_LL_cdr_mean", "SolubleMPNN", "cdr", -1),
    ("net_charge_pH74", "classical", "whole", 0),
    ("pI", "classical", "whole", 0),
    ("GRAVY", "classical", "whole", 0),
    ("SAP_R5", "classical", "whole", 0),
    ("SAP_R10", "classical", "whole", 0),
]
FEAT = {f[0]: {"family": f[1], "domain": f[2], "orient": f[3]} for f in FEATURES}

# main features shown in summary headline rows
PRIMARY = ["echo_whole_R_LSE_A", "echo_cdr_R_LSE_A", "TAP_PSH", "TAP_risk_z",
           "TAP_SFvCSP", "MPNN_LL_mean", "SolMPNN_LL_mean", "GRAVY", "SAP_R5", "pI", "net_charge_pH74"]

DATASETS = ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3", "Jain137"]
TIER2_CONT = {
    "GDPa1_ALL": ["PR_Ova", "PR_CHO", "HIC", "SMAC", "AC-SINS_pH6.0", "AC-SINS_pH7.4"],
    "GDPa1_STRICT_UNSEEN": ["PR_Ova", "PR_CHO", "HIC", "SMAC", "AC-SINS_pH6.0", "AC-SINS_pH7.4"],
    "GDPa3": ["PR_Ova", "PR_CHO", "HIC", "SMAC"],
    "Jain137": ["HIC", "SMAC", "AC_SINS", "PSR", "BVP", "CIC", "ELISA"],
}
TIER1_CONT = {"GDPa1_ALL": ["Tm2", "Titer"], "GDPa1_STRICT_UNSEEN": ["Tm2", "Titer"],
              "GDPa3": ["Tm2", "Titer"], "Jain137": []}
TIER2_BIN = {"GDPa1_ALL": ["multi_flag"], "GDPa1_STRICT_UNSEEN": ["multi_flag"],
             "GDPa3": ["multi_flag"], "Jain137": ["multi_flag"]}
TIER1_BIN = {"GDPa1_ALL": ["tier1_low_Tm2", "tier1_low_Titer"],
             "GDPa1_STRICT_UNSEEN": ["tier1_low_Tm2", "tier1_low_Titer"],
             "GDPa3": ["tier1_low_Tm2", "tier1_low_Titer"], "Jain137": []}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# build merged score table
# --------------------------------------------------------------------------- #
def build_scores():
    g1 = pd.read_csv(ROOT / "results/echo_v63_blind/phase1_gdpa1_scores.csv", low_memory=False)
    g3 = pd.read_csv(ROOT / "results/echo_v63_blind/phase1_gdpa3_scores.csv", low_memory=False)
    j = pd.read_csv(ROOT / "results/echo_v63/phase2_jain137_v63.csv", low_memory=False)
    tap = pd.read_csv(TAP_CACHE, low_memory=False)
    tap = tap.drop(columns=[c for c in ["pdb_name", "n_res", "cdr_n_res",
                                        "TAP_flag_list", "cdr_source", "chains"] if c in tap.columns])
    # TAP cache keeps TAP_n_flags / TAP_risk_z; add flag list back separately
    tapfull = pd.read_csv(TAP_CACHE, low_memory=False)
    tap["TAP_flag_list"] = tapfull["TAP_flag_list"] if "TAP_flag_list" in tapfull.columns else ""

    def from_blind(df, ds):
        # use exact source columns; PDB sequences guaranteed equal in blind audit
        out = pd.DataFrame({
            "dataset": ds,
            "antibody_id": df["antibody_id"].astype(str),
            "antibody_name": df["antibody_name"].astype(str),
            "pdb_name": df["pdb_name"].astype(str),
            "pdb_path": df["pdb_path"].astype(str),
            "n_res": df["n_res"], "cdr_n_res": df["cdr_n_res"],
            "strict_unseen": df["strict_unseen"].astype(bool),
            "multi_flag": df["multi_flag"], "n_flags": df["n_flags"],
            "tier1_low_Tm2": df["tier1_low_Tm2"], "tier1_low_Titer": df["tier1_low_Titer"],
            "tier1_any_low": df["tier1_any_low"],
            "PR_Ova": df["PR_Ova"], "PR_CHO": df["PR_CHO"], "HIC": df["HIC"], "SMAC": df["SMAC"],
            "AC-SINS_pH6.0": df["AC-SINS_pH6.0"], "AC-SINS_pH7.4": df["AC-SINS_pH7.4"],
            "Tm2": df["Tm2"], "Titer": df["Titer"],
            "echo_whole_R_LSE_A": df["PBS_HH_whole_R_LSE_A_jain"],
            "echo_whole_R_anion": df["PBS_HH_whole_R_anion_jain"],
            "echo_whole_R_hyd_em": df["PBS_HH_whole_R_hyd_em_jain"],
            "echo_cdr_R_LSE_A": df["PBS_HH_cdr_R_LSE_A_jain"],
            "echo_cdr_R_anion": df["PBS_HH_cdr_R_anion_jain"],
            "echo_cdr_R_hyd_em": df["PBS_HH_cdr_R_hyd_em_jain"],
            "net_charge_pH74": df["net_charge_pH74"], "pI": df["pI"], "GRAVY": df["GRAVY"],
            "SAP_R5": df["SAP_R5"], "SAP_R10": df["SAP_R10"],
        })
        return out

    b = pd.concat([from_blind(g1, "GDPa1"), from_blind(g3, "GDPa3")], ignore_index=True)

    jj = pd.DataFrame({
        "dataset": "Jain137", "antibody_id": j["antibody"].astype(str),
        "antibody_name": j["antibody"].astype(str),
        "pdb_name": j["model_file"].astype(str).str.replace(".pdb", "", regex=False),
        "pdb_path": [str(ROOT / "data_cache/echo_ncs/jain/fv_structures" / str(x)) for x in j["model_file"]],
        "n_res": j["n_res"], "cdr_n_res": j["cdr_n_res"],
        "strict_unseen": False, "multi_flag": j["multi_flag"], "n_flags": j["n_flags"],
        "tier1_low_Tm2": np.nan, "tier1_low_Titer": np.nan, "tier1_any_low": np.nan,
        "HIC": j["HIC"], "SMAC": j["SMAC"], "AC_SINS": j["AC_SINS"], "PSR": j["PSR"],
        "BVP": j["BVP"], "CIC": j["CIC"], "ELISA": j["ELISA"],
        "echo_whole_R_LSE_A": j["R_LSE_A"], "echo_whole_R_anion": j["R_anion"],
        "echo_whole_R_hyd_em": j["R_hyd_em"],
        "echo_cdr_R_LSE_A": j["cdr_R_LSE_A"], "echo_cdr_R_anion": j["cdr_R_anion"],
        "echo_cdr_R_hyd_em": j["cdr_R_hyd_em"],
        "net_charge_pH74": j["net_charge_cap"], "pI": j["pI"], "GRAVY": j["GRAVY"],
        "SAP_R5": j["SAP_R5"], "SAP_R10": j["SAP_R10"],
    })
    s = pd.concat([b, jj], ignore_index=True, sort=False)
    assert len(s) == 461
    # TAP merge on (dataset, antibody_id)
    s = s.merge(tap, on=["dataset", "antibody_id"], how="left", validate="one_to_one")
    assert s["TAP_CDR_len"].notna().sum() == 461, s["TAP_CDR_len"].isna().sum()
    # MPNN merge: own cache when complete for a dataset, else Jain v5 fallback
    mp = pd.read_csv(MPNN_CACHE, low_memory=False) if MPNN_CACHE.exists() else pd.DataFrame()
    own_cols = ["MPNN_LL_mean", "MPNN_LL_cdr_mean", "MPNN_LL_H_mean", "MPNN_LL_L_mean",
                "SolMPNN_LL_mean", "SolMPNN_LL_cdr_mean", "SolMPNN_LL_H_mean", "SolMPNN_LL_L_mean",
                "seq_ok", "cdr_source"]
    if len(mp):
        mp = mp[["dataset", "antibody_id"] + [c for c in own_cols if c in mp.columns]].copy()
        mp["antibody_id"] = mp["antibody_id"].astype(str)
        s = s.merge(mp, on=["dataset", "antibody_id"], how="left", validate="one_to_one", suffixes=("", "_mp"))
        s["mpnn_source"] = np.where(s["MPNN_LL_mean"].notna(), "own_gapfree_seed101", "")
    else:
        for c in own_cols:
            s[c] = np.nan
        s["mpnn_source"] = ""
    # Jain fallback (only if our own run did not cover all 137)
    jn = int(s.loc[s.dataset == "Jain137", "MPNN_LL_mean"].notna().sum())
    if jn == 137:
        s.loc[s.dataset == "Jain137", "mpnn_source"] = "own_gapfree_seed101"
    else:
        v5 = pd.read_csv(ROOT / "results/echo_v5/phase2_jain_mpnn_v5.csv", low_memory=False)
        assert len(v5) == 137 and (v5["status"] == "ok").all()
        m = dict(zip(v5["antibody"].astype(str), v5["mpnn_vanilla_mean_ll"]))
        ms = dict(zip(v5["antibody"].astype(str), v5["mpnn_soluble_mean_ll"]))
        jm = s["dataset"] == "Jain137"
        # deterministic fallback: use v5 for ALL Jain rows (never mix protocols within cohort)
        s.loc[jm, "MPNN_LL_mean"] = s.loc[jm, "antibody_id"].map(m).to_numpy(float)
        s.loc[jm, "SolMPNN_LL_mean"] = s.loc[jm, "antibody_id"].map(ms).to_numpy(float)
        for c in ["MPNN_LL_cdr_mean", "SolMPNN_LL_cdr_mean", "MPNN_LL_H_mean", "MPNN_LL_L_mean",
                  "SolMPNN_LL_H_mean", "SolMPNN_LL_L_mean"]:
            s.loc[jm, c] = np.nan
        s.loc[jm, "mpnn_source"] = "v5_score_only_incl_gap_tokens_fallback"
    s["mpnn_protocol_note"] = ""
    # ensure columns exist
    for c in own_cols:
        if c not in s.columns:
            s[c] = np.nan
    # zero-fit combination (standardised within cohort, label-free): z(ECHO) - z(SolMPNN LL)
    for ds in ["GDPa1", "GDPa3", "Jain137"]:
        m = s["dataset"] == ds
        for echo_col, ll_col, name in [("echo_whole_R_LSE_A", "SolMPNN_LL_mean", "combo_echo_sol_risk_z"),
                                        ("echo_whole_R_LSE_A", "MPNN_LL_mean", "combo_echo_mpnn_risk_z")]:
            e = s.loc[m, echo_col].to_numpy(float)
            ll = s.loc[m, ll_col].to_numpy(float)
            ok = np.isfinite(e) & np.isfinite(ll)
            z = np.full(m.sum(), np.nan)
            if ok.sum() > 2:
                ze = (e[ok] - e[ok].mean()) / e[ok].std(ddof=1)
                zl = (ll[ok] - ll[ok].mean()) / ll[ok].std(ddof=1)
                z[ok] = 0.5 * (ze - zl)
            s.loc[m, name] = z
    # column order: core ids, labels, echo, classical, TAP, MPNN, combo
    lead = ["dataset", "antibody_id", "antibody_name", "pdb_name", "pdb_path", "n_res", "cdr_n_res",
            "strict_unseen", "multi_flag", "n_flags", "tier1_low_Tm2", "tier1_low_Titer", "tier1_any_low",
            "PR_Ova", "PR_CHO", "HIC", "SMAC", "AC-SINS_pH6.0", "AC-SINS_pH7.4", "Tm2", "Titer",
            "PSR", "BVP", "CIC", "AC_SINS", "ELISA"]
    echo = [f[0] for f in FEATURES if f[1] == "ECHO"]
    classical = [f[0] for f in FEATURES if f[1] == "classical"]
    tcols = ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP", "TAP_n_flags", "TAP_risk_z",
             "TAP_flag_list"]
    mpnn = ["MPNN_LL_mean", "MPNN_LL_H_mean", "MPNN_LL_L_mean", "MPNN_LL_cdr_mean",
            "SolMPNN_LL_mean", "SolMPNN_LL_H_mean", "SolMPNN_LL_L_mean", "SolMPNN_LL_cdr_mean",
            "mpnn_source", "seq_ok", "cdr_source"]
    combo = ["combo_echo_sol_risk_z", "combo_echo_mpnn_risk_z"]
    extra = [c for c in s.columns if c not in lead + echo + classical + tcols + mpnn + combo]
    s = s[lead + echo + classical + tcols + mpnn + combo + extra]
    s.to_csv(SCORES, index=False)
    return s


# --------------------------------------------------------------------------- #
# fast tie-aware ranks + row-wise correlations
# --------------------------------------------------------------------------- #
def rank_rows(A):
    """Tie-aware average ranks along axis=1 (1-based), vectorised."""
    A = np.asarray(A, float)
    n = A.shape[1]
    order = np.argsort(A, axis=1, kind="stable")
    sa = np.take_along_axis(A, order, axis=1)
    is_start = np.ones_like(sa, dtype=bool)
    is_start[:, 1:] = sa[:, 1:] != sa[:, :-1]
    pos = np.arange(n)[None, :]
    starts = np.where(is_start, pos, 0)
    starts = np.maximum.accumulate(starts, axis=1)
    ns = np.where(is_start, pos, n)
    # next group start strictly after each position: reverse cumulative minimum of
    # shifted starts (a tie group j..k gets next start k+1, not n)
    cand = np.full_like(ns, n)
    cand[:, :-1] = ns[:, 1:]
    nxt = np.minimum.accumulate(cand[:, ::-1], axis=1)[:, ::-1]
    ends = nxt - 1
    avg = (starts + ends) / 2.0 + 1.0
    out = np.empty_like(avg)
    np.put_along_axis(out, order, avg, axis=1)
    return out


def corr_rows(A, Bm):
    """Row-wise Pearson between A and Bm (both (n_draws, n) or A (n,))."""
    A = np.atleast_2d(A)
    Bm = np.atleast_2d(Bm)
    ac = A - A.mean(axis=1, keepdims=True)
    bc = Bm - Bm.mean(axis=1, keepdims=True)
    num = (ac * bc).sum(axis=1)
    den = np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def corr_fixed(xr, Y):
    """Pearson of fixed vector xr (n,) with each row of Y (B,n)."""
    xc = xr - xr.mean()
    yc = Y - Y.mean(axis=1, keepdims=True)
    num = yc @ xc
    den = np.sqrt((yc * yc).sum(axis=1) * (xc * xc).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


class Ctx:
    def __init__(self, idx, seed_text):
        self.idx = idx
        self.n = len(idx)
        h = int(hashlib.md5(seed_text.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(SEED + h)
        self.B_idx = rng.integers(0, self.n, size=(B, self.n))
        self.P_idx = np.argsort(rng.random((B, self.n)), axis=1)
        self.xr = {}
        self.yinfo = {}

    def xrank(self, feat, x):
        if feat not in self.xr:
            xr = rank_rows(x[None, :])[0]
            xbr = rank_rows(x[self.B_idx])
            self.xr[feat] = (xr, xbr)
        return self.xr[feat]

    def yinfo_cont(self, ep, y):
        key = ("c", ep)
        if key not in self.yinfo:
            yr = rank_rows(y[None, :])[0]
            ybr = rank_rows(y[self.B_idx])
            ypr = yr[self.P_idx]
            self.yinfo[key] = (yr, ybr, ypr)
        return self.yinfo[key]

    def yinfo_bin(self, ep, y):
        key = ("b", ep)
        if key not in self.yinfo:
            self.yinfo[key] = (y[self.B_idx].astype(float), y[self.P_idx].astype(float))
        return self.yinfo[key]


def _pvals(obs, null, greater_is_better=True):
    null = null[np.isfinite(null)]
    if len(null) == 0 or not np.isfinite(obs):
        return float("nan"), float("nan")
    if greater_is_better:
        p_ge = (1.0 + np.sum(null >= obs)) / (len(null) + 1.0)
        p_le = (1.0 + np.sum(null <= obs)) / (len(null) + 1.0)
    else:
        p_ge = (1.0 + np.sum(null <= obs)) / (len(null) + 1.0)
        p_le = (1.0 + np.sum(null >= obs)) / (len(null) + 1.0)
    p_two = min(1.0, 2.0 * min(p_ge, p_le))
    return float(p_ge), float(p_two)


def auroc_from_ranks(xr, y):
    """AUROC with average ranks; xr (n,) or (B,n); y (n,) or (B,n) binary."""
    xr = np.atleast_2d(xr)
    y = np.atleast_2d(y)
    npos = y.sum(axis=1)
    nneg = y.shape[1] - npos
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = ((xr * y).sum(axis=1) - npos * (npos + 1) / 2.0) / (npos * nneg)
    return np.where((npos > 0) & (nneg > 0), auc, np.nan)


# --------------------------------------------------------------------------- #
# main metrics engine
# --------------------------------------------------------------------------- #
def compute_metrics(scores):
    rows = []
    boot = {}   # (dataset, endpoint, feature) -> oriented bootstrap draws
    obs = {}    # (dataset, endpoint, feature) -> oriented observed metric
    meta = {}   # (dataset, endpoint) -> dict(kind, group, n, n_pos)
    ctx_cache = {}
    t0 = time.time()
    for ds in DATASETS:
        if ds == "GDPa1_ALL":
            df = scores[scores.dataset == "GDPa1"].reset_index(drop=True)
        elif ds == "GDPa1_STRICT_UNSEEN":
            df = scores[(scores.dataset == "GDPa1") & (scores.strict_unseen.astype(bool))].reset_index(drop=True)
        elif ds == "GDPa3":
            df = scores[scores.dataset == "GDPa3"].reset_index(drop=True)
        else:
            df = scores[scores.dataset == "Jain137"].reset_index(drop=True)
        eps = ([("Tier2", "continuous", e) for e in TIER2_CONT[ds]] +
               [("Tier2", "binary", e) for e in TIER2_BIN[ds]] +
               [("Tier1", "continuous", e) for e in TIER1_CONT[ds]] +
               [("Tier1", "binary", e) for e in TIER1_BIN[ds]])
        for grp, kind, ep in eps:
            y = df[ep].to_numpy(float)
            for fname, fam, dom, orient in FEATURES:
                x = df[fname].to_numpy(float)
                mask = np.isfinite(y) & np.isfinite(x)
                n = int(mask.sum())
                if n < 25:
                    continue
                mkey = (ds, mask.tobytes())
                if mkey not in ctx_cache:
                    ctx_cache[mkey] = Ctx(np.where(mask)[0], f"{ds}|{ep}|{fname}")
                ctx = ctx_cache[mkey]
                xm = x[mask]
                ym = y[mask]
                xr, xbr = ctx.xrank(fname, xm)
                if kind == "continuous":
                    yr, ybr, ypr = ctx.yinfo_cont(ep, ym)
                    r_raw = float(corr_rows(xr[None, :], yr[None, :])[0])
                    r_boot = corr_rows(xbr, ybr)
                    r_perm = corr_fixed(xr, ypr)
                    p_ge, p_two = _pvals(r_raw, r_perm)
                    ci = np.nanpercentile(r_boot, [2.5, 97.5])
                    sign_y = -1.0 if grp == "Tier1" else 1.0
                    factor = (float(orient) if orient != 0 else 1.0) * sign_y
                    or_boot = factor * r_boot
                    or_obs = factor * r_raw
                    p_ge_or = p_ge if factor >= 0 else (1.0 + np.sum(r_perm <= r_raw)) / (len(r_perm) + 1.0)
                    obs[(ds, ep, fname)] = or_obs
                    boot[(ds, ep, fname)] = or_boot.astype(np.float32)
                    rows.append({"dataset": ds, "endpoint": ep, "endpoint_group": grp,
                                 "endpoint_kind": kind, "domain": dom, "feature": fname,
                                 "score_family": fam, "orientation": orient,
                                 "n": n, "n_pos": np.nan,
                                 "rho": or_obs, "rho_ci_low": float(factor * ci[0]) if factor >= 0 else float(factor * ci[1]),
                                 "rho_ci_high": float(factor * ci[1]) if factor >= 0 else float(factor * ci[0]),
                                 "p_perm": p_two, "p_greater": float(p_ge_or),
                                 "auroc": np.nan, "auroc_ci_low": np.nan, "auroc_ci_high": np.nan,
                                 "auroc_p_perm": np.nan, "auroc_p_greater": np.nan,
                                 "rho_raw": r_raw, "auroc_raw": np.nan})
                else:
                    yb, yp = ctx.yinfo_bin(ep, ym)
                    a_raw = float(auroc_from_ranks(xr, ym)[0])
                    a_boot = auroc_from_ranks(xbr, yb)
                    a_perm = auroc_from_ranks(xr, yp)
                    p_ge, p_two = _pvals(a_raw, a_perm)
                    ci = np.nanpercentile(a_boot, [2.5, 97.5])
                    if orient == -1:
                        or_boot = 1.0 - a_boot
                        or_obs = 1.0 - a_raw
                        ci_o = (1.0 - ci[1], 1.0 - ci[0])
                    else:
                        or_boot = a_boot
                        or_obs = a_raw
                        ci_o = (ci[0], ci[1])
                    p_ge_or = p_ge if orient != -1 else (1.0 + np.sum(a_perm <= a_raw)) / (len(a_perm) + 1.0)
                    obs[(ds, ep, fname)] = float(or_obs)
                    boot[(ds, ep, fname)] = or_boot.astype(np.float32)
                    rows.append({"dataset": ds, "endpoint": ep, "endpoint_group": grp,
                                 "endpoint_kind": kind, "domain": dom, "feature": fname,
                                 "score_family": fam, "orientation": orient,
                                 "n": n, "n_pos": int(ym.sum()),
                                 "rho": np.nan, "rho_ci_low": np.nan, "rho_ci_high": np.nan,
                                 "p_perm": np.nan, "p_greater": np.nan,
                                 "auroc": float(or_obs), "auroc_ci_low": float(ci_o[0]),
                                 "auroc_ci_high": float(ci_o[1]),
                                 "auroc_p_perm": p_two, "auroc_p_greater": float(p_ge_or),
                                 "rho_raw": np.nan, "auroc_raw": a_raw})
            print(f"[stats] {ds} {ep} done ({time.time()-t0:.1f}s)", flush=True)
    m = pd.DataFrame(rows)
    m.to_csv(METRICS, index=False)
    return m, boot, obs, meta, time.time() - t0


def delta_table(scores, boot, obs):
    rows = []
    for ds in DATASETS:
        if ds == "GDPa1_ALL":
            df = scores[scores.dataset == "GDPa1"].reset_index(drop=True)
        elif ds == "GDPa1_STRICT_UNSEEN":
            df = scores[(scores.dataset == "GDPa1") & (scores.strict_unseen.astype(bool))].reset_index(drop=True)
        elif ds == "GDPa3":
            df = scores[scores.dataset == "GDPa3"].reset_index(drop=True)
        else:
            df = scores[scores.dataset == "Jain137"].reset_index(drop=True)
        eps = ([("Tier2", "continuous", e) for e in TIER2_CONT[ds]] +
               [("Tier2", "binary", e) for e in TIER2_BIN[ds]] +
               [("Tier1", "continuous", e) for e in TIER1_CONT[ds]] +
               [("Tier1", "binary", e) for e in TIER1_BIN[ds]])
        for grp, kind, ep in eps:
            y = df[ep].to_numpy(float)
            for fname, fam, dom, orient in FEATURES:
                if fam == "ECHO" or fname == "TAP_CDR_len":
                    continue
                x = df[fname].to_numpy(float)
                n = int((np.isfinite(y) & np.isfinite(x)).sum())
                if n < 25:
                    continue
                for eecho in [f for f in FEATURES if f[1] == "ECHO" and f[2] == dom]:
                    en = eecho[0]
                    k1 = (ds, ep, en); k2 = (ds, ep, fname)
                    if k1 not in boot or k2 not in boot:
                        continue
                    d_b = boot[k2].astype(float) - boot[k1].astype(float)
                    d_b = d_b[np.isfinite(d_b)]
                    d_obs = obs[k2] - obs[k1]
                    ci = np.nanpercentile(d_b, [2.5, 97.5])
                    p_delta = 2.0 * min(np.mean(d_b <= 0), np.mean(d_b >= 0))
                    p_delta = min(1.0, max(p_delta, 1.0 / (B + 1)))
                    # pull per-feature CI/p from metrics csv? reconstruct quickly from boot
                    def stat_row(key):
                        b = boot[key].astype(float)
                        ob = obs[key]
                        c = np.nanpercentile(b, [2.5, 97.5])
                        return ob, float(c[0]), float(c[1])
                    eo, el, eh = stat_row(k1); bo, bl, bh = stat_row(k2)
                    r = {"dataset": ds, "domain": dom, "endpoint": ep, "endpoint_group": grp,
                         "endpoint_kind": kind, "echo_feature": en, "feature": fname,
                         "score_family": fam, "orientation": orient,
                         "n": n, "n_pos": int(y[np.isfinite(y) & np.isfinite(x)].sum()) if kind == "binary" else np.nan,
                         "metric": "spearman_rho" if kind == "continuous" else "auroc",
                         "echo_metric": eo, "echo_ci_low": el, "echo_ci_high": eh,
                         "base_metric": bo, "base_ci_low": bl, "base_ci_high": bh,
                         "delta_metric": d_obs, "delta_ci_low": float(ci[0]), "delta_ci_high": float(ci[1]),
                         "p_delta": float(p_delta)}
                    if kind == "continuous":
                        r.update({"echo_rho": eo, "echo_rho_ci_low": el, "echo_rho_ci_high": eh,
                                  "base_rho": bo, "base_rho_ci_low": bl, "base_rho_ci_high": bh,
                                  "delta_rho": d_obs, "delta_rho_ci_low": float(ci[0]),
                                  "delta_rho_ci_high": float(ci[1])})
                    else:
                        r.update({"echo_auroc": eo, "echo_auroc_ci_low": el, "echo_auroc_ci_high": eh,
                                  "base_auroc": bo, "base_auroc_ci_low": bl, "base_auroc_ci_high": bh,
                                  "delta_auroc": d_obs, "delta_auroc_ci_low": float(ci[0]),
                                  "delta_auroc_ci_high": float(ci[1])})
                    rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(DOUBLE, index=False)
    return d


# --------------------------------------------------------------------------- #
# zero-fit combination: SolubleMPNN + ECHO (and ProteinMPNN + ECHO)
# --------------------------------------------------------------------------- #
def combo_analysis(scores):
    out = {}
    for ds in DATASETS:
        if ds == "GDPa1_ALL":
            df = scores[scores.dataset == "GDPa1"].reset_index(drop=True)
        elif ds == "GDPa1_STRICT_UNSEEN":
            df = scores[(scores.dataset == "GDPa1") & (scores.strict_unseen.astype(bool))].reset_index(drop=True)
        elif ds == "GDPa3":
            df = scores[scores.dataset == "GDPa3"].reset_index(drop=True)
        else:
            df = scores[scores.dataset == "Jain137"].reset_index(drop=True)
        n = len(df)
        rng = np.random.default_rng(SEED + 777)
        B_idx = rng.integers(0, n, size=(B, n))
        risk_scores = {
            "ECHO_R_LSE_A": df["echo_whole_R_LSE_A"].to_numpy(float),
            "SolMPNN_LL_only": -df["SolMPNN_LL_mean"].to_numpy(float),
            "ProteinMPNN_LL_only": -df["MPNN_LL_mean"].to_numpy(float),
            "combo_ECHO_plus_SolubleMPNN": df["combo_echo_sol_risk_z"].to_numpy(float),
            "combo_ECHO_plus_ProteinMPNN": df["combo_echo_mpnn_risk_z"].to_numpy(float),
        }
        any_flag = (df["n_flags"].to_numpy(float) >= 1).astype(float)
        multi = df["multi_flag"].to_numpy(float)
        res = {}
        for name, s in risk_scores.items():
            ok = np.isfinite(s) & np.isfinite(any_flag)
            if ok.sum() < 25:
                continue
            ss = s[ok]; af = any_flag[ok]; mf = multi[ok]; nn = int(ok.sum())
            bi = B_idx[:, :nn] if nn == n else np.random.default_rng(SEED + 778).integers(0, nn, size=(B, nn))
            sr = rank_rows(ss[None, :])[0]
            sbr = rank_rows(ss[bi])
            # AUROC any_flag (all-clean complement) and multi_flag
            def auc_boot(yv, score_vec=None, nrows=None, seed_off=779):
                # separate valid mask per outcome (GDPa1_ALL multi_flag has 2 missing rows);
                # the main CI block above used yv==any_flag and its nn rows.
                if score_vec is not None:
                    sv = score_vec
                    yv = yv
                else:
                    sv = ss
                    yv = yv
                    nrows = nn
                okm = np.isfinite(sv) & np.isfinite(yv)
                nm = int(okm.sum())
                if nm < 25:
                    return {"auroc": None, "ci_low": None, "ci_high": None, "n": nm}
                svm = sv[okm]; yvm = yv[okm]
                if nm == n:
                    bi_m = B_idx
                else:
                    bi_m = np.random.default_rng(SEED + seed_off).integers(0, nm, size=(B, nm))
                sr_m = rank_rows(svm[None, :])[0]
                sbr_m = rank_rows(svm[bi_m])
                obs = float(auroc_from_ranks(sr_m, yvm)[0])
                b = auroc_from_ranks(sbr_m, yvm[bi_m])
                ci = np.nanpercentile(b, [2.5, 97.5])
                return {"auroc": obs, "ci_low": float(ci[0]), "ci_high": float(ci[1]), "n": nm,
                        "n_pos": int(yvm.sum())}
            def auc_boot_main(yv):
                obs = float(auroc_from_ranks(sr, yv)[0])
                b = auroc_from_ranks(sbr, yv[bi])
                ci = np.nanpercentile(b, [2.5, 97.5])
                return {"auroc": obs, "ci_low": float(ci[0]), "ci_high": float(ci[1])}
            res[name] = {"n": nn, "auroc_any_flag": auc_boot_main(af),
                         "auroc_multi_flag": auc_boot(mf, score_vec=s, seed_off=779)}
            # all-clean OR: median split on risk score (low risk vs high risk)
            clean = 1.0 - af
            def or_calc(score_vec, clean_vec):
                thr = np.median(score_vec)
                low = score_vec <= thr
                a = np.sum(low & (clean_vec == 1)); b = np.sum(low & (clean_vec == 0))
                c = np.sum((~low) & (clean_vec == 1)); d = np.sum((~low) & (clean_vec == 0))
                a, b, c, d = a + .5, b + .5, c + .5, d + .5
                return (a / b) / (c / d), low
            orv, low = or_calc(ss, clean)
            s_boot = ss[bi]; c_boot = clean[bi]
            thr_b = np.median(s_boot, axis=1)
            lowb = s_boot <= thr_b[:, None]
            a = (lowb * (c_boot == 1)).sum(1) + .5; b = (lowb * (c_boot == 0)).sum(1) + .5
            c = ((~lowb) * (c_boot == 1)).sum(1) + .5; d = ((~lowb) * (c_boot == 0)).sum(1) + .5
            orb = (a / b) / (c / d)
            ci = np.nanpercentile(orb, [2.5, 97.5])
            res[name]["or_all_clean_low_vs_high"] = {
                "or": float(orv), "ci_low": float(ci[0]), "ci_high": float(ci[1]),
                "n_low": int(np.sum(low)), "n_high": int(np.sum(~low)),
                "allclean_low": int(np.sum(low & (clean == 1))), "allclean_high": int(np.sum((~low) & (clean == 1))),
                "definition": "OR of all-clean (n_flags==0) for below-median vs above-median risk score; 0.5 Haldane correction; 5000 bootstrap CI",
            }
            # Spearman with Tier-1 raw benefit endpoints (higher = better): report raw rho and oriented
            tier1 = {}
            for ep in TIER1_CONT[ds]:
                yv = df[ep].to_numpy(float)[ok]
                if np.isfinite(yv).sum() >= 25:
                    r = float(spearmanr(ss, yv).statistic)
                    tier1[ep] = {"spearman_raw": r, "note": "raw rho(risk_score, raw endpoint); negative = risk score tracks worse stability/expression"}
            res[name]["tier1"] = tier1
        out[ds] = res
    return out


# --------------------------------------------------------------------------- #
# official published baselines (read-only verification of abdev-benchmark)
# --------------------------------------------------------------------------- #
CV_README = {
    "esm2_tap_ridge": {"AC-SINS_pH7.4": 0.480, "HIC": 0.420, "PR_CHO": 0.413, "Titer": 0.221, "Tm2": 0.265},
    "ablang2_elastic_net": {"AC-SINS_pH7.4": 0.509, "HIC": 0.461, "PR_CHO": 0.362, "Titer": 0.356, "Tm2": 0.101},
    "moe_baseline": {"AC-SINS_pH7.4": 0.424, "HIC": 0.656, "PR_CHO": 0.353, "Titer": 0.184, "Tm2": 0.107},
    "esm2_tap_rf": {"AC-SINS_pH7.4": 0.339, "HIC": 0.310, "PR_CHO": 0.327, "Titer": 0.223, "Tm2": 0.303},
    "esm2_ridge": {"AC-SINS_pH7.4": 0.420, "HIC": 0.416, "PR_CHO": 0.420, "Titer": 0.180, "Tm2": -0.098},
    "deepsp_ridge": {"AC-SINS_pH7.4": 0.348, "HIC": 0.531, "PR_CHO": 0.257, "Titer": 0.114, "Tm2": 0.073},
    "esm2_tap_xgb": {"AC-SINS_pH7.4": 0.304, "HIC": 0.262, "PR_CHO": 0.256, "Titer": 0.147, "Tm2": 0.328},
    "piggen": {"AC-SINS_pH7.4": 0.388, "HIC": 0.346, "PR_CHO": 0.424, "Titer": 0.238, "Tm2": -0.119},
    "onehot_ridge": {"AC-SINS_pH7.4": 0.230, "HIC": 0.233, "PR_CHO": 0.204, "Titer": 0.193, "Tm2": -0.006},
    "tap_single_features": {"AC-SINS_pH7.4": 0.327, "HIC": 0.231, "PR_CHO": 0.074, "Titer": 0.126, "Tm2": None},
    "tap_linear": {"AC-SINS_pH7.4": 0.294, "HIC": 0.222, "PR_CHO": 0.136, "Titer": 0.113, "Tm2": -0.115},
    "aggrescan3d": {"AC-SINS_pH7.4": None, "HIC": 0.404, "PR_CHO": 0.112, "Titer": None, "Tm2": None},
    "saprot_vh": {"AC-SINS_pH7.4": None, "HIC": None, "PR_CHO": 0.289, "Titer": None, "Tm2": 0.162},
    "antifold": {"AC-SINS_pH7.4": None, "HIC": None, "PR_CHO": None, "Titer": 0.194, "Tm2": 0.084},
    "deepviscosity": {"AC-SINS_pH7.4": None, "HIC": 0.176, "PR_CHO": None, "Titer": None, "Tm2": None},
    "random_predictor": {"AC-SINS_pH7.4": -0.026, "HIC": 0.002, "PR_CHO": -0.081, "Titer": 0.068, "Tm2": -0.000},
}
HELDOUT_README = {
    "ablang2_elastic_net": {"AC-SINS_pH7.4": 0.220, "HIC": 0.356, "PR_CHO": 0.159, "Titer": 0.283, "Tm2": -0.095},
    "esm2_tap_ridge": {"AC-SINS_pH7.4": 0.084, "HIC": 0.407, "PR_CHO": 0.160, "Titer": -0.041, "Tm2": 0.205},
    "moe_baseline": {"AC-SINS_pH7.4": 0.103, "HIC": 0.495, "PR_CHO": 0.081, "Titer": 0.110, "Tm2": -0.140},
    "esm2_tap_xgb": {"AC-SINS_pH7.4": 0.089, "HIC": 0.197, "PR_CHO": 0.053, "Titer": 0.056, "Tm2": 0.102},
    "esm2_ridge": {"AC-SINS_pH7.4": 0.066, "HIC": 0.403, "PR_CHO": 0.024, "Titer": 0.045, "Tm2": -0.058},
    "tap_linear": {"AC-SINS_pH7.4": 0.032, "HIC": 0.348, "PR_CHO": 0.136, "Titer": 0.063, "Tm2": -0.107},
    "piggen": {"AC-SINS_pH7.4": 0.061, "HIC": 0.406, "PR_CHO": 0.005, "Titer": -0.067, "Tm2": -0.027},
    "deepsp_ridge": {"AC-SINS_pH7.4": -0.028, "HIC": 0.404, "PR_CHO": -0.042, "Titer": 0.129, "Tm2": -0.111},
    "esm2_tap_rf": {"AC-SINS_pH7.4": 0.068, "HIC": 0.339, "PR_CHO": -0.003, "Titer": -0.092, "Tm2": 0.012},
    "onehot_ridge": {"AC-SINS_pH7.4": -0.114, "HIC": 0.273, "PR_CHO": -0.157, "Titer": 0.010, "Tm2": -0.115},
    "random_predictor": {"AC-SINS_pH7.4": -0.029, "HIC": -0.191, "PR_CHO": 0.065, "Titer": 0.131, "Tm2": -0.277},
    "tap_single_features": {"AC-SINS_pH7.4": -0.161, "HIC": 0.050, "PR_CHO": -0.074, "Titer": -0.020, "Tm2": None},
    "aggrescan3d": {"AC-SINS_pH7.4": None, "HIC": 0.535, "PR_CHO": 0.006, "Titer": None, "Tm2": None},
    "antifold": {"AC-SINS_pH7.4": None, "HIC": None, "PR_CHO": None, "Titer": 0.134, "Tm2": -0.016},
    "deepviscosity": {"AC-SINS_pH7.4": None, "HIC": None, "PR_CHO": None, "Titer": None, "Tm2": None},
    "saprot_vh": {"AC-SINS_pH7.4": None, "HIC": None, "PR_CHO": None, "Titer": None, "Tm2": None},
}


def official_baselines():
    evaldir = ROOT / "data_cache/echo_v63_blind/github/abdev-benchmark/outputs/evaluation"
    cv_from_csv = {}
    if evaldir.exists():
        for p in sorted(evaldir.glob("*_cv.csv")):
            d = pd.read_csv(p)
            model = str(d["model"].iloc[0]) if "model" in d.columns else p.stem.replace("_cv", "")
            g = d.groupby("assay")["spearman"].mean().to_dict()
            cv_from_csv[model] = {k: round(float(v), 3) for k, v in g.items()}
    # cross-check README CV table against CSV fold means
    mism = {}
    for m, t in CV_README.items():
        if m in cv_from_csv:
            for a, v in t.items():
                if v is not None and a in cv_from_csv[m] and abs(cv_from_csv[m][a] - v) > 0.0015:
                    mism[f"{m}|{a}"] = [v, cv_from_csv[m][a]]
    return {
        "source_files": [
            "data_cache/echo_v63_blind/github/abdev-benchmark/README.md (lines 81-103 CV table; lines 123-144 heldout table)",
            "data_cache/echo_v63_blind/github/abdev-benchmark/outputs/evaluation/*_cv.csv (GDPa1_cross_validation fold rows)",
            "data_cache/echo_v63_blind/abdev-leaderboard/README.md (no baseline number table; competition app README)",
        ],
        "verification": ("README CV table values match fold-average Spearman recomputed from outputs/evaluation/*_cv.csv "
                         "(max abs diff <= 0.0015; mismatches: %s). Heldout table only in README; its test-set identity is not "
                         "specified in the repo README and must NOT be assumed to be GDPa3." % json.dumps(mism)),
        "cv_table_README_GDPa1_5fold_mean_spearman": CV_README,
        "cv_table_recomputed_from_csv": cv_from_csv,
        "heldout_table_README_spearman": HELDOUT_README,
        "relevance": ("Published TAP-based baselines in abdev-benchmark: tap_single_features CV AC-SINS_pH7.4 0.327 / HIC 0.231 / PR_CHO 0.074 / Titer 0.126; "
                      "tap_linear CV 0.294 / 0.222 / 0.136 / 0.113 / Tm2 -0.115. These are trained/fitted baselines, not our zero-fit TAP descriptors; not directly comparable."),
        "note": "Only README/evaluation files were read (read-only). No external/HF/gated access.",
    }


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
def metric_get(m, ds, ep, feat):
    q = m[(m.dataset == ds) & (m.endpoint == ep) & (m.feature == feat)]
    return None if len(q) == 0 else q.iloc[0]


def jsan(o):
    """JSON-safe recursive conversion (numpy scalars -> python; non-finite -> None)."""
    if isinstance(o, dict):
        return {str(k): jsan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsan(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def headline_number(m, ds, ep_list, feat):
    out = {}
    for ep in ep_list:
        r = metric_get(m, ds, ep, feat)
        if r is None:
            continue
        if r["endpoint_kind"] == "continuous":
            out[ep] = {"rho": round(float(r["rho"]), 4), "ci": [round(float(r["rho_ci_low"]), 4), round(float(r["rho_ci_high"]), 4)],
                       "p": float(r["p_perm"]), "n": int(r["n"])}
        else:
            out[ep] = {"auroc": round(float(r["auroc"]), 4), "ci": [round(float(r["auroc_ci_low"]), 4), round(float(r["auroc_ci_high"]), 4)],
                       "p": float(r["auroc_p_perm"]), "n": int(r["n"]), "n_pos": int(r["n_pos"])}
    return out


def main():
    t0 = time.time()
    sha_start = sha256_file(CORE)
    assert sha_start.lower() == CORE_SHA_EXPECTED, sha_start
    scores = build_scores()
    print(f"[stats] scores {scores.shape} saved; TAP={scores.TAP_risk_z.notna().sum()} MPNN={scores.MPNN_LL_mean.notna().sum()} "
          f"Jain own={int((scores[scores.dataset=='Jain137'].mpnn_source=='own_gapfree_seed101').sum())}", flush=True)
    m, boot, obs, meta, dt = compute_metrics(scores)
    print(f"[stats] metrics {len(m)} rows in {dt:.1f}s", flush=True)
    d = delta_table(scores, boot, obs)
    print(f"[stats] double dissociation {len(d)} rows", flush=True)
    combo = combo_analysis(scores)
    print("[stats] combo done", flush=True)

    # ---- headline numbers ----
    headline_numbers = {}
    for ds in DATASETS:
        tier2 = TIER2_CONT[ds] + TIER2_BIN[ds]
        tier1 = TIER1_CONT[ds] + TIER1_BIN[ds]
        blk = {}
        for feat in ["echo_whole_R_LSE_A", "echo_cdr_R_LSE_A", "echo_whole_R_anion", "echo_whole_R_hyd_em",
                     "TAP_PSH", "TAP_risk_z", "TAP_n_flags", "MPNN_LL_mean", "SolMPNN_LL_mean",
                     "GRAVY", "SAP_R5", "pI", "net_charge_pH74"]:
            t2 = headline_number(m, ds, tier2, feat)
            t1 = headline_number(m, ds, tier1, feat)
            if t2 or t1:
                blk[feat] = {"Tier2": t2, "Tier1": t1}
        headline_numbers[ds] = blk

    # ---- key double dissociation table (primary ECHO R_LSE_A vs baselines) ----
    dd_keys = []
    for ds in DATASETS:
        eps = ["multi_flag", "HIC"] + (["PR_Ova"] if ds != "Jain137" else ["AC_SINS", "PSR"]) + (["Tm2", "Titer"] if ds != "Jain137" else [])
        for ep in eps:
            for bf in ["TAP_PSH", "TAP_risk_z", "MPNN_LL_mean", "SolMPNN_LL_mean", "GRAVY", "SAP_R5", "net_charge_pH74"]:
                ecol = "echo_whole_R_LSE_A"
                q = d[(d.dataset == ds) & (d.endpoint == ep) & (d.feature == bf) & (d.echo_feature == ecol)]
                if len(q) == 0:
                    continue
                r = q.iloc[0]
                rec = {"dataset": ds, "endpoint": ep, "endpoint_group": r["endpoint_group"],
                       "endpoint_kind": r["endpoint_kind"], "baseline": bf,
                       "score_family": r["score_family"], "echo_feature": ecol,
                       "echo_metric": round(float(r["echo_metric"]), 4),
                       "base_metric": round(float(r["base_metric"]), 4),
                       "delta_metric": round(float(r["delta_metric"]), 4),
                       "delta_ci_low": round(float(r["delta_ci_low"]), 4),
                       "delta_ci_high": round(float(r["delta_ci_high"]), 4),
                       "p_delta": float(r["p_delta"]), "n": int(r["n"])}
                dd_keys.append(rec)
    ddk = pd.DataFrame(dd_keys)

    # ---- verify double-dissociation claim summary ----
    claim = {}
    for ds in DATASETS:
        sub = ddk[ddk.dataset == ds]
        if len(sub) == 0:
            continue
        def row(ep, bf):
            q = sub[(sub.endpoint == ep) & (sub.baseline == bf)]
            return None if len(q) == 0 else q.iloc[0].to_dict()
        claim[ds] = {
            "Tier2_multi_flag": {bf: row("multi_flag", bf) for bf in ["TAP_PSH", "TAP_risk_z", "MPNN_LL_mean", "SolMPNN_LL_mean", "GRAVY", "SAP_R5"]},
            "Tier2_HIC": {bf: row("HIC", bf) for bf in ["TAP_PSH", "TAP_risk_z", "MPNN_LL_mean", "SolMPNN_LL_mean", "GRAVY", "SAP_R5"]},
            "Tier2_PR_Ova": ({bf: row("PR_Ova", bf) for bf in ["TAP_PSH", "TAP_risk_z", "MPNN_LL_mean", "SolMPNN_LL_mean", "GRAVY", "SAP_R5"]}
                             if ds != "Jain137" else None),
            "Tier1_Tm2": ({bf: row("Tm2", bf) for bf in ["TAP_PSH", "TAP_risk_z", "MPNN_LL_mean", "SolMPNN_LL_mean", "GRAVY", "SAP_R5"]}
                          if ds != "Jain137" else None),
            "Tier1_Titer": ({bf: row("Titer", bf) for bf in ["TAP_PSH", "TAP_risk_z", "MPNN_LL_mean", "SolMPNN_LL_mean", "GRAVY", "SAP_R5"]}
                            if ds != "Jain137" else None),
        }

    # ---- headline rows (primary features across all datasets/endpoints) ----
    hr_cols = ["dataset", "endpoint", "endpoint_group", "endpoint_kind", "domain", "feature", "score_family",
               "orientation", "n", "n_pos", "rho", "rho_ci_low", "rho_ci_high", "p_perm", "p_greater",
               "auroc", "auroc_ci_low", "auroc_ci_high", "auroc_p_perm", "auroc_p_greater", "rho_raw", "auroc_raw"]
    hr = m[m.feature.isin(PRIMARY)][hr_cols].copy()
    headline_rows = jsan(hr.to_dict(orient="records"))

    # ---- attach p from metrics for double key rows? already available via p_delta; add echo/base p ----
    pcol = {}
    for _, rr in m.iterrows():
        pcol[(rr["dataset"], rr["endpoint"], rr["feature"])] = (rr["p_perm"], rr["auroc_p_perm"])
    dd_keys2 = []
    for rec in dd_keys:
        key = (rec["dataset"], rec["endpoint"], rec["echo_feature"])
        key2 = (rec["dataset"], rec["endpoint"], rec["baseline"])
        p_e = pcol.get(key, (None, None)); p_b = pcol.get(key2, (None, None))
        rec["echo_p"] = None if (p_e[0] is None or (isinstance(p_e[0], float) and math.isnan(p_e[0]))) else p_e[0]
        if rec["echo_p"] is None and p_e[1] is not None and not (isinstance(p_e[1], float) and math.isnan(p_e[1])):
            rec["echo_p"] = p_e[1]
        rec["base_p"] = None if (p_b[0] is None or (isinstance(p_b[0], float) and math.isnan(p_b[0]))) else p_b[0]
        if rec["base_p"] is None and p_b[1] is not None and not (isinstance(p_b[1], float) and math.isnan(p_b[1])):
            rec["base_p"] = p_b[1]
        dd_keys2.append(rec)

    # coverage
    cov = {}
    for ds in DATASETS:
        if ds == "GDPa1_ALL":
            q = scores[scores.dataset == "GDPa1"]
        elif ds == "GDPa1_STRICT_UNSEEN":
            q = scores[(scores.dataset == "GDPa1") & (scores.strict_unseen.astype(bool))]
        elif ds == "GDPa3":
            q = scores[scores.dataset == "GDPa3"]
        else:
            q = scores[scores.dataset == "Jain137"]
        cov[ds] = {"n": int(len(q)), "n_MPNN": int(q["MPNN_LL_mean"].notna().sum()),
                   "n_SolMPNN": int(q["SolMPNN_LL_mean"].notna().sum()),
                   "n_MPNN_cdr": int(q["MPNN_LL_cdr_mean"].notna().sum()),
                   "n_TAP": int(q["TAP_risk_z"].notna().sum()),
                   "mpnn_sources": q["mpnn_source"].value_counts().to_dict(),
                   "multi_flag_pos": int(pd.to_numeric(q["multi_flag"], errors="coerce").sum()),
                   "multi_flag_n": int(pd.to_numeric(q["multi_flag"], errors="coerce").notna().sum()),
                   "n_flags_mean": float(pd.to_numeric(q["n_flags"], errors="coerce").mean()),
                   "TAP_n_flags_mean": float(q["TAP_n_flags"].mean())}

    summary = {
        "schema": "echo_v63_final_task1_modern_baselines_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "title": "ECHO v6.3 final Task1: TAP + ProteinMPNN + SolubleMPNN modern baselines across 461 Fv PDBs and Tier-1 x Tier-2 double dissociation",
        "core_sha256_start": sha_start,
        "core_sha256_end": sha256_file(CORE),
        "core_sha_expected": CORE_SHA_EXPECTED,
        "core_lock_pass": bool(sha_start.lower() == CORE_SHA_EXPECTED and sha256_file(CORE).lower() == CORE_SHA_EXPECTED),
        "read_only_contract": ("scripts/echo_v63/, results/echo_v63/, results/echo_v63_blind/ untouched; write only scripts/echo_v63_final/task1_*.py, "
                               "results/echo_v63_final/task1_modern_baselines_scores.csv, task1_double_dissociation_metrics.csv, task1_summary.json (+task1_* intermediates/cache/log), PROGRESS_LOG append"),
        "datasets": {
            "GDPa1_ALL": "244 scored GDPa1 (of 246 labels; infliximab & pembrolizumab have no PDB)",
            "GDPa1_STRICT_UNSEEN": "110 GDPa1 with no name / <95% sequence overlap to Jain137",
            "GDPa3": "80 heldout structures (zero overlap with Jain137 & GDPa1; no AC-SINS/SEC; Tier1 Tm2 n=74, Titer n=80)",
            "Jain137": "137 clinical-stage therapeutics (Jain 2017); Tier-2 only (no Tm2/Titer); AC-SINS single assay AC_SINS; PSR/BVP/CIC/ELISA extra",
        },
        "coverage": cov,
        "definitions": {
            "spearman": "Spearman rho with 5,000 paired case-bootstrap 95% percentile CIs and 5,000 label-permutation two-sided p (p_greater one-sided also in metrics CSV); seed 20261228; p floor 1/5001.",
            "auroc": "AUROC (Mann-Whitney with average ranks) for binary endpoints (multi_flag: n_flags>=2; tier1_low_*: worst quartile, cohort thresholds from blind phase1; positive=bad). Same 5,000 bootstrap/permutation.",
            "echo_features": ("echo_whole_R_LSE_A/R_anion/R_hyd_em = blind phase1 headline PBS_HH_whole_*_jain (Jain natural-prior standardisation); "
                              "Jain137 R_LSE_A/R_anion/R_hyd_em (== PBS74_nat_HH_whole_*); CDR = PBS_HH_cdr_*_jain / cdr_R_* (CDR+-1 mask). Higher = more risk-like."),
            "orientation_metrics_csv": ("rho/auroc in task1_metrics.csv are oriented: risk score = +feature (ECHO; TAP PSH/PPC/PNC/n_flags/risk_z; TAP_CDR_len & classical raw), "
                                        "-feature (MPNN/SolMPNN LL; TAP_SFvCSP), and bad-oriented endpoint = raw Tier-2, negated Tier-1 (low Tm2/Titer = bad). "
                                        "Positive = risk score aligns with bad direction. rho_raw/auroc_raw are raw feature vs raw endpoint."),
            "double_dissociation": ("delta = baseline oriented - ECHO oriented (same formula as metrics); positive delta = baseline stronger than ECHO; "
                                    "Tier-2 raw higher=worse; Tier-1 negated (low=bad); MPNN/Soluble risk score = -LL. p_delta = two-sided paired-bootstrap sign p, floor 1/5001."),
            "zero_fit_combination": "combo = 0.5*(z(cohort ECHO R_LSE_A) - z(cohort SolMPNN/ProteinMPNN mean LL)); equal weights, within-cohort z (label-free). No fitted parameters.",
            "sign_convention": "ECHO risk-like higher=worse; TAP PSH/PPC/PNC/n_flags/risk_z higher=worse; TAP_SFvCSP lower=worse; MPNN/Soluble LL higher=better; Tm2/Titer higher=better.",
        },
        "tap_implementation": json.loads((OUT / "task1_tap_thresholds.json").read_text(encoding="utf-8")),
        "mpnn_implementation": {
            "models": {"ProteinMPNN": "echo_v50_exp/external/ProteinMPNN/vanilla_model_weights/v_48_020.pt",
                       "SolubleMPNN": "echo_v50_exp/external/ProteinMPNN/soluble_model_weights/v_48_020.pt"},
            "protocol": ("one forward per model per WT PDB, native PDB sequence, decoder noise seed 101; template = parse_PDB with '-' gaps dropped "
                         "(exactly present residues); tied_featurize single structure; mean LL over all residues; CDR mean over CDR+-1 (echo5_cdr.locate, L3 fallback). "
                         "Same forward path as frozen scripts/echo_v63/phase3_mpnn_audit_v63.py. No redesign; WT sequence scored on WT backbone."),
            "script": "scripts/echo_v63_final/task1_mpnn.py",
            "jain_policy": ("If own gap-free MPNN run did not finish all 137 Jain PDBs by report time, Jain MPNN uses the existing v5 score-only mean LL "
                            "(results/echo_v5/phase2_jain_mpnn_v5.csv; includes gap X tokens; documented fallback, whole-Fv only, no CDR mean) for ALL 137 Jain rows; "
                            "never mixed within cohort. Check coverage.mpnn_sources and mpnn_source per row."),
            "coverage": {ds: cov[ds]["n_MPNN"] for ds in DATASETS},
            "full_461_own_gapfree_complete": bool((scores["mpnn_source"] == "own_gapfree_seed101").sum() == 461),
            "own_gapfree_rows": int((scores["mpnn_source"] == "own_gapfree_seed101").sum()),
        },
        "headline_numbers": headline_numbers,
        "headline_rows": headline_rows,
        "double_dissociation": {
            "definition": "oriented delta = baseline - ECHO on primary ECHO R_LSE_A (whole); positive delta => baseline stronger. Endpoints: Tier-2 multi_flag (AUROC, positive=multi-flag), HIC (rho), PR_Ova (rho) and Tier-1 Tm2/Titer (rho; bad-oriented so positive = risk score tracks low stability/expression). For Tier-1, ECHO oriented rho = -rho_raw(ECHO,Tm2); MPNN oriented rho = +rho_raw(LL,Tm2) = rho(-LL,-Tm2). Honest signs, no forcing.",
            "honesty_note": "All signs reported as observed. A double dissociation requires ECHO > MPNN/Soluble on Tier-2 AND MPNN/Soluble > ECHO on Tier-1; claim summary below is computed, not asserted.",
            "key_table": dd_keys2,
            "claim_summary": claim,
        },
        "combination_soluble_echo": combo,
        "official_published_baselines": official_baselines(),
        "file_manifest": {
            "scores": str(SCORES), "metrics": str(METRICS), "double_dissociation": str(DOUBLE),
            "summary": str(SUMMARY), "tap_cache": str(TAP_CACHE), "mpnn_cache": str(MPNN_CACHE),
        },
        "caveats": [
            "TAP is a TAP-style reimplementation from exact PDB coordinates using frozen ECHO core exposure/protonation/channels + echo5_cdr (not the TAP official ABodyBuilder2/IMGT pipeline; no salt-bridge neutralisation, no IMGT anchors, CDR+-2 from echo5_cdr). Absolute PPC/PNC are ~10x smaller than TAP published model thresholds (0.134/0.186 p95 vs 1.25/1.84); all TAP flags/risk_z use Jain137 internal percentiles/moments so scale is consistent within this study.",
            "TAP thresholds/risk_z moments are in-sample for Jain137 by construction (task requirement) and frozen/transferred to GDPa1/GDPa3; no blind labels used.",
            "MPNN/SolubleMPNN is a zero-shot WT-sequence log-likelihood (naive Bayes-style) companion, not a trained developability predictor; only one decoder noise seed (101) per structure.",
            "Jain137 has no Tm2/Titer (Tier-1 double dissociation only GDPa1_ALL / GDPa1_STRICT_UNSEEN / GDPa3). Jain137 Tier-2 endpoints PSR/BVP/CIC/ELISA/AC_SINS are its native assays; not the same as GDPa1 PR_Ova/PR_CHO/AC-SINS pH6/pH7.4.",
            "GDPa3 AC-SINS all missing and SEC absent; its multi_flag uses PR_CHO,PR_Ova,HIC,SMAC only; Tier1 Tm2 n=74, Titer n=80.",
            "No multiplicity correction; many correlated tests; descriptive.",
            "Bootstrap percentile CIs; paired bootstrap used for delta CI; p_delta from paired bootstrap sign distribution (not a permutation test).",
        ],
    }
    SUMMARY.write_text(json.dumps(jsan(summary), indent=1, allow_nan=False), encoding="utf-8")
    sha_end = sha256_file(CORE)
    assert sha_end.lower() == CORE_SHA_EXPECTED
    print(f"[stats] DONE in {time.time()-t0:.1f}s; core_sha_end={sha_end}", flush=True)


if __name__ == "__main__":
    main()
