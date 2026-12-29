#!/usr/bin/env python3
"""ECHO v6.3 FINAL GPU Task G4 -- Part 3: Davis 67x442/68x442 right-censoring
sensitivity audit (plus exact column-count / Selumetinib 3.76-vs-3.77 audit).

Inputs (read-only):
  data_cache/echo_v5/davis/Y                       (68 x 442 Kd matrix, nM)
  data_cache/echo_v5/davis/proteins.txt            (442 kinase columns)
  data_cache/echo_v5/davis/ligands_can.txt         (68 PubChem CIDs)
  results/echo_v63_blind/phase4_davis_column_classification.csv
  results/echo_v63_blind/phase4_davis_lit_results.csv
  results/echo_v63_blind/phase4_davis_summary.json

The Davis Kd matrix is right-censored at 10,000 nM (assay cap).  The v6.3
phase4 analysis treated a censored off-target as Kd=10,000 nM (w=c/Kd).
Here we recompute the exact open competitive-horizon quantities for 3
censoring treatments of OFF-targets only (curated on-targets are unchanged;
none of the 1,968 on-target positions is censored):
  base   : censored Kd=10,000 nM (w=c/10,000)
  inf    : censored Kd=infinity (w=0; strictly observed off-targets only)
  kd50k  : censored Kd=50,000 nM (w=c/50,000)

Quantities per drug/scenario/c (canonical ECHO sign convention, see
scripts/echo_v63_final/task5_davis_sign_reproduce.py):
  w_T=c/Kd_T; w1=max off-target w; w_tail=sum(off w)-w1; S=w1+w_tail
  eps_open=w_tail/(1+S); bias_exact=ln((1+S)/(1+w1))
  Delta_naive_canon=ln(w_T/(1+w1)); Delta_ECHO_canon=ln(w_T/(1+S))
  P_T=sigmoid(Delta); horizon_crossing=(Delta_naive>0 & Delta_ECHO<0)

Also splits w_tail/S into observed (Kd<10,000) vs censored (=10,000)
contributions, and reports, per scenario x concentration x treatment:
mean/median w_tail, S, bias, fold, number of horizon-crossing drugs, plus
retained/lost/gained crossers relative to the base treatment.

Writes ONLY:
  results/echo_v63_gpu_final/task_g4_davis_censoring_audit.csv     (per-drug long, 1818 rows)
  results/echo_v63_gpu_final/task_g4_davis_censoring_aggregate.csv (27 rows)
  results/echo_v63_gpu_final/task_g4_davis_censoring_summary.json
  results/echo_v63_gpu_final/PROGRESS_LOG.md (append)
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g4_common as C

BLIND = C.ROOT / "results" / "echo_v63_blind"
DAVIS = C.ROOT / "data_cache" / "echo_v5" / "davis"
OUT = C.OUT
CSV_AUDIT = OUT / "task_g4_davis_censoring_audit.csv"
CSV_AGG = OUT / "task_g4_davis_censoring_aggregate.csv"
JSON = OUT / "task_g4_davis_censoring_summary.json"

SCEN_SHORT = {
    "LIT_PRIMARY_WT_ONLY": "WT_ONLY",
    "LIT_PRIMARY_ALL_442": "ALL_442",
    "ARGMIN_KD_SENSITIVITY": "ARGMIN",
}
SCENS = ["LIT_PRIMARY_WT_ONLY", "LIT_PRIMARY_ALL_442", "ARGMIN_KD_SENSITIVITY"]
CONCS = [10.0, 100.0, 1000.0]
TREATMENTS = ["base", "inf", "kd50k"]


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def horizon_rows(kd_row, on_idx, off_idx, c, mode):
    """Return canonical metrics + observed/censored w_tail split."""
    kd = np.asarray(kd_row, dtype=float)
    on_kd = kd[on_idx]
    off_kd = kd[off_idx]
    kd_T = float(on_kd.min())
    w_T = float(c / kd_T)

    obs_mask = off_kd < 10000.0
    cen_mask = ~obs_mask
    w_obs = (c / off_kd[obs_mask]).astype(float)
    if mode == "base":
        w_cen = np.full(int(cen_mask.sum()), float(c / 10000.0))
    elif mode == "inf":
        w_cen = np.zeros(int(cen_mask.sum()), dtype=float)
    elif mode == "kd50k":
        w_cen = np.full(int(cen_mask.sum()), float(c / 50000.0))
    else:
        raise ValueError(mode)

    n_obs = int(w_obs.size)
    n_cen = int(w_cen.size)
    if n_obs + n_cen == 0:
        w1 = 0.0
        w_tail_obs = 0.0
        w_tail_cen = 0.0
        w1_kd = float("nan")
        w1_is_censored = False
    else:
        # np.argmax on concatenated [w_obs, w_cen] (obs first => obs wins ties)
        allw = np.concatenate([w_obs, w_cen])
        j = int(np.argmax(allw))
        w1 = float(allw[j])
        w1_is_censored = j >= n_obs
        w1_kd = float(off_kd[j])
        w_tail_obs = float(w_obs.sum() - (w1 if not w1_is_censored else 0.0))
        w_tail_cen = float(w_cen.sum() - (w1 if w1_is_censored else 0.0))
    w_tail = w_tail_obs + w_tail_cen
    S = w1 + w_tail
    eps = w_tail / (1.0 + S)
    bias = math.log((1.0 + S) / (1.0 + w1))
    dn = math.log(w_T / (1.0 + w1))
    de = math.log(w_T / (1.0 + S))
    crossing = bool((dn > 0.0) and (de < 0.0))
    return {
        "n_off_total": int(n_obs + n_cen),
        "n_off_observed": n_obs,
        "n_off_censored": n_cen,
        "w_T": w_T,
        "on_target_kd_min_nM": kd_T,
        "w1": w1,
        "w1_kd_nM": w1_kd,
        "w1_is_censored": w1_is_censored,
        "w_tail": w_tail,
        "w_tail_obs_contrib": w_tail_obs,
        "w_tail_cens_contrib": w_tail_cen,
        "frac_w_tail_cens": (w_tail_cen / w_tail) if w_tail > 0 else 0.0,
        "S_total": S,
        "eps_open": eps,
        "bias_exact_open": bias,
        "fold_overestimation": math.exp(bias),
        "Delta_naive_canon": dn,
        "Delta_ECHO_canon": de,
        "P_T_naive": sigmoid(dn),
        "P_T_ECHO": sigmoid(de),
        "horizon_crossing": crossing,
    }


def main() -> int:
    t0 = time.time()
    core_start = C.assert_core("start")
    OUT.mkdir(parents=True, exist_ok=True)
    C.log(f"START G4 Part3 Davis censoring audit; core SHA start OK {core_start[:12]}...", "g4-davis")

    Y = np.asarray(pickle.load(open(DAVIS / "Y", "rb"), encoding="latin1"), dtype=float)
    lig = json.loads((DAVIS / "ligands_can.txt").read_text())
    prot = json.loads((DAVIS / "proteins.txt").read_text())
    cids = list(lig.keys())
    kinases = [str(k) for k in prot.keys()]
    name_to_idx = {k: i for i, k in enumerate(kinases)}
    assert Y.shape == (68, 442), Y.shape
    assert len(cids) == 68 and len(kinases) == 442

    cls = pd.read_csv(BLIND / "phase4_davis_column_classification.csv")
    lit = pd.read_csv(BLIND / "phase4_davis_lit_results.csv", low_memory=False)
    p4sum = json.loads((BLIND / "phase4_davis_summary.json").read_text())
    assert len(lit) == 606 and lit.shape[1] == 46, lit.shape
    assert (cls["davis_kinase"].astype(str).tolist() == kinases), "classification order != proteins.txt"
    assert cls["column_index"].tolist() == list(range(442))
    wt_idx = np.where(cls["included_in_WT_ONLY"].to_numpy(bool))[0]
    all_idx = np.arange(442)
    assert len(wt_idx) == 379
    assert len(set(kinases)) == 442 and len(set(cids)) == 68
    assert not np.isnan(Y).any()
    assert (Y == 10000.0).sum() + (Y < 10000.0).sum() == Y.size

    # ---------------- audit checks ----------------
    audit = {
        "Y_shape": list(Y.shape),
        "Y_dtype": str(Y.dtype),
        "Y_nan": int(np.isnan(Y).sum()),
        "Y_min_nM": float(Y.min()),
        "Y_max_nM": float(Y.max()),
        "n_cells": int(Y.size),
        "n_observed_lt_10000": int((Y < 10000.0).sum()),
        "n_censored_eq_10000": int((Y == 10000.0).sum()),
        "frac_censored": float((Y == 10000.0).mean()),
        "n_columns": len(kinases),
        "n_unique_columns": len(set(kinases)),
        "n_duplicate_columns": len(kinases) - len(set(kinases)),
        "n_drugs": len(cids),
        "n_unique_drugs": len(set(cids)),
        "n_duplicate_drugs": len(cids) - len(set(cids)),
        "column_classification_rows": int(len(cls)),
        "column_class_counts": cls["column_class"].value_counts().to_dict(),
        "WT_ONLY_columns": int(len(wt_idx)),
        "classification_exact_order_matches_proteins_txt": True,
        "lit_results_shape": list(lit.shape),
        "lit_results_nan_by_col": {k: int(v) for k, v in lit.isna().sum().items() if v > 0},
        "lit_numeric_nan_total": int(lit.select_dtypes(include=[np.number]).isna().sum().sum()),
        "lit_nan_interpretation": "primary_targets NaN 3 = pan-control Staurosporine in ARGMIN scenario (no curated primary target); co_primary_targets NaN 156 = empty co-primary fields; no numeric NaN.",
        "scenario_conc_rows": {f"{SCEN_SHORT[s]}|{int(c)}": int(((lit.scenario == s) & (lit.c_nM == c)).sum())
                               for s in SCENS for c in CONCS},
        "on_target_positions_at_10000": 0,  # verified below
    }
    # on-target censoring check
    on_pos = 0
    on_total = 0
    for r in lit.itertuples():
        oi = [name_to_idx[x] for x in str(r.on_target_columns).split("|")]
        on_total += len(oi)
        on_pos += int((Y[int(r.drug_index), oi] == 10000.0).sum())
    audit["on_target_positions"] = int(on_total)
    audit["on_target_positions_at_10000"] = int(on_pos)
    audit["on_target_columns_censored"] = int(on_pos)
    assert on_pos == 0

    # ---------------- Selumetinib 3.76 vs 3.77 audit ----------------
    sel = lit[lit.drug_name == "Selumetinib"].sort_values(["scenario", "c_nM"])
    assert len(sel) == 9 and sel.drug_index.nunique() == 1
    si = int(sel.drug_index.iloc[0])
    sel_wt100 = sel[(sel.scenario == "LIT_PRIMARY_WT_ONLY") & (sel.c_nM == 100.0)].iloc[0]
    on_sel = [name_to_idx[x] for x in str(sel_wt100.on_target_columns).split("|")]
    off_sel = np.setdiff1d(wt_idx, on_sel)
    kd_off = Y[si, off_sel]
    w_sel = 100.0 / kd_off
    w_sel_obs = w_sel[kd_off < 10000.0]
    w_sel_cen = w_sel[kd_off == 10000.0]
    w1_sel = float(w_sel.max())
    w_tail_direct = float(w_sel.sum() - w1_sel)
    S_direct = float(w_sel.sum())
    j1 = int(np.argmax(w_sel))
    sel_audit = {
        "drug_index": si,
        "pubchem_cid": str(cids[si]),
        "scenario": "LIT_PRIMARY_WT_ONLY",
        "c_nM": 100.0,
        "on_target_columns": str(sel_wt100.on_target_columns),
        "on_target_kd_min_nM": float(Y[si, on_sel].min()),
        "on_target_kd_values_nM": {kinases[j]: float(Y[si, j]) for j in on_sel},
        "n_off_targets": int(len(off_sel)),
        "n_off_observed_lt_10000": int((kd_off < 10000.0).sum()),
        "n_off_censored_eq_10000": int((kd_off == 10000.0).sum()),
        "w1": w1_sel,
        "w1_kinase": kinases[int(off_sel[j1])],
        "w1_kd_nM": float(kd_off[j1]),
        "w_tail_phase4_csv": float(sel_wt100.w_tail),
        "S_total_phase4_csv": float(sel_wt100.S_total),
        "w_tail_direct_from_Y": w_tail_direct,
        "S_total_direct_from_Y": S_direct,
        "w_tail_round2": round(w_tail_direct, 2),
        "S_total_round2": round(S_direct, 2),
        "S_total_minus_w_tail": float(S_direct - w_tail_direct),
        "w1_check": float(100.0 / 7000.0),
        "resolution": "3.76 = w_tail (sum of all off-target weights except the top one); 3.77 = S_total = w_tail + w1 = 3.76 + 100/7000 = 3.774286. Both are correct; the apparent 3.76-vs-3.77 difference is w_tail vs w1+w_tail, not a missing/NaN/duplicate error. phase4 CSV stores both consistently (w_tail=3.76, S_total=3.7742857142857). No NaN, no duplicate drug row, no duplicate kinase column.",
        "w_obs_sum": float(w_sel_obs.sum()),
        "w_cens_sum": float(w_sel_cen.sum()),
        "w_tail_obs_contrib": float(w_sel_obs.sum() - w1_sel),
        "w_tail_cens_contrib": float(w_sel_cen.sum()),
        "frac_w_tail_cens": float(w_sel_cen.sum() / w_tail_direct),
        "Selumetinib_9_rows_unique": True,
    }
    # consistency: all phase4 w_tail/S_total/censoring etc. reproduced in base mode

    # ---------------- per-drug x scenario x c x treatment ----------------
    recs = []
    horizon_lists = {}
    base_key = {}
    for r in lit.itertuples():
        scen = str(r.scenario)
        short = SCEN_SHORT[scen]
        c = float(r.c_nM)
        di = int(r.drug_index)
        oi = [name_to_idx[x] for x in str(r.on_target_columns).split("|")]
        if scen == "LIT_PRIMARY_WT_ONLY":
            off = np.setdiff1d(wt_idx, oi)
        else:
            off = np.setdiff1d(all_idx, oi)
        assert len(off) == int(r.n_off_targets), (r.drug_name, scen, len(off), r.n_off_targets)
        for mode in TREATMENTS:
            m = horizon_rows(Y[di], oi, off, c, mode)
            rec = {
                "scenario": short,
                "c_nM": c,
                "drug_index": di,
                "drug_name": str(r.drug_name),
                "pan_control": int(r.pan_control),
                "treatment": mode,
                "censor_rule": {"base": "Kd=10000 (w=c/10000)", "inf": "Kd=inf (w=0; observed off-targets only)",
                                "kd50k": "Kd=50000 (w=c/50000)"}[mode],
                **m,
            }
            recs.append(rec)
            if mode == "base":
                base_key[(short, c, di)] = m
            if mode == "inf":
                horizon_lists.setdefault((short, c), {})["inf"] = horizon_lists.setdefault((short, c), {}).get("inf", [])
            # horizon lists are filled below from recs
    out = pd.DataFrame(recs)
    # order treatments base, inf, kd50k
    out["treatment"] = pd.Categorical(out["treatment"], categories=TREATMENTS, ordered=True)
    out["_scen"] = out["scenario"].map({v: i for i, v in enumerate(["WT_ONLY", "ALL_442", "ARGMIN"])})
    out = out.sort_values(["_scen", "c_nM", "drug_index", "treatment"], kind="stable").drop(columns=["_scen"]).reset_index(drop=True)
    out["treatment"] = out["treatment"].astype(str)

    # base reproduction against phase4 CSV
    base = out[out.treatment == "base"].copy()
    lit_key = lit.assign(scenario_short=lit.scenario.map(SCEN_SHORT)).set_index(
        ["scenario_short", "c_nM", "drug_index"])
    max_abs = {}
    for col_out, col_p4 in [("w_tail", "w_tail"), ("w1", "w1"), ("S_total", "S_total"),
                            ("eps_open", "eps_open"), ("bias_exact_open", "bias_exact_open_kBT"),
                            ("fold_overestimation", "fold_overestimation_exp_bias")]:
        a = base.set_index(["scenario", "c_nM", "drug_index"])[col_out]
        b = lit_key[col_p4]
        common = a.index.intersection(b.index)
        err = float(np.max(np.abs(a.loc[common].to_numpy(float) - b.loc[common].to_numpy(float))))
        max_abs[col_out] = err
    # canonical deltas: phase4 stored opposite sign
    for col_out, col_p4 in [("Delta_naive_canon", "delta_naive_open_kBT"),
                            ("Delta_ECHO_canon", "delta_echo_open_kBT")]:
        a = base.set_index(["scenario", "c_nM", "drug_index"])[col_out]
        b = lit_key[col_p4]
        common = a.index.intersection(b.index)
        err = float(np.max(np.abs(a.loc[common].to_numpy(float) + b.loc[common].to_numpy(float))))
        max_abs[col_out + "_plus_phase4_stored"] = err
    # base horizon crossing must equal canonical sign-audit counts (7,13,16 / 10,13,16 / 38,50,55)
    base_hc = base.groupby(["scenario", "c_nM"])["horizon_crossing"].sum().to_dict()
    expected_base = {
        ("WT_ONLY", 10.0): 7, ("WT_ONLY", 100.0): 13, ("WT_ONLY", 1000.0): 16,
        ("ALL_442", 10.0): 10, ("ALL_442", 100.0): 13, ("ALL_442", 1000.0): 16,
        ("ARGMIN", 10.0): 38, ("ARGMIN", 100.0): 50, ("ARGMIN", 1000.0): 55,
    }
    hc_ok = {f"{k[0]}|{int(k[1])}": {"base": int(base_hc.get(k, -1)), "expected": v, "match": int(base_hc.get(k, -1)) == v}
             for k, v in expected_base.items()}
    repro_ok = all(v < 1e-9 for v in max_abs.values()) and all(x["match"] for x in hc_ok.values())
    C.log(f"base reproduction: max_abs={max_abs}; horizon_counts_match={all(x['match'] for x in hc_ok.values())}", "g4-davis")
    assert repro_ok, (max_abs, hc_ok)

    # ---------------- aggregate table ----------------
    agg_rows = []
    for sc in ["WT_ONLY", "ALL_442", "ARGMIN"]:
        for c in CONCS:
            sub_base = out[(out.scenario == sc) & (out.c_nM == c) & (out.treatment == "base")]
            base_names = set(sub_base.loc[sub_base.horizon_crossing, "drug_name"])
            for mode in TREATMENTS:
                sub = out[(out.scenario == sc) & (out.c_nM == c) & (out.treatment == mode)]
                names = set(sub.loc[sub.horizon_crossing, "drug_name"])
                agg_rows.append({
                    "scenario": sc, "c_nM": c, "treatment": mode,
                    "n_drugs": int(len(sub)),
                    "mean_w_tail": float(sub.w_tail.mean()),
                    "median_w_tail": float(sub.w_tail.median()),
                    "mean_S_total": float(sub.S_total.mean()),
                    "median_S_total": float(sub.S_total.median()),
                    "mean_bias_exact_kBT": float(sub.bias_exact_open.mean()),
                    "median_bias_exact_kBT": float(sub.bias_exact_open.median()),
                    "mean_fold_overestimation": float(sub.fold_overestimation.mean()),
                    "median_fold_overestimation": float(sub.fold_overestimation.median()),
                    "max_bias_kBT": float(sub.bias_exact_open.max()),
                    "max_bias_drug": str(sub.loc[sub.bias_exact_open.idxmax(), "drug_name"]),
                    "mean_eps_open": float(sub.eps_open.mean()),
                    "n_horizon_crossing": int(sub.horizon_crossing.sum()),
                    "pct_horizon_crossing": round(100.0 * sub.horizon_crossing.mean(), 4),
                    "n_horizon_retained_from_base": int(len(names & base_names)),
                    "n_horizon_lost_vs_base": int(len(base_names - names)),
                    "n_horizon_gained_vs_base": int(len(names - base_names)),
                    "n_drugs_with_censored_w_in_tail": int((sub.w_tail_cens_contrib > 0).sum()),
                    "mean_n_off_observed": float(sub.n_off_observed.mean()),
                    "mean_n_off_censored": float(sub.n_off_censored.mean()),
                    "mean_w_tail_cens_contrib": float(sub.w_tail_cens_contrib.mean()),
                    "mean_w_tail_obs_contrib": float(sub.w_tail_obs_contrib.mean()),
                    "median_frac_w_tail_cens": float(sub.frac_w_tail_cens.median()),
                    "mean_frac_w_tail_cens": float(sub.frac_w_tail_cens.mean()),
                })
    agg = pd.DataFrame(agg_rows)
    C.write_csv(CSV_AGG, agg)
    C.write_csv(CSV_AUDIT, out)
    C.log(f"wrote {C.rel(CSV_AUDIT)} rows={len(out)} and {C.rel(CSV_AGG)} rows={len(agg)}", "g4-davis")

    # ---------------- horizon crossing sensitivity details ----------------
    hc = {}
    for sc in ["WT_ONLY", "ALL_442", "ARGMIN"]:
        hc[sc] = {}
        for c in CONCS:
            keys = {}
            sets = {}
            for mode in TREATMENTS:
                s = out[(out.scenario == sc) & (out.c_nM == c) & (out.treatment == mode)]
                keys[mode] = int(s.horizon_crossing.sum())
                sets[mode] = set(s.loc[s.horizon_crossing, "drug_name"])
            hc[sc][str(int(c))] = {
                "n_drugs": int(len(out[(out.scenario == sc) & (out.c_nM == c) & (out.treatment == "base")])),
                "base_n": keys["base"], "cens_inf_n": keys["inf"], "cens_50000_n": keys["kd50k"],
                "retained_base_to_inf": len(sets["base"] & sets["inf"]),
                "lost_base_to_inf": sorted(sets["base"] - sets["inf"]),
                "gained_base_to_inf": sorted(sets["inf"] - sets["base"]),
                "retained_base_to_50000": len(sets["base"] & sets["kd50k"]),
                "lost_base_to_50000": sorted(sets["base"] - sets["kd50k"]),
                "gained_base_to_50000": sorted(sets["kd50k"] - sets["base"]),
                "base_list": sorted(sets["base"]),
                "cens_inf_list": sorted(sets["inf"]),
                "cens_50000_list": sorted(sets["kd50k"]),
            }

    # ---------------- observed vs censored contribution ----------------
    contrib = {}
    for sc in ["WT_ONLY", "ALL_442", "ARGMIN"]:
        contrib[sc] = {}
        for c in CONCS:
            s = out[(out.scenario == sc) & (out.c_nM == c) & (out.treatment == "base")]
            contrib[sc][str(int(c))] = {
                "n_drugs": int(len(s)),
                "n_off_targets_mean": float(s.n_off_total.mean()),
                "n_off_targets_total": int(s.n_off_total.sum()),
                "n_off_observed_mean": float(s.n_off_observed.mean()),
                "n_off_censored_mean": float(s.n_off_censored.mean()),
                "total_w_tail": float(s.w_tail.sum()),
                "total_w_tail_obs_contrib": float(s.w_tail_obs_contrib.sum()),
                "total_w_tail_cens_contrib": float(s.w_tail_cens_contrib.sum()),
                "pct_w_tail_from_censored": round(100.0 * float(s.w_tail_cens_contrib.sum() / s.w_tail.sum()), 4),
                "median_pct_w_tail_from_censored": round(100.0 * float(s.frac_w_tail_cens.median()), 4),
                "mean_w_tail": float(s.w_tail.mean()),
                "mean_w_tail_obs_contrib": float(s.w_tail_obs_contrib.mean()),
                "mean_w_tail_cens_contrib": float(s.w_tail_cens_contrib.mean()),
                "n_drugs_all_off_censored": int((s.n_off_observed == 0).sum()),
            }

    # ---------------- Selumetinib under all 3 treatments ----------------
    sel_treat = {}
    for mode in TREATMENTS:
        r = out[(out.scenario == "WT_ONLY") & (out.c_nM == 100.0) & (out.drug_name == "Selumetinib") & (out.treatment == mode)].iloc[0]
        sel_treat[mode] = {k: C.clean(r[k]) for k in [
            "n_off_observed", "n_off_censored", "w1", "w_tail", "w_tail_obs_contrib", "w_tail_cens_contrib",
            "S_total", "eps_open", "bias_exact_open", "fold_overestimation", "Delta_naive_canon",
            "Delta_ECHO_canon", "P_T_naive", "P_T_ECHO", "horizon_crossing"]}

    summary = {
        "task": "G4 Part 3 Davis 67x442/68x442 right-censoring sensitivity + Selumetinib 3.76/3.77 audit",
        "generated": C.now(),
        "status": "complete",
        "core_sha256_start": core_start,
        "core_sha256_end": C.assert_core("summary"),
        "inputs": {
            "Y": {"path": "data_cache/echo_v5/davis/Y", "sha256": C.sha256(DAVIS / "Y")},
            "proteins": {"path": "data_cache/echo_v5/davis/proteins.txt", "sha256": C.sha256(DAVIS / "proteins.txt")},
            "ligands": {"path": "data_cache/echo_v5/davis/ligands_can.txt", "sha256": C.sha256(DAVIS / "ligands_can.txt")},
            "phase4_results": {"path": "results/echo_v63_blind/phase4_davis_lit_results.csv", "sha256": C.sha256(BLIND / "phase4_davis_lit_results.csv")},
            "column_classification": {"path": "results/echo_v63_blind/phase4_davis_column_classification.csv", "sha256": C.sha256(BLIND / "phase4_davis_column_classification.csv")},
            "phase4_summary": {"path": "results/echo_v63_blind/phase4_davis_summary.json", "sha256": C.sha256(BLIND / "phase4_davis_summary.json")},
        },
        "audit": audit,
        "selumetinib_100nM_WT_ONLY_audit": sel_audit,
        "selumetinib_treatments": sel_treat,
        "base_reproduction": {
            "max_abs_diff_vs_phase4": max_abs,
            "base_horizon_counts_vs_sign_audit": hc_ok,
            "pass": bool(repro_ok),
            "note": "canonical Delta = -phase4 stored delta; base treatment reproduces phase4 w_tail/w1/S/eps/bias/fold and canonical sign-audit horizon counts.",
        },
        "censoring_definition": {
            "Y_cap_nM": 10000.0,
            "applies_to": "OFF-targets only; curated on-targets are unchanged (0/1968 on-target Kd are at the 10,000 cap).",
            "treatments": {"base": "Kd=10000 (w=c/10000)", "inf": "Kd=inf (w=0; strictly observed off-targets only)", "kd50k": "Kd=50000 (w=c/50000)"},
        },
        "horizon_crossing_definition": "Delta_naive_canon > 0 AND Delta_ECHO_canon < 0, i.e. P_T_naive > 0.5 and P_T_ECHO < 0.5 (naive 1+w1 model says on-target engagement >50%, exact open ECHO says <50%).",
        "horizon_crossing_sensitivity": hc,
        "observed_vs_censored_contribution_base": contrib,
        "concentration_detail_ignored": "conc 10/100/1000 nM as in phase4; 67 non-pan drugs for WT_ONLY/ALL_442 and 68 for ARGMIN (Staurosporine pan control included only in ARGMIN).",
        "outputs": {
            "per_drug_csv": C.rel(CSV_AUDIT), "aggregate_csv": C.rel(CSV_AGG),
            "rows_per_drug": int(len(out)), "rows_aggregate": int(len(agg)),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    C.write_json(JSON, summary)
    C.log("KEY horizon crossing counts (base -> cens=inf -> cens=50k): "
          + "; ".join(f"{sc} c={int(c)}: {v['base_n']}->{v['cens_inf_n']}->{v['cens_50000_n']} (retained {v['retained_base_to_inf']})"
                      for sc, cc in hc.items() for c, v in [(float(k), v) for k, v in cc.items()]), "g4-davis")
    C.log(f"DONE G4 Part3 elapsed={time.time()-t0:.1f}s core SHA end OK", "g4-davis")
    return 0


if __name__ == "__main__":
    sys.exit(main())
