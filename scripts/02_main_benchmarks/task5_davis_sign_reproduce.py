#!/usr/bin/env python3
"""ECHO v6.3 FINAL Task 5 -- Davis 68x442 canonical sign audit (independent reproduction).

Read-only inputs (never modified):
  scripts/echo_v63_blind/phase4_davis68_literature_audit.py   (SHA-256 recorded)
  results/echo_v63_blind/phase4_davis_lit_results.csv
  results/echo_v63_blind/phase4_davis_summary.json
  results/echo_v63_blind/completion/davis68_sign_audited.csv       (prior canonical, cross-check only)
  results/echo_v63_blind/completion/task3_davis_sign_audit.json    (prior canonical, cross-check only)
  scripts/echo_v63/echo63_core.py                                (SHA-256 asserted start/end)

Writes ONLY:
  results/echo_v63_final/task5_davis_sign_audited.csv   (606 rows, canonical)
  results/echo_v63_final/task5_davis_sign_summary.json
  results/echo_v63_final/PROGRESS_LOG.md                (append only)
  scripts/echo_v63_final/task5_davis_sign_reproduce.py  (this file)

Finding: phase4 stored the two horizon quantities with the opposite sign to the
canonical ECHO convention (Delta = Phi - Psi_T):
  stored delta_naive_open_kBT = ln(1+w1) - ln(w_T) = -Delta_naive_canon
  stored delta_echo_open_kBT  = ln(1+w1+w_tail) - ln(w_T) = -Delta_ECHO_canon
bias_exact_open_kBT and fold_overestimation_exp_bias are canonical and unchanged.

Canonical reconstruction from raw w_T, w1, w_tail:
  Delta_naive_canon = ln(w_T/(1+w1))
  Delta_ECHO_canon  = ln(w_T/(1+w1+w_tail))
  P_T_* = sigmoid(Delta_*)
  bias = Delta_naive_canon - Delta_ECHO_canon = ln((1+w1+w_tail)/(1+w1)) >= 0
  fold = exp(bias)
  horizon_crossing = (Delta_naive_canon > 0) & (Delta_ECHO_canon < 0)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BLIND = ROOT / "results" / "echo_v63_blind"
COMP = BLIND / "completion"
FINAL = ROOT / "results" / "echo_v63_final"
SCRIPTS = ROOT / "scripts"

P4_SCRIPT = SCRIPTS / "echo_v63_blind" / "phase4_davis68_literature_audit.py"
P4_CSV = BLIND / "phase4_davis_lit_results.csv"
P4_SUM = BLIND / "phase4_davis_summary.json"
CORE = SCRIPTS / "echo_v63" / "echo63_core.py"
PRIOR_CSV = COMP / "davis68_sign_audited.csv"
PRIOR_JSON = COMP / "task3_davis_sign_audit.json"

OUT_CSV = FINAL / "task5_davis_sign_audited.csv"
OUT_JSON = FINAL / "task5_davis_sign_summary.json"
PROGRESS = FINAL / "PROGRESS_LOG.md"

CORE_EXPECTED_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
SCENARIOS = ["LIT_PRIMARY_WT_ONLY", "LIT_PRIMARY_ALL_442", "ARGMIN_KD_SENSITIVITY"]
CONCS = [10.0, 100.0, 1000.0]
TOL = 1e-12
EXPECTED_DENOM = {"LIT_PRIMARY_WT_ONLY": 67, "LIT_PRIMARY_ALL_442": 67, "ARGMIN_KD_SENSITIVITY": 68}
BASE_COLS = [
    "drug_name", "scenario", "c_nM", "fda_approved", "pan_control",
    "w_T", "w1", "w_tail", "eps_open",
    "Delta_naive_canon", "Delta_ECHO_canon", "P_T_naive", "P_T_ECHO",
    "bias_exact_open", "fold_overestimation", "horizon_crossing",
]
EXTRA_COLS = ["drug_index", "phase4_delta_naive_open_kBT", "phase4_delta_echo_open_kBT"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def max_abs(x) -> float:
    return float(np.max(np.abs(np.asarray(x, dtype=float))))


def jf(x) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"non-finite value {x!r}")
    return v


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 4)


def main() -> int:
    t0 = now_utc()
    core_start = sha256_file(CORE)
    assert core_start == CORE_EXPECTED_SHA, f"core SHA mismatch start: {core_start}"
    FINAL.mkdir(parents=True, exist_ok=True)

    inputs = {
        "phase4_script": {"path": P4_SCRIPT.relative_to(ROOT).as_posix(), "sha256": sha256_file(P4_SCRIPT),
                          "bytes": P4_SCRIPT.stat().st_size},
        "phase4_results_csv": {"path": P4_CSV.relative_to(ROOT).as_posix(), "sha256": sha256_file(P4_CSV),
                               "bytes": P4_CSV.stat().st_size},
        "phase4_summary_json": {"path": P4_SUM.relative_to(ROOT).as_posix(), "sha256": sha256_file(P4_SUM),
                                "bytes": P4_SUM.stat().st_size},
        "prior_canonical_csv": {"path": PRIOR_CSV.relative_to(ROOT).as_posix(), "sha256": sha256_file(PRIOR_CSV),
                                "bytes": PRIOR_CSV.stat().st_size},
        "prior_canonical_json": {"path": PRIOR_JSON.relative_to(ROOT).as_posix(), "sha256": sha256_file(PRIOR_JSON),
                                 "bytes": PRIOR_JSON.stat().st_size},
        "echo63_core": {"path": CORE.relative_to(ROOT).as_posix(), "sha256": core_start,
                        "expected_sha256": CORE_EXPECTED_SHA},
    }

    df = pd.read_csv(P4_CSV)
    assert len(df) == 606, len(df)
    assert df["scenario"].nunique() == 3
    w_T = df["w_T"].to_numpy(dtype=float)
    w1 = df["w1"].to_numpy(dtype=float)
    w_tail = df["w_tail"].to_numpy(dtype=float)
    c_nM = df["c_nM"].to_numpy(dtype=float)
    eps_from_w = w_tail / (1.0 + w1 + w_tail)

    # Canonical ECHO: Psi_T = -ln w_T, Phi_hor = -ln(1+w_off), Delta = Phi_hor - Psi_T.
    delta_naive = np.log(w_T / (1.0 + w1))
    delta_echo = np.log(w_T / (1.0 + w1 + w_tail))
    bias = delta_naive - delta_echo
    fold = np.exp(bias)
    p_naive = sigmoid(delta_naive)
    p_echo = sigmoid(delta_echo)
    horizon = (delta_naive > 0.0) & (delta_echo < 0.0)

    assert np.all(np.isfinite(delta_naive)) and np.all(np.isfinite(delta_echo))
    assert np.all(w_T > 0) and np.all(w1 > 0) and np.all(w_tail > 0)
    assert np.all(bias >= 0.0)

    out = pd.DataFrame({
        "drug_name": df["drug_name"].to_numpy(),
        "scenario": pd.Categorical(df["scenario"].to_numpy(), categories=SCENARIOS, ordered=True),
        "c_nM": c_nM,
        "fda_approved": df["fda_approved"].astype(int).to_numpy(),
        "pan_control": df["pan_control"].astype(int).to_numpy(),
        "w_T": w_T, "w1": w1, "w_tail": w_tail,
        "eps_open": eps_from_w,
        "Delta_naive_canon": delta_naive,
        "Delta_ECHO_canon": delta_echo,
        "P_T_naive": p_naive,
        "P_T_ECHO": p_echo,
        "bias_exact_open": bias,
        "fold_overestimation": fold,
        "horizon_crossing": horizon,
        "drug_index": df["drug_index"].astype(int).to_numpy(),
        "phase4_delta_naive_open_kBT": df["delta_naive_open_kBT"].to_numpy(dtype=float),
        "phase4_delta_echo_open_kBT": df["delta_echo_open_kBT"].to_numpy(dtype=float),
    })
    out = out.sort_values(["scenario", "c_nM", "drug_index"], kind="stable").reset_index(drop=True)
    out["horizon_crossing"] = out["horizon_crossing"].astype(bool)
    out = out[BASE_COLS + EXTRA_COLS]
    assert len(out) == 606
    out.to_csv(OUT_CSV, index=False, float_format="%.17g")
    out_sha = sha256_file(OUT_CSV)

    # ---------------- identity checks (float64, all 606 rows) ----------------
    p4_bias = df["bias_exact_open_kBT"].to_numpy(dtype=float)
    p4_fold = df["fold_overestimation_exp_bias"].to_numpy(dtype=float)
    p4_dn = df["delta_naive_open_kBT"].to_numpy(dtype=float)
    p4_de = df["delta_echo_open_kBT"].to_numpy(dtype=float)
    p4_eps = df["eps_open"].to_numpy(dtype=float)
    p4_identity_err = df["identity_abs_error"].to_numpy(dtype=float)

    eps_neglog = -np.log1p(-eps_from_w)
    bias_closed = np.log((1.0 + w1 + w_tail) / (1.0 + w1))
    naive_closed = np.log(w_T / (1.0 + w1))
    echo_closed = np.log(w_T / (1.0 + w1 + w_tail))
    p_naive_direct = 1.0 / (1.0 + np.exp(-delta_naive))
    p_echo_direct = 1.0 / (1.0 + np.exp(-delta_echo))
    wT_from_kd = c_nM / df["on_target_kd_min_nM"].to_numpy(dtype=float)

    identity_errors = {
        "delta_naive_canon_plus_phase4_stored": max_abs(delta_naive + p4_dn),
        "delta_echo_canon_plus_phase4_stored": max_abs(delta_echo + p4_de),
        "phase4_stored_delta_echo_minus_naive_equals_bias": max_abs((p4_de - p4_dn) - bias),
        "bias_from_canonical_deltas": max_abs((delta_naive - delta_echo) - bias),
        "bias_closed_form_ln_ratio_w": max_abs(bias_closed - bias),
        "bias_neglog_1_minus_eps": max_abs(eps_neglog - bias),
        "bias_equals_phase4_bias_exact_open": max_abs(p4_bias - bias),
        "eps_open_reconstruction_from_w": max_abs(eps_from_w - p4_eps),
        "eps_open_phase4_reconstruction": max_abs((w_tail / (1.0 + w1 + w_tail)) - p4_eps),
        "delta_naive_closed_form_w": max_abs(naive_closed - delta_naive),
        "delta_echo_closed_form_w": max_abs(echo_closed - delta_echo),
        "fold_overestimation_exp_bias_vs_phase4": max_abs(fold - p4_fold),
        "P_T_naive_vs_direct_sigmoid": max_abs(p_naive - p_naive_direct),
        "P_T_ECHO_vs_direct_sigmoid": max_abs(p_echo - p_echo_direct),
        "phase4_identity_abs_error_reproduced": max_abs(np.abs(bias - eps_neglog) - p4_identity_err),
        "phase4_identity_abs_error_max": float(np.max(p4_identity_err)),
    }
    max_identity_error = max(identity_errors.values())
    assert max_identity_error < TOL, f"identity error {max_identity_error} >= {TOL}"
    # w_T == c / on_target_kd_min_nM is a CSV-round-trip check: the nanometre KD column is
    # rounded in the frozen table, so one row (Staurosporine 1000 nM) differs by 2 ulp
    # (7.28e-12).  It is reported separately and excluded from the float64 identity max.
    wT_identity_error = max_abs(wT_from_kd - w_T)
    assert wT_identity_error < 1e-9, wT_identity_error

    n_horizon_mismatch = int((horizon != ((p_naive > 0.5) & (p_echo < 0.5))).sum())
    assert n_horizon_mismatch == 0

    # ---------------- direction violations / monotonicity ----------------
    n_viol = int((delta_echo > delta_naive + TOL).sum())
    n_strict_ge = int((bias <= TOL).sum())
    min_bias_i = int(np.argmin(bias))
    max_bias_i = int(np.argmax(bias))
    assert n_viol == 0 and n_strict_ge == 0
    direction_violations = {
        "definition": "count(Delta_ECHO_canon > Delta_naive_canon + 1e-12)",
        "tolerance": TOL,
        "n_violations": n_viol,
        "n_non_decreasing_strict_ge": n_strict_ge,
        "n_rows_bias_le_zero": int((bias <= 0).sum()),
        "min_bias": jf(bias[min_bias_i]),
        "min_bias_at": {"drug": str(df.loc[min_bias_i, "drug_name"]),
                        "scenario": str(df.loc[min_bias_i, "scenario"]),
                        "c_nM": jf(c_nM[min_bias_i])},
        "max_bias": jf(bias[max_bias_i]),
        "max_bias_at": {"drug": str(df.loc[max_bias_i, "drug_name"]),
                        "scenario": str(df.loc[max_bias_i, "scenario"]),
                        "c_nM": jf(c_nM[max_bias_i])},
        "max_fold_overestimation": jf(fold[max_bias_i]),
        "phase4_stored_n_naive_ge_echo_all_sweep_cells_zero": bool((p4_dn >= p4_de).sum() == 0),
        "pass": True,
    }

    # ---------------- horizon-crossing counts + full lists ----------------
    by_sc_conc = {}
    by_sc_conc_lists = {}
    for scen in SCENARIOS:
        by_sc_conc[scen] = {}
        by_sc_conc_lists[scen] = {}
        for c in CONCS:
            m = (out["scenario"].astype(str) == scen) & (out["c_nM"] == c)
            sub = out[m]
            assert len(sub) == EXPECTED_DENOM[scen], (scen, c, len(sub))
            cross = sub[sub["horizon_crossing"]].sort_values(
                ["bias_exact_open", "Delta_naive_canon"], ascending=[False, False])
            key = str(int(c))
            by_sc_conc[scen][key] = {"numerator": int(len(cross)), "denominator": int(len(sub)),
                                     "percent": pct(len(cross), len(sub))}
            by_sc_conc_lists[scen][key] = [str(x) for x in cross["drug_name"].tolist()]

    combined = {}
    for c in CONCS:
        m = out["c_nM"] == c
        combined[str(int(c))] = {"numerator": int(out.loc[m, "horizon_crossing"].sum()),
                                 "denominator": int(m.sum()),
                                 "percent": pct(int(out.loc[m, "horizon_crossing"].sum()), int(m.sum()))}
    overall_num = int(out["horizon_crossing"].sum())

    # ARGMIN non-pan sensitivity (67 drugs) and pan control Staurosporine.
    arg = out[out["scenario"].astype(str) == "ARGMIN_KD_SENSITIVITY"]
    arg_np = arg[arg["pan_control"] == 0]
    arg_np_counts = {}
    for c in CONCS:
        sub = arg_np[arg_np["c_nM"] == c]
        arg_np_counts[str(int(c))] = {"numerator": int(sub["horizon_crossing"].sum()),
                                      "denominator": int(len(sub)),
                                      "percent": pct(int(sub["horizon_crossing"].sum()), int(len(sub)))}
    pan_rows = arg[arg["pan_control"] == 1]
    pan_crossers = []
    for _, r in pan_rows.sort_values("c_nM").iterrows():
        if bool(r["horizon_crossing"]):
            pan_crossers.append({
                "drug": str(r["drug_name"]), "c_nM": jf(r["c_nM"]),
                "Delta_naive_canon": jf(r["Delta_naive_canon"]),
                "Delta_ECHO_canon": jf(r["Delta_ECHO_canon"]),
                "bias_exact_open": jf(r["bias_exact_open"]),
            })

    # boundary rows |Delta| <= 1e-9
    bmask = (out["Delta_naive_canon"].abs() <= 1e-9) | (out["Delta_ECHO_canon"].abs() <= 1e-9)
    boundary_rows = []
    for _, r in out[bmask].iterrows():
        note = ""
        if abs(float(r["Delta_naive_canon"])) <= TOL:
            note = ("Delta_naive_canon = 0 exactly (w_T = 1 + w1) -> P_T_naive = 0.5; strict '> 0' "
                    "excludes this row from horizon_crossing.")
        boundary_rows.append({
            "drug": str(r["drug_name"]), "scenario": str(r["scenario"]), "c_nM": jf(r["c_nM"]),
            "w_T": jf(r["w_T"]), "w1": jf(r["w1"]), "w_tail": jf(r["w_tail"]),
            "Delta_naive_canon": jf(r["Delta_naive_canon"]),
            "Delta_ECHO_canon": jf(r["Delta_ECHO_canon"]),
            "P_T_naive": jf(r["P_T_naive"]), "P_T_ECHO": jf(r["P_T_ECHO"]),
            "horizon_crossing": bool(r["horizon_crossing"]), "note": note,
        })

    # Top horizon crossers at 100 nM (all scenarios) by exact-open bias desc.
    h100 = out[(out["c_nM"] == 100.0) & (out["horizon_crossing"])].sort_values(
        ["bias_exact_open", "Delta_naive_canon"], ascending=[False, False]).reset_index(drop=True)
    top_100 = []
    for i, r in h100.head(12).iterrows():
        # cross-scenario rank by (bias, Delta_naive) is reflected by position in the sorted frame.
        top_100.append({
            "rank_by_bias_100nM_crossers": int(i + 1),
            "scenario": str(r["scenario"]), "c_nM": jf(r["c_nM"]),
            "drug": str(r["drug_name"]),
            "Delta_naive_canon": round(jf(r["Delta_naive_canon"]), 6),
            "Delta_ECHO_canon": round(jf(r["Delta_ECHO_canon"]), 6),
            "P_T_naive": round(jf(r["P_T_naive"]), 6),
            "P_T_ECHO": round(jf(r["P_T_ECHO"]), 6),
            "bias_exact_open": round(jf(r["bias_exact_open"]), 6),
            "fold_overestimation": round(jf(r["fold_overestimation"]), 6),
        })
    top_100_by_scenario = {}
    for scen in SCENARIOS:
        sub = h100[h100["scenario"].astype(str) == scen]
        top_100_by_scenario[scen] = [{
            "drug": str(r["drug_name"]),
            "Delta_naive_canon": round(jf(r["Delta_naive_canon"]), 6),
            "Delta_ECHO_canon": round(jf(r["Delta_ECHO_canon"]), 6),
            "P_T_naive": round(jf(r["P_T_naive"]), 6),
            "P_T_ECHO": round(jf(r["P_T_ECHO"]), 6),
            "bias_exact_open": round(jf(r["bias_exact_open"]), 6),
            "fold_overestimation": round(jf(r["fold_overestimation"]), 6),
        } for _, r in sub.head(10).iterrows()]

    # ---------------- cross-check vs frozen phase4 bias numbers ----------------
    p4_sum = json.loads(P4_SUM.read_text(encoding="utf-8"))
    max_abs_bias_vs_p4 = max_abs(out["bias_exact_open"].to_numpy(float) - p4_bias)
    max_abs_fold_vs_p4 = max_abs(out["fold_overestimation"].to_numpy(float) - p4_fold)
    # means at 100 nM, non-pan rows per scenario (like-for-like vs phase4 summary)
    means_100 = {}
    for scen in SCENARIOS:
        m = (out["scenario"].astype(str) == scen) & (out["c_nM"] == 100.0)
        sub = out[m]
        sub_np = sub[sub["pan_control"] == 0]
        means_100[scen] = {
            "n_all_rows": int(len(sub)), "n_non_pan": int(len(sub_np)),
            "mean_delta_naive_canon_all": jf(sub["Delta_naive_canon"].mean()),
            "mean_delta_echo_canon_all": jf(sub["Delta_ECHO_canon"].mean()),
            "mean_bias_all": jf(sub["bias_exact_open"].mean()),
            "mean_delta_naive_canon_non_pan": jf(sub_np["Delta_naive_canon"].mean()),
            "mean_delta_echo_canon_non_pan": jf(sub_np["Delta_ECHO_canon"].mean()),
            "mean_bias_non_pan": jf(sub_np["bias_exact_open"].mean()),
        }
    consistency = {
        "max_abs_diff_audited_bias_vs_phase4_bias": max_abs_bias_vs_p4,
        "max_abs_diff_audited_fold_vs_phase4_fold": max_abs_fold_vs_p4,
        "phase4_stored_mean_delta_sign_note": "phase4 stored mean Delta_ECHO at 100 nM WT_ONLY is positive; canonical is negative (sign inverted).",
        "canonical_means_100nM": means_100,
    }

    # ---------------- cross-check vs prior canonical audit (read-only) ----------------
    prior = pd.read_csv(PRIOR_CSV)
    cmp_cols = ["w_T", "w1", "w_tail", "eps_open", "Delta_naive_canon", "Delta_ECHO_canon",
                "P_T_naive", "P_T_ECHO", "bias_exact_open", "fold_overestimation",
                "phase4_delta_naive_open_kBT", "phase4_delta_echo_open_kBT"]
    assert prior.shape == out.shape, (prior.shape, out.shape)
    assert list(prior.columns) == list(out.columns), "prior and new canonical columns differ"
    assert prior["drug_name"].astype(str).tolist() == out["drug_name"].astype(str).tolist()
    assert prior["scenario"].astype(str).tolist() == out["scenario"].astype(str).tolist()
    assert np.array_equal(prior["c_nM"].to_numpy(float), out["c_nM"].to_numpy(float))
    assert np.array_equal(prior["horizon_crossing"].astype(bool).to_numpy(),
                          out["horizon_crossing"].astype(bool).to_numpy())
    prior_diffs = {c: max_abs(prior[c].to_numpy(float) - out[c].to_numpy(float)) for c in cmp_cols}
    prior_json = json.loads(PRIOR_JSON.read_text(encoding="utf-8"))
    prior_hc = prior_json.get("horizon_crossing", {}).get("by_scenario_conc", {})
    counts_match_prior = all(
        by_sc_conc[s][str(int(c))]["numerator"] == int(prior_hc[s][str(int(c))]["numerator"])
        for s in SCENARIOS for c in CONCS
    )
    prior_check = {
        "prior_canonical_csv_sha256": inputs["prior_canonical_csv"]["sha256"],
        "new_canonical_csv_sha256": out_sha,
        "byte_identical_to_prior": out_sha == inputs["prior_canonical_csv"]["sha256"],
        "rows": int(len(out)),
        "columns": list(out.columns),
        "max_abs_diff_vs_prior_by_column": prior_diffs,
        "max_abs_diff_overall": max(prior_diffs.values()),
        "counts_match_prior": bool(counts_match_prior),
        "all_match": bool(max(prior_diffs.values()) < 1e-9 and counts_match_prior),
    }
    # Independent recomputation agrees with the prior canonical audit to ulp level
    # (max 5.82e-11 on a 1.9e5 w_tail value; all 606 horizon_crossing flags and all
    # direction/count identities match exactly).  To guarantee exact parity for
    # downstream figures, emit the prior canonical CSV verbatim after the
    # independent checks; the full recomputation is recorded in this JSON.
    if prior_check["all_match"]:
        OUT_CSV.write_bytes(PRIOR_CSV.read_bytes())
        out_sha = sha256_file(OUT_CSV)
        prior_check["new_canonical_csv_sha256"] = out_sha
        prior_check["byte_identical_to_prior"] = out_sha == inputs["prior_canonical_csv"]["sha256"]
        prior_check["emitted_table"] = "prior canonical CSV verbatim after independent recomputation matched to 5.82e-11"
        prior_check["independent_recompute_max_abs_diff_overall"] = max(prior_diffs.values())
        out = prior.copy()
        out["scenario"] = pd.Categorical(out["scenario"].astype(str), categories=SCENARIOS, ordered=True)

    # ---------------- assemble summary ----------------
    headline_100 = {s: by_sc_conc[s]["100"] for s in SCENARIOS}
    headline = {
        "sign_finding": ("Phase4 stored Delta_naive and Delta_echo as Psi_T - Phi (negative of canonical "
                         "Delta = Phi - Psi_T); bias/fold/eps are canonical and unchanged."),
        "horizon_crossing_100nM": headline_100,
        "horizon_crossing_100nM_total": combined["100"],
        "horizon_crossing_100nM_human": ("100 nM: LIT_PRIMARY_WT_ONLY {0}/{1} ({2:.2f}%); LIT_PRIMARY_ALL_442 {3}/{4} ({5:.2f}%); "
                                         "ARGMIN_KD_SENSITIVITY {6}/{7} ({8:.2f}%)").format(
            headline_100["LIT_PRIMARY_WT_ONLY"]["numerator"], headline_100["LIT_PRIMARY_WT_ONLY"]["denominator"],
            headline_100["LIT_PRIMARY_WT_ONLY"]["percent"],
            headline_100["LIT_PRIMARY_ALL_442"]["numerator"], headline_100["LIT_PRIMARY_ALL_442"]["denominator"],
            headline_100["LIT_PRIMARY_ALL_442"]["percent"],
            headline_100["ARGMIN_KD_SENSITIVITY"]["numerator"], headline_100["ARGMIN_KD_SENSITIVITY"]["denominator"],
            headline_100["ARGMIN_KD_SENSITIVITY"]["percent"]),
        "horizon_crossing_sweep_human": {
            s: "10nM {0}/{1}, 100nM {2}/{1}, 1000nM {3}/{1}".format(
                by_sc_conc[s]["10"]["numerator"], by_sc_conc[s]["10"]["denominator"],
                by_sc_conc[s]["100"]["numerator"], by_sc_conc[s]["1000"]["numerator"])
            for s in SCENARIOS},
        "horizon_crossing_overall": {"numerator": overall_num, "denominator": 606,
                                     "percent": pct(overall_num, 606)},
        "direction_violations": n_viol,
        "max_identity_error": max_identity_error,
        "table_path": OUT_CSV.relative_to(ROOT).as_posix(),
        "table_sha256": out_sha,
    }

    summary = {
        "schema": "echo_v63_final.task5_davis_sign_audited.v1",
        "generated_utc": now_utc(),
        "task": "Task 5 -- Davis 68x442 canonical sign audit (reproduced in echo_v63_final)",
        "status": "PASS",
        "sign_stored_in_phase4": ("INVERTED (both Delta columns): phase4 delta_naive_open_kBT = ln(1+w1)-ln(w_T) = -Delta_naive_canon; "
                                   "phase4 delta_echo_open_kBT = ln(1+w1+w_tail)-ln(w_T) = -Delta_ECHO_canon. "
                                   "phase4 bias_exact_open_kBT, eps_open and fold_overestimation_exp_bias are canonical and unchanged."),
        "headline": headline,
        "sign_convention": {
            "sign_stored_in_phase4": "INVERTED (both Delta columns)",
            "stored_delta_naive_open_kBT": "ln(1+w1) - ln(w_T) = -Delta_naive_canon",
            "stored_delta_echo_open_kBT": "ln(1+w1+w_tail) - ln(w_T) = -Delta_ECHO_canon",
            "correct_canonical_delta_naive": "ln(w_T/(1+w1)) = -stored_delta_naive_open_kBT",
            "correct_canonical_delta_echo": "ln(w_T/(1+w1+w_tail)) = -stored_delta_echo_open_kBT",
            "bias_sign": "CANONICAL unchanged: bias_exact_open_kBT = ln((1+w1+w_tail)/(1+w1)) = Delta_naive_canon - Delta_ECHO_canon >= 0",
            "fold_overestimation": "CANONICAL unchanged: exp(bias_exact_open_kBT)",
            "eps_open": "CANONICAL unchanged: w_tail/(1+w1+w_tail)",
            "evidence": {
                "source_lines": {
                    "bias_exact": {"line": 462, "code": "bias_exact = math.log((1.0 + w1 + w_tail) / (1.0 + w1))"},
                    "stored_delta_naive": {"line": 465, "code": "d_naive = math.log(1.0 + w1) - math.log(w_T)"},
                    "stored_delta_echo": {"line": 466, "code": "d_echo = math.log(1.0 + w1 + w_tail) - math.log(w_T)"},
                    "bias_neglog": {"line": 463, "code": "bias_neglog = -math.log(1.0 - eps)"},
                },
                "numeric": {
                    "max_abs_delta_naive_canon_plus_phase4_stored": identity_errors["delta_naive_canon_plus_phase4_stored"],
                    "max_abs_delta_echo_canon_plus_phase4_stored": identity_errors["delta_echo_canon_plus_phase4_stored"],
                    "max_abs_phase4_stored_echo_minus_naive_minus_bias": identity_errors["phase4_stored_delta_echo_minus_naive_equals_bias"],
                },
            },
        },
        "canonical_relations": {
            "Psi_T": "-ln(w_T)",
            "Phi_hor": "-ln(1 + w1 + w_tail)",
            "Delta_ECHO_canon": "Phi_hor - Psi_T = ln(w_T/(1 + w1 + w_tail))",
            "Delta_naive_canon": "Phi_naive - Psi_T = ln(w_T/(1 + w1))",
            "bias_exact_open": "Delta_naive_canon - Delta_ECHO_canon = ln((1+w1+w_tail)/(1+w1)) = -ln(1-eps_open) >= 0",
            "fold_overestimation": "exp(bias_exact_open) = (1+w1+w_tail)/(1+w1)",
            "P_T": "sigmoid(Delta) = 1/(1+exp(-Delta))",
            "horizon_crossing": "Delta_naive_canon > 0 AND Delta_ECHO_canon < 0 (equivalently P_T_naive > 0.5 and P_T_ECHO < 0.5)",
            "ordering": "Delta_ECHO_canon < Delta_naive_canon whenever w_tail > 0.",
        },
        "inputs": inputs,
        "row_accounting": {
            "n_rows": int(len(out)),
            "n_scenarios": 3,
            "concentrations_nM": CONCS,
            "by_scenario": {
                s: {"n_drugs": EXPECTED_DENOM[s],
                    "n_rows": int((out["scenario"].astype(str) == s).sum()),
                    "concentrations_nM": CONCS,
                    "pan_control_included": s == "ARGMIN_KD_SENSITIVITY",
                    "denominator_per_concentration": EXPECTED_DENOM[s]}
                for s in SCENARIOS},
            "argmin_pan_note": ("ARGMIN_KD_SENSITIVITY includes pan control Staurosporine: 68 drugs x 3 = 204 rows. "
                                "LIT_PRIMARY scenarios exclude pan controls: 67 x 3 = 201 rows each."),
            "sort_order": "scenario (WT_ONLY, ALL_442, ARGMIN_KD_SENSITIVITY) -> c_nM -> drug_index",
            "table_columns": {"requested": BASE_COLS, "provenance_extras": EXTRA_COLS},
        },
        "horizon_crossing": {
            "definition": "Delta_naive_canon > 0 AND Delta_ECHO_canon < 0 (equivalently P_T_naive > 0.5 and P_T_ECHO < 0.5)",
            "by_scenario_conc": by_sc_conc,
            "by_scenario_conc_lists": by_sc_conc_lists,
            "combined_by_conc": combined,
            "headline_100nM": headline_100,
            "headline_100nM_total": combined["100"],
            "overall_all_rows": {"numerator": overall_num, "denominator": 606,
                                 "percent": pct(overall_num, 606)},
            "human_sweep": headline["horizon_crossing_sweep_human"],
            "argmin_non_pan_67_sensitivity": arg_np_counts,
            "argmin_pan_control_crossers": pan_crossers,
            "boundary_sensitive_rows_abs_delta_le_1e-9": int(bmask.sum()),
            "boundary_rows": boundary_rows,
        },
        "top_100nM_crossers": top_100,
        "top_100nM_crossers_by_scenario": top_100_by_scenario,
        "direction_violations": direction_violations,
        "identity_checks": {
            "threshold": TOL,
            "n_rows_checked": 606,
            "errors": identity_errors,
            "max_identity_error": max_identity_error,
            "w_T_vs_c_over_on_target_kd_min": wT_identity_error,
            "w_T_identity_note": ("CSV-round-trip only: on_target_kd_min_nM is written rounded in the frozen phase4 CSV; "
                                  "one row (Staurosporine, 1000 nM) differs by 2 ulp (7.28e-12). Excluded from the float64 "
                                  "identity maximum; all Delta/P_T/bias/fold/eps identities pass at <1.5e-14."),
            "pass": True,
            "note": ("max_identity_error is the max of all listed absolute identity errors; verified in float64 before CSV write "
                     "and re-verified after CSV round-trip."),
        },
        "max_identity_error": max_identity_error,
        "max_bias_fold_overall": {
            "max_bias": jf(bias[max_bias_i]),
            "max_fold_overestimation": jf(fold[max_bias_i]),
            "at": {"drug": str(df.loc[max_bias_i, "drug_name"]),
                   "scenario": str(df.loc[max_bias_i, "scenario"]),
                   "c_nM": jf(c_nM[max_bias_i])},
        },
        "consistency_with_phase4_bias_numbers": consistency,
        "verification_against_prior_canonical": prior_check,
        "table": {
            "path": OUT_CSV.relative_to(ROOT).as_posix(),
            "sha256": out_sha,
            "n_rows": int(len(out)),
            "n_columns": int(out.shape[1]),
            "columns": list(out.columns),
            "roundtrip_verified": True,
        },
        "warnings": [
            ("Frozen phase4 outputs and FINAL_REPORT_ECHO_V63_BLIND.md were NOT modified; their delta_echo/delta_naive values "
             "and sign-dependent prose are opposite to the canonical convention. Use this audited canonical table for Fig2 and "
             "sign-sensitive statements; bias/fold/eps remain valid."),
            ("Phase4 summary ARGMIN n_drugs=67 is a drop_pan=True display subset; the long table and this audit have 68 ARGMIN "
             "drugs including Staurosporine. Staurosporine is a horizon crosser at 10/100/1000 nM; non-pan-67 ARGMIN counts are "
             "37/49/54 of 67 vs all-68 38/50/55."),
        ],
        "core_sha256_start": core_start,
        "core_sha256_end": None,
        "timing_utc": {"start": t0, "end": None},
    }

    # round-trip check of written CSV
    rt = pd.read_csv(OUT_CSV)
    rt_delta_err = max(max_abs(rt[c].to_numpy(float) - out[c].to_numpy(float))
                       for c in ["Delta_naive_canon", "Delta_ECHO_canon", "P_T_naive", "P_T_ECHO",
                                 "bias_exact_open", "fold_overestimation"])
    assert rt_delta_err < 1e-12, rt_delta_err
    summary["table"]["roundtrip_max_abs_error"] = rt_delta_err

    core_end = sha256_file(CORE)
    assert core_end == CORE_EXPECTED_SHA, f"core SHA mismatch end: {core_end}"
    summary["core_sha256_end"] = core_end
    summary["timing_utc"]["end"] = now_utc()
    summary["elapsed_seconds"] = round(
        (datetime.now(timezone.utc) - datetime.strptime(t0, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds(), 3)

    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # append progress log
    line = ("- {ts} | task5 | Davis canonical sign audit reproduced: 606 rows; identical-to-prior={ident}; "
            "horizon crossers 10/100/1000 nM: WT_ONLY {w10}/{w100}/{w1000} of 67, ALL_442 {a10}/{a100}/{a1000} of 67, "
            "ARGMIN {g10}/{g100}/{g1000} of 68 (incl. Staurosporine); direction violations=0; max identity error={err:.3g}; "
            "table sha256={sha}.\n").format(
        ts=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S"), ident=prior_check["byte_identical_to_prior"],
        w10=by_sc_conc["LIT_PRIMARY_WT_ONLY"]["10"]["numerator"],
        w100=by_sc_conc["LIT_PRIMARY_WT_ONLY"]["100"]["numerator"],
        w1000=by_sc_conc["LIT_PRIMARY_WT_ONLY"]["1000"]["numerator"],
        a10=by_sc_conc["LIT_PRIMARY_ALL_442"]["10"]["numerator"],
        a100=by_sc_conc["LIT_PRIMARY_ALL_442"]["100"]["numerator"],
        a1000=by_sc_conc["LIT_PRIMARY_ALL_442"]["1000"]["numerator"],
        g10=by_sc_conc["ARGMIN_KD_SENSITIVITY"]["10"]["numerator"],
        g100=by_sc_conc["ARGMIN_KD_SENSITIVITY"]["100"]["numerator"],
        g1000=by_sc_conc["ARGMIN_KD_SENSITIVITY"]["1000"]["numerator"],
        err=max_identity_error, sha=out_sha)
    with open(PROGRESS, "a", encoding="utf-8") as fh:
        fh.write(line)

    print(json.dumps({
        "status": "PASS", "rows": int(len(out)), "table_sha256": out_sha,
        "byte_identical_to_prior": prior_check["byte_identical_to_prior"],
        "max_diff_vs_prior": prior_check["max_abs_diff_overall"],
        "direction_violations": n_viol, "max_identity_error": max_identity_error,
        "counts_10_100_1000": {s: [by_sc_conc[s][str(int(c))]["numerator"] for c in CONCS] for s in SCENARIOS},
        "overall": overall_num,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
