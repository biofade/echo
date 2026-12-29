#!/usr/bin/env python3
"""ECHO v6.3 FINAL GPU Task G4 -- Part 2: Tg32 symmetrical dual-threshold
benchmark (rapid clearance CL>5.4 and CL>7.68 mL/day/kg).

All methods evaluated on the same 43 Tg32 antibodies:
  ECHO whole R_LSE_A / ECHO CDR R_LSE_A / ECHO CDR R_hyd_em,
  SAP10, TAP n_flags, TAP PSH, ProteinMPNN, SolubleMPNN,
  ESM-2 35M zero-shot, ESM-2 650M masked PLL (g1, if landed),
  AbLang2 masked PLL (g1, if landed),
  Simple_Charge_SAP10 composite = 0.5*(z(net_charge)+z(SAP10)), within-Tg32 z.

Bootstrap: 5,000 paired case resamples (seed 20261229), same index matrix for
every method and both thresholds; AUROC 95% percentile CI; paired delta =
AUROC(method) - AUROC(ECHO whole R_LSE_A) with CI and two-sided sign p.
Additional paired deltas vs ECHO CDR R_hyd_em (the best ECHO axis at CL>5.4)
are reported as *_vs_cdr_hyd columns.

Orientation (risk score = higher is worse): ECHO +; SAP10 +; TAP +; MPNN /
SolubleMPNN -mean LL; ESM / AbLang -mean masked PLL; composite +.

NOTE on Tg32 joins: the Tg32 3D score table uses antibody_id tg32_00..tg32_42
with idx=1..43, while the ESM/AbLang2 tidy table uses tg32_01..tg32_43
(same order / sequences, 1-based index).  We join on the numeric idx
(t.idx == suffix of tg32_NN), NOT on the shifted string, and assert that all
43 VH sequences match in order.

Writes ONLY:
  results/echo_v63_gpu_final/task_g4_tg32_dual_threshold.csv
  results/echo_v63_gpu_final/task_g4_tg32_dual_summary.json
  results/echo_v63_gpu_final/PROGRESS_LOG.md (append)
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g4_common as C

FINAL = C.ROOT / "results" / "echo_v63_final"
PLM = C.ROOT / "results" / "echo_v63_plm"
OUT = C.OUT
CSV = OUT / "task_g4_tg32_dual_threshold.csv"
JSON = OUT / "task_g4_tg32_dual_summary.json"

SEED = C.SEED
B = C.B
THRESHOLDS = [("CL>5.4", 5.4), ("CL>7.68", 7.68)]
ECHO_WHOLE = "primary_plasma_310.15K_HH__whole__R_LSE_A_scaf"
ECHO_CDR = "primary_plasma_310.15K_HH__cdr__R_LSE_A_scaf"
ECHO_CDR_HYD = "primary_plasma_310.15K_HH__cdr__R_hyd_em_scaf"


def tg32_idx_map(t: pd.DataFrame) -> pd.Series:
    """numeric suffix of tg32_NN -> row position in t."""
    suf = t["antibody_id"].astype(str).str.extract(r"tg32_(\d+)$")[0].astype(int)
    assert suf.is_unique
    return pd.Series(t.index.to_numpy(), index=suf.to_numpy())


def load_tg32():
    t = pd.read_csv(FINAL / "task3_tg32_3d_scores.csv", low_memory=False)
    assert len(t) == 43
    assert t["idx"].tolist() == list(range(1, 44)), t["idx"].tolist()
    # ESM-2 35M zero-shot (tidy table: Tg32 ids tg32_01..tg32_43 == idx 1..43)
    ez = pd.read_csv(PLM / "task1_esm2_zeroshot_scores.csv", low_memory=False)
    e = ez[ez["cohort"] == "Tg32"].copy()
    assert len(e) == 43
    e["_tg_idx"] = e["antibody_id"].astype(str).str.extract(r"tg32_(\d+)$")[0].astype(int)
    assert sorted(e["_tg_idx"].tolist()) == list(range(1, 44))
    # sequence-order integrity check (VH stripped/upper in both tables)
    t_vh = t["heavy"].astype(str).str.strip().str.upper().to_numpy()
    e_vh = e["sequence_VH"].astype(str).str.strip().str.upper().to_numpy()
    assert np.array_equal(t_vh, e_vh), "Tg32 VH sequence order mismatch"
    t["ESM2_LL_mean"] = e.set_index("_tg_idx")["ESM2_LL_mean"].reindex(t["idx"]).to_numpy(float)
    assert t["ESM2_LL_mean"].notna().all()

    # g1 ESM-2 650M / AbLang2 masked PLL (if landed; tidy table or per-antibody CSVs)
    g1meta = {}
    g1found, _ = C.load_g1_plm_scores()
    for key, col in [("ESM2_650M", "ESM650_masked_PLL_mean"), ("AbLang2", "AbLang2_masked_PLL_paired")]:
        if key not in g1found:
            continue
        g = g1found[key]["df"]
        g = g[g["cohort"] == "Tg32"].copy()
        if len(g) == 0:
            continue
        g["_tg_idx"] = g["antibody_id"].astype(str).str.extract(r"tg32_(\d+)$")[0].astype(int)
        assert len(g) == 43 and sorted(g["_tg_idx"].tolist()) == list(range(1, 44)), (len(g), g["antibody_id"].head().tolist())
        m = g.set_index("_tg_idx")["score"].reindex(t["idx"]).to_numpy(float)
        assert np.isfinite(m).all(), (key, int(np.isnan(m).sum()))
        t[col] = m
        g1meta[col] = {"file": g1found[key]["file"], "column": g1found[key]["column"],
                       "n_nonnull": int(t[col].notna().sum())}
    # composite: within-Tg32 z (same formula as nc_boost task2: 0.5*(zNC+zSAP10))
    z = lambda x: (x - x.mean()) / x.std(ddof=1)
    t["Simple_Charge_SAP10_sum"] = 0.5 * (z(t["net_charge"]) + z(t["SAP10"]))
    return t, g1meta


def main() -> int:
    t0 = time.time()
    core_start = C.assert_core("start")
    OUT.mkdir(parents=True, exist_ok=True)
    C.log(f"START G4 Part2 Tg32 dual-threshold benchmark; core SHA start OK {core_start[:12]}...", "g4-tg32")
    t, g1meta = load_tg32()
    C.log(f"Tg32 rows=43; CL>5.4 pos={(t.cl_ml_day_kg > 5.4).sum()}; CL>7.68 pos={(t.cl_ml_day_kg > 7.68).sum()}; g1 cols={list(g1meta)}", "g4-tg32")

    methods = [
        # label, family, column, sign (+1 as-is risk, -1 negate LL), role
        ("ECHO whole R_LSE_A", "ECHO_whole", ECHO_WHOLE, +1, "reference_echo"),
        ("ECHO CDR R_LSE_A", "ECHO_cdr", ECHO_CDR, +1, "echo_axis"),
        ("ECHO CDR R_hyd_em", "ECHO_cdr", ECHO_CDR_HYD, +1, "echo_axis"),
        ("SAP10", "classical", "SAP10", +1, "baseline"),
        ("Simple_Charge_SAP10 (cohort_z sum)", "classical_composite", "Simple_Charge_SAP10_sum", +1, "baseline"),
        ("TAP n_flags", "TAP", "TAP_n_flags", +1, "baseline"),
        ("TAP PSH", "TAP", "TAP_PSH", +1, "baseline"),
        ("ProteinMPNN", "ProteinMPNN", "MPNN_LL_mean", -1, "baseline"),
        ("SolubleMPNN", "SolubleMPNN", "SolMPNN_LL_mean", -1, "baseline"),
        ("ESM-2 35M zero-shot", "ESM2_35M", "ESM2_LL_mean", -1, "baseline"),
    ]
    if "ESM650_masked_PLL_mean" in t.columns and t["ESM650_masked_PLL_mean"].notna().all():
        methods.append(("ESM-2 650M masked PLL", "ESM2_650M_maskedPLL", "ESM650_masked_PLL_mean", -1, "baseline"))
    if "AbLang2_masked_PLL_paired" in t.columns and t["AbLang2_masked_PLL_paired"].notna().all():
        methods.append(("AbLang2 masked PLL", "AbLang2_maskedPLL", "AbLang2_masked_PLL_paired", -1, "baseline"))

    n = len(t)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(B, n))
    echo_w = t[ECHO_WHOLE].to_numpy(dtype=float)
    echo_h = t[ECHO_CDR_HYD].to_numpy(dtype=float)

    rows = []
    per_thr = {}
    for tname, thr in THRESHOLDS:
        y = (t["cl_ml_day_kg"].to_numpy(dtype=float) > thr).astype(float)
        npos = int(y.sum())
        assert npos == (26 if thr == 5.4 else 16), (tname, npos)
        ew_b = C.auroc_boot(echo_w, y, idx)
        eh_b = C.auroc_boot(echo_h, y, idx)
        ew_obs = C.auroc_obs(echo_w, y)
        eh_obs = C.auroc_obs(echo_h, y)
        thr_rows = []
        for label, fam, col, sgn, role in methods:
            x = sgn * t[col].to_numpy(dtype=float)
            assert np.isfinite(x).all(), (label, col)
            obs = C.auroc_obs(x, y)
            xb = C.auroc_boot(x, y, idx)
            lo, hi = C.pct_ci(xb)
            # paired deltas
            db = xb - ew_b
            d_obs = obs - ew_obs
            d_lo, d_hi = C.pct_ci(db)
            p_d = C.boot_two_sided_p(db)
            dh_b = xb - eh_b
            dh_obs = obs - eh_obs
            dh_lo, dh_hi = C.pct_ci(dh_b)
            p_dh = C.boot_two_sided_p(dh_b)
            row = {
                "threshold": tname,
                "cl_cutoff_ml_day_kg": thr,
                "n": n,
                "n_pos": npos,
                "method": label,
                "family": fam,
                "role": role,
                "column": col,
                "risk_sign": sgn,
                "auroc": obs,
                "auroc_ci_low": lo,
                "auroc_ci_high": hi,
                "echo_whole_auroc": ew_obs,
                "delta_vs_echo_whole": d_obs,
                "delta_vs_echo_whole_ci_low": d_lo,
                "delta_vs_echo_whole_ci_high": d_hi,
                "p_delta_vs_echo_whole": p_d,
                "echo_cdr_hyd_auroc": eh_obs,
                "delta_vs_echo_cdr_hyd": dh_obs,
                "delta_vs_echo_cdr_hyd_ci_low": dh_lo,
                "delta_vs_echo_cdr_hyd_ci_high": dh_hi,
                "p_delta_vs_echo_cdr_hyd": p_dh,
                "n_boot": B,
                "seed": SEED,
            }
            rows.append(row)
            thr_rows.append(row)
            C.log(
                f"{tname} {label}: AUROC={obs:.4f} [{lo:.4f},{hi:.4f}] "
                f"d_vs_ECHO_whole={d_obs:+.4f} [{d_lo:+.4f},{d_hi:+.4f}] p={p_d:.4g} "
                f"d_vs_ECHO_cdr_hyd={dh_obs:+.4f} p={p_dh:.4g}",
                "g4-tg32",
            )
        per_thr[tname] = thr_rows

    out = pd.DataFrame(rows)
    C.write_csv(CSV, out)
    C.log(f"wrote {C.rel(CSV)} rows={len(out)} methods={len(methods)}", "g4-tg32")

    # compact tables (sorted by AUROC) and selected headlines
    tables = {}
    for tname, _ in THRESHOLDS:
        rr = sorted(per_thr[tname], key=lambda r: -r["auroc"])
        tables[tname] = [
            {
                "method": r["method"], "family": r["family"],
                "auroc": round(r["auroc"], 6),
                "ci": [round(r["auroc_ci_low"], 6), round(r["auroc_ci_high"], 6)],
                "delta_vs_echo_whole": round(r["delta_vs_echo_whole"], 6),
                "delta_ci": [round(r["delta_vs_echo_whole_ci_low"], 6), round(r["delta_vs_echo_whole_ci_high"], 6)],
                "p_delta_vs_echo_whole": r["p_delta_vs_echo_whole"],
                "delta_vs_echo_cdr_hyd": round(r["delta_vs_echo_cdr_hyd"], 6),
                "p_delta_vs_echo_cdr_hyd": r["p_delta_vs_echo_cdr_hyd"],
            }
            for r in rr
        ]
    summary = {
        "task": "G4 Part 2 Tg32 symmetrical dual-threshold CL benchmark",
        "generated": C.now(),
        "status": "complete",
        "core_sha256_start": core_start,
        "core_sha256_end": C.assert_core("summary"),
        "seed": SEED,
        "n_boot": B,
        "thresholds": {
            "CL>5.4": {"rule": "cl_ml_day_kg > 5.4", "n_pos": 26, "n_neg": 17},
            "CL>7.68": {"rule": "cl_ml_day_kg > 7.68", "n_pos": 16, "n_neg": 27},
        },
        "methods": [m[0] for m in methods],
        "g1_scores_used": g1meta,
        "join_note": "Tg32 ESM/AbLang2 ids tg32_01..tg32_43 == table idx 1..43 (3D table antibody_id tg32_00..tg32_42); joined on numeric idx, VH sequence order asserted identical.",
        "method_notes": {
            "risk_orientation": "ECHO +; SAP10 +; TAP + (pre-specified in v6.3 task1; TAP_PSH raw AUROC <0.5 on Tg32 is reported as-is, NOT flipped); MPNN/Soluble = -mean LL; ESM/AbLang = -mean masked PLL/PLL; composite = 0.5*(zNC+zSAP10) within Tg32",
            "delta_reference": "paired delta = AUROC(method) - AUROC(ECHO whole R_LSE_A); also reported vs ECHO CDR R_hyd_em",
            "bootstrap": "5000 paired case resamples, same index matrix for all methods and both thresholds, seed 20261229; percentile 95% CI; two-sided sign p floor 1/(B+1)",
        },
        "tables_by_threshold_sorted": tables,
        "checks": {
            "echo_whole_auroc_cl5.4": round(C.auroc_obs(echo_w, (t.cl_ml_day_kg > 5.4).to_numpy(float)), 6),
            "echo_whole_auroc_cl7.68": round(C.auroc_obs(echo_w, (t.cl_ml_day_kg > 7.68).to_numpy(float)), 6),
            "prior_task3_echo_whole_cl5.4": 0.708145,
            "prior_task3_sap10_cl5.4": 0.692308,
            "prior_task3_echo_cdr_hyd_cl5.4": 0.735294,
            "prior_ncboost_Simple_Charge_SAP10_cl5.4": 0.728507,
            "Simple_Charge_SAP10_reproduced_cl5.4": round(float(out[(out.threshold == "CL>5.4") & out.method.str.startswith("Simple_Charge")].auroc.iloc[0]), 6),
        },
        "outputs": {"csv": C.rel(CSV)},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    C.write_json(JSON, summary)
    C.log(f"DONE G4 Part2 rows={len(out)} elapsed={time.time()-t0:.1f}s core SHA end OK", "g4-tg32")
    return 0


if __name__ == "__main__":
    sys.exit(main())
