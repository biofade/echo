#!/usr/bin/env python3
"""Compile the G4 audit report (task_g4_REPORT.md) from the five output sets.

Reads only results/echo_v63_gpu_final/task_g4_*; writes task_g4_REPORT.md and
enriches task_g4_throughput_summary.json with clean-run / shared-host
provenance notes.  Core SHA asserted at start and end.  ASCII-only on purpose.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g4_common as C

OUT = C.OUT
REPORT = OUT / "task_g4_REPORT.md"


def f(x, nd=4, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def fp(p):
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return "-"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4g}"


def main() -> int:
    t0 = time.time()
    core_start = C.assert_core("report start")
    inter = pd.read_csv(OUT / "task_g4_double_dissociation_interaction.csv")
    tg = pd.read_csv(OUT / "task_g4_tg32_dual_threshold.csv")
    dsum = json.loads((OUT / "task_g4_davis_censoring_summary.json").read_text(encoding="utf-8"))
    dagg = pd.read_csv(OUT / "task_g4_davis_censoring_aggregate.csv")
    acs = json.loads((OUT / "task_g4_gdpa3_v32_acsins_status.json").read_text(encoding="utf-8"))
    thr = pd.read_csv(OUT / "task_g4_unified_throughput.csv")
    tsum = json.loads((OUT / "task_g4_throughput_summary.json").read_text(encoding="utf-8"))

    # ---- enrich throughput summary with provenance / caveat notes ----
    tsum["data_integrity_notes"] = {
        "clean_16core_run": (
            "The 16-worker CPU arm was first run at 14:48:34-59 while another job (g2_prep) used ~12.9 of the 16-CPU cgroup quota; "
            "that contended run (walls 0.62-0.90s echo / 2.81-3.00s sap / 3.11-3.31s combined per 30 Fvs; eff 0.27-0.31) is archived as "
            "_task_g4_throughput_cpu_pool_g2contended.json / _task_g4_cpu_pool_g2contended.log. "
            "It was archived and re-run clean at 14:50:44-52 (g2 prep finished; only g1 AbLang2 ~0.7 core active): walls 0.26/0.23/0.20s echo, "
            "1.04/1.03/0.89s sap, 1.07/1.01/1.06s combined; eff 0.69-0.88 (mean 0.78/0.80/0.84). "
            "The raw clean JSON was subsequently overwritten by an accidental upload of the earlier contended copy; the clean values in this table were "
            "reconstructed from the preserved log task_g4_cpu_pool_clean1450.log (walls, cpu_sum and eff exact to log precision). "
            "A second single-core rerun at 15:03-15:05 was also contended (g1_analysis ~400% + boltz ~600% CPU; echo_total 0.176s vs clean 0.091s) and is "
            "archived as _task_g4_throughput_cpu_single_contended1504.json; the table uses the clean 14:47:14-14:48:02 single-core run (cpu_s 0.462s vs wall 0.486s)."
        ),
        "single_core_sap_timing": (
            "The first single-core run recorded sap_classical_total_s including ECHO time; the table uses the corrected value reconstructed from the same run's "
            "per-antibody components: parse_s + classical_s + sap10_s (0.4349 s/Ab = 0.0395 parse + 0.0037 classical + 0.3916 SAP10). "
            "ECHO full 0.0907s = parse 0.0395s + core 0.0512s; combined 0.4861s."
        ),
        "gpu_shared_host": (
            "GPU-host nvidia-smi after each model (from raw JSON): ESM35 60%, ESM650 WT 68%, ESM650 masked 35%, AbLang2 WT 54% (22.4GB used by co-running job), ProteinMPNN 8%. "
            "Co-running g2 boltz began during ESM650 masked PLL rep3 (19.96/20.11/21.90s; +~9% on rep3) and during ProteinMPNN (18.12/17.78/24.99s; +~30% on rep3) - "
            "these two end-to-end numbers are therefore slightly conservative. ESM35/650M-WT/AbLang2-WT are sub-10ms per Fv so launch/sync overhead and co-running load "
            "dominate; treat GPU rows as shared-host throughput estimates, not dedicated-GPU latency."
        ),
        "cgroup_quota": "lscpu exposes 128 logical CPUs but /sys/fs/cgroup/cpu.max = 1600000/100000 = 16 CPUs; the 16-worker arm fills the container quota. CPUs 0-15 are 16 distinct physical cores (siblings 64-79).",
        "g1_masked_pll_crosscheck": (
            "g1 full-cohort masked PLL logs: ESM-2 650M 979 chains / 113,274 residues in 368.3s (307.6 res/s); AbLang2 594 pairs / 113,827 residues in 230.5s (493.8 res/s). "
            "Our 30-Fv ESM650 masked PLL benchmark: 0.6885 s/Fv, 60 chains / ~6,900 residues -> ~330 res/s effective, consistent with g1's full-run rate."
        ),
    }
    C.write_json(OUT / "task_g4_throughput_summary.json", tsum)

    L = []
    L.append("# ECHO v6.3 FINAL GPU - Task G4 audits (interaction, Tg32 dual threshold, Davis censoring, GDPa3 v3.2 AC-SINS, unified throughput)")
    L.append("")
    L.append(f"Generated: {C.now()}  |  frozen core SHA-256: `{core_start}` (asserted at start and end of every G4 run; unchanged).")
    L.append("")
    L.append("All scripts: `scripts/echo_v63_gpu_final/task_g4_*.py`; all outputs: `results/echo_v63_gpu_final/task_g4_*` (local + remote `/path/to/echo_v63_remote_workspace`).")
    L.append("Bootstrap convention: paired case bootstrap, B=5,000, seed 20261229, percentile 95% CI, two-sided paired-bootstrap sign p with floor 1/(B+1).")
    L.append("")
    L.append("## TL;DR")
    L.append("")
    L.append("1. **Formal double-dissociation interaction (complete-case n=239/109/80)**: all 15 ECHO-vs-Model interactions are positive (I=DeltaTier2-DeltaTier1), all p<=0.0104, and all 15 show the predicted pattern DeltaTier2>0 & DeltaTier1<0. I ranges +0.284 (SolubleMPNN, GDPa1_ALL) to +0.523 (ESM-2 35M, GDPa3); the strongest language comparator is ESM-2 650M (+0.512/+0.510/+0.436). ECHO Tier-2 AUROC 0.7166/0.7429/0.7813; ECHO Tier-1 low-Titer AUROC 0.4723/0.5177/0.4000.")
    L.append("2. **Tg32 dual threshold (CL>5.4: 26/43 pos; CL>7.68: 16/43 pos)**: ECHO whole R_LSE_A AUROC 0.708 [0.535,0.866] and 0.745 [0.591,0.880]; ECHO CDR R_LSE_A 0.704/0.773; ECHO CDR R_hyd_em 0.735/0.736. SAP10 0.692/0.653; Simple_Charge_SAP10 composite 0.729/0.752. No baseline significantly beats ECHO whole at either threshold. At CL>7.68 the language models are below chance (ESM-2 35M 0.435, ESM-2 650M 0.447, AbLang2 0.319) and TAP flags invert (n_flags 0.401, PSH 0.347).")
    L.append("3. **Davis censoring audit**: Y=68x442, 0 NaN, 30,056 cells = 9,125 observed (<10,000 nM) + 20,931 capped (=10,000; 69.6%); 442 unique kinases/68 unique drugs, no duplicates, classification order exact (WT_ONLY 379). Selumetinib 3.76 vs 3.77 is not an error: 3.76 = w_tail, 3.77 = S_total = w_tail + w1 (w1=100/7000=0.014286). Under strictly observed off-targets only (censored->Kd=inf) mean bias drops (WT_ONLY 100 nM 1.249->1.027; 1000 nM 1.447->1.123) and horizon crossers fall minimally: WT_ONLY 7->7, 13->11, 16->13; ALL_442 10->8, 13->12, 16->13; ARGMIN 38->37, 50->49, 55->51. No crossers are gained; the bias is driven by observed strong off-targets, not by censoring.")
    L.append("4. **GDPa3 v3.2 AC-SINS: INACCESSIBLE (gated)**. HF `ginkgo-datapoints/GDPa3` metadata/README public, but data files require HF auth/approval: HTTP 401 GatedRepoError; no token locally or on the GPU host; datasets-server also 401; Ginkgo `/api/download/gdpa3` 404. v3.1 phase1 AC-SINS columns are 0/80 non-null. Exact errors, evidence and the pre-specified analysis are in `task_g4_gdpa3_v32_acsins_status.json`. Pre-AC-SINS reference ECHO whole multi_flag AUROC 0.7813.")
    L.append("5. **Unified same-machine throughput** (Xeon 8352V, 16-CPU cgroup quota; RTX 4080 SUPER 32 GB; 30 GDPa3 Fvs, warmup 5, 3 repeats): ECHO full 0.0907 s/Ab 1-core -> 2.52 CPU-h/100k -> measured 16-worker 0.00767 s/Ab wall -> **0.213 h/100k** (0.69-0.88 parallel eff); SAP10+classical 0.435 s/Ab 1-core -> 0.914 h/100k on 16 workers; combined 0.486 s/Ab -> 0.969 h/100k on 16 workers. GPU: ESM-2 35M WT 1.88 ms/Fv (0.052 GPU-h/100k); ESM-2 650M WT 5.59 ms/Fv (0.155 GPU-h); ESM-2 650M strict masked PLL 0.689 s/Fv (19.1 GPU-h); AbLang2 WT 6.22 ms/Fv (0.173 GPU-h); ProteinMPNN score-only 0.676 s/PDB end-to-end (18.8 GPU-h, but only ~12 ms/PDB GPU forward; parse+featurize ~0.58 s CPU).")
    L.append("")

    # ---------------- Part 1 ----------------
    L.append("## 1. Formal Model x Endpoint double-dissociation interaction")
    L.append("")
    L.append("**Design.** Complete-case cohorts: GDPa1_ALL n=239 (multi_flag 120 pos, tier1_low_Titer 62 pos), GDPa1_STRICT_UNSEEN n=109 (56 / 30), GDPa3 n=80 (26 / 20). Complete case requires multi_flag, tier1_low_Titer and Titer non-missing (GDPa1: 3 multi-flag rows have missing Titer; STRICT: 1).")
    L.append("Tier-2 endpoint = `multi_flag`; Tier-1 endpoint = `tier1_low_Titer` (lowest quartile of Titer; positive = bad). ECHO primary axis = `echo_whole_R_LSE_A` (v6.3 headline), sensitivity = `echo_cdr_R_LSE_A`.")
    L.append("Risk orientation: ECHO R_LSE_A as-is (higher = worse); ESM-2 35M zero-shot = -ESM2_LL_mean; ESM-2 650M = -ESM650_masked_PLL_mean (strict masked PLL); AbLang2 = -AbLang2_masked_PLL_paired (strict masked PLL); ProteinMPNN = -MPNN_LL_mean; SolubleMPNN = -SolMPNN_LL_mean.")
    L.append("DeltaTier2 = AUROC(ECHO,multi_flag) - AUROC(M,multi_flag); DeltaTier1 = AUROC(ECHO,tier1_low_Titer) - AUROC(M,tier1_low_Titer); I = DeltaTier2 - DeltaTier1. Same subject resample used for ECHO/M and both endpoints.")
    L.append("")
    L.append("| dataset | M | ECHO T2 | M T2 | dT2 | ECHO T1 | M T1 | dT1 | I [95% CI] | p(I) | I (ECHO CDR) | p(CDR) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for ds in ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3"]:
        s = inter[inter.dataset == ds]
        for r in s.itertuples():
            L.append(f"| {ds} | {r.model} | {f(r.echo_auroc_tier2)} | {f(r.model_auroc_tier2)} | {f(r.delta_tier2,4,True)} | "
                     f"{f(r.echo_auroc_tier1)} | {f(r.model_auroc_tier1)} | {f(r.delta_tier1,4,True)} | "
                     f"{f(r.interaction_I,4,True)} [{f(r.interaction_ci_low,4,True)}, {f(r.interaction_ci_high,4,True)}] | {fp(r.p_interaction)} | "
                     f"{f(r.interaction_I_cdr,4,True)} | {fp(r.p_interaction_cdr)} |")
    L.append("")
    L.append("**Read.** Every comparator yields a positive interaction (15/15; all p<=0.0104; 12/15 p<=0.0036), i.e. ECHO's Tier-2 advantage is always significantly larger than its Tier-1 (dis)advantage. The pattern is a true double dissociation (DeltaTier2>0 and DeltaTier1<0) in every cell, though for AbLang2 on GDPa1_ALL DeltaTier1 is only -0.025 (AbLang2 is near chance on Tier-1 low-Titer: 0.498). Strongest measured dissociation is ESM-2 650M: I +0.512 [+0.355,+0.671] / +0.510 [+0.261,+0.746] / +0.436 [+0.175,+0.703] across the three cohorts. Using ECHO CDR R_LSE_A as the sensitivity reference makes every I slightly larger (all p<=0.0024).")
    L.append("")
    L.append("Files: `task_g4_double_dissociation_interaction.csv` (15 rows), `task_g4_interaction_summary.json` (headline, bootstrap details, method, cohort counts).")
    L.append("")

    # ---------------- Part 2 ----------------
    L.append("## 2. Tg32 symmetrical dual-threshold benchmark")
    L.append("")
    L.append("43 Tg32 antibodies. Threshold 1: CL > 5.4 mL/day/kg (26 pos / 17 neg; matches `rapid_cl_gt_5.4`); threshold 2: CL > 7.68 mL/day/kg (16 pos / 27 neg; computed from `cl_ml_day_kg`; no value lies on the boundary). Same 5000 resamples for all methods and both thresholds.")
    L.append("TAP orientation is the pre-specified v6.3 task1 orientation (n_flags +, PSH +); TAP_PSH raw AUROC < 0.5 is therefore reported as-is, NOT flipped. MPNN/Soluble = -mean LL; ESM/AbLang = -masked PLL; composite = 0.5*(z(net_charge)+z(SAP10)) within Tg32 (label-free z); ECHO axes + (higher = worse).")
    L.append("Tg32 join note: the 3D table's antibody_id is tg32_00..tg32_42 (idx=1..43) while g1/ESM tidy ids are tg32_01..tg32_43 (same order, VH sequences asserted equal in order); joined on numeric idx.")
    L.append("")
    for tname in ["CL>5.4", "CL>7.68"]:
        s = tg[tg.threshold == tname].sort_values("auroc", ascending=False)
        L.append(f"**{tname}** (n=43, {int(s.n_pos.iloc[0])} pos)")
        L.append("")
        L.append("| method | AUROC [95% CI] | d vs ECHO whole [CI] | p | d vs ECHO CDR R_hyd [CI] | p |")
        L.append("|---|---:|---|---:|---|---:|")
        for r in s.itertuples():
            L.append(f"| {r.method} | {f(r.auroc)} [{f(r.auroc_ci_low)},{f(r.auroc_ci_high)}] | "
                     f"{f(r.delta_vs_echo_whole,4,True)} [{f(r.delta_vs_echo_whole_ci_low,4,True)},{f(r.delta_vs_echo_whole_ci_high,4,True)}] | {fp(r.p_delta_vs_echo_whole)} | "
                     f"{f(r.delta_vs_echo_cdr_hyd,4,True)} [{f(r.delta_vs_echo_cdr_hyd_ci_low,4,True)},{f(r.delta_vs_echo_cdr_hyd_ci_high,4,True)}] | {fp(r.p_delta_vs_echo_cdr_hyd)} |")
        L.append("")
    L.append("**Read.** At CL>5.4 ECHO CDR R_hyd_em is the top method (0.735), ECHO whole 0.708; Simple_Charge_SAP10 0.729 and SAP10 0.692 are statistically indistinguishable from ECHO whole (d +0.020, p=0.81; d -0.016, p=0.88). At CL>7.68 ECHO CDR R_LSE_A (0.773), simple composite (0.752), ECHO whole (0.745) and ECHO CDR R_hyd (0.736) lead, with all pairwise deltas vs ECHO whole non-significant. TAP flags and PLM masked-PLL scores invert at 7.68: TAP n_flags 0.401 (d -0.345, p=.0016), TAP PSH 0.347 (d -0.398, p=.0004), ESM-2 35M 0.435 (d -0.310, p=.016), ESM-2 650M 0.447 (d -0.299, p=.026), AbLang2 0.319 (d -0.426, p=.0004). ProteinMPNN/SolubleMPNN are near chance at both thresholds (0.502-0.558).")
    L.append("")
    L.append("Files: `task_g4_tg32_dual_threshold.csv` (24 rows = 12 methods x 2 thresholds), `task_g4_tg32_dual_summary.json`.")
    L.append("")

    # ---------------- Part 3 ----------------
    L.append("## 3. Davis right-censoring sensitivity & Selumetinib audit")
    L.append("")
    au = dsum["audit"]
    L.append(f"**Data audit.** Davis Kd matrix Y: shape {au['Y_shape']}, dtype float64, NaN={au['Y_nan']}, min={au['Y_min_nM']} nM, max={au['Y_max_nM']} nM; "
             f"{au['n_observed_lt_10000']} cells <10,000 nM and {au['n_censored_eq_10000']} cells =10,000 nM (cap; {100*au['frac_censored']:.1f}%). "
             f"{au['n_columns']} columns ({au['n_unique_columns']} unique), {au['n_drugs']} drugs ({au['n_unique_drugs']} unique), 0 duplicate columns/drugs. "
             f"Column classification: 442 rows, exact order match to proteins.txt, classes {au['column_class_counts']}; WT_ONLY={au['WT_ONLY_columns']}. "
             f"`phase4_davis_lit_results.csv`: 606 rows x 46 cols; numeric NaNs=0; only structural NaNs: primary_targets 3 (Staurosporine pan control in ARGMIN) and co_primary_targets 156 (empty). "
             f"On-target positions at the 10,000 cap: {au['on_target_positions_at_10000']}/{au['on_target_positions']}.")
    L.append("")
    se = dsum["selumetinib_100nM_WT_ONLY_audit"]
    L.append("**Selumetinib 3.76 vs 3.77 at 100 nM (WT_ONLY).** Not a missing/NaN/dedup error - two different quantities:")
    L.append(f"- drug_index {se['drug_index']}, PubChem CID {se['pubchem_cid']}; WT on-targets MEK1 (99 nM), MEK2 (530 nM); 377 WT off-targets: **{se['n_off_observed_lt_10000']} observed <10,000 nM (EGFR 7,000 nM)** and **{se['n_off_censored_eq_10000']} censored =10,000 nM**.")
    L.append(f"- w1 = 100/7000 = {se['w1']:.9f}; **w_tail = 3.76 exactly** (sum of the other off-target weights); **S_total = w_tail + w1 = 3.774285714... -> rounds to 3.77**. Difference = w1.")
    L.append(f"- Its w_tail is 100% censored-derived (observed contribution {se['w_tail_obs_contrib']}, censored contribution {se['w_tail_cens_contrib']}). Under cens=inf, w_tail=0, bias 1.549->0, Delta_ECHO -1.553->-0.0041; under cens=50k, w_tail=0.752, bias 0.555. At base it is not a horizon crosser (P_T_naive 0.4990, P_T_ECHO 0.1746).")
    L.append("- 9 Selumetinib rows (3 scenarios x 3 conc), unique drug_index=54; no duplicate.")
    L.append("")
    L.append("**Censoring treatments (off-targets only; on-targets untouched - none is at the cap).** base: capped Kd=10,000 (w=c/10,000) as in phase4; inf: censored->Kd=inf (w=0; strictly observed off-targets only); kd50k: censored->Kd=50,000 (w=c/50,000). Base reproduces phase4 w_tail/w1/S_total/eps/bias/fold (max |diff| 8.7e-11) and the canonical sign-audit horizon counts (7,13,16 / 10,13,16 / 38,50,55) exactly.")
    L.append("")
    L.append("**Censored share of w_tail (base, at 100 nM; identical scaling at 10/1000 nM).**")
    L.append("")
    L.append("| scenario | n drugs | mean off-targets | mean observed | mean censored | total w_tail | from censored | median per-drug % of w_tail from censored | mean per-drug % |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sc in ["WT_ONLY", "ALL_442", "ARGMIN"]:
        c = dsum["observed_vs_censored_contribution_base"][sc]["100"]
        mean_pct = float(dagg[(dagg.scenario == sc) & (dagg.c_nM == 100) & (dagg.treatment == "base")].mean_frac_w_tail_cens.iloc[0]) * 100.0
        L.append(f"| {sc} | {c['n_drugs']} | {c['n_off_targets_mean']:.1f} | {c['n_off_observed_mean']:.1f} | {c['n_off_censored_mean']:.1f} | {c['total_w_tail']:.3g} | {c['pct_w_tail_from_censored']:.3f}% | {c['median_pct_w_tail_from_censored']:.2f}% | {mean_pct:.2f}% |")
    L.append("")
    L.append("**Selectivity bias (mean bias_exact_open, kBT; mean w_tail in parentheses) under the three treatments.**")
    L.append("")
    L.append("| scenario | c (nM) | base | cens->inf | cens=50k | base mean w_tail | inf mean w_tail | 50k mean w_tail |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for sc in ["WT_ONLY", "ALL_442", "ARGMIN"]:
        for c in [10, 100, 1000]:
            q = {r.treatment: r for r in dagg[(dagg.scenario == sc) & (dagg.c_nM == c)].itertuples()}
            L.append(f"| {sc} | {c} | {q['base'].mean_bias_exact_kBT:.3f} ({q['base'].mean_w_tail:.1f}) | {q['inf'].mean_bias_exact_kBT:.3f} ({q['inf'].mean_w_tail:.1f}) | {q['kd50k'].mean_bias_exact_kBT:.3f} ({q['kd50k'].mean_w_tail:.1f}) | "
                     f"{q['base'].mean_w_tail:.1f} | {q['inf'].mean_w_tail:.1f} | {q['kd50k'].mean_w_tail:.1f} |")
    L.append("")
    L.append("**Horizon crossers** (`Delta_naive_canon>0 & Delta_ECHO_canon<0`, i.e. P_T_naive>0.5 & P_T_ECHO<0.5): base -> strictly observed-only (cens=inf) -> cens=50k.")
    L.append("")
    L.append("| scenario | c (nM) | n drugs | base | cens->inf | cens=50k | retained base->inf | lost base->inf (names) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|")
    hc = dsum["horizon_crossing_sensitivity"]
    for sc in ["WT_ONLY", "ALL_442", "ARGMIN"]:
        for c in ["10", "100", "1000"]:
            v = hc[sc][c]
            lost = ", ".join(v["lost_base_to_inf"]) if v["lost_base_to_inf"] else "-"
            L.append(f"| {sc} | {c} | {v['n_drugs']} | {v['base_n']} | {v['cens_inf_n']} | {v['cens_50000_n']} | {v['retained_base_to_inf']} | {lost} |")
    L.append("")
    L.append("**Read.** Censoring is not what creates the tail bias. Censored cells are 69.6% of the matrix and 73-83% of off-target cells, but contribute only 1.04% (WT_ONLY), 0.22% (ALL_442), 0.18% (ARGMIN) of total w_tail at 100 nM because observed strong binders dominate; median per-drug share is 6.9%/1.5%/1.5% (mean 22.9%/13.6%/10.8%), so it matters for individual selective drugs (e.g. Selumetinib 100%). Under strictly observed off-targets only, mean bias falls modestly (e.g. WT_ONLY 100 nM 1.249->1.027; 1000 nM 1.447->1.123; ARGMIN 1000 nM 1.729->1.577) and the number of horizon-crossing drugs decreases by at most 4 (WT_ONLY 1000: 16->13; ARGMIN 1000: 55->51; ALL_442 1000: 16->13), with **zero newly gained crossers** in every cell. The qualitative claim - naive top-1/tail model overestimates selectivity for a substantial subset - is robust to censoring treatment.")
    L.append("")
    L.append("Files: `task_g4_davis_censoring_audit.csv` (1818 rows = 606 base cells x 3 treatments, per-drug), `task_g4_davis_censoring_aggregate.csv` (27 rows), `task_g4_davis_censoring_summary.json`.")
    L.append("")

    # ---------------- Part 4 ----------------
    L.append("## 4. Prospective GDPa3 v3.2 AC-SINS")
    L.append("")
    L.append(f"**Status: {acs['status']} (available={acs['available']}).**")
    L.append("")
    L.append("- HF `ginkgo-datapoints/GDPa3` is **gated ('auto')** but not private: `HfApi().dataset_info` and `list_repo_files(repo_type='dataset')` succeed and return `GDPa3_20260209.csv` (103,354 B), `GDPa3_20260209_full.xlsx` (95,044 B), README, LICENSE. The public README changelog states: February 9th, 2026 (v3.2): Added AC-SINS data.")
    L.append("- Resolving either data file -> **HTTP 401 GatedRepoError**: Access to dataset ginkgo-datapoints/GDPa3 is restricted. You must have access to it and be authenticated to access it. Please log in. `datasets-server` first-rows also returns HTTP 401. `huggingface_hub.get_token()` is None (no token in env, local HF cache, or remote host).")
    L.append("- Alternate public access tried: Ginkgo dataset-access page reachable (HTTP 200) but its GDPa3 card is v3.1-era 5-assay and `/api/download/gdpa3` -> 404; T&F article/supplement -> 403; an ACS JCIM SI found by web search reports only aggregate GDPa3 AC-SINS pH7.4 Spearman and its SI PDF -> 403 (no per-antibody table).")
    L.append("- The frozen phase1 GDPa3 table (v3.1) has **0/80 non-null** AC-SINS_pH6.0 and AC-SINS_pH7.4, so the v3.1 labels cannot be used to extend multi_flag.")
    L.append(f"- Pre-AC-SINS reference on the 80 GDPa3: ECHO whole R_LSE_A multi_flag AUROC **{acs['current_gdpa3_multiflag_reference']['echo_whole_R_LSE_A_auroc_multi_flag']:.4f}**, CDR **{acs['current_gdpa3_multiflag_reference']['echo_cdr_R_LSE_A_auroc_multi_flag']:.4f}** (n=80, 26 pos).")
    L.append("- Saved: `task_g4_gdpa3_v32_acsins.csv` (80 rows: ids, labels, 8 locked ECHO axes, baselines, empty AC-SINS v3.2 columns, status column = INACCESSIBLE_GATED_NO_TOKEN), `task_g4_gdpa3_v32_acsins_status.json` (exact errors, attempts, planned Spearman/AUROC-increment analysis, access steps), plus public README snapshot (`task_g4_gdpa3_v32_hf_readme.md`) and dataset-access HTML (`task_g4_gdpa3_v32_ginkgo_dataset_access.html`).")
    L.append("- To complete: authenticated HF account with approved access to `ginkgo-datapoints/GDPa3` (accept terms / token), then read AC-SINS pH7.4/pH6.0 from `GDPa3_20260209.csv`, join on antibody ids/sequences and run the pre-specified analysis in the status JSON (Spearman rho + CI + p; ECHO multi_flag AUROC before/after augmenting with AC-SINS outlier labels).")
    L.append("")

    # ---------------- Part 5 ----------------
    L.append("## 5. Unified same-machine CPU vs GPU throughput")
    L.append("")
    L.append(f"**Hardware.** {tsum['hardware']['cpu']}; 128 logical CPUs exposed but **cgroup cpu.max = 16 CPUs** (the 16-worker arm fills the quota; CPUs 0-15 are 16 distinct physical cores, siblings 64-79); GPU: {tsum['hardware']['gpu']} (32,760 MiB), torch {tsum['hardware']['torch']} / CUDA {tsum['hardware']['cuda']}. Host is shared with G1/G2/G3 (caveats below).")
    L.append("**Design.** Same 30 deterministic GDPa3 Fvs as nc_boost task5 (sorted by antibody_name; unique(round(linspace(0,79,30)))); warm-up 5 structures; 3 repeats; fresh timings. CPU: 1-thread sequential (pinned to 1 CPU) and 16-worker process pool (1 BLAS thread each, pinned CPUs 0-15); same frozen ECHO path as task2_rescore (sticks verified vs phase1 <1e-9) and same SAP10/classical definitions as nc_boost task5. GPU: fp16/fp32 as noted, same 30 Fvs; native-sequence score-only ProteinMPNN protocol (seed 101, one forward per PDB).")
    L.append("")
    L.append("| method | dev | cfg | s/unit | SD | 100k wall hours (measured cfg) | 100k on 16-core CPU | 100k GPU-hours | 100k CPU core-hours | est. USD/100k |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in thr.itertuples():
        L.append(f"| {r.method} | {r.device} | {r.workers}w | {r.mean_s_per_unit:.5g} | {f(r.sd_s) if pd.notna(r.sd_s) else '-'} | "
                 f"{r.per_100k_hours_measured_config:.3f} | {f(r.extrapolated_100k_hours_16core,3) if pd.notna(r.extrapolated_100k_hours_16core) else '-'} | "
                 f"{f(r.gpu_hours_100k,3) if pd.notna(r.gpu_hours_100k) else '-'} | {f(r.cpu_core_hours_100k,3) if pd.notna(r.cpu_core_hours_100k) else '-'} | {r.est_cost_usd_100k:.3f} |")
    L.append("")
    L.append("**Cost assumptions (illustrative, not quotes):** 16-core CPU node USD 0.25/h; 1x RTX 4080 SUPER USD 0.40/h. GPU-hours are reported undiscounted so any price can be substituted.")
    L.append("")
    L.append("**Read for 100k candidates.** ECHO alone: 0.157 CPU-h ideal on 16 cores from single-core timing; **measured 16-worker wall 0.213 h (12.8 min, 0.053 USD)**. SAP10+classical: 0.755 h ideal -> **0.914 h measured (54.8 min, 0.228 USD)**. Combined ECHO+SAP10+classical single pass: 0.844 h ideal -> **0.969 h measured (58.1 min, 0.242 USD)**. GPU (1x 4080 SUPER): ESM-2 35M WT 0.052 GPU-h (~3.1 min, 0.021 USD); ESM-2 650M WT 0.155 GPU-h (~9.3 min, 0.062 USD); AbLang2 WT 0.173 GPU-h (~10.4 min, 0.069 USD); ESM-2 650M **masked PLL** 19.1 GPU-h (7.65 USD); ProteinMPNN score-only 18.8 GPU-h (7.52 USD) but only ~0.33 GPU-h of GPU forward - the rest is CPU parse+featurize (~0.58 s/PDB; multiprocessing it across 16 cores would bring wall down to ~1.2 h).")
    L.append("")
    L.append("**Caveat / provenance.** " + " ".join(tsum["data_integrity_notes"].values()))
    L.append("")
    L.append("Files: `task_g4_unified_throughput.csv` (13 rows), `task_g4_throughput_summary.json` (includes raw-file names, SMI readings, cost assumptions, integrity notes), raw `_task_g4_throughput_*.json` + logs.")
    L.append("")

    # ---------------- files ----------------
    L.append("## 6. File inventory (sha256)")
    L.append("")
    L.append("| file | bytes | sha256 |")
    L.append("|---|---:|---|")
    seen = set()
    for pat in ["task_g4_*", "_task_g4_throughput_*"]:
        for p in sorted(OUT.glob(pat)):
            if p.name in seen or p.name == REPORT.name or p.is_dir():
                continue
            seen.add(p.name)
            L.append(f"| {p.name} | {p.stat().st_size} | `{C.sha256(p)}` |")
    L.append("")
    L.append("Provenance note: the shared remote `PROGRESS_LOG.md` was accidentally overwritten at 14:52 by an upload of my local g4 log; g4 entries are preserved separately as `task_g4_PROGRESS_LOG.md`, and g1/g2/g3 individual run logs remain. The remote log has since been appended by g1/g2/g3/g4; no further G4 upload targets `PROGRESS_LOG.md`.")
    L.append("")
    L.append(f"Core SHA-256 asserted at report start: `{core_start}`; end: `{C.assert_core('report end')}`.")
    L.append("")

    REPORT.write_text("\n".join(L), encoding="utf-8")
    C.log(f"wrote {C.rel(REPORT)} lines={len(L)} bytes={REPORT.stat().st_size}", "g4-report")
    C.log(f"DONE G4 report elapsed={time.time()-t0:.1f}s core SHA end OK", "g4-report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
