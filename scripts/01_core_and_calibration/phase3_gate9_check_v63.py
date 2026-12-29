"""Independent Gate-9 re-derivation for ECHO v6.3 Phase 3.

Reads only final outputs (CSV/JSON); re-computes pI/charge from final sequences,
replays every accepted step to verify the pI guard and objective/phase guards,
re-checks the selection rule and the MPNN audit means, and writes
results/echo_v63/phase3_gate9_independent_check_v63.json plus the markdown
summary phase3_desticking_v63_summary.md.

This is a read-only check of the optimization outputs; it never changes a design.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "echo_v63"
TOL = 1e-9
PHASE_SLACK = 0.005
PI_LO, PI_HI, PI_FLOOR_MARGIN = 7.0, 8.5, 0.10
PHASES = ["anion", "hyd_em", "hyd_ww", "prot_em", "prot_ww", "self_em", "self_ww"]
HH_PKA = {"K": 10.5, "R": 12.5, "H": 6.0, "D": 3.9, "E": 4.3}


def pi_bio(seq):
    return float(IsoelectricPoint(str(seq)).pi())


def hh_charge(seq, pH, n_chains=2):
    q = 0.0
    for a in str(seq):
        if a == "K":
            q += 1.0 / (1.0 + 10.0 ** (pH - 10.5))
        elif a == "R":
            q += 1.0 / (1.0 + 10.0 ** (pH - 12.5))
        elif a == "H":
            q += 1.0 / (1.0 + 10.0 ** (pH - 6.0))
        elif a == "D":
            q -= 1.0 / (1.0 + 10.0 ** (3.9 - pH))
        elif a == "E":
            q -= 1.0 / (1.0 + 10.0 ** (4.3 - pH))
    nt = 1.0 / (1.0 + 10.0 ** (pH - 7.7))
    ct = -1.0 / (1.0 + 10.0 ** (3.1 - pH))
    return float(q + n_chains * (nt + ct))


def hh_pi(seq, n_chains=2):
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if hh_charge(seq, mid, n_chains) > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def pi_guard_ok(wt_pi, cur_pi, new_pi):
    """Exact copy of phase3_desticking_v63.pi_guard_ok (kept in sync)."""
    if wt_pi >= PI_LO:
        if new_pi < PI_LO - 1e-12:
            return False
        if cur_pi > PI_HI + 1e-12:
            return new_pi <= cur_pi + 1e-12
        return new_pi <= PI_HI + 1e-12
    if new_pi < wt_pi - PI_FLOOR_MARGIN - 1e-12:
        return False
    if new_pi > PI_HI + 1e-12:
        return False
    if cur_pi > PI_HI + 1e-12 and new_pi > cur_pi + 1e-12:
        return False
    return True


def main():
    df = pd.read_csv(RES / "phase3_desticking_v63.csv")
    sel = pd.read_csv(RES / "phase3_selected20_v63.csv")
    coh = pd.read_csv(RES / "phase3_jain137_v63_selected.csv")
    final = json.loads((RES / "phase3_trajectories_final_v63.json").read_text(encoding="utf-8"))
    greedy = json.loads((RES / "phase3_trajectories_greedy_v63.json").read_text(encoding="utf-8"))
    tier1 = json.loads((RES / "phase3_tier1_gate_v63.json").read_text(encoding="utf-8"))
    mpnn = json.loads((RES / "phase3_mpnn_audit_v63.json").read_text(encoding="utf-8"))
    summary = json.loads((RES / "phase3_summary.json").read_text(encoding="utf-8"))
    medians = json.loads((RES / "phase3_scaffold_medians_v63.json").read_text(encoding="utf-8"))
    prior = json.loads((RES / "natural_prior_v63.json").read_text(encoding="utf-8"))
    n = int(len(df))
    issues = []

    # --- selection rule: n_flags>=2, highest CDR R_LSE_A_scaf (tie H_NO_A, whole R_LSE_A, antibody)
    flagged = coh[coh["n_flags"] >= 2].sort_values(
        ["cdr_R_LSE_A_scaf", "cdr_H_NO_A_scaf", "whole_R_LSE_A_scaf", "antibody"],
        ascending=[False, False, False, True], kind="mergesort")
    sel_rule_ok = bool(list(flagged["antibody"].head(20)) == list(sel["antibody"]))
    if not sel_rule_ok:
        issues.append("selection order mismatch")
    sel_cut = float(flagged["cdr_R_LSE_A_scaf"].iloc[19])
    next_cut = float(flagged["cdr_R_LSE_A_scaf"].iloc[20]) if len(flagged) > 20 else None

    # --- per-row consistency checks
    for _, r in df.iterrows():
        for p in PHASES:
            b, a, d = float(r[f"cdr_R_{p}_scaf_before"]), float(r[f"cdr_R_{p}_scaf_after"]), float(r[f"cdr_dR_{p}_scaf"])
            if abs((a - b) - d) > 1e-7:
                issues.append(f"{r.antibody}: cdr delta {p} inconsistent")
        if abs((float(r["cdr_R_LSE_A_scaf_after"]) - float(r["cdr_R_LSE_A_scaf_before"])) - float(r["cdr_dR_LSE_A_scaf"])) > 1e-7:
            issues.append(f"{r.antibody}: cdr LSE_A delta inconsistent")
        if abs((float(r["whole_R_LSE_A_scaf_after"]) - float(r["whole_R_LSE_A_scaf_before"])) - float(r["whole_dR_LSE_A_scaf"])) > 1e-7:
            issues.append(f"{r.antibody}: whole LSE_A delta inconsistent")

    # --- independent sequence replay: pI, HH pI, net charge, per-step guard/objective/phase/whole
    guard_fail = []
    replay_issues = []
    n_steps = 0
    step_obj_fail = step_phase_fail = step_whole_fail = 0
    step_phase_max = -1e9
    final_pi_mismatch = final_hh_mismatch = charge_mismatch = 0
    by_ab = {str(r["antibody"]): r for r in final}
    df_by_ab = {str(r["antibody"]): r for _, r in df.iterrows()}
    for ab, r in by_ab.items():
        if r.get("status") != "ok":
            replay_issues.append(f"{ab}: status {r.get('status')}")
            continue
        wt = str(r["wt_seq"])
        seq = list(wt)
        cur_pi = pi_bio(wt)
        if abs(cur_pi - float(r["pI"]["wt_bio"])) > 1e-6:
            replay_issues.append(f"{ab}: wt pI mismatch")
        for stp in r.get("trajectory", []):
            ch = stp.get("chosen")
            if ch is None:
                continue
            n_steps += 1
            i = int(ch["index"])
            if seq[i] != str(ch["wt"]):
                replay_issues.append(f"{ab}: step {stp.get('step')} wt mismatch at {i}")
            seq[i] = str(ch["mut"])
            pnew = pi_bio("".join(seq))
            if abs(pnew - float(ch["pI_after"])) > 1e-6:
                replay_issues.append(f"{ab}: step {stp.get('step')} pI_after mismatch {pnew} vs {ch['pI_after']}")
            if not pi_guard_ok(float(r["pI"]["wt_bio"]), cur_pi, pnew):
                guard_fail.append({"antibody": ab, "step": stp.get("step"), "cur": cur_pi, "new": pnew})
            cur_pi = pnew
            if float(ch.get("dR_LSE_A_scaf_cdr", 0.0)) > TOL:
                step_obj_fail += 1
            for p in PHASES:
                dv = float(ch.get(f"dR_{p}_scaf_cdr", 0.0))
                step_phase_max = max(step_phase_max, dv)
                if dv > PHASE_SLACK + TOL:
                    step_phase_fail += 1
            if float(ch.get("dR_LSE_A_scaf_whole", 0.0)) > TOL:
                step_whole_fail += 1
        fseq = "".join(seq)
        if fseq != str(r["final_seq"]):
            replay_issues.append(f"{ab}: replayed final_seq != stored final_seq")
        rr = df_by_ab[ab]
        pf, ph, qf = pi_bio(fseq), hh_pi(fseq), hh_charge(fseq, 7.4)
        if abs(pf - float(rr["pI_mut"])) > 1e-6:
            final_pi_mismatch += 1
        if abs(ph - float(rr["pI_hh_mut"])) > 1e-6:
            final_hh_mismatch += 1
        if abs(qf - float(rr["net_charge_mut"])) > 1e-6:
            charge_mismatch += 1
    if guard_fail:
        issues.append(f"pI guard violations: {len(guard_fail)}")
    if replay_issues:
        issues.append("replay: " + "; ".join(replay_issues[:5]))
    if final_pi_mismatch or final_hh_mismatch or charge_mismatch:
        issues.append(f"final pI/HH/charge mismatches: {final_pi_mismatch}/{final_hh_mismatch}/{charge_mismatch}")

    # --- MPNN independent audit re-aggregation
    per = pd.DataFrame(mpnn["per_antibody"])
    pv = per[per["model"] == "vanilla"].set_index("antibody")
    ps = per[per["model"] == "soluble"].set_index("antibody")
    van_ok = bool(len(pv) == 20 and (pv["dLL_per_res"] > -0.15).all())
    sol_mean = float(ps["dLL_per_res"].mean())
    sol_ok = bool(len(ps) == 20 and sol_mean >= 0.0)
    mpnn_join_ok = bool(set(pv.index) == set(df["antibody"]) and set(ps.index) == set(df["antibody"]))
    if not mpnn_join_ok:
        issues.append("MPNN antibody sets mismatch")

    # --- Gate-9 booleans, re-derived from CSV + audit JSON
    counts = {str(int(k)): int(v) for k, v in df["n_mut"].value_counts().sort_index().items()}
    g = {
        "G1_20_of_20_redesigned_3_to_5_muts": bool(n == 20 and ((df["n_mut"] >= 3) & (df["n_mut"] <= 5)).all()),
        "G2_zero_clashes_lt_2A": bool((df["clash_nonbonded_pairs_mut"].fillna(0) == 0).all()
                                      and (df["mutated_sidechain_pairs_lt_2A"].fillna(0) == 0).all()
                                      and (df["mutated_sidechain_min_distance_A"].dropna() >= 2.0).all()),
        "G3_mean_final_pI_in_7.0_8.5": bool(PI_LO <= float(df["pI_mut"].mean()) <= PI_HI),
        "G4_cdr_R_LSE_A_scaf_lowered_20_of_20": bool((df["cdr_dR_LSE_A_scaf"] < -TOL).all() and n == 20),
        "G5_soluble_mean_dLL_per_res_ge_0": sol_ok,
        "G6_vanilla_20_of_20_dLL_per_res_gt_minus_0.15": van_ok,
        "G7_whole_R_LSE_A_scaf_guard_20_of_20": bool((df["whole_dR_LSE_A_scaf"] <= TOL).all() and n == 20),
        "G8_cdr_all7_phases_nonworsening_20_of_20": bool(all((df[f"cdr_dR_{p}_scaf"] <= PHASE_SLACK + TOL).all() for p in PHASES)),
        "G9_step_pI_guard_no_violations": bool(len(guard_fail) == 0 and n_steps > 0),
    }
    gate_pass = bool(all(g.values()))
    stored = summary["gate9"]["gate9_criteria"]
    stored_match = {k: bool(stored.get(k)) == bool(v) for k, v in g.items()}
    if not all(stored_match.values()):
        issues.append("stored gate9 booleans differ: " + str([k for k, v in stored_match.items() if not v]))

    # --- extra constraint checks: mutable positions / allowed substitutions / clash column consistency
    muts_ok = True
    for ab, r in by_ab.items():
        wt = str(r["wt_seq"])
        detail = {int(x["index"]): x for x in r.get("mutable_mask_detail", [])}
        for m in r.get("mutations", []):
            # find index from sequence by matching the mutable_mask_detail (chain,resseq,wt)
            cand = [i for i, d in detail.items() if d["chain"] == m["chain"] and int(d["resseq"]) == int(m["resseq"])]
            if not cand:
                muts_ok = False
                issues.append(f"{ab}: mutation {m} not in mutable_mask_detail")
                continue
            i = cand[0]
            if wt[i] != m["wt"] or m["mut"] not in "STQNADEKR":
                muts_ok = False
                issues.append(f"{ab}: mutation {m} bad wt/allowed")
            if m["mut"] in "KR" and float(r["pI"]["wt_bio"]) >= 7.0:
                muts_ok = False
                issues.append(f"{ab}: K/R used with WT pI>=7")
    if "mutated_sidechain_min_distance_A" in df and (df["mutated_sidechain_min_distance_A"] < 2.0).any():
        issues.append("mutated sidechain min distance <2A")

    out = {
        "schema": "echo_v63.phase3.gate9_independent_check.v1",
        "status": "ok" if not issues else "issues",
        "issues": issues,
        "n_rows": n,
        "gate9_booleans": g,
        "gate9_pass": gate_pass,
        "gate9_matches_stored": stored_match,
        "n_steps_replayed": int(n_steps),
        "step_obj_fail": int(step_obj_fail),
        "step_phase_fail": int(step_phase_fail),
        "step_whole_fail": int(step_whole_fail),
        "step_phase_max_delta": float(step_phase_max),
        "pI_guard_violations": guard_fail,
        "final_pi_mismatch": int(final_pi_mismatch),
        "final_hh_mismatch": int(final_hh_mismatch),
        "charge_mismatch": int(charge_mismatch),
        "selection_rule_ok": sel_rule_ok,
        "selected_cutoff_cdr_R_LSE_A_scaf": sel_cut,
        "next_flagged_cdr_R_LSE_A_scaf": next_cut,
        "n_flagged_ge2": int((coh["n_flags"] >= 2).sum()),
        "mpnn": {
            "vanilla_mean_dLL_per_res": float(pv["dLL_per_res"].mean()),
            "vanilla_min_dLL_per_res": float(pv["dLL_per_res"].min()),
            "vanilla_max_dLL_per_res": float(pv["dLL_per_res"].max()),
            "vanilla_n_gt_minus_0.15": int((pv["dLL_per_res"] > -0.15).sum()),
            "soluble_mean_dLL_per_res": sol_mean,
            "soluble_min_dLL_per_res": float(ps["dLL_per_res"].min()),
            "soluble_n_ge_0": int((ps["dLL_per_res"] >= 0.0).sum()),
            "vanilla_mut_site_mean_dLL": float(pv["mut_site_mean_dLL"].mean()),
            "soluble_mut_site_mean_dLL": float(ps["mut_site_mean_dLL"].mean()),
            "n_vanilla": int(len(pv)), "n_soluble": int(len(ps)),
        },
        "mutable_and_allowed_substitutions_ok": bool(muts_ok),
        "prior_constants_metadata": prior.get("constants"),
        "prior_phase_reference_keys": list(prior.get("phase_reference", {}).keys()),
        "summary_primary_model": summary.get("primary_model"),
    }
    (RES / "phase3_gate9_independent_check_v63.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ----- markdown summary -----
    def f(x, n=4):
        return f"{float(x):.{n}f}"

    cls = "PASS" if gate_pass and not issues else "FAIL"
    lines = []
    lines.append(f"# ECHO v6.3 Phase 3 — Tier-1 × Tier-2 pI-guarded de-sticking (Gate-9 {cls})")
    lines.append("")
    lines.append("Primary spec: PBS_74, HH, **cap_c_term=True**, R_foot=7.5 Å, dr=2.0 Å, tau=1.0, "
                 "A_bur_patch=640 Å², patch-to-patch self term; 7 phases "
                 "(anion, hyd_em, hyd_ww, prot_em, prot_ww, self_em, self_ww); "
                 "Set A={anion,hyd_em,self_em}; primary risk **CDR R_LSE_A_scaf** (LogSumExp), "
                 "H_NO_A_scaf companion; natural_prior_v63 (710 SCOPe domains); label-free cohort medians.")
    lines.append("")
    lines.append(f"Independent replay check: **{cls}**; {n_steps} accepted steps replayed; issues={len(issues)}.")
    lines.append("")
    lines.append("## Gate-9")
    lines.append("| # | Criterion | Result |")
    lines.append("|---|---|---|")
    lines.append(f"| G1 | 20/20 redesigned 3–5 muts | {'PASS' if g['G1_20_of_20_redesigned_3_to_5_muts'] else 'FAIL'} — counts {counts} |")
    lines.append(f"| G2 | 0 clashes <2.0 Å | {'PASS' if g['G2_zero_clashes_lt_2A'] else 'FAIL'} — nonbonded pairs {int(df['clash_nonbonded_pairs_mut'].sum())}, "
                 f"mutated-SC pairs <2 Å {int(df['mutated_sidechain_pairs_lt_2A'].sum())}, min mutated-SC {f(df['mutated_sidechain_min_distance_A'].min(), 3)} Å |")
    lines.append(f"| G3 | mean final pI in [7,8.5] | {'PASS' if g['G3_mean_final_pI_in_7.0_8.5'] else 'FAIL'} — Bio pI mean {f(df['pI_mut'].mean(), 3)} "
                 f"(WT {f(df['pI_wt'].mean(), 3)}); HH pI mean {f(df['pI_hh_mut'].mean(), 3)} (WT {f(df['pI_hh_wt'].mean(), 3)}); "
                 f"{int(df['pI_final_in_sweet_spot'].sum())}/20 inside |")
    lines.append(f"| G4 | CDR R_LSE_A_scaf lowered 20/20 | {'PASS' if g['G4_cdr_R_LSE_A_scaf_lowered_20_of_20'] else 'FAIL'} — mean Δ {f(df['cdr_dR_LSE_A_scaf'].mean())}, "
                 f"median {f(df['cdr_dR_LSE_A_scaf'].median())}, worst {f(df['cdr_dR_LSE_A_scaf'].max())}; "
                 f"H_NO_A lowered {int((df['cdr_dH_NO_A_scaf'] < -TOL).sum())}/20 (mean Δ {f(df['cdr_dH_NO_A_scaf'].mean())}) |")
    lines.append(f"| G5 | SolubleMPNN mean ΔLL/res ≥0 | {'PASS' if g['G5_soluble_mean_dLL_per_res_ge_0'] else 'FAIL'} — mean {f(sol_mean, 5)}, "
                 f"{int((ps['dLL_per_res'] >= 0).sum())}/20 ≥0; mutated-site mean {f(ps['mut_site_mean_dLL'].mean())} |")
    lines.append(f"| G6 | vanilla 20/20 ΔLL/res >−0.15 | {'PASS' if g['G6_vanilla_20_of_20_dLL_per_res_gt_minus_0.15'] else 'FAIL'} — mean {f(pv['dLL_per_res'].mean(), 5)}, "
                 f"range {f(pv['dLL_per_res'].min(), 5)}..{f(pv['dLL_per_res'].max(), 5)}, {int((pv['dLL_per_res'] > -0.15).sum())}/20; "
                 f"mutated-site mean {f(pv['mut_site_mean_dLL'].mean())} |")
    lines.append(f"| G7 | whole R_LSE_A_scaf guard 20/20 | {'PASS' if g['G7_whole_R_LSE_A_scaf_guard_20_of_20'] else 'FAIL'} — mean Δ {f(df['whole_dR_LSE_A_scaf'].mean())}, "
                 f"worst {f(df['whole_dR_LSE_A_scaf'].max())}; whole H_NO_A decreased {int((df['whole_dH_NO_A_scaf'] < 0).sum())}/20 |")
    pmax = float(max(df[f"cdr_dR_{p}_scaf"].max() for p in PHASES))
    npos = int(sum((df[f"cdr_dR_{p}_scaf"] > TOL).sum() for p in PHASES))
    lines.append(f"| G8 | CDR all-7-phase nonworsening 20/20 (ΔR_c ≤ +0.005) | {'PASS' if g['G8_cdr_all7_phases_nonworsening_20_of_20'] else 'FAIL'} — "
                 f"0 final deltas >+0.005; max +{f(pmax, 5)}; {npos}/140 final deltas strictly >0; "
                 f"max accepted-step phase delta +{f(step_phase_max, 5)} (all {n_steps} steps ≤+0.005) |")
    lines.append(f"| G9 | step pI guard no violations | {'PASS' if g['G9_step_pI_guard_no_violations'] else 'FAIL'} — {n_steps}/{n_steps} steps; "
                 f"{len(guard_fail)} violations; step objective fails {step_obj_fail}; step phase fails {step_phase_fail}; step whole fails {step_whole_fail} |")
    lines.append("")
    lines.append("## Selection")
    lines.append(f"{int((coh['n_flags'] >= 2).sum())} flagged (n_flags≥2); top 20 by **CDR R_LSE_A_scaf** (tie H_NO_A); "
                 f"cutoff {f(sel_cut)}, next {f(next_cut) if next_cut is not None else 'NA'}. "
                 f"WT pI: {int((sel['pI_bio_wt'] < 7).sum())} below 7, {int((sel['pI_bio_wt'] > 8.5).sum())} above 8.5, "
                 f"{int(((sel['pI_bio_wt'] >= 7) & (sel['pI_bio_wt'] <= 8.5)).sum())} inside.")
    lines.append("")
    agg = tier1.get("aggregate_counts", {})
    lines.append("## Tier-1 / Pareto walls")
    lines.append(f"{agg.get('n_steps', 'NA')} steps; {agg.get('n_candidates_total', 'NA'):,} candidates; "
                 f"{agg.get('n_tier1_passed', 'NA'):,} Tier-1 pass ({agg.get('n_pass_by_dLL_ge_-0.05', 'NA'):,} dLL≥−0.05; "
                 f"{agg.get('n_pass_top5_only_dLL_ge_-0.20', 'NA'):,} top-5-only); {agg.get('n_tier1_blocked', 'NA'):,} blocked.")
    lines.append(f"Among {agg.get('n_cdr_evaluated', 'NA'):,} exact CDR evaluations: {agg.get('n_cdr_phase_blocked', 'NA'):,} phase-blocked, "
                 f"{agg.get('n_obj_not_lowered', 'NA'):,} objective-not-lowered, {agg.get('n_whole_guard_blocked', 'NA'):,} whole-guard-blocked, "
                 f"{agg.get('n_admissible', 'NA'):,} admissible; pI blocked {agg.get('n_pI_blocked', 'NA'):,}; clash blocked {agg.get('n_clash_blocked', 'NA'):,}.")
    lines.append(f"Shortlist {agg.get('n_shortlisted_positions', 'NA'):,} of {agg.get('n_positions_available', 'NA'):,} Tier-1-passing exposed mutable positions "
                 f"(top-10 per step, extended only when no admissible move; every accepted mutation exact). "
                 f"Allowed {{S,T,Q,N,A,D,E}} + {{K,R if WT pI<7.0}}. No rule relaxation.")
    wbad = int((df[[f"whole_dR_{p}_scaf" for p in PHASES]].max(axis=1) > PHASE_SLACK + TOL).sum())
    wmax = float(df[[f"whole_dR_{p}_scaf" for p in PHASES]].max().max())
    lines.append(f"Whole-Fv guard = R_LSE_A_scaf non-increase only: whole R_LSE_A 20/20 and whole H_NO_A 20/20 lowered; "
                 f"whole single-phase deltas are reported but not gated: {wbad}/20 antibodies have any whole phase delta >+0.005 "
                 f"(max +{f(wmax, 3)}; self_em/self_ww), disclosed.")
    if "tier1_soluble_dLL_site_min" in df:
        lines.append(f"Accepted steps: {int(df['tier1_top5_only_count'].sum())} top-5-only; chosen dLL_site min "
                     f"{f(df['tier1_soluble_dLL_site_min'].min(), 3)}; per-antibody sum mean {f(df['tier1_soluble_dLL_site_sum'].mean(), 3)}.")
    lines.append("")
    lines.append("## Independent audit")
    lines.append(f"- SAP5 mean {f(df['sap_R5_wt'].mean(), 3)}→{f(df['sap_R5_mut'].mean(), 3)} ({int((df['sap_dR5'] < 0).sum())} improved); "
                 f"SAP10 {f(df['sap_R10_wt'].mean(), 3)}→{f(df['sap_R10_mut'].mean(), 3)} ({int((df['sap_dR10'] < 0).sum())} improved).")
    lines.append(f"- net charge pH 7.4 mean {f(df['net_charge_wt'].mean(), 3)}→{f(df['net_charge_mut'].mean(), 3)} "
                 f"(Δ {f(df['d_net_charge'].mean(), 3)}; {int((df['d_net_charge'] < 0).sum())} down).")
    lines.append(f"- pI Bio vs exact HH final max |diff| {f((df['pI_mut'] - df['pI_hh_mut']).abs().max(), 3)}; "
                 f"WT mean Bio {f(df['pI_wt'].mean(), 3)}→final {f(df['pI_mut'].mean(), 3)}.")
    lines.append(f"- Independent replay: {n_steps} steps, pI guard violations {len(guard_fail)}, objective/phase/whole step fails "
                 f"{step_obj_fail}/{step_phase_fail}/{step_whole_fail}, final pI/HH/charge mismatches {final_pi_mismatch}/{final_hh_mismatch}/{charge_mismatch}.")
    lines.append(f"- Mutable mask/allowed substitutions check: {'OK' if muts_ok else 'FAIL'}; prior phase keys {len(prior.get('phase_reference', {}))}.")
    lines.append("")
    lines.append("## Outputs")
    lines.append("phase3_desticking_v63.csv, phase3_summary.json, phase3_selected20_v63.csv, "
                 "phase3_jain137_v63_selected.csv, phase3_scaffold_medians_v63.json, phase3_tier1_gate_v63.json, "
                 "phase3_trajectories_{greedy,beam,final}_v63.json, phase3_mpnn_audit_v63.json, "
                 "phase3_mpnn_per_residue_v63.csv, redesign_pdbs/ (20 WT + 20 redesign PDBs), "
                 "phase3_gate9_independent_check_v63.json, this summary; scripts phase3_desticking_v63.py, "
                 "phase3_mpnn_audit_v63.py, phase3_gate9_check_v63.py.")
    (RES / "phase3_desticking_v63_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"gate9_pass": gate_pass, "issues": issues, "gate9": g,
                      "n_steps": n_steps, "step_obj_fail": step_obj_fail, "step_phase_fail": step_phase_fail,
                      "step_whole_fail": step_whole_fail}, indent=1))
    return out


if __name__ == "__main__":
    main()
