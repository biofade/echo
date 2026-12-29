"""Task4 finalize: enrich task4_summary.json with QC breakdown, predictor
coverage (incl. honestly NOT_RUN MPNN/SolubleMPNN), and a compact headline
block; append final PROGRESS_LOG entry.  Reads/writes only allowed task4 paths.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "echo_v63_final"
S = json.loads((RES / "task4_summary.json").read_text(encoding="utf-8"))
M = pd.read_csv(RES / "task4_vhh_metrics.csv")
SC = pd.read_csv(RES / "task4_vhh_scores.csv")


def rnd(x, n=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def one(coh, feat):
    d = M[(M["cohort"] == coh) & (M["feature"] == feat)]
    if len(d) == 0:
        return None
    r = d.iloc[0]
    if coh == "library160":
        return {"auroc": rnd(r.auroc), "auroc_ci": [rnd(r.auroc_ci_low), rnd(r.auroc_ci_high)], "auroc_p_perm": rnd(r.auroc_p_perm, 5),
                "spearman": rnd(r.spearman), "spearman_ci": [rnd(r.spearman_ci_low), rnd(r.spearman_ci_high)], "spearman_p_perm": rnd(r.spearman_p_perm, 5),
                "or_top10": rnd(r.or_top10, 3), "or_top10_ci": [rnd(r.or_top10_ci_low, 3), rnd(r.or_top10_ci_high, 3)],
                "or_top20": rnd(r.or_top20, 3), "or_top20_ci": [rnd(r.or_top20_ci_low, 3), rnd(r.or_top20_ci_high, 3)],
                "or_top20_fisher_p": rnd(r.or_top20_fisher_p, 6)}
    return {"n": int(r.n), "spearman": rnd(r.spearman), "spearman_ci": [rnd(r.spearman_ci_low), rnd(r.spearman_ci_high)],
            "spearman_p_perm": rnd(r.spearman_p_perm, 5), "or_top20_exploratory": rnd(r.or_top20, 3),
            "or_top20_fisher_p": rnd(r.or_top20_fisher_p, 6)}


lib = "library160"; ix = "index48"
key = {
    "ECHO_PBS74_whole_R_LSE_A_nat": {"library160": "PBS74_whole_R_LSE_A_nat", "index48": "PBS74_whole_R_LSE_A_nat"},
    "ECHO_PBS74_cdr_R_LSE_A_nat": {"library160": "PBS74_cdr_R_LSE_A_nat", "index48": "PBS74_cdr_R_LSE_A_nat"},
    "ECHO_PBS74_whole_R_LSE_A_scaf": {"library160": "PBS74_whole_R_LSE_A_scaf", "index48": "PBS74_whole_R_LSE_A_scaf"},
    "ECHO_PBS74_cdr_R_LSE_A_scaf": {"library160": "PBS74_cdr_R_LSE_A_scaf", "index48": "PBS74_cdr_R_LSE_A_scaf"},
    "ECHO_HIC_AS15_whole_R_LSE_A_nat": {"library160": "HIC_AS15_whole_R_LSE_A_nat", "index48": "HIC_AS15_whole_R_LSE_A_nat"},
    "ECHO_HIC_AS15_cdr_R_LSE_A_nat": {"library160": "HIC_AS15_cdr_R_LSE_A_nat", "index48": "HIC_AS15_cdr_R_LSE_A_nat"},
    "ECHO_ACSINS_LOW_whole_R_LSE_A_nat": {"library160": "ACSINS_LOW_whole_R_LSE_A_nat", "index48": "ACSINS_LOW_whole_R_LSE_A_nat"},
    "ECHO_ACSINS_LOW_cdr_R_LSE_A_nat": {"library160": "ACSINS_LOW_cdr_R_LSE_A_nat", "index48": "ACSINS_LOW_cdr_R_LSE_A_nat"},
    "CLASSICAL_net_charge_pH74": {"library160": "net_charge_pH74", "index48": "net_charge_pH74"},
    "CLASSICAL_pI": {"library160": "pI", "index48": "pI"},
    "CLASSICAL_GRAVY": {"library160": "GRAVY", "index48": "GRAVY"},
    "CLASSICAL_SAP_R5": {"library160": "SAP_R5", "index48": "SAP_R5"},
    "CLASSICAL_SAP_R10": {"library160": "SAP_R10", "index48": "SAP_R10"},
    "TAP_CDR_len": {"library160": "TAP_CDR_len", "index48": "TAP_CDR_len"},
    "TAP_PSH": {"library160": "TAP_PSH", "index48": "TAP_PSH"},
    "TAP_PPC": {"library160": "TAP_PPC", "index48": "TAP_PPC"},
    "TAP_PNC": {"library160": "TAP_PNC", "index48": "TAP_PNC"},
}
headline_short = {"library160": {}, "index48": {}}
for label, mp in key.items():
    for coh in ("library160", "index48"):
        v = one(coh, mp[coh])
        if v is not None:
            headline_short[coh][label] = v

# ranking of all tested features (exploratory)
for coh, sortcol in (("library160", "auroc"), ("index48", "spearman")):
    d = M[M["cohort"] == coh].sort_values(sortcol, ascending=False)
    headline_short[coh]["_top5"] = [
        {"feature": r.feature, ("auroc" if coh == "library160" else "spearman"): rnd(getattr(r, sortcol)),
         "ci": [rnd(getattr(r, sortcol + "_ci_low")), rnd(getattr(r, sortcol + "_ci_high"))],
         "p_perm": rnd(getattr(r, sortcol + "_p_perm"), 5)}
        for r in d.head(5).itertuples()
    ]

# ---------- QC extras ----------
bad = SC[~SC["geo_disulfide_qc_ok"]]
S["qc"]["geo_disulfide_by_cohort"] = {
    "definition": "geometric intrachain disulfide: at least one CYS SG-SG pair < 2.8 A (generous vs core 2.3 A internal flag; unrefined model_1 geometry can be stretched)",
    "index48": {"pass": int(SC[SC.cohort == "index48"]["geo_disulfide_qc_ok"].sum()), "n": int((SC.cohort == "index48").sum())},
    "library160": {"pass": int(SC[SC.cohort == "library160"]["geo_disulfide_qc_ok"].sum()), "n": int((SC.cohort == "library160").sum())},
    "pass_total": int(SC["geo_disulfide_qc_ok"].sum()), "n_total": int(len(SC)),
    "zero_geo_disulfide_ids": bad["vhh_id"].tolist(),
    "zero_geo_disulfide_sg_sg_min": {str(r.vhh_id): rnd(r.sg_sg_min_dist, 3) for r in bad.itertuples()},
    "core_23A_is_disulfide_residues_by_cohort": {
        "index48": int(SC[SC.cohort == "index48"]["core_is_disulfide_residues_23"].sum()),
        "library160": int(SC[SC.cohort == "library160"]["core_is_disulfide_residues_23"].sum()),
    },
    "note": "core's internal 2.3 A SG-SG criterion flags far fewer disulfides on unrefined predicted models than the generous 2.8 A QC; scoring is frozen core as-is.",
}
S["qc"]["cdr_regex_failures"] = {
    "n": int(len(S["qc"]["scoring_errors"])),
    "ids": [e["vhh_id"] for e in S["qc"]["scoring_errors"]],
    "error": "ValueError: no VH H3 anchor (WG[A-Z]G / W[A-Z]{2}G)",
    "consequence": "these 4/160 library VHH are excluded from all metrics; binary cohort n=156 (78 high/78 low). Whole-domain ECHO for them was also not computed because CDR localisation is a prerequisite in this pipeline.",
}

# ---------- predictor coverage ----------
S["predictor_coverage"] = {
    "echo_v63": {"status": "DONE", "n_features": int((M["feature_group"] == "echo").sum() // 2), "n_metrics_rows": int((M["feature_group"] == "echo").sum()),
                 "primary": "PBS_74 HH R_LSE_A (whole & CDR); HIC_AS15 / ACSINS_LOW HH companions",
                 "standardizations": ["SCOPE_NAT_REF", "COHORT_MEDIAN_UNLABELED (per-cohort, label-free)"]},
    "classical_baselines": {"status": "DONE", "features": ["net_charge_pH74 (ECHO HH pH7.4 structure charge)", "pI (Biopython IsoelectricPoint)", "GRAVY (Kyte-Doolittle)", "SAP_R5", "SAP_R10 (structure SAP top-10% surface residues)"]},
    "tap_vhh_adapted": {"status": "DONE", "features": ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC"], "definition": "task1_tap.py definitions restricted to single VHH chain; exposure >=0.30; CDR+-2 vicinity; CA-CA <=7.5 A; HH charges pH 7.4; KD 1..10"},
    "proteinmpnn_ll": {"status": "NOT_RUN", "reason": "time-boxed out (deadline); no VHH ProteinMPNN likelihood pipeline run for this cohort; no numbers reported"},
    "solublempnn_ll": {"status": "NOT_RUN", "reason": "time-boxed out (deadline); no VHH SolubleMPNN likelihood pipeline run for this cohort; no numbers reported"},
}

# ---------- Fig5 / manuscript-facing compact block ----------
S["headline_short"] = headline_short
S["headline_verdict"] = {
    "Tier2_library160_binary": "ACSINS_LOW_CDR_R_LSE_A_nat AUROC 0.727 [0.642,0.803] (p_perm=0.0002), Spearman 0.393, Top-20% OR 7.73 [3.00,27.33]; ECHO ACSINS_LOW whole 0.715; PBS_74 whole 0.626 / CDR 0.654; HIC_AS15 null (0.51). Classical net_charge_pH74 0.714 [0.631,0.791], TAP_PPC 0.620, TAP_PSH 0.478, SAP_R5 0.411.",
    "Tier2_index48_continuous": "Continuous PSR Biorep average: ECHO ACSINS_LOW CDR R_LSE_A Spearman +0.444 [0.205,0.642] p=.002 (R_LSE_C +0.500); PBS_74 primary null (+0.068 whole / +0.124 CDR); HIC null (-0.151/-0.180); net_charge +0.657 [0.481,0.778]; TAP_PSH -0.339 (opposite direction).",
    "Tier1_Tm": "NOT_ESTIMABLE: no Tm/thermostability in acquired Harvey 2022 VHH data.",
    "overall": "Zero-shot cross-scaffold VHH transfer: ACSINS_LOW-self-interaction ECHO is the only ECHO condition with clear Tier-2 signal and is at parity with (CDR, slightly above; whole, equal to) simple net charge; PBS_74 polyreactivity signal is weak and HIC is null. No claim of ECHO superiority over classical baselines.",
}
S["readme_for_fig5"] = {
    "scores_csv_columns_key": ["vhh_id (IDX_00..47 / LIB_000..159)", "cohort (index48|library160)", "split", "sequence_vh", "label_binary (library160 1=high FACS; NaN index48)", "biorep_average (index48 only)", "qc_* / n_res / sg_sg_min_dist / n_geo_disulfide_pairs_sg28 / cdr_ranges_json", "PBS74|HIC_AS15|ACSINS_LOW _{whole|cdr}_stick_* and _*_nat/_scaf", "net_charge_pH74, pI, GRAVY, SAP_R5, SAP_R10, TAP_*"],
    "metrics_csv_columns_key": ["endpoint", "cohort", "tier", "n", "n_pos", "n_neg", "feature", "feature_group (echo|baseline|tap_vhh_adapted)", "domain", "env", "ref", "axis", "auroc + CI + perm p", "spearman + CI + perm p", "or_top10/20 + bootstrap CI + Fisher p (library160 only; index48 has exploratory or_top20 only)"],
    "n": {"index48": 48, "library160_scored": 156, "library160_sampled": 160, "library160_regex_failed": 4, "predicted_total": 208},
    "caveats": ["library160 = label-blind sample of FACS library, not an official held-out panel", "index48 has no binary label (all exp_phenotype_binary=1); continuous only", "single-model NanoBodyBuilder2, unrefined", "4/160 CDR regex failures excluded (n=156)", "8/156 library predicted models have SG-SG 2.81-3.29 A (>2.8 A QC)", "no ProteinMPNN/SolubleMPNN LL, no Tier-1 Tm", "exploratory, no multiple-testing claims"],
}
S["status"] = "OK"
S["status_detail"] = "both cohorts scored: index48 48/48 (continuous Tier-2 PSR), library160 156/160 (binary Tier-2 FACS; 4 CDR-regex failures excluded); all 208 PDBs predicted. ProteinMPNN/SolubleMPNN LL NOT_RUN; Tier-1 Tm NOT_ESTIMABLE."
S["finalized_local"] = time.strftime("%Y-%m-%d %H:%M:%S")
(RES / "task4_summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False), encoding="utf-8")

# ---------- PROGRESS_LOG ----------
log = RES / "PROGRESS_LOG.md"
entry = ("- 2026-12-28 21:42 | task4 vhh-blind | COMPLETE (status OK). 204 scored: index48 n=48 continuous PSR (Biorep) + library160 n=156 binary FACS (78/78; 4 H3-regex fails LIB_030/111/130/152 excluded). "
         "Tier2 library160: ECHO ACSINS_LOW_CDR_R_LSE_A_nat AUROC .727 [.642,.803] p=.0002 rho .393, OR10 5.00, OR20 7.73 [3.00,27.33]; ACSINS_LOW_whole .715; PBS_74 whole .626 [.536,.713] / CDR .654 [.568,.741]; HIC_AS15 .509/.514 ns. "
         "Baselines: net_charge_pH74 .714 [.631,.791]; pI .663; TAP_PPC .620; GRAVY .471; SAP_R5 .411; TAP_PSH .478. "
         "Index48 continuous: ACSINS_LOW CDR R_LSE_A rho .444 [.205,.642] p=.002 (R_LSE_C .500); PBS_74 whole .068 / CDR .124 ns; HIC -.151/-.180 ns; net_charge .657 [.481,.778]; TAP_PSH -.339. "
         "QC: seq exact 204/204, 0 NaN core, 196/204 geo disulfide <2.8A (8 library stretched 2.81-3.29A), TR converged all envs. Tier1 Tm NOT_ESTIMABLE; MPNN/Soluble NOT_RUN. Files: task4_vhh_scores.csv, task4_vhh_metrics.csv, task4_summary.json.\n")
with open(log, "a", encoding="utf-8") as f:
    f.write(entry)
print("WROTE enriched summary; headline_short keys:", len(headline_short["library160"]), len(headline_short["index48"]))
print(json.dumps({k: headline_short["library160"].get(k) for k in ["ECHO_PBS74_whole_R_LSE_A_nat", "ECHO_PBS74_cdr_R_LSE_A_nat", "ECHO_ACSINS_LOW_cdr_R_LSE_A_nat", "CLASSICAL_net_charge_pH74", "TAP_PPC"]}, indent=1))
