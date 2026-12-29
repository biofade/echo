#!/usr/bin/env python3
"""ECHO v6.3 FINAL GPU Task G4 -- Part 1: formal Model x Endpoint
double-dissociation interaction test (complete-case cohorts).

For each complete-case cohort (GDPa1_ALL n=239, GDPa1_STRICT_UNSEEN n=109,
GDPa3 n=80; require multi_flag AND tier1_low_Titer/Titer defined) and each
comparator M:

    Delta_Tier2 = AUROC(ECHO, multi_flag)       - AUROC(M, multi_flag)
    Delta_Tier1 = AUROC(ECHO, tier1_low_Titer)  - AUROC(M, tier1_low_Titer)
    I           = Delta_Tier2 - Delta_Tier1

Paired case bootstrap, B=5000, seed 20261229: the SAME subject resample is
used for ECHO and M and for both endpoints, so the interaction accounts for
the within-subject pairing.  Percentile 95% CI; two-sided paired-bootstrap
sign p, floor 1/(B+1).  Risk orientation: ECHO R_LSE_A (higher = worse),
-LL / -PLL for the language models, -mean LL for ProteinMPNN/SolubleMPNN
(higher LL = better), so every score is a "higher risk" score and all AUROCs
are oriented in the same direction.

Primary ECHO axis = echo_whole_R_LSE_A (the v6.3 headline axis); ECHO CDR
R_LSE_A is reported as a sensitivity in extra *_cdr columns.

Reads (read-only):
  results/echo_v63_blind/phase1_gdpa1_scores.csv
  results/echo_v63_blind/phase1_gdpa3_scores.csv
  results/echo_v63_plm/task1_esm2_zeroshot_scores.csv
  results/echo_v63_final/task1_modern_baselines_scores.csv
  results/echo_v63_gpu_final/task_g1_* scores (ESM-2 650M, AbLang2; if landed)

Writes ONLY:
  results/echo_v63_gpu_final/task_g4_double_dissociation_interaction.csv
  results/echo_v63_gpu_final/task_g4_interaction_summary.json
  results/echo_v63_gpu_final/PROGRESS_LOG.md (append)
"""
from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g4_common as C

BLIND = C.ROOT / "results" / "echo_v63_blind"
PLM = C.ROOT / "results" / "echo_v63_plm"
FINAL = C.ROOT / "results" / "echo_v63_final"
OUT = C.OUT
CSV = OUT / "task_g4_double_dissociation_interaction.csv"
JSON = OUT / "task_g4_interaction_summary.json"

SEED = C.SEED
B = C.B


def zcol(df, name):
    """numeric column -> float array, NaN if absent."""
    if name not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)


def build_cohorts():
    g1 = pd.read_csv(BLIND / "phase1_gdpa1_scores.csv", low_memory=False)
    g3 = pd.read_csv(BLIND / "phase1_gdpa3_scores.csv", low_memory=False)

    def complete(df):
        return (
            df["multi_flag"].notna()
            & df["tier1_low_Titer"].notna()
            & df["Titer"].notna()
        )

    out = {}
    m = complete(g1)
    out["GDPa1_ALL"] = g1[m].reset_index(drop=True)
    out["GDPa1_STRICT_UNSEEN"] = g1[m & g1["strict_unseen"].astype(bool)].reset_index(drop=True)
    out["GDPa3"] = g3[complete(g3)].reset_index(drop=True)
    for ds, df in out.items():
        assert df["antibody_id"].is_unique, ds
        assert df["multi_flag"].notna().all() and df["tier1_low_Titer"].notna().all()
    return out


def load_g1_models():
    """Discover g1 ESM-2 650M / AbLang2 score tables (schema tolerant).

    Returns dict model_key -> DataFrame[cohort, antibody_id, score].
    Model key in {"ESM2_650M","AbLang2"}; score is the modelled LL/PLL
    (higher = better) and is negated later.
    """
    found = {}
    files = sorted(OUT.glob("task_g1_*.csv"))
    for f in files:
        if any(k in f.name.lower() for k in ["manifest", "summary", "status", "throughput", "bench"]):
            continue
        try:
            d = pd.read_csv(f, low_memory=False)
        except Exception:
            continue
        if len(d) < 40:
            continue
        cols = {c.lower(): c for c in d.columns}
        idcol = None
        for cand in ["antibody_id", "id", "row_id", "name"]:
            if cand in cols:
                idcol = cols[cand]
                break
        cohcol = None
        for cand in ["cohort", "dataset", "cohort_name"]:
            if cand in cols:
                cohcol = cols[cand]
                break
        if idcol is None or cohcol is None:
            continue
        d = d.rename(columns={idcol: "antibody_id", cohcol: "cohort"})
        for key, pat, prefs in [
            ("ESM2_650M", r"(650|esm2?_650|esm650)",
             ["ESM650_masked_PLL_mean", "ESM650_masked_PLL_residue_weighted", "ESM650_WT_LL_mean"]),
            ("AbLang2", r"ablang",
             ["AbLang2_masked_PLL_paired", "AbLang2_masked_PLL_residue_weighted", "AbLang2_WT_LL_mean"]),
        ]:
            # explicit g1 schema preference (per-residue mean masked PLL, VH/VL averaged)
            scorecol = None
            for p in prefs:
                if p in d.columns and pd.api.types.is_numeric_dtype(d[p]):
                    scorecol = p
                    break
            if scorecol is None:
                cand_cols = [
                    c for c in d.columns
                    if re.search(pat, str(c), flags=re.I)
                    and not re.search(r"^(cohort|antibody_id|dataset|row_id)$", str(c))
                    and pd.api.types.is_numeric_dtype(d[c])
                ]
                if not cand_cols:
                    continue
                cand_cols.sort(key=lambda c: (
                    0 if re.search(r"masked", str(c), flags=re.I) else 1,
                    0 if re.search(r"(mean|avg|paired|per_res|residue)", str(c), flags=re.I) else 1,
                    len(str(c)),
                ))
                scorecol = cand_cols[0]
            sub = d[["cohort", "antibody_id", scorecol]].copy()
            sub = sub.rename(columns={scorecol: "score"})
            sub["cohort"] = sub["cohort"].astype(str)
            sub["antibody_id"] = sub["antibody_id"].astype(str)
            sub = sub.dropna(subset=["score"]).drop_duplicates(["cohort", "antibody_id"])
            if len(sub) < 40:
                continue
            if key not in found or len(sub) > len(found[key]["df"]):
                found[key] = {"file": f.name, "column": str(scorecol), "df": sub}
    return found


def assemble():
    coh = build_cohorts()
    counts = {}
    for ds, df in coh.items():
        counts[ds] = {
            "n": int(len(df)),
            "n_pos_multi_flag": int(df["multi_flag"].sum()),
            "n_pos_tier1_low_Titer": int(df["tier1_low_Titer"].sum()),
        }

    ez = pd.read_csv(PLM / "task1_esm2_zeroshot_scores.csv", low_memory=False)
    mb = pd.read_csv(FINAL / "task1_modern_baselines_scores.csv", low_memory=False)
    g1m, g1meta = C.load_g1_plm_scores()

    datasets = {}
    for ds, df in coh.items():
        c = "GDPa1" if ds.startswith("GDPa1") else "GDPa3"
        # blind phase1 stores the frozen ECHO axes as PBS_HH_*_jain (identical
        # to the modern-baselines echo_whole_R_LSE_A / echo_cdr_R_LSE_A columns)
        d = df[["antibody_id", "antibody_name", "multi_flag", "tier1_low_Titer",
                "Titer", "PBS_HH_whole_R_LSE_A_jain", "PBS_HH_cdr_R_LSE_A_jain"]].copy()
        d = d.rename(columns={"PBS_HH_whole_R_LSE_A_jain": "echo_whole_R_LSE_A",
                              "PBS_HH_cdr_R_LSE_A_jain": "echo_cdr_R_LSE_A"})
        d["echo_whole_R_LSE_A"] = pd.to_numeric(d["echo_whole_R_LSE_A"], errors="coerce")
        d["echo_cdr_R_LSE_A"] = pd.to_numeric(d["echo_cdr_R_LSE_A"], errors="coerce")
        assert d["echo_whole_R_LSE_A"].notna().all() and d["echo_cdr_R_LSE_A"].notna().all(), ds

        # ESM-2 35M zero-shot: risk = -ESM2_LL_mean
        e = ez[ez["cohort"] == c][["antibody_id", "ESM2_LL_mean"]].copy()
        e["antibody_id"] = e["antibody_id"].astype(str)
        e = e.rename(columns={"ESM2_LL_mean": "ESM2_35M_LL_mean"})
        d = d.merge(e, on="antibody_id", how="left", validate="one_to_one")

        # ProteinMPNN / SolubleMPNN: risk = -mean LL over all residues (native sequence)
        b = mb[mb["dataset"] == c][["antibody_id", "MPNN_LL_mean", "SolMPNN_LL_mean"]].copy()
        b["antibody_id"] = b["antibody_id"].astype(str)
        d = d.merge(b, on="antibody_id", how="left", validate="one_to_one")

        for key, v in g1m.items():
            s = v["df"][v["df"]["cohort"] == c][["antibody_id", "score"]].copy()
            s = s.rename(columns={"score": f"{key}_LL"})
            d = d.merge(s, on="antibody_id", how="left", validate="one_to_one")

        for col in ["ESM2_35M_LL_mean", "MPNN_LL_mean", "SolMPNN_LL_mean"] + [f"{k}_LL" for k in g1m]:
            d[col] = pd.to_numeric(d[col], errors="coerce")
        datasets[ds] = d
    return datasets, counts, g1meta


def main() -> int:
    t0 = time.time()
    core_start = C.assert_core("start")
    OUT.mkdir(parents=True, exist_ok=True)
    C.log(f"START G4 Part1 interaction test; core SHA start OK {core_start[:12]}...", "g4-int")

    datasets, counts, g1meta = assemble()
    C.log(f"complete-case cohorts: {counts}; g1 models found: {g1meta}", "g4-int")

    # model definitions: (label, family, column with LL (higher better) or None, raw risk col)
    model_specs = [
        ("ESM-2 35M zero-shot", "ESM2_35M_zeroshot", "ESM2_35M_LL_mean"),
        ("ESM-2 650M masked PLL", "ESM2_650M_maskedPLL", "ESM2_650M_LL"),
        ("AbLang2 masked PLL", "AbLang2_maskedPLL", "AbLang2_LL"),
        ("ProteinMPNN", "ProteinMPNN", "MPNN_LL_mean"),
        ("SolubleMPNN", "SolubleMPNN", "SolMPNN_LL_mean"),
    ]

    rows = []
    boot_store = {}
    cohort_order = ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3"]
    for di, ds in enumerate(cohort_order):
        d = datasets[ds]
        n = len(d)
        y2 = d["multi_flag"].to_numpy(dtype=float)
        y1 = d["tier1_low_Titer"].to_numpy(dtype=float)
        echo = d["echo_whole_R_LSE_A"].to_numpy(dtype=float)
        echo_cdr = d["echo_cdr_R_LSE_A"].to_numpy(dtype=float)
        rng = np.random.default_rng(SEED + di)
        idx = rng.integers(0, n, size=(B, n))

        e2_obs = C.auroc_obs(echo, y2)
        e1_obs = C.auroc_obs(echo, y1)
        ec2_obs = C.auroc_obs(echo_cdr, y2)
        ec1_obs = C.auroc_obs(echo_cdr, y1)
        e2_b = C.auroc_boot(echo, y2, idx)
        e1_b = C.auroc_boot(echo, y1, idx)
        ec2_b = C.auroc_boot(echo_cdr, y2, idx)
        ec1_b = C.auroc_boot(echo_cdr, y1, idx)

        for label, fam, llcol in model_specs:
            if llcol not in d.columns or d[llcol].notna().sum() < n:
                C.log(f"SKIP {ds} x {label}: score column missing/incomplete ({llcol})", "g4-int")
                continue
            ll = d[llcol].to_numpy(dtype=float)
            assert np.isfinite(ll).all(), (ds, label)
            ms = -ll  # risk orientation: higher LL = better -> negate
            m2_obs = C.auroc_obs(ms, y2)
            m1_obs = C.auroc_obs(ms, y1)
            m2_b = C.auroc_boot(ms, y2, idx)
            m1_b = C.auroc_boot(ms, y1, idx)
            d2 = e2_obs - m2_obs
            d1 = e1_obs - m1_obs
            I = d2 - d1
            d2b = e2_b - m2_b
            d1b = e1_b - m1_b
            Ib = d2b - d1b
            d2_lo, d2_hi = C.pct_ci(d2b)
            d1_lo, d1_hi = C.pct_ci(d1b)
            I_lo, I_hi = C.pct_ci(Ib)
            p_d2 = C.boot_two_sided_p(d2b)
            p_d1 = C.boot_two_sided_p(d1b)
            p_I = C.boot_two_sided_p(Ib)

            # sensitivity: ECHO CDR R_LSE_A instead of whole
            d2c = ec2_obs - m2_obs
            d1c = ec1_obs - m1_obs
            Ic = d2c - d1c
            d2cb = ec2_b - m2_b
            d1cb = ec1_b - m1_b
            Icb = d2cb - d1cb
            I_lo_c, I_hi_c = C.pct_ci(Icb)
            p_Ic = C.boot_two_sided_p(Icb)

            row = {
                "dataset": ds,
                "n": n,
                "n_pos_multi_flag": int(y2.sum()),
                "n_pos_tier1_low_Titer": int(y1.sum()),
                "model": label,
                "model_family": fam,
                "echo_axis": "echo_whole_R_LSE_A",
                "echo_auroc_tier2": e2_obs,
                "model_auroc_tier2": m2_obs,
                "delta_tier2": d2,
                "delta_tier2_ci_low": d2_lo,
                "delta_tier2_ci_high": d2_hi,
                "p_delta_tier2": p_d2,
                "echo_auroc_tier1": e1_obs,
                "model_auroc_tier1": m1_obs,
                "delta_tier1": d1,
                "delta_tier1_ci_low": d1_lo,
                "delta_tier1_ci_high": d1_hi,
                "p_delta_tier1": p_d1,
                "interaction_I": I,
                "interaction_ci_low": I_lo,
                "interaction_ci_high": I_hi,
                "p_interaction": p_I,
                "pattern_double_dissociation": bool(d2 > 0 and d1 < 0),
                "echo_cdr_auroc_tier2": ec2_obs,
                "delta_tier2_cdr": d2c,
                "echo_cdr_auroc_tier1": ec1_obs,
                "delta_tier1_cdr": d1c,
                "interaction_I_cdr": Ic,
                "interaction_cdr_ci_low": I_lo_c,
                "interaction_cdr_ci_high": I_hi_c,
                "p_interaction_cdr": p_Ic,
                "n_boot": B,
                "seed": SEED,
            }
            rows.append(row)
            boot_store[f"{ds}|{fam}"] = {
                "d2_boot_mean": float(np.nanmean(d2b)),
                "d1_boot_mean": float(np.nanmean(d1b)),
                "I_boot_mean": float(np.nanmean(Ib)),
                "I_boot_sd": float(np.nanstd(Ib, ddof=1)),
                "n_valid_boot": int(np.isfinite(Ib).sum()),
            }
            C.log(
                f"{ds} x {label}: ECHO T2/T1={e2_obs:.4f}/{e1_obs:.4f} "
                f"M T2/T1={m2_obs:.4f}/{m1_obs:.4f} dT2={d2:+.4f} dT1={d1:+.4f} "
                f"I={I:+.4f} [{I_lo:+.4f},{I_hi:+.4f}] p={p_I:.4g}",
                "g4-int",
            )

    out = pd.DataFrame(rows)
    C.write_csv(CSV, out)
    C.log(f"wrote {C.rel(CSV)} rows={len(out)}", "g4-int")

    # compact headline block for the report
    headline = []
    for r in rows:
        headline.append({
            "dataset": r["dataset"], "model": r["model"],
            "echo_auroc_tier2": round(r["echo_auroc_tier2"], 6),
            "model_auroc_tier2": round(r["model_auroc_tier2"], 6),
            "delta_tier2": round(r["delta_tier2"], 6),
            "echo_auroc_tier1": round(r["echo_auroc_tier1"], 6),
            "model_auroc_tier1": round(r["model_auroc_tier1"], 6),
            "delta_tier1": round(r["delta_tier1"], 6),
            "interaction_I": round(r["interaction_I"], 6),
            "interaction_ci": [round(r["interaction_ci_low"], 6), round(r["interaction_ci_high"], 6)],
            "p_interaction": r["p_interaction"],
            "interaction_I_cdr": round(r["interaction_I_cdr"], 6),
            "p_interaction_cdr": r["p_interaction_cdr"],
        })

    summary = {
        "task": "G4 Part 1 formal Model x Endpoint double-dissociation interaction",
        "generated": C.now(),
        "status": "complete",
        "core_sha256_start": core_start,
        "core_sha256_end": C.assert_core("summary"),
        "seed": SEED,
        "n_boot": B,
        "method": {
            "delta_tier2": "AUROC(ECHO, multi_flag) - AUROC(M, multi_flag)",
            "delta_tier1": "AUROC(ECHO, tier1_low_Titer) - AUROC(M, tier1_low_Titer)",
            "interaction_I": "delta_tier2 - delta_tier1",
            "bootstrap": "paired case bootstrap: same subject resample for ECHO/M and Tier2/Tier1 within cohort",
            "ci": "percentile 95%",
            "p": "two-sided paired-bootstrap sign p, floor 1/(B+1)",
            "risk_orientation": "ECHO R_LSE_A as-is; -ESM/AbLang LL (masked PLL); -ProteinMPNN/SolubleMPNN mean LL",
            "echo_primary": "echo_whole_R_LSE_A",
            "echo_sensitivity": "echo_cdr_R_LSE_A",
            "complete_case": "multi_flag, tier1_low_Titer and Titer all non-missing",
        },
        "cohort_counts": counts,
        "g1_scores_used": g1meta,
        "models_included": sorted({r["model"] for r in rows}),
        "models_not_run": sorted(
            {m[0] for m in model_specs} - {r["model"] for r in rows}
        ),
        "headline": headline,
        "bootstrap_details": boot_store,
        "outputs": {"csv": C.rel(CSV)},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    C.write_json(JSON, summary)
    C.log(
        f"DONE G4 Part1 rows={len(out)} models={summary['models_included']} "
        f"elapsed={time.time()-t0:.1f}s core SHA end OK",
        "g4-int",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
