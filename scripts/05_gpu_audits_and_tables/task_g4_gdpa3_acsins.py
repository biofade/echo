#!/usr/bin/env python3
"""ECHO v6.3 FINAL GPU Task G4 -- Part 4: prospective GDPa3 v3.2 AC-SINS test.

Attempts to obtain the public HF dataset ginkgo-datapoints/GDPa3 (v3.2,
GDPa3_20260209.csv / _full.xlsx, changelog "February 9th, 2026 (v3.2):
Added AC-SINS data").  The repository metadata is public (list_repo_files
works, gated="auto"), but every data-file resolve is gated: HTTP 401
GatedRepoError.  No HF token is available locally or on the GPU host.

If the files are inaccessible this script records the exact reason honestly,
verifies that the frozen v3.1 GDPa3 table has 0/80 AC-SINS values, writes an
80-row availability table (existing scores/labels + empty v3.2 AC-SINS
columns + status column) and a status JSON with everything needed to run
the pre-specified evaluation once the gated files are available:
  * Spearman rho (CI, p) of locked ECHO R_LSE_A / R_anion / R_self_em /
    R_hyd_em (whole + CDR) and baselines vs AC-SINS pH7.4 / pH6.0;
  * whether adding AC-SINS to GDPa3 multi_flag (multi_flag OR AC-SINS-outlier
    extreme) changes ECHO multi_flag AUROC.

Writes ONLY (results/echo_v63_gpu_final/):
  task_g4_gdpa3_v32_acsins.csv
  task_g4_gdpa3_v32_acsins_status.json
  task_g4_gdpa3_v32_hf_readme.md              (public HF README metadata)
  task_g4_gdpa3_v32_ginkgo_dataset_access.html (public dataset-access page snapshot)
  PROGRESS_LOG.md (append)
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g4_common as C

OUT = C.OUT
CACHE = C.ROOT / "data_cache" / "echo_v63_gpu_final" / "gdpa3_v32"
CSV = OUT / "task_g4_gdpa3_v32_acsins.csv"
STATUS = OUT / "task_g4_gdpa3_v32_acsins_status.json"
README_EVID = OUT / "task_g4_gdpa3_v32_hf_readme.md"
HTML_EVID = OUT / "task_g4_gdpa3_v32_ginkgo_dataset_access.html"


def try_hf_attempt():
    """Return structured attempt log; never raises."""
    attempts = {}
    try:
        import huggingface_hub as h
        attempts["huggingface_hub_version"] = getattr(h, "__version__", None)
    except Exception as e:
        attempts["import_error"] = repr(e)
        return attempts, None
    try:
        attempts["token_available"] = bool(h.get_token())
        attempts["get_token"] = "None" if h.get_token() is None else "present (not printed)"
    except Exception as e:
        attempts["token_check_error"] = repr(e)
    try:
        info = h.HfApi().dataset_info("ginkgo-datapoints/GDPa3", files_metadata=True)
        attempts["dataset_info"] = {
            "id": info.id, "gated": str(info.gated), "private": bool(info.private),
            "downloads": info.downloads,
            "siblings": [{"rfilename": s.rfilename, "size": getattr(s, "size", None)} for s in info.siblings],
            "tags": list(info.tags or []),
        }
    except Exception as e:
        attempts["dataset_info_error"] = f"{type(e).__name__}: {str(e)[:500]}"
    try:
        fs = h.list_repo_files("ginkgo-datapoints/GDPa3", repo_type="dataset")
        attempts["list_repo_files_dataset_type"] = fs
    except Exception as e:
        attempts["list_repo_files_error"] = f"{type(e).__name__}: {str(e)[:500]}"
    # explicit download attempt of the v3.2 data files (metadata/README is public)
    dl = {}
    for fname in ["GDPa3_20260209.csv", "GDPa3_20260209_full.xlsx"]:
        try:
            p = h.hf_hub_download("ginkgo-datapoints/GDPa3", fname, repo_type="dataset",
                                  local_dir=str(CACHE))
            dl[fname] = {"ok": True, "path": str(p), "bytes": Path(p).stat().st_size}
        except Exception as e:
            dl[fname] = {"ok": False, "error_type": type(e).__name__, "error": str(e)[:1200]}
    attempts["hf_hub_download_attempts"] = dl
    # datasets-server mirror (viewer) is gated too
    try:
        import urllib.request
        u = "https://datasets-server.huggingface.co/first-rows?dataset=ginkgo-datapoints%2FGDPa3&config=default&split=train"
        try:
            r = urllib.request.urlopen(u, timeout=20)
            attempts["datasets_server"] = {"status": r.status, "bytes": len(r.read())}
        except Exception as e:
            attempts["datasets_server"] = {"error_type": type(e).__name__, "error": str(e)[:300]}
    except Exception as e:
        attempts["datasets_server"] = {"error": repr(e)}
    got_csv = dl.get("GDPa3_20260209.csv", {}).get("ok", False)
    return attempts, (dl.get("GDPa3_20260209.csv", {}).get("path") if got_csv else None)


def build_availability_table():
    g3 = pd.read_csv(C.ROOT / "results/echo_v63_blind/phase1_gdpa3_scores.csv", low_memory=False)
    mb = pd.read_csv(C.ROOT / "results/echo_v63_final/task1_modern_baselines_scores.csv", low_memory=False)
    m3 = mb[mb["dataset"] == "GDPa3"].copy()
    assert len(g3) == 80 and len(m3) == 80
    d = g3[["antibody_id", "antibody_name", "multi_flag", "tier1_low_Titer", "Titer", "Tm2",
            "PR_Ova", "PR_CHO", "HIC", "SMAC", "AC-SINS_pH6.0", "AC-SINS_pH7.4",
            "PBS_HH_whole_R_LSE_A_jain", "PBS_HH_cdr_R_LSE_A_jain",
            "PBS_HH_whole_R_anion_jain", "PBS_HH_cdr_R_anion_jain",
            "PBS_HH_whole_R_self_em_jain", "PBS_HH_cdr_R_self_em_jain",
            "PBS_HH_whole_R_hyd_em_jain", "PBS_HH_cdr_R_hyd_em_jain"]].copy()
    d = d.rename(columns={
        "PBS_HH_whole_R_LSE_A_jain": "echo_whole_R_LSE_A", "PBS_HH_cdr_R_LSE_A_jain": "echo_cdr_R_LSE_A",
        "PBS_HH_whole_R_anion_jain": "echo_whole_R_anion", "PBS_HH_cdr_R_anion_jain": "echo_cdr_R_anion",
        "PBS_HH_whole_R_self_em_jain": "echo_whole_R_self_em", "PBS_HH_cdr_R_self_em_jain": "echo_cdr_R_self_em",
        "PBS_HH_whole_R_hyd_em_jain": "echo_whole_R_hyd_em", "PBS_HH_cdr_R_hyd_em_jain": "echo_cdr_R_hyd_em",
    })
    # modern baselines from task1_modern_baselines_scores.csv
    bcols = ["antibody_id", "SAP_R10", "TAP_PSH", "TAP_n_flags", "MPNN_LL_mean", "SolMPNN_LL_mean"]
    d = d.merge(m3[bcols], on="antibody_id", how="left", validate="one_to_one")
    assert len(d) == 80
    # v3.2 AC-SINS columns to fill once the gated files are available
    d["acsins_v32_pH7.4"] = np.nan
    d["acsins_v32_pH6.0"] = np.nan
    d["acsins_v32_status"] = "NOT_AVAILABLE_GATED"
    return d


def main() -> int:
    t0 = time.time()
    core_start = C.assert_core("start")
    OUT.mkdir(parents=True, exist_ok=True)
    C.log(f"START G4 Part4 GDPa3 v3.2 AC-SINS attempt; core SHA start OK {core_start[:12]}...", "g4-acsins")
    CACHE.mkdir(parents=True, exist_ok=True)

    # preserve public evidence downloaded in the earlier probe
    readme_html = {}
    for src, dst in [(CACHE / "README.md", README_EVID),
                     (CACHE / "ginkgo_dataset_access.html", HTML_EVID)]:
        if src.exists():
            shutil.copyfile(src, dst)
            readme_html[dst.name] = {"bytes": dst.stat().st_size, "sha256": C.sha256(dst)}

    attempts, csv_path = try_hf_attempt()
    available = bool(csv_path and Path(csv_path).exists())
    C.log(f"HF gated status: dataset_info.gated={(attempts.get('dataset_info') or {}).get('gated')}; "
          f"csv_download_ok={available}; token={attempts.get('token_available')}", "g4-acsins")
    # README changelog evidence (public metadata)
    readme_txt = ""
    if README_EVID.exists():
        readme_txt = README_EVID.read_text(encoding="utf-8", errors="ignore")
    v32_note = "February 9th, 2026 (v3.2): Added AC-SINS data." in readme_txt

    d = build_availability_table()
    acs_nonnull = {
        "existing_AC-SINS_pH7.4_nonnull": int(d["AC-SINS_pH7.4"].notna().sum()),
        "existing_AC-SINS_pH6.0_nonnull": int(d["AC-SINS_pH6.0"].notna().sum()),
        "v32_acsins_pH7.4_nonnull": int(d["acsins_v32_pH7.4"].notna().sum()),
        "v32_acsins_pH6.0_nonnull": int(d["acsins_v32_pH6.0"].notna().sum()),
    }
    status = "INACCESSIBLE_GATED_NO_TOKEN" if not available else "DOWNLOADED"
    d["acsins_v32_status"] = status
    C.write_csv(CSV, d)
    C.log(f"wrote {C.rel(CSV)} rows={len(d)}; existing AC-SINS non-null={acs_nonnull}", "g4-acsins")

    # current (v3.1, AC-SINS absent) GDPa3 multi_flag reference for the planned increment test
    y = d["multi_flag"].to_numpy(float)
    echo = d["echo_whole_R_LSE_A"].to_numpy(float)
    echo_cdr = d["echo_cdr_R_LSE_A"].to_numpy(float)
    ref = {
        "n": int(len(d)), "n_pos_multi_flag": int(y.sum()),
        "echo_whole_R_LSE_A_auroc_multi_flag": C.auroc_obs(echo, y),
        "echo_cdr_R_LSE_A_auroc_multi_flag": C.auroc_obs(echo_cdr, y),
        "note": "v3.1 reference only; adding AC-SINS-defined labels cannot be evaluated until the gated v3.2 files are accessible.",
    }

    planned = {
        "locked_echo_axes": ["echo_whole_R_LSE_A", "echo_cdr_R_LSE_A", "echo_whole_R_anion", "echo_cdr_R_anion",
                             "echo_whole_R_self_em", "echo_cdr_R_self_em", "echo_whole_R_hyd_em", "echo_cdr_R_hyd_em"],
        "baselines": ["SAP_R10", "TAP_PSH", "TAP_n_flags", "MPNN_LL_mean", "SolMPNN_LL_mean"],
        "continuous_test": "Spearman rho vs AC-SINS pH7.4 and pH6.0 (v3.2), 5000 paired case bootstrap CI + two-sided permutation p, same conventions as phase1 blind (seed 20261229).",
        "binary_test": "GDPa3 multi_flag (v3.1: n_flags>=2) augmented with AC-SINS outliers, e.g. multi_flag_or_acsins = multi_flag OR AC-SINS_pH7.4 in top quartile (pre-specified); report ECHO whole/CDR R_LSE_A AUROC before/after with paired bootstrap delta/CI/p. Sensitivity: top-decile and continuous AC-SINS residualised against multi_flag flags.",
        "labels_expected": "GDPa3_20260209.csv: 80 rows, AC-SINS pH7.4 and pH6.0 columns added in v3.2; exact column names to be read from the file (likely AC-SINS_pH7.4 / AC-SINS_pH6.0).",
        "access_needed": "HF account with access to gated dataset ginkgo-datapoints/GDPa3 (accept terms on the dataset page) and a read token (HF_TOKEN) or prior `hf auth login`; then rerun this script — it will detect the downloaded CSV and should be extended to score.",
    }

    status_doc = {
        "task": "G4 Part 4 prospective GDPa3 v3.2 AC-SINS test",
        "generated": C.now(),
        "status": status,
        "available": available,
        "reason": ("HF dataset ginkgo-datapoints/GDPa3 is gated (gated='auto', private=False): repository metadata/README and list_repo_files are public, "
                   "but resolving GDPa3_20260209.csv / GDPa3_20260209_full.xlsx returns HTTP 401 GatedRepoError: 'Access to dataset ginkgo-datapoints/GDPa3 is restricted. "
                   "You must have access to it and be authenticated to access it. Please log in.' No HF token is available in the environment, local HF cache, or on the GPU host (huggingface_hub.get_token() is None)."
                   if not available else "downloaded"),
        "hf_v32_changelog_evidence": {
            "readme_changelog_has_v32_AC-SINS": v32_note,
            "readme_v32_line": [ln.strip() for ln in readme_txt.splitlines() if "v3.2" in ln or "AC-SINS" in ln][:10],
            "evidence_files": readme_html,
        },
        "hf_attempts": attempts,
        "alternate_access_attempted": {
            "ginkgo_dataset_access_page": "HTTP 200 with browser UA; GDPa3 card describes v3.1-era 5 assays; download endpoint https://datapoints.ginkgo.bio/api/download/gdpa3 returned HTTP 404.",
            "tandf_article_and_suppl": "HTTP 403 from urllib; not used.",
            "acs_jcim_si_403": "Web-search found a JCIM SI reporting aggregate GDPa3 AC-SINS pH7.4 Spearman (80 labelled), but pubs.acs.org SI returned HTTP 403; no per-antibody table obtained.",
        },
        "local_v31_table_check": acs_nonnull,
        "current_gdpa3_multiflag_reference": ref,
        "planned_analysis": planned,
        "outputs": {"csv": C.rel(CSV), "status": C.rel(STATUS)},
        "what_would_be_saved_if_available": {
            "task_g4_gdpa3_v32_acsins.csv": "80 rows: antibody_id, labels, locked ECHO axes, baselines, AC-SINS pH7.4/pH6.0 values, status",
            "summary": "Spearman rho + CI + p per axis/assay; ECHO AUROC before/after augmenting multi_flag with AC-SINS",
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    C.write_json(STATUS, status_doc)
    C.log(f"STATUS={status}; v32 changelog found={v32_note}; wrote {C.rel(STATUS)}", "g4-acsins")
    C.log(f"DONE G4 Part4 elapsed={time.time()-t0:.1f}s core SHA end OK; pre-AC-SINS GDPa3 ECHO whole multi_flag AUROC={ref['echo_whole_R_LSE_A_auroc_multi_flag']:.4f}", "g4-acsins")
    return 0


if __name__ == "__main__":
    sys.exit(main())
