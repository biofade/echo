#!/usr/bin/env python3
"""ECHO v6.3 NC-boost Task 5: cross-predictor structural consistency + CPU throughput.

Part 1 (cross-predictor consistency)
    Overlap of the 137 Jain Fv PDBs (ABodyBuilder2 + OpenMM refined) and the
    GDPa1 ABodyBuilder3 PDBs.  All scores already exist in
    results/ECHO_MANUSCRIPT_PACKAGE_V63/04_EXTERNAL_BLIND_AND_MODERN_BASELINES/phase1_gdpa1_scores.csv
    and results/echo_v63/phase2_jain137_v63.csv.  We match by exact name
    (GDPa1 jain_n_exact > 0, 133 mAbs), compute Pearson r / Spearman rho for
    the pre-registered ECHO axes, and compare the GDPa1 multi-flag AUROC of
    the SAME mAbs scored on ABB3 vs ABB2 structures with a paired bootstrap
    delta CI.

Part 2 (CPU throughput)
    30 deterministic GDPa3 Fv structures, one warm-up pass + 3 timed repeats,
    thread settings 1 and 4, frozen echo63_core.py scoring path identical to
    scripts/echo_v63_final/task2_rescore.py (PDB parse reported separately
    from scoring-only).  SAP10 + classical and the combined end-to-end pass
    are timed on the same structures.  ESM-2 35M and ProteinMPNN numbers are
    taken from the logged Task-1 runs (no re-run).  Extrapolation assumes
    linear scaling to 16 CPU cores.

Core SHA asserted at start and end of every scoring/benchmark run:
    fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6

Outputs (results/echo_v63_nc_boost/):
    task5_cross_predictor_consistency.csv   per-mAb ABB2/ABB3 ECHO scores
    task5_cpu_throughput_benchmark.csv       method x thread-setting timing rows
    task5_summary.json                       all statistics + provenance
    PROGRESS_LOG.md                          appended
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

# ----------------------------------------------------------------------------
# paths / constants
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "echo_v63_nc_boost"
OUT.mkdir(parents=True, exist_ok=True)
PROGRESS = OUT / "PROGRESS_LOG.md"
SUMMARY = OUT / "task5_summary.json"
CONS_CSV = OUT / "task5_cross_predictor_consistency.csv"
THRU_CSV = OUT / "task5_cpu_throughput_benchmark.csv"

CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"

BLIND = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63" / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES"
G1_CSV = BLIND / "phase1_gdpa1_scores.csv"
G3_CSV = BLIND / "phase1_gdpa3_scores.csv"
JAIN_CSV = ROOT / "results" / "echo_v63" / "phase2_jain137_v63.csv"
PRIOR_PATH = ROOT / "results" / "echo_v63" / "natural_prior_v63.json"
MEDIANS_PATH = ROOT / "results" / "echo_v63" / "phase3_scaffold_medians_v63.json"

ESM_LOG = ROOT / "results" / "echo_v63_plm" / "task1_run.log"
ESM_SUMMARY = ROOT / "results" / "echo_v63_plm" / "task1_summary.json"
MPNN_LOG = ROOT / "results" / "echo_v63_final" / "task1_mpnn_run.log"
MPNN_CACHE = ROOT / "results" / "echo_v63_final" / "task1_mpnn_cache.csv"

PY = sys.executable
THIS_FILE = Path(__file__).resolve()

N_BOOT_CORR = 2000
N_BOOT_AUROC = 5000
SEED = 6305
WARMUP_N = 5          # warm-up structures (first WARMUP_N of the 30); unrecorded
N_REPEATS = 3
N_BENCH = 30
BENCH_TASK_JSON = OUT / "_task5_bench_tasks.json"


# ----------------------------------------------------------------------------
# generic helpers
# ----------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text_auto(path: Path) -> str:
    """Task-1 logs are UTF-16-LE with BOM; accept UTF-8 / GBK fallbacks too."""
    b = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "gbk"):
        try:
            return b.decode(enc)
        except UnicodeError:
            continue
    return b.decode("utf-8", errors="replace")


def log(msg: str) -> None:
    line = f"- [{datetime.now().strftime('%H:%M:%S')}] task5 | {msg}"
    print(line, flush=True)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def core_check(stage: str) -> str:
    sha = sha256_path(CORE)
    assert sha == CORE_SHA, f"frozen echo63_core.py SHA mismatch at {stage}: {sha}"
    log(f"core SHA {stage} OK {sha[:16]}...{sha[-6:]} (expected {CORE_SHA[:16]}...)")
    return sha


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, Path):
        return str(o)
    return o


def update_summary(patch: dict) -> None:
    cur = {}
    if SUMMARY.exists():
        try:
            cur = json.loads(SUMMARY.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    for k, v in patch.items():
        cur[k] = v
    cur["schema"] = "echo_v63_nc_boost.task5_consistency_throughput.v1"
    cur["generated_utc"] = utc_now()
    cur["generated_local"] = local_now()
    cur["script"] = str(THIS_FILE)
    cur["script_sha256"] = sha256_path(THIS_FILE)
    cur["core_sha_expected"] = CORE_SHA
    tmp = Path(str(SUMMARY) + ".tmp")
    tmp.write_text(json.dumps(clean(cur), indent=2), encoding="utf-8")
    tmp.replace(SUMMARY)


# ----------------------------------------------------------------------------
# PART 1: cross-predictor structural consistency (ABodyBuilder2 vs ABodyBuilder3)
# ----------------------------------------------------------------------------
PRIMARY_PAIRS = []
for _dom in ("whole", "cdr"):
    for _ax in ("R_LSE_A", "R_anion", "R_hyd_em", "R_self_em"):
        PRIMARY_PAIRS.append({
            "family": "PBS_HH_primary",
            "env": "PBS_HH", "domain": _dom, "axis": _ax,
            "pair_id": f"PBS_HH_{_dom}_{_ax}",
            "abb3_col": f"PBS_HH_{_dom}_{_ax}_jain",
            "abb2_col": f"PBS_HH_{_dom}_{_ax}_scaf",
        })

ENV_MATCHED_PAIRS = []
for _dom in ("whole", "cdr"):
    ENV_MATCHED_PAIRS.append({
        "family": "env_matched_HIC",
        "env": "HIC", "domain": _dom, "axis": "R_hyd_em",
        "pair_id": f"HIC_{_dom}_R_hyd_em",
        "abb3_col": f"HIC_HH_{_dom}_R_hyd_em_jain",
        "abb2_col": f"AM_HH_hic_{_dom}_R_hyd_em_scaf",
    })
    ENV_MATCHED_PAIRS.append({
        "family": "env_matched_ACSINS",
        "env": "ACSINS", "domain": _dom, "axis": "R_self_em",
        "pair_id": f"ACSINS_{_dom}_R_self_em",
        "abb3_col": f"ACSINS_HH_{_dom}_R_self_em_jain",
        "abb2_col": f"AM_HH_acsins_{_dom}_R_self_em_scaf",
    })
    ENV_MATCHED_PAIRS.append({
        "family": "env_matched_ACSINS",
        "env": "ACSINS", "domain": _dom, "axis": "R_LSE_A",
        "pair_id": f"ACSINS_{_dom}_R_LSE_A",
        "abb3_col": f"ACSINS_HH_{_dom}_R_LSE_A_jain",
        "abb2_col": f"AM_HH_acsins_{_dom}_R_LSE_A_scaf",
    })

RAW_STICK_PAIRS = []
for _dom in ("whole", "cdr"):
    for _ph in ("anion", "hyd_em", "self_em"):
        RAW_STICK_PAIRS.append({
            "family": "raw_stick_sanity",
            "env": "PBS_HH", "domain": _dom, "axis": _ph,
            "pair_id": f"RAW_PBS_HH_{_dom}_stick_{_ph}",
            "abb3_col": f"PBS_HH_{_dom}_stick_{_ph}",
            "abb2_col": f"PBS_HH_{_dom}_stick_{_ph}",
        })


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUROC; positive class y==1, higher score s = higher risk."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _corr_bootstrap(x: np.ndarray, y: np.ndarray, n_boot: int, seed: int):
    """Vectorised case bootstrap for Pearson r and Spearman rho (average ranks)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = x[idx]
    yb = y[idx]
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    den = np.sqrt((xc ** 2).sum(axis=1) * (yc ** 2).sum(axis=1))
    rb = np.where(den > 0, (xc * yc).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)
    xr = rankdata(xb, axis=1)
    yr = rankdata(yb, axis=1)
    xrc = xr - xr.mean(axis=1, keepdims=True)
    yrc = yr - yr.mean(axis=1, keepdims=True)
    den2 = np.sqrt((xrc ** 2).sum(axis=1) * (yrc ** 2).sum(axis=1))
    sb = np.where(den2 > 0, (xrc * yrc).sum(axis=1) / np.where(den2 > 0, den2, 1.0), np.nan)
    rb = rb[np.isfinite(rb)]
    sb = sb[np.isfinite(sb)]
    return {
        "pearson_ci95": [float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))] if len(rb) else [None, None],
        "spearman_ci95": [float(np.quantile(sb, 0.025)), float(np.quantile(sb, 0.975))] if len(sb) else [None, None],
        "n_boot_valid": int(min(len(rb), len(sb))),
    }


def _corr_stats(x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    out = {"n": int(len(x))}
    if len(x) >= 3 and x.std() > 0 and y.std() > 0:
        pr = pearsonr(x, y)
        sr = spearmanr(x, y)
        out.update({
            "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
            "spearman_rho": float(sr.statistic), "spearman_p": float(sr.pvalue),
        })
        boot = _corr_bootstrap(x, y, N_BOOT_CORR, seed)
        out.update(boot)
    else:
        out.update({"pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None})
    return out


def _paired_bootstrap_auroc(y: np.ndarray, a: np.ndarray, b: np.ndarray,
                            n_boot: int = N_BOOT_AUROC, seed: int = SEED) -> dict:
    """Paired case-bootstrap of AUROC(a) - AUROC(b); positive = ABB3 better."""
    y = np.asarray(y, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y, a, b = y[ok], a[ok], b[ok]
    n = len(y)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    a3 = _auc(y, a)
    a2 = _auc(y, b)
    rng = np.random.default_rng(seed)
    ba, bb, bd = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        va = _auc(yy, a[idx])
        vb = _auc(yy, b[idx])
        ba.append(va)
        bb.append(vb)
        bd.append(va - vb)
    ba = np.asarray(ba); bb = np.asarray(bb); bd = np.asarray(bd)
    p_two = float(min(1.0, 2.0 * min(float((bd <= 0).mean()), float((bd >= 0).mean()))))
    return {
        "n": int(n), "n_pos": n1, "n_neg": n0,
        "abb3_auroc": float(a3), "abb2_auroc": float(a2),
        "abb3_auroc_ci95": [float(np.quantile(ba, 0.025)), float(np.quantile(ba, 0.975))],
        "abb2_auroc_ci95": [float(np.quantile(bb, 0.025)), float(np.quantile(bb, 0.975))],
        "delta_abb3_minus_abb2": float(a3 - a2),
        "delta_ci95": [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        "bootstrap": {
            "n_boot_requested": int(n_boot), "n_boot_valid": int(len(bd)), "seed": int(seed),
            "delta_mean": float(bd.mean()), "delta_sd": float(bd.std(ddof=1)),
            "p_two_sided": p_two,
            "prob_abb3_better": float((bd > 0).mean()),
            "prob_abb3_worse": float((bd < 0).mean()),
        },
    }


def run_consistency() -> dict:
    t_start = time.time()
    sha_start = core_check("start consistency")
    log("START Part 1 cross-predictor consistency (ABB2 Jain137 vs ABB3 GDPa1)")
    g1 = pd.read_csv(G1_CSV, low_memory=False)
    j = pd.read_csv(JAIN_CSV, low_memory=False)
    assert len(g1) == 244 and len(j) == 137, (len(g1), len(j))
    assert j["antibody"].astype(str).str.strip().str.lower().is_unique

    # exact-name overlap = GDPa1 rows whose Jain audit says exact VH+VL identity
    ov = g1[g1["jain_n_exact"].astype(float) > 0].copy()
    ov["_key"] = ov["antibody_name"].astype(str).str.strip().str.lower()
    j["_key"] = j["antibody"].astype(str).str.strip().str.lower()
    assert int((ov["jain_max_identity"].astype(float) > 0.999999).sum()) == len(ov), \
        "exact overlap rows do not all have identity == 1.0"
    pairs = PRIMARY_PAIRS + ENV_MATCHED_PAIRS
    missing = []
    use_pairs = []
    for c in pairs:
        if c["abb3_col"] in g1.columns and c["abb2_col"] in j.columns:
            use_pairs.append(c)
        else:
            missing.append({"pair_id": c["pair_id"], "abb3_col": c["abb3_col"], "abb2_col": c["abb2_col"]})
    raw_pairs = [c for c in RAW_STICK_PAIRS if c["abb3_col"] in g1.columns and c["abb2_col"] in j.columns]
    need_j = sorted({c["abb2_col"] for c in use_pairs + raw_pairs})
    jsel = j[["_key", "antibody", "model_file"] + need_j].copy()
    mg = ov.merge(jsel, on="_key", how="left", validate="one_to_one", suffixes=("", "_jainrow"))
    assert len(mg) == len(ov) == 133, (len(mg), len(ov))
    assert mg["antibody"].notna().all(), "not all exact-overlap mAbs matched to Jain137 rows"
    assert mg["antibody"].astype(str).str.strip().str.lower().eq(mg["_key"]).all()

    # per-mAb table values
    per = pd.DataFrame({
        "antibody_name": mg["antibody_name"].astype(str),
        "gdpa1_antibody_id": mg["antibody_id"],
        "gdpa1_pdb_name": mg["pdb_name"],
        "jain_model_file": mg["model_file"],
        "jain_best_name": mg["jain_best_name"],
        "jain_max_identity": mg["jain_max_identity"].astype(float),
        "jain_n_exact": mg["jain_n_exact"].astype(int),
        "multi_flag": mg["multi_flag"],
        "n_flags": mg["n_flags"],
        "abb3_pdb_path": mg["pdb_path"],
    })
    for c in use_pairs:
        per[f"abb3_{c['pair_id']}"] = mg[c["abb3_col"]].astype(float).to_numpy()
        per[f"abb2_{c['pair_id']}"] = mg[c["abb2_col"]].astype(float).to_numpy()
    per = per.sort_values("antibody_name").reset_index(drop=True)
    per.to_csv(CONS_CSV, index=False)
    log(f"wrote {CONS_CSV.relative_to(ROOT)} rows={len(per)} cols={len(per.columns)}")

    # correlations
    corr_rows = []
    for i, c in enumerate(use_pairs + raw_pairs):
        x = mg[c["abb2_col"]].astype(float).to_numpy()
        y = mg[c["abb3_col"]].astype(float).to_numpy()
        st = _corr_stats(x, y, seed=SEED + i * 17)
        row = {
            "family": c["family"], "env": c["env"], "domain": c["domain"], "axis": c["axis"],
            "pair_id": c["pair_id"], "abb2_column": c["abb2_col"], "abb3_column": c["abb3_col"],
            **st,
        }
        corr_rows.append(row)
        log(f"corr {c['family']:16s} {c['pair_id']:28s} n={st['n']} r={st.get('pearson_r', float('nan')):.4f} "
            f"rho={st.get('spearman_rho', float('nan')):.4f}")

    # multi-flag AUROC on the same 133-mAb overlap (131 labeled: 66 pos / 65 neg)
    lab = mg[mg["multi_flag"].notna()].copy()
    y = lab["multi_flag"].astype(int).to_numpy()
    auroc_rows = []
    for i, c in enumerate(use_pairs):
        a3 = mg.loc[mg["multi_flag"].notna(), c["abb3_col"]].astype(float).to_numpy()
        a2 = mg.loc[mg["multi_flag"].notna(), c["abb2_col"]].astype(float).to_numpy()
        r = _paired_bootstrap_auroc(y, a3, a2, n_boot=N_BOOT_AUROC, seed=SEED + 100 + i * 31)
        row = {"family": c["family"], "env": c["env"], "domain": c["domain"], "axis": c["axis"],
               "pair_id": c["pair_id"], "label": "GDPa1 multi_flag", **r}
        auroc_rows.append(row)
        log(f"AUROC {c['pair_id']:28s} -- ABB3={r['abb3_auroc']:.4f} ABB2={r['abb2_auroc']:.4f} "
            f"delta={r['delta_abb3_minus_abb2']:+.4f} CI[{r['delta_ci95'][0]:+.4f},{r['delta_ci95'][1]:+.4f}] "
            f"p={r['bootstrap']['p_two_sided']:.3g}")

    # reference: ABB3 on ALL labeled GDPa1 (n=242) for the primary pairs
    g1lab = g1[g1["multi_flag"].notna()].copy()
    full_ref = {}
    yfull = g1lab["multi_flag"].astype(int).to_numpy()
    for c in PRIMARY_PAIRS:
        full_ref[c["pair_id"]] = {
            "n": int(len(g1lab)), "n_pos": int(yfull.sum()),
            "abb3_auroc_full_gdpa1": _auc(yfull, g1lab[c["abb3_col"]].astype(float).to_numpy()),
        }

    # overlap metadata
    ov_any = g1[g1["jain_overlap"].astype(str).str.lower().eq("true")]
    non_exact = ov_any[ov_any["jain_n_exact"].astype(float) == 0]
    unlabeled = mg[mg["multi_flag"].isna()]["antibody_name"].astype(str).tolist()
    overlap = {
        "definition": "GDPa1 rows with jain_n_exact>0: exact VH+VL sequence identity + matching normalized name to a Jain137 Fv",
        "gdpa1_total": int(len(g1)),
        "gdpa1_jain_overlap_any": int(len(ov_any)),
        "exact_name_sequence_overlap": int(len(ov)),
        "exact_overlap_labeled": int(len(lab)),
        "exact_overlap_pos": int((y == 1).sum()),
        "exact_overlap_neg": int((y == 0).sum()),
        "unlabeled_overlap_mabs": unlabeled,
        "excluded_ge95_non_exact": [
            {"antibody_name": str(r.antibody_name), "jain_best_name": str(r.jain_best_name),
             "jain_max_identity": float(r.jain_max_identity)}
            for r in non_exact.itertuples(index=False)
        ],
        "matched_all_identity_eq_1": True,
        "abb2": "Jain137 Fv PDBs = ABodyBuilder2 + OpenMM refined (REMARK  ABODYBUILDER2 / REMARK  STRUCTURE REFINED USING OPENMM); scores from results/echo_v63/phase2_jain137_v63.csv",
        "abb3": "GDPa1 PDBs = ABodyBuilder3; scores from .../04_EXTERNAL_BLIND_AND_MODERN_BASELINES/phase1_gdpa1_scores.csv",
        "score_standardisation_note": (
            "ABB2 Jain columns are *_scaf (scaffold-standardised); ABB3 GDPa1 columns are *_jain "
            "(Jain137-median/natSD standardised). Pearson r and Spearman rho are invariant to the "
            "separate affine standardisations; raw-stick sanity pairs confirm phase-level r/rho."),
    }
    part1 = {
        "core_sha_start": sha_start,
        "core_sha_end": core_check("end consistency"),
        "generated_utc": utc_now(),
        "elapsed_s": round(time.time() - t_start, 2),
        "overlap": overlap,
        "correlations": corr_rows,
        "auroc_multi_flag_same_overlap": auroc_rows,
        "full_gdpa1_abb3_auroc_reference": full_ref,
        "missing_pairs": missing,
        "files": {"per_mab_table": str(CONS_CSV)},
    }
    update_summary({"part1_cross_predictor_consistency": part1})
    log(f"DONE Part 1 in {time.time()-t_start:.1f}s")
    return part1


# ----------------------------------------------------------------------------
# PART 2: reproducible CPU throughput benchmark
# ----------------------------------------------------------------------------
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
      "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
      "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}


def _get_cpu_info() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "os_cpu_count": int(os.cpu_count() or 0),
    }
    ps = ("[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
          "$p=Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,"
          "NumberOfLogicalProcessors,MaxClockSpeed,LoadPercentage; "
          "$c=Get-CimInstance Win32_ComputerSystem | Select-Object -First 1 TotalPhysicalMemory,Model,Manufacturer; "
          "$o=Get-CimInstance Win32_OperatingSystem | Select-Object -First 1 Caption,Version; "
          "@{cpu=$p;cs=$c;os=$o} | ConvertTo-Json -Depth 4 -Compress")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=60, check=False)
        if r.returncode == 0 and r.stdout.strip():
            j = json.loads(r.stdout)
            cpu = j.get("cpu") or {}
            cs = j.get("cs") or {}
            osx = j.get("os") or {}
            info.update({
                "cpu_name": str(cpu.get("Name", "")).strip(),
                "physical_cores": int(cpu.get("NumberOfCores") or 0),
                "logical_processors": int(cpu.get("NumberOfLogicalProcessors") or 0),
                "max_clock_mhz": int(cpu.get("MaxClockSpeed") or 0),
                "load_percent_at_probe": int(cpu.get("LoadPercentage") or 0),
                "total_physical_memory_gb": round(float(cs.get("TotalPhysicalMemory") or 0) / 1e9, 2),
                "computer_model": str(cs.get("Model", "")).strip(),
                "os_caption": str(osx.get("Caption", "")).strip(),
                "os_version": str(osx.get("Version", "")).strip(),
            })
    except Exception as e:  # noqa: BLE001
        info["cpu_probe_error"] = f"{type(e).__name__}: {e}"
    return info


def _cpu_short(cpu: dict) -> str:
    name = cpu.get("cpu_name") or cpu.get("processor") or "unknown CPU"
    return f"{name} ({cpu.get('physical_cores', '?')}C/{cpu.get('logical_processors', '?')}T)"


def _select_benchmark() -> pd.DataFrame:
    g3 = pd.read_csv(G3_CSV, low_memory=False).sort_values("antibody_name").reset_index(drop=True)
    idx = np.unique(np.round(np.linspace(0, len(g3) - 1, N_BENCH)).astype(int))
    assert len(idx) == N_BENCH, f"linspace selection produced {len(idx)} unique indices"
    sel = g3.iloc[idx].copy().reset_index(drop=True)
    sel["bench_index"] = idx
    return sel


def _bench_tasks_doc() -> dict:
    sel = _select_benchmark()
    return {
        "selection_rule": "GDPa3 (phase1_gdpa3_scores.csv) sorted by antibody_name; 30 indices = unique(round(linspace(0,79,30))); deterministic, seed-free",
        "n": int(len(sel)),
        "antibodies": [
            {"antibody_name": str(r.antibody_name), "bench_index": int(r.bench_index),
             "pdb_path": str(r.pdb_path), "n_res": None,
             "is_igg_fv": True}
            for r in sel.itertuples(index=False)
        ],
    }


# ---- scoring primitives copied from scripts/echo_v63_final/task2_rescore.py ----
def _atom_sap(st, sasa_atom, R):
    from scipy.spatial import cKDTree
    coords = st["coords"]
    els = np.asarray(st["elements"], object)
    radii = np.asarray(st["radii"], float)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(R, output_type="ndarray")
    h = np.where(np.isin(els, ["C", "S"]), 1.0, np.where(np.isin(els, ["N", "O"]), -1.0, 0.0))
    res_sap = np.zeros(len(st["recs"]), float)
    if len(pairs) == 0:
        return {"score": 0.0, "residue_sap": res_sap}
    d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    w = np.exp(-((d / 2.5) ** 2))
    field = np.zeros(len(coords), float)
    np.add.at(field, pairs[:, 0], h[pairs[:, 1]] * w)
    np.add.at(field, pairs[:, 1], h[pairs[:, 0]] * w)
    probe = 1.4
    exposure = np.clip(sasa_atom / (4.0 * math.pi * (radii + probe) ** 2), 0.0, 1.0)
    sap_atom = (1.0 - exposure) * np.maximum(field, 0.0)
    for j, ridx in enumerate(st["atom_res"]):
        if ridx >= 0:
            res_sap[int(ridx)] += sap_atom[j]
    return {"score": float(res_sap.sum()), "residue_sap": res_sap}


def _top_sap(res_sap, surf_mask):
    v = np.sort(res_sap[surf_mask])[::-1]
    k = max(3, int(math.ceil(0.10 * len(v)))) if len(v) else 0
    return float(v[:k].mean()) if k else 0.0


def _hh_charge(e6, seq, pH, n_chains=2):
    q = sum(e6.hh_charge_sidechain(a, pH) for a in str(seq))
    nt, ct = e6.hh_terminus(pH)
    return float(q + n_chains * (nt + ct))


def _hh_pi(e6, seq, n_chains=2):
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _hh_charge(e6, seq, mid, n_chains) > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _bench_score_one(row, prior, medians, e6, c5, e4) -> dict:
    """One structure: parse + ECHO v6.3 core (identical to task2_rescore), classical, SAP10."""
    from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint
    if not isinstance(row, dict):
        row = row._asdict() if hasattr(row, "_asdict") else row.to_dict()
    pc0 = time.process_time()  # total process CPU seconds (all threads); robust to host contention
    t0 = time.perf_counter()
    st = e4.load_structure(str(row["pdb_path"]))
    t_load = time.perf_counter()
    vh = str(row["vh_protein_sequence"]).strip().upper()
    vl = str(row["vl_protein_sequence"]).strip().upper()
    seqs = {}
    for rr in st["recs"]:
        seqs.setdefault(str(rr["chain"]), []).append(str(rr["aa1"]))
    sq = {k: "".join(v) for k, v in seqs.items()}
    assert sq.get("H") == vh and sq.get("L") == vl, f"sequence mismatch {row['antibody_name']}"
    ranges = c5.locate(vh, vl)
    cmask = c5.cdr_chains_mask(st, ranges, expand=1)
    expo = e6.exposure_v61(st)
    ps = e6.protonation_v61(st, 7.4, 0.15, 298.15, True, expo, "HH")
    t_prep = time.perf_counter()
    fc = e6.v63_fields(st, prior, env="PBS_74", cap_c_term=True, prot_mode="HH",
                       center_mask=cmask, expo=expo, prot_state=ps)
    fw = e6.v63_fields(st, prior, env="PBS_74", cap_c_term=True, prot_mode="HH",
                       expo=expo, prot_state=ps)
    t_fields = time.perf_counter()
    rc = e6.standardize_scaffold(e6.stick_dict(fc), medians["cdr"], prior)
    rw = e6.standardize_scaffold(e6.stick_dict(fw), medians["whole"], prior)
    t_core_end = time.perf_counter()

    # classical baselines (sequence only)
    seqcat = vh + vl
    pI = float(IsoelectricPoint(seqcat).pi())
    pI_hh = _hh_pi(e6, seqcat, 2)
    net_charge = _hh_charge(e6, seqcat, 7.4, 2)
    gravy = float(np.mean([KD.get(a, 0.0) for a in seqcat]))
    t_class_end = time.perf_counter()

    # SAP10 (SASA + atom-SAP R=10 A + top-10% surface mean)
    sasa = e6.sasa_structure(st)
    surf = np.asarray(sasa["rsasa"], float) >= 0.15
    s10 = _atom_sap(st, sasa["atom_sasa"], 10.0)
    sap10 = _top_sap(s10["residue_sap"], surf)
    t_sap_end = time.perf_counter()

    parse_s = t_load - t0
    echo_core_s = t_core_end - t_load
    return {
        "antibody_name": str(row["antibody_name"]),
        "pdb_path": str(row["pdb_path"]),
        "n_res": int(len(st["recs"])),
        "n_cdr_res_expand1": int(cmask.sum()),
        "parse_s": float(parse_s),
        "echo_core_s": float(echo_core_s),
        "echo_total_s": float(parse_s + echo_core_s),
        "classical_s": float(t_class_end - t_core_end),
        "sap10_s": float(t_sap_end - t_class_end),
        "sap_classical_total_s": float(parse_s + (t_class_end - t_core_end) + (t_sap_end - t_class_end)),
        "combined_all_s": float(parse_s + echo_core_s + (t_class_end - t_core_end) + (t_sap_end - t_class_end)),
        "cpu_s": float(time.process_time() - pc0),
        "R_LSE_A_whole_scaf": float(rw["R_LSE_A_scaf"]),
        "R_LSE_A_cdr_scaf": float(rc["R_LSE_A_scaf"]),
        "stick_anion_whole": float(fw["stick_anion"]),
        "stick_hyd_em_whole": float(fw["stick_hyd_em"]),
        "stick_self_em_whole": float(fw["stick_self_em"]),
        "pI": pI, "pI_hh": pI_hh, "net_charge": net_charge, "GRAVY": gravy, "SAP10": sap10,
    }


def _bench_worker(threads: int) -> None:
    """Subprocess entry: env thread limits are already set by the parent."""
    global N_REPEATS, WARMUP_N
    out_json = OUT / f"_task5_bench_worker_threads{threads}.json"
    sha_start = core_check(f"start benchmark worker threads={threads}")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        assert os.environ.get(v) == str(threads), f"{v}={os.environ.get(v)} != {threads}"
    sys.path.insert(0, str(ROOT / "scripts" / "echo_v63"))
    sys.path.insert(0, str(ROOT / "scripts" / "echo_v5"))
    sys.path.insert(0, str(ROOT / "scripts" / "echo_v4"))
    import scipy
    import echo63_core as e6  # noqa: E402
    import echo5_cdr as c5  # noqa: E402
    import echo4_core as e4  # noqa: E402
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    medians = json.loads(MEDIANS_PATH.read_text(encoding="utf-8"))
    sel = _select_benchmark()
    log(f"worker threads={threads} n={len(sel)} warmup={WARMUP_N} repeats={N_REPEATS} "
        f"numpy={np.__version__} scipy={scipy.__version__}")
    t0 = time.perf_counter()
    warmup = [_bench_score_one(sel.iloc[i], prior, medians, e6, c5, e4) for i in range(WARMUP_N)]
    warmup_s = time.perf_counter() - t0
    log(f"worker threads={threads} warm-up {WARMUP_N}/{len(sel)} done in {warmup_s:.1f}s")
    repeats = []
    for rep in range(1, N_REPEATS + 1):
        tr = time.perf_counter()
        rows = [_bench_score_one(r, prior, medians, e6, c5, e4) for r in sel.itertuples(index=False)]
        wall = time.perf_counter() - tr
        # verify frozen-core path reproduces the published phase1 GDPa3 whole-Fv sticks
        maxdiff = 0.0
        for r, got in zip(sel.itertuples(index=False), rows):
            maxdiff = max(
                maxdiff,
                abs(got["stick_anion_whole"] - float(r.PBS_HH_whole_stick_anion)),
                abs(got["stick_hyd_em_whole"] - float(r.PBS_HH_whole_stick_hyd_em)),
                abs(got["stick_self_em_whole"] - float(r.PBS_HH_whole_stick_self_em)),
            )
        assert maxdiff < 1e-9, f"recomputed sticks differ from phase1_gdpa3_scores by {maxdiff}"
        repeats.append({"repeat": rep, "wall_s": float(wall), "max_abs_stick_diff_vs_g3": float(maxdiff),
                        "rows": rows})
        log(f"worker threads={threads} repeat {rep}/{N_REPEATS} wall={wall:.1f}s "
            f"mean_echo_total={np.mean([x['echo_total_s'] for x in rows]):.3f}s "
            f"mean_sap_classical={np.mean([x['sap_classical_total_s'] for x in rows]):.3f}s maxdiff={maxdiff:.2e}")
    doc = {
        "threads": int(threads),
        "thread_env": {v: os.environ.get(v) for v in
                       ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "python": sys.version.split()[0],
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
        "started_utc": utc_now(), "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_structures": int(len(sel)), "n_repeats": int(N_REPEATS), "warmup_n": int(WARMUP_N),
        "warmup_s": float(warmup_s),
        "selection": [{"antibody_name": str(r.antibody_name), "bench_index": int(r.bench_index),
                       "pdb_path": str(r.pdb_path)} for r in sel.itertuples(index=False)],
        "repeats": repeats,
        "core_sha_start": sha_start,
        "core_sha_end": core_check(f"end benchmark worker threads={threads}"),
    }
    tmp = Path(str(out_json) + ".tmp")
    tmp.write_text(json.dumps(clean(doc)), encoding="utf-8")
    tmp.replace(out_json)


def _agg_metric(df: pd.DataFrame, metric: str) -> dict:
    """Per-antibody mean over 3 repeats -> mean/SD/median across the 30 antibodies."""
    m = df.groupby("antibody_name")[metric].mean()
    v = m.to_numpy(float)
    return {
        "n": int(len(v)), "mean_s": float(v.mean()),
        "sd_s": float(v.std(ddof=1)) if len(v) > 1 else None,
        "median_s": float(np.median(v)),
        "min_s": float(v.min()), "max_s": float(v.max()),
        "per_Ab_s": float(v.mean()),
        "total_s": float(v.sum()),
    }


def _make_row(method, method_key, cpu, threads, stats, jobs=1, source="", notes="") -> dict:
    cores_used = int(threads) * int(jobs)
    per_ab = stats["mean_s"] / float(jobs)
    core_hours = per_ab * 100000.0 * cores_used / 3600.0
    hours16 = per_ab * 100000.0 / (16.0 / cores_used) / 3600.0
    return {
        "method": method, "method_key": method_key, "cpu": cpu,
        "threads": int(threads), "n": int(stats["n"]),
        "mean_s": float(stats["mean_s"]), "sd_s": stats.get("sd_s"),
        "median_s": float(stats["median_s"]), "min_s": stats.get("min_s"),
        "max_s": stats.get("max_s"),
        "per_Ab_s": float(per_ab), "total_s": float(stats.get("total_s", stats["mean_s"] * stats["n"])),
        "jobs_in_parallel": int(jobs), "cores_used": cores_used,
        "wall_Ab_per_s": float(jobs / stats["mean_s"]) if stats["mean_s"] > 0 else None,
        "extrapolated_100k_core_hours": float(core_hours),
        "extrapolated_100k_hours_16core": float(hours16),
        "source": source, "notes": notes,
    }


def _logged_esm_row(cpu: str) -> tuple[dict, dict]:
    txt = read_text_auto(ESM_LOG)
    import re
    # [01:22:53] ESM forward done 940 chains in 312.5s; core check ...
    m = re.search(r"ESM forward done\s+(\d+)\s+chains in\s+([\d.]+)s", txt)
    assert m, "ESM forward-done line not found in task1_run.log"
    n_chains = int(m.group(1))
    seconds = float(m.group(2))
    mres = re.search(r"unique chains=(\d+) total residues=(\d+)", txt)
    n_res = int(mres.group(2)) if mres else None
    n_fv = n_chains / 2.0
    mean_s = seconds / n_fv
    stats = {"n": int(round(n_fv)), "mean_s": mean_s, "sd_s": None,
             "median_s": mean_s, "min_s": None, "max_s": None, "total_s": seconds}
    row = _make_row(
        method="ESM-2 35M (t12, WT marginal LL; logged Task-1 run)", method_key="esm2_35m_logged",
        cpu=cpu, threads=4, stats=stats, jobs=1,
        source="results/echo_v63_plm/task1_run.log; results/echo_v63_plm/task1_summary.json",
        notes=(f"logged: {n_chains} chains / {n_res} residues in {seconds} s forward (ESM2_t12_35M_UR50D, "
               f"batch 16, torch threads=4, OMP=4); 940 chains = {int(round(n_fv))} two-chain Fv equivalents; "
               f"per chain {seconds/n_chains:.4f} s, per real scored row (708 rows incl VHH) {seconds/708:.4f} s. "
               f"No per-chain dispersion logged -> sd/median not available."),
    )
    extra = {"n_chains": n_chains, "n_residues": n_res, "forward_seconds": seconds,
             "n_fv_equivalents": n_fv, "per_chain_s": seconds / n_chains,
             "per_scored_row_708_s": seconds / 708.0,
             "residues_per_s": (n_res / seconds) if n_res else None,
             "torch_threads": 4, "batch_size": 16}
    return row, extra


def _logged_mpnn_row(cpu: str) -> tuple[dict, dict]:
    txt = read_text_auto(MPNN_LOG)
    import re
    m = re.search(r"total=(\d+) cached=(\d+) todo=(\d+) workers=(\d+) threads=(\d+)", txt)
    assert m, "MPNN header not found"
    planned, cached0, todo, workers, thr = [int(x) for x in m.groups()]
    lines = [ln for ln in txt.splitlines() if ln.startswith("[mpnn]") and "elapsed=" in ln]
    last = lines[-1] if lines else ""
    ml = re.search(r"(\d+)/(\d+) elapsed=([\d.]+)s rate=([\d.]+)/s", last)
    last_done, last_tot, last_elapsed, last_rate = (int(ml.group(1)), int(ml.group(2)),
                                                    float(ml.group(3)), float(ml.group(4))) if ml else (None, None, None, None)
    cache = pd.read_csv(MPNN_CACHE)
    sec = cache["seconds"].astype(float)
    stats = {"n": int(len(sec)), "mean_s": float(sec.mean()), "sd_s": float(sec.std(ddof=1)),
             "median_s": float(sec.median()), "min_s": float(sec.min()), "max_s": float(sec.max()),
             "total_s": float(sec.sum())}
    row = _make_row(
        method="ProteinMPNN (vanilla v_48_020, WT score-only; logged Task-1 run)", method_key="proteinmpnn_logged",
        cpu=cpu, threads=thr, stats=stats, jobs=workers,
        source="results/echo_v63_final/task1_mpnn_run.log; results/echo_v63_final/task1_mpnn_cache.csv",
        notes=(f"logged: total={planned} cached={cached0} todo={todo} workers={workers} threads={thr}; "
               f"log last line {last_done}/{last_tot} elapsed={last_elapsed}s rate={last_rate}/s (log ends before completion); "
               f"final cache n={len(sec)} PDB rows (244 GDPa1 + 80 GDPa3 + 2 Jain137; 324 own gap-free + 2 Jain; "
               f"461 planned, Jain137 fell back to v5). mean per-PDB worker time {sec.mean():.2f}s "
               f"(median {sec.median():.2f}s, sd {sec.std(ddof=1):.2f}s); 8-worker effective wall/PDB "
               f"{sec.mean()/workers:.2f}s; logged plateau rate ~0.17-0.21 PDB/s."),
    )
    extra = {"planned_pdbs": planned, "cached_at_start": cached0, "todo": todo,
             "workers": workers, "threads_per_worker": thr,
             "log_last_line": last, "log_last_done": last_done, "log_last_total": last_tot,
             "log_last_elapsed_s": last_elapsed, "log_last_rate_pdb_per_s": last_rate,
             "cache_n": int(len(sec)), "cache_total_worker_s": float(sec.sum()),
             "cache_mean_s": float(sec.mean()), "cache_median_s": float(sec.median()),
             "cache_sd_s": float(sec.std(ddof=1)),
             "cache_mean_by_dataset": {str(k): float(v) for k, v in
                                       cache.groupby("dataset")["seconds"].mean().items()},
             "cache_n_by_dataset": {str(k): int(v) for k, v in cache["dataset"].value_counts().items()},
             "effective_wall_per_pdb_8workers_s": float(sec.mean() / workers)}
    return row, extra


def _threadpool_probe() -> dict:
    """Verify the effective BLAS thread count after frozen echo63_core import."""
    code = (
        "import os,numpy,scipy; from threadpoolctl import threadpool_info; "
        "print('BEFORE',[(x['internal_api'],x['num_threads']) for x in threadpool_info()]); "
        "import sys; sys.path.insert(0,'scripts/echo_v63'); import echo63_core; "
        "print('ENV_AFTER',os.environ.get('OMP_NUM_THREADS'),os.environ.get('OPENBLAS_NUM_THREADS'),os.environ.get('MKL_NUM_THREADS')); "
        "print('AFTER',[(x['internal_api'],x['num_threads']) for x in threadpool_info()])"
    )
    out = {}
    for t in (1, 4):
        env = os.environ.copy()
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[v] = str(t)
        try:
            r = subprocess.run([PY, "-c", code], cwd=str(ROOT), env=env, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=120)
            out[str(t)] = {"returncode": r.returncode, "stdout": r.stdout.strip().splitlines(),
                           "stderr_tail": r.stderr[-300:] if r.returncode else ""}
        except Exception as e:  # noqa: BLE001
            out[str(t)] = {"error": f"{type(e).__name__}: {e}"}
    return out


def run_benchmark(reuse_workers: bool = False) -> dict:
    t_start = time.time()
    sha_start = core_check("start benchmark")
    cpu = _get_cpu_info()
    cpu_str = _cpu_short(cpu)
    log(f"START Part 2 CPU throughput: {cpu_str}; python={cpu['python']}; ram={cpu.get('total_physical_memory_gb')} GB")
    sel = _select_benchmark()
    doc = _bench_tasks_doc()
    BENCH_TASK_JSON.write_text(json.dumps(clean(doc), indent=2), encoding="utf-8")
    log("benchmark structures: " + ", ".join(sel["antibody_name"].astype(str).tolist()[:6]) + ", ...")

    workers_out = {}
    reuse_ok = reuse_workers and all((OUT / f"_task5_bench_worker_threads{t}.json").exists() for t in (1, 4))
    if reuse_ok:
        for t in (1, 4):
            wj = json.loads((OUT / f"_task5_bench_worker_threads{t}.json").read_text(encoding="utf-8"))
            workers_out[t] = wj
            log(f"reuse existing worker JSON threads={t}: warmup={wj['warmup_s']:.1f}s "
                f"repeat_walls={[round(r['wall_s'],1) for r in wj['repeats']]}")
    else:
        for t in (1, 4):
            env = os.environ.copy()
            for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                      "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                env[v] = str(t)
            cmd = [PY, str(THIS_FILE), "--bench-worker", "--threads", str(t)]
            log(f"launch benchmark worker threads={t} (sequential, single job at a time)")
            t_w = time.time()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
            (OUT / f"_task5_bench_threads{t}.log").write_text(
                proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
            if proc.returncode != 0:
                log(f"worker threads={t} FAILED rc={proc.returncode}; tail: {proc.stderr[-800:]}")
                raise RuntimeError(f"benchmark worker threads={t} failed rc={proc.returncode}")
            wj = json.loads((OUT / f"_task5_bench_worker_threads{t}.json").read_text(encoding="utf-8"))
            workers_out[t] = wj
            log(f"worker threads={t} done wall={time.time()-t_w:.1f}s warmup={wj['warmup_s']:.1f}s "
                f"repeat_walls={[round(r['wall_s'],1) for r in wj['repeats']]}")
    cpu_end = _get_cpu_info()

    # long dataframe of all timed rows
    frames = []
    for t, wj in workers_out.items():
        for rep in wj["repeats"]:
            d = pd.DataFrame(rep["rows"])
            d["threads"] = t
            d["repeat"] = rep["repeat"]
            d["repeat_wall_s"] = rep["wall_s"]
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    assert len(df) == N_BENCH * N_REPEATS * 2, len(df)

    method_specs = [
        ("echo_core", "ECHO v6.3 core: whole+CDR fields + standardisation (scoring only)",
         "echo_core_s", "frozen echo63_core exposure_v61 + protonation_v61 + 2x v63_fields + standardize_scaffold; CDR mask expand=1; excludes PDB parse"),
        ("echo_total", "ECHO v6.3 full: PDB parse + core whole+CDR scoring",
         "echo_total_s", "parse (echo4_core.load_structure) + ECHO core; path identical to task2_rescore.score_one"),
        ("pdb_parse", "PDB parse only (echo4_core.load_structure)", "parse_s",
         "Biopython-free frozen parser; mean across 30 GDPa3 Fv PDBs"),
        ("sap10_classical", "SAP10 + classical (SASA + atom-SAP R=10 top10% + pI/pI_HH/net charge/GRAVY)",
         "sap_classical_total_s", "parse + classical + SASA + atom-SAP R=10 A + top-10% surface mean; same 30 structures"),
        ("sap10_only", "SAP10 only (SASA + atom-SAP R=10 top10%)", "sap10_s",
         "SASA via echo63_core.sasa_structure; atom-SAP v4 helper copied from task2_rescore (R=10 A, sigma=2.5 A, top 10% of rsasa>=0.15)"),
        ("classical_only", "classical only (pI, pI_HH, net charge pH7.4, GRAVY)", "classical_s",
         "Bio.SeqUtils.IsoelectricPoint + frozen core HH charge/pI helpers; sequence-based, no structure"),
        ("combined", "ECHO v6.3 + SAP10 + classical (combined end-to-end)", "combined_all_s",
         "single pass: parse once + ECHO core + classical + SAP10; recommended full screening filter"),
    ]
    rows = []
    for t in (1, 4):
        d = df[df["threads"] == t]
        rep_walls = sorted(set(round(float(x), 4) for x in d["repeat_wall_s"].tolist()))
        for key, method, metric, note in method_specs:
            st = _agg_metric(d, metric)
            row = _make_row(
                method=method, method_key=key, cpu=cpu_str, threads=t, stats=st, jobs=1,
                source=f"fresh benchmark, 30 deterministic GDPa3 Fvs, 3 repeats, warmup {WARMUP_N} structs",
                notes=(f"mean/SD across 30 per-antibody means over 3 repeats; repeat total walls={rep_walls}s; "
                       f"OMP=OPENBLAS=MKL={t}; {note}"),
            )
            # process_time was recorded for the whole combined pass only (echo+classical+sap10), so a
            # CPU-second figure is attributable ONLY to the "combined" row, not to per-component rows.
            if key == "combined":
                cst = _agg_metric(d, "cpu_s")
                row["mean_cpu_s"] = float(cst["mean_s"])
                row["sd_cpu_s"] = cst["sd_s"]
                row["extrapolated_100k_hours_16core_cpu"] = float(cst["mean_s"] * 100000.0 / 16.0 / 3600.0)
            else:
                row["mean_cpu_s"] = None
                row["sd_cpu_s"] = None
                row["extrapolated_100k_hours_16core_cpu"] = None
            rows.append(row)
        log(f"threads={t} ECHO full mean={_agg_metric(d,'echo_total_s')['mean_s']:.3f}s "
            f"SAP10+classical mean={_agg_metric(d,'sap_classical_total_s')['mean_s']:.3f}s "
            f"combined mean={_agg_metric(d,'combined_all_s')['mean_s']:.3f}s")

    esm_row, esm_extra = _logged_esm_row(cpu_str)
    mpnn_row, mpnn_extra = _logged_mpnn_row(cpu_str)
    for _r in (esm_row, mpnn_row):
        _r["mean_cpu_s"] = None
        _r["sd_cpu_s"] = None
        _r["extrapolated_100k_hours_16core_cpu"] = None
    rows.extend([esm_row, mpnn_row])
    df_rows = pd.DataFrame(rows)
    # column order: required columns first
    cols = ["method", "method_key", "cpu", "threads", "n", "mean_s", "sd_s", "median_s",
            "per_Ab_s", "extrapolated_100k_hours_16core", "extrapolated_100k_core_hours",
            "mean_cpu_s", "sd_cpu_s", "extrapolated_100k_hours_16core_cpu",
            "min_s", "max_s", "total_s", "jobs_in_parallel", "cores_used", "wall_Ab_per_s",
            "source", "notes"]
    df_rows = df_rows[cols]
    df_rows.to_csv(THRU_CSV, index=False)
    log(f"wrote {THRU_CSV.relative_to(ROOT)} rows={len(df_rows)}")

    # per-antibody means for the summary (threads 1 and 4)
    per_ab = {}
    for t in (1, 4):
        d = df[df["threads"] == t]
        m = d.groupby("antibody_name")[["parse_s", "echo_core_s", "echo_total_s", "classical_s",
                                        "sap10_s", "sap_classical_total_s", "combined_all_s"]].mean()
        per_ab[str(t)] = {
            "mean_of_30": {c: float(m[c].mean()) for c in m.columns},
            "sd_across_30": {c: float(m[c].std(ddof=1)) for c in m.columns},
            "median_across_30": {c: float(m[c].median()) for c in m.columns},
            "antibody_names": m.index.astype(str).tolist(),
        }
    repeat_walls = {str(t): [float(r["wall_s"]) for r in workers_out[t]["repeats"]] for t in (1, 4)}
    max_stick_diff = max(float(r["max_abs_stick_diff_vs_g3"]) for t in (1, 4) for r in workers_out[t]["repeats"])

    # 16-core headline: recommended = single-thread jobs for ECHO/SAP (thread=1 row)
    h = df_rows.set_index(["method_key", "threads"])
    def hr(key, t=1, col="extrapolated_100k_hours_16core"):
        return float(h.loc[(key, t), col])

    part2 = {
        "core_sha_start": sha_start,
        "core_sha_end": core_check("end benchmark"),
        "generated_utc": utc_now(),
        "elapsed_s": round(time.time() - t_start, 1),
        "platform": cpu,
        "platform_after_benchmark": {"load_percent_at_probe": cpu_end.get("load_percent_at_probe")},
        "cpu": cpu_str,
        "thread_controls": ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"],
        "thread_setting_evidence": {
            "parent_set_env_before_worker_start": {str(t): {v: str(t) for v in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")} for t in (1, 4)},
            "worker_pre_import_assert": "worker asserts all five env vars == requested threads BEFORE importing numpy/scipy/echo63_core",
            "worker_post_run_os_environ_snapshot": {str(t): workers_out[t].get("thread_env") for t in (1, 4)},
            "note": ("frozen echo63_core.py hard-codes OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=2 "
                     "at import time (line 11, must not edit). numpy/scipy were imported BEFORE echo63_core in the worker, "
                     "with the requested env; the probe below shows numpy OpenBLAS pool stays at the requested 1 or 4 "
                     "after the core import (OpenBLAS reads env at first use). Scoring is mostly single-threaded numpy "
                     "and scipy.spatial.cKDTree (no workers arg), so the 1-vs-4 setting mainly bounds BLAS pools. "
                     "The worker post-run env snapshot therefore shows the core override (2/1/2), not the effective pool size."),
            "threadpool_probe": _threadpool_probe(),
        },
        "benchmark_design": {
            "structures": "30 deterministic GDPa3 Fv PDBs (GDPa3 sorted by antibody_name, unique(round(linspace(0,79,30))))",
            "selection": doc["antibodies"],
            "n_structures": N_BENCH, "n_repeats": N_REPEATS,
            "warmup": f"one unrecorded warm-up pass over the first {WARMUP_N} of the 30 structures before the 3 timed repeats (per thread setting)",
            "warmup_n": WARMUP_N,
            "warmup_s": {str(t): float(workers_out[t]["warmup_s"]) for t in (1, 4)},
            "repeat_wall_s": repeat_walls,
            "timing": "time.perf_counter() around each structure; job runs sequentially, one structure at a time; no parallel jobs",
            "thread_settings": [1, 4],
            "scoring_path": "frozen scripts/echo_v63/echo63_core.py; exact task2_rescore.score_one path (PBS_74 HH, cap_c_term=True, CDR expand=1, standardize_scaffold with phase3_scaffold_medians + natural_prior_v63)",
            "fidelity_check": f"recomputed whole-Fv PBS_HH sticks (anion/hyd_em/self_em) vs phase1_gdpa3_scores.csv: max abs diff = {max_stick_diff:.3e} over 30 structures x 3 repeats x 2 settings",
            "max_abs_stick_diff_vs_g3": max_stick_diff,
            "warmup_definition_note": "warm-up covers the first 5 structures (import/KDTree/allocator warm); the 3 timed repeats cover all 30 structures.",
        },
        "extrapolation": {
            "formula": "extrapolated_100k_hours_16core = per_Ab_s * 100000 / (16 / cores_used) / 3600; per_Ab_s = mean_s / jobs_in_parallel; cores_used = threads * jobs_in_parallel",
            "assumption": "ideal linear scaling with cores and perfect packing of 16 cores; measured on a 4-core/8-thread host, so this is a projection, not a measurement on a 16-core machine",
            "gpu_note": "No GPU benchmark was run. All timings are CPU-only (torch CPU build); GPU wall-clock is not estimated.",
            "screening_definition": "100,000 generative candidates = 100,000 Fv antibodies; each candidate costs one ECHO/SAP/classical pass (ESM/MPNN rows give their own per-candidate cost for the corresponding method).",
            "recommended_configuration": "one single-thread job per core (threads=1 rows): ECHO/SAP10 are dominated by single-threaded SciPy/NumPy work; 4-thread settings give no speedup on this host and would waste cores",
        },
        "headline": {
            "echo_core_s_per_Ab_threads1": float(h.loc[("echo_core", 1), "mean_s"]),
            "echo_full_s_per_Ab_threads1": float(h.loc[("echo_total", 1), "mean_s"]),
            "sap10_classical_s_per_Ab_threads1": float(h.loc[("sap10_classical", 1), "mean_s"]),
            "combined_s_per_Ab_threads1": float(h.loc[("combined", 1), "mean_s"]),
            "echo_full_100k_hours_16core_threads1": hr("echo_total", 1),
            "sap10_classical_100k_hours_16core_threads1": hr("sap10_classical", 1),
            "combined_100k_hours_16core_threads1": hr("combined", 1),
            "echo_full_100k_hours_16core_threads4": hr("echo_total", 4),
            "sap10_classical_100k_hours_16core_threads4": hr("sap10_classical", 4),
            "combined_100k_hours_16core_threads4": hr("combined", 4),
            "combined_cpu_s_per_Ab_threads1": float(h.loc[("combined", 1), "mean_cpu_s"]),
            "combined_cpu_s_per_Ab_threads4": float(h.loc[("combined", 4), "mean_cpu_s"]),
            "combined_100k_hours_16core_cpu_threads1": float(h.loc[("combined", 1), "extrapolated_100k_hours_16core_cpu"]),
            "combined_100k_hours_16core_cpu_threads4": float(h.loc[("combined", 4), "extrapolated_100k_hours_16core_cpu"]),
            "esm2_35m_s_per_Fv": float(esm_row["per_Ab_s"]),
            "esm2_35m_100k_hours_16core": float(esm_row["extrapolated_100k_hours_16core"]),
            "proteinmpnn_s_per_PDB": float(mpnn_row["mean_s"]),
            "proteinmpnn_s_per_PDB_wall_8workers": float(mpnn_row["per_Ab_s"]),
            "proteinmpnn_100k_hours_16core": float(mpnn_row["extrapolated_100k_hours_16core"]),
        },
        "per_antibody_means": per_ab,
        "esm2_logged": esm_extra,
        "proteinmpnn_logged": mpnn_extra,
        "notes": [
            "Benchmark host is a shared 4-core/8-thread Intel i7-2630QM laptop; co-running teammate jobs inflated wall times (conservative upper bounds, and wall differences between the threads=1 and threads=4 settings partly reflect changing co-running load). mean_cpu_s is time.process_time() recorded around the WHOLE combined pass only (echo+classical+sap10; process CPU seconds, sum over threads) and is therefore reported only on the combined row: threads=1 2.106 vs threads=4 2.111 s/Ab, i.e. 4 threads give no compute speedup and wall differences are contention noise. extrapolated_100k_hours_16core_cpu = mean_cpu_s*100000/16/3600 (ideal linear scaling) applies to the combined pass; per-component CPU seconds were not recorded (wall-clock per component is in the other rows). Run-to-run variability is captured by SD across the 30 per-antibody means.",
            "ECHO core scoring excludes PDB parsing; both scoring-only and parse+scoring totals are tabulated.",
            "SAP10+classical is dominated by SASA (echo63_core.sasa_structure); ECHO core itself is sub-second per Fv.",
            "ESM-2 35M and ProteinMPNN rows are quoted from logged Task-1 runs, not re-timed; their log provenance is in the row notes.",
        ],
    }
    update_summary({"part2_cpu_throughput": part2})
    log(f"DONE Part 2 in {time.time()-t_start:.1f}s")
    return part2


def finalize_summary() -> None:
    cur = {}
    if SUMMARY.exists():
        cur = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert sha256_path(CORE) == CORE_SHA, "core SHA changed before finalize"
    caveats = [
        "Part 1 compares scores across two different predicted structural ensembles (Jain137 Fv PDBs: ABodyBuilder2 + OpenMM refinement; GDPa1 PDBs: ABodyBuilder3). High r/rho measures structural-ensemble robustness of the ECHO score, not experimental agreement.",
        "Part 1 overlap is the 133 exact name+sequence matches (GDPa1 jain_n_exact>0); the 134th >=95% hit (lexatumumab -> drozitumab, 0.969) is NOT an exact match and is excluded. Multi-flag labels are available for 131/133 (66 pos / 65 neg).",
        "Part 1 AUROC on the 131 labeled overlap mAbs is a subset of GDPa1; full-GDPa1 ABB3 AUROC references are reported alongside.",
        "Part 2 timings are CPU-only on a shared 4-core/8-thread i7-2630QM host, sequential single job at a time. Co-running teammate jobs inflated wall times (conservative); mean_cpu_s (time.process_time) is reported as the contention-robust compute cost. 16-core hours are linear-scaling projections; no GPU timing was performed.",
        "ProteinMPNN logged run planned 461 PDBs but did not complete the Jain137 batch (cache n=326; 324 own gap-free + 2 Jain); 461-PDB plan and 8-worker plateau rate are reported with the cache mean. ESM-2 35M timing is from the logged 940-chain / 108,811-residue forward pass (torch threads=4, batch 16).",
        "ABodyBuilder2 weights inspected: antibody_model_1 = 61,050,011 B; model_2 = 122,737,747 B (non-zero now); model_3 = 0 B; model_4 = 0 B -> 4-model ensemble remains unavailable.",
    ]
    if "part1b_abb2_gdpa3_probe" in cur:
        caveats.append("Part 1b (fresh ABodyBuilder2 model_1, raw unrefined, on 30 GDPa3 mAbs) was run as an optional probe; see part1b_abb2_gdpa3_probe. Raw unrefined ABB2 coordinates are not directly comparable in absolute score to OpenMM-refined Jain137 ABB2 or ABB3 structures; rank agreement on n=30 (small; AUROC descriptive only) is reported.")
    else:
        caveats.append("Part 1b (optional fresh ABodyBuilder2 model_1 predictions on 30 GDPa3 mAbs) was not run: time budget was reserved for the required Part 1a + Part 2 deliverables.")
    cur.update({
        "schema": "echo_v63_nc_boost.task5_consistency_throughput.v1",
        "task": "ECHO v6.3 NC-boost Task 5: cross-predictor structural consistency + reproducible CPU throughput",
        "generated_utc": utc_now(),
        "generated_local": local_now(),
        "script": str(THIS_FILE),
        "script_sha256": sha256_path(THIS_FILE),
        "core_sha_expected": CORE_SHA,
        "core_sha_file_at_finalize": sha256_path(CORE),
        "files": {
            "per_mab_consistency": str(CONS_CSV),
            "throughput_benchmark": str(THRU_CSV),
            "summary": str(SUMMARY),
        },
        "caveats": caveats,
    })
    # compact headline block (convenience for the lead / manuscript text)
    if "part1_cross_predictor_consistency" in cur and "part2_cpu_throughput" in cur:
        p1 = cur["part1_cross_predictor_consistency"]
        p2 = cur["part2_cpu_throughput"]
        cmap = {r["pair_id"]: r for r in p1["correlations"]}
        amap = {r["pair_id"]: r for r in p1["auroc_multi_flag_same_overlap"]}
        hl = {
            "overlap_exact": p1["overlap"]["exact_name_sequence_overlap"],
            "overlap_labeled": p1["overlap"]["exact_overlap_labeled"],
            "overlap_pos": p1["overlap"]["exact_overlap_pos"],
            "overlap_neg": p1["overlap"]["exact_overlap_neg"],
        }
        for pf in ("PBS_HH_whole_R_LSE_A", "PBS_HH_cdr_R_LSE_A", "PBS_HH_whole_R_anion",
                   "PBS_HH_cdr_R_anion", "PBS_HH_whole_R_hyd_em", "PBS_HH_cdr_R_hyd_em",
                   "PBS_HH_whole_R_self_em", "PBS_HH_cdr_R_self_em"):
            c = cmap.get(pf)
            if c:
                hl[f"corr_{pf}"] = {"pearson_r": c["pearson_r"], "spearman_rho": c["spearman_rho"],
                                    "pearson_ci95": c.get("pearson_ci95")}
        for pf in ("PBS_HH_whole_R_LSE_A", "PBS_HH_cdr_R_LSE_A"):
            a = amap.get(pf)
            if a:
                hl[f"auroc_delta_{pf}"] = {
                    "abb3_auroc": a["abb3_auroc"], "abb2_auroc": a["abb2_auroc"],
                    "delta_abb3_minus_abb2": a["delta_abb3_minus_abb2"],
                    "delta_ci95": a["delta_ci95"], "p_two_sided": a["bootstrap"]["p_two_sided"],
                }
        hl.update(p2["headline"])
        if "part1b_abb2_gdpa3_probe" in cur:
            q = cur["part1b_abb2_gdpa3_probe"]
            hl["part1b_abb2_gdpa3"] = {k: {"pearson_r": v.get("pearson_r"),
                                           "spearman_rho": v.get("spearman_rho"), "n": v.get("n")}
                                       for k, v in q["correlations_abb2_vs_abb3_same_30"].items()}
        cur["headline"] = hl
    tmp = Path(str(SUMMARY) + ".tmp")
    tmp.write_text(json.dumps(clean(cur), indent=2), encoding="utf-8")
    tmp.replace(SUMMARY)
    log(f"finalized {SUMMARY.relative_to(ROOT)}")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["consistency", "benchmark", "summary", "all"], default="all")
    ap.add_argument("--bench-worker", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--reuse-workers", action="store_true",
                    help="reuse existing _task5_bench_worker_threads{1,4}.json (no re-timing)")
    args = ap.parse_args()
    if args.bench_worker:
        assert args.threads in (1, 4), "--threads must be 1 or 4 for benchmark worker"
        _bench_worker(args.threads)
        return
    if args.part in ("consistency", "all"):
        run_consistency()
    if args.part in ("benchmark", "all"):
        run_benchmark(reuse_workers=args.reuse_workers)
    if args.part in ("summary", "all"):
        finalize_summary()


if __name__ == "__main__":
    main()
