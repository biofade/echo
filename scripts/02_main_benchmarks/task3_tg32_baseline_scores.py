#!/usr/bin/env python3
"""ECHO v6.3 FINAL Task 3 -- modern baselines on the 43 Tg32 true-3D PK PDBs.

Adds to the existing 43-row task2 score table (read-only):
  * TAP structural descriptors on the SAME 43 predicted ABodyBuilder2 PDBs
    (TAP_CDR_len, TAP_PSH, TAP_PPC, TAP_PNC, TAP_SFvCSP, TAP_n_flags, TAP_risk_z)
    using the Task1 implementation scripts/echo_v63_final/task1_tap.py and
    Jain137-calibrated thresholds results/echo_v63_final/task1_tap_thresholds.json.
  * vanilla ProteinMPNN + SolubleMPNN native-sequence log-likelihood
    (mean over all residues and CDR+/-1 mean; one forward per model, noise seed 101)
    using scripts/echo_v63_final/task1_mpnn.py (same protocol/weights as
    scripts/echo_v63/phase3_mpnn_audit_v63.py).
  * keeps the 5 classical baselines (net_charge, pI, GRAVY, SAP5, SAP10) and
    ECHO v6.3 columns from task2 unchanged, appends new columns.

Writes ONLY:
  results/echo_v63_final/task3_tg32_3d_scores.csv
  results/echo_v63_final/task3_tap_cache.csv
  results/echo_v63_final/task3_mpnn_cache.csv
  results/echo_v63_final/PROGRESS_LOG.md (append)
  scripts/echo_v63_final/task3_tg32_baseline_scores.py (this file)

Frozen core SHA-256 asserted at start and end.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results" / "echo_v63_final"
SCRIPTS = ROOT / "scripts"
CORE = SCRIPTS / "echo_v63" / "echo63_core.py"
CORE_EXPECTED_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
T2_SCORES = ROOT / "results" / "echo_v63_blind" / "completion" / "task2_tg32_3d_scores.csv"
TAP_THRESH = FINAL / "task1_tap_thresholds.json"
OUT_SCORES = FINAL / "task3_tg32_3d_scores.csv"
TAP_CACHE = FINAL / "task3_tap_cache.csv"
MPNN_CACHE = FINAL / "task3_mpnn_cache.csv"
PROGRESS = FINAL / "PROGRESS_LOG.md"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "echo_v63_final"))
sys.path.insert(0, str(SCRIPTS / "echo_v63"))
sys.path.insert(0, str(SCRIPTS / "echo_v5"))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def log(msg: str) -> None:
    line = f"- {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S')} | task3 | {msg}\n"
    with open(PROGRESS, "a", encoding="utf-8") as fh:
        fh.write(line)


def tap_worker(pdb_path: str) -> dict:
    import task1_tap as tt
    return tt.tap_descriptors(pdb_path, thresholds=tt.load_thresholds(TAP_THRESH))


_T1M = None


def _init_mpnn_worker() -> None:
    global _T1M
    sys.path.insert(0, str(SCRIPTS / "echo_v63_final"))
    import task1_mpnn as t1m
    t1m._init_worker(threads=1)
    _T1M = t1m


def _score_mpnn(task: dict) -> dict:
    return _T1M.score_one(task)


def main() -> int:
    t_start = time.time()
    core_start = sha256(CORE)
    assert core_start == CORE_EXPECTED_SHA, f"CORE SHA mismatch: {core_start}"
    FINAL.mkdir(parents=True, exist_ok=True)
    assert T2_SCORES.exists(), T2_SCORES
    assert TAP_THRESH.exists(), f"missing TAP thresholds: {TAP_THRESH}"
    log(f"START baselines on Tg32 43 predicted PDBs; core SHA ok {core_start[:12]}...")

    s = pd.read_csv(T2_SCORES)
    assert len(s) == 43, len(s)
    assert s["pdb_path"].notna().all()
    base_cols = list(s.columns)
    paths = [str(Path(p)) for p in s["pdb_path"]]
    assert all(Path(p).exists() for p in paths)

    # ---------------- TAP on the 43 PDBs ----------------
    tap_rows = []
    if TAP_CACHE.exists():
        tc = pd.read_csv(TAP_CACHE)
        done = set(tc["pdb_path"].astype(str))
    else:
        tc = pd.DataFrame()
        done = set()
    todo = [p for p in paths if p not in done]
    print(f"[tap] cached={len(done)} todo={len(todo)}", flush=True)
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(tap_worker, p): p for p in todo}
            for fut in as_completed(futs):
                p = futs[fut]
                r = fut.result()
                r["pdb_path"] = p
                tap_rows.append(r)
        tc = pd.concat([tc, pd.DataFrame(tap_rows)], ignore_index=True) if len(tc) else pd.DataFrame(tap_rows)
        # keep canonical order matching s
        tc["_ord"] = tc["pdb_path"].map({p: i for i, p in enumerate(paths)})
        tc = tc.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
        tc.to_csv(TAP_CACHE, index=False)
    print(f"[tap] done n={len(tc)} wall={time.time()-t0:.1f}s cols={list(tc.columns)}", flush=True)
    assert len(tc) == 43
    assert tc["pdb_path"].tolist() == paths
    assert tc["TAP_n_flags"].notna().all() and tc["TAP_risk_z"].notna().all()

    # ---------------- ProteinMPNN + SolubleMPNN on the 43 PDBs ----------------
    if MPNN_CACHE.exists():
        mc = pd.read_csv(MPNN_CACHE)
        done_m = set(mc["pdb_path"].astype(str))
    else:
        mc = pd.DataFrame()
        done_m = set()
    tasks = []
    for i, r in s.iterrows():
        p = str(Path(r["pdb_path"]))
        if p in done_m:
            continue
        tasks.append({
            "dataset": "Tg32_3D", "antibody_id": str(r["antibody_id"]),
            "antibody_name": str(r["antibody_id"]), "pdb_name": Path(p).stem,
            "pdb_path": p, "vh": str(r["heavy"]).strip().upper(),
            "vl": str(r["light"]).strip().upper(),
        })
    print(f"[mpnn] cached={len(done_m)} todo={len(tasks)}", flush=True)
    t0 = time.time()
    new_m = []
    if tasks:
        with ProcessPoolExecutor(max_workers=4, initializer=_init_mpnn_worker) as ex:
            futs = [ex.submit(_score_mpnn, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                r["pdb_path"] = [t["pdb_path"] for t in tasks if t["antibody_id"] == r["antibody_id"]][0]
                new_m.append(r)
                if len(new_m) % 8 == 0 or len(new_m) == len(tasks):
                    print(f"[mpnn] {len(new_m)}/{len(tasks)} elapsed={time.time()-t0:.1f}s", flush=True)
        mc = pd.concat([mc, pd.DataFrame(new_m)], ignore_index=True) if len(mc) else pd.DataFrame(new_m)
        mc["_ord"] = mc["pdb_path"].map({p: i for i, p in enumerate(paths)})
        mc = mc.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
        mc.to_csv(MPNN_CACHE, index=False)
    print(f"[mpnn] done n={len(mc)} wall={time.time()-t0:.1f}s", flush=True)
    assert len(mc) == 43, len(mc)
    assert mc["pdb_path"].tolist() == paths
    assert mc["seq_ok"].all(), mc.loc[~mc["seq_ok"].astype(bool), ["antibody_id", "seq_ok"]]
    assert mc["MPNN_LL_mean"].notna().all() and mc["SolMPNN_LL_mean"].notna().all()

    # ---------------- merge: original 163 task2 cols + TAP + MPNN cols ----------------
    tap_keep = ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP",
                "TAP_n_flags", "TAP_flag_list", "TAP_risk_z",
                "cdr_source", "n_cdrvic", "n_exposed", "frac_exposed", "SFvCSP_VH_q", "SFvCSP_VL_q"]
    tap_keep = [c for c in tap_keep if c in tc.columns]
    mpnn_keep = ["MPNN_LL_mean", "MPNN_LL_cdr_mean", "MPNN_LL_H_mean", "MPNN_LL_L_mean",
                 "SolMPNN_LL_mean", "SolMPNN_LL_cdr_mean", "SolMPNN_LL_H_mean", "SolMPNN_LL_L_mean",
                 "n_res", "cdr_n_res", "cdr_source", "seq_ok"]
    mpnn_keep = [c for c in mpnn_keep if c in mc.columns]
    out = s.copy()
    for c in tap_keep:
        out[c] = tc[c].to_numpy()
    for c in mpnn_keep:
        # avoid column collision for cdr_source/n_res if any
        out["mpnn_" + c if c in out.columns else c] = mc[c].to_numpy()
    out["baselines_added"] = "TAP(task1_tap,Jain137 thresholds)+ProteinMPNN+SolubleMPNN(native-seq mean/CDR LL, seed101)"
    out.to_csv(OUT_SCORES, index=False)
    print(f"[scores] wrote {OUT_SCORES} rows={len(out)} cols={out.shape[1]} (+{out.shape[1]-len(base_cols)} new)", flush=True)

    core_end = sha256(CORE)
    assert core_end == CORE_EXPECTED_SHA, f"CORE SHA mismatch end: {core_end}"
    log(f"DONE baseline score table: rows={len(out)} cols={out.shape[1]} (task2 base {len(base_cols)} + TAP/MPNN {out.shape[1]-len(base_cols)}); "
        f"TAP n_flags dist={out['TAP_n_flags'].value_counts().sort_index().to_dict()}; "
        f"MPNN_LL_mean median={out['MPNN_LL_mean'].median():.4f}; SolMPNN_LL_mean median={out['SolMPNN_LL_mean'].median():.4f}; "
        f"wall={time.time()-t_start:.1f}s; core SHA end ok")
    print(f"[done] wall={time.time()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
