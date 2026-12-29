#!/usr/bin/env python3
"""ECHO v6.3 FINAL GPU Task G3-A: ABodyBuilder2 multi-model structural predictions.

Runs on the remote GPU host (or CPU fallback).  Generates raw, unrefined ABodyBuilder2
model_k coordinates for all requested models (default 1,2,3,4) and every antibody in
the two frozen blind cohorts:

  * Tg32  n=43  (task3_tg32_3d_scores.csv; heavy/light columns)
  * GDPa3 n=80  (phase1_gdpa3_scores.csv; vh_protein_sequence/vl_protein_sequence)

Predictions are saved as  results/echo_v63_gpu_final/task_g3_pred_pdbs/<cohort>/<id>_model<k>.pdb
and are resume-safe (existing non-trivial PDBs are skipped).

ANARCI numbering is bypassed by a label-only sequential-numbering shim (the model
input is raw sequence order only; exactly as in the frozen v6.3 Task-2 / Task-5 ABB2
shims).  No OpenMM refinement is performed: raw model_k coordinates
(antibody.save_single_unrefined) so that model_1..4 frames are directly comparable.

Outputs (local + remote results/echo_v63_gpu_final/):
  task_g3_pred_pdbs/<cohort>/<id>_model<k>.pdb
  task_g3_predict_log.json        (per-antibody timings, ranking, error estimates)
  task_g3_predict_manifest.json   (weights state, torch/GPU, counts, core SHA)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "echo_v63_gpu_final"
PKG = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63"
TG32_CSV = PKG / "05_CROSS_SCAFFOLD_VHH_AND_3D_PK" / "task3_tg32_3d_scores.csv"
GDPA3_CSV = PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "phase1_gdpa3_scores.csv"
PDB_DIR = OUT / "task_g3_pred_pdbs"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
MIN_PDB_BYTES = 5000

_PREDICTOR = None
_MODELS = None


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def md5_path(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def core_check(stage):
    sha = sha256_path(CORE)
    assert sha == CORE_SHA, f"core SHA mismatch at {stage}: {sha}"
    print(f"[{utc_now()}] core SHA {stage} OK {sha[:16]}...", flush=True)
    return sha


def weights_dir():
    import ImmuneBuilder
    return Path(ImmuneBuilder.__file__).resolve().parent / "trained_model"


def weights_state():
    wd = weights_dir()
    out = {}
    for k in (1, 2, 3, 4):
        p = wd / f"antibody_model_{k}"
        rec = {"path": str(p), "exists": p.exists(),
               "bytes": int(p.stat().st_size) if p.exists() else 0}
        if p.exists() and p.stat().st_size > 10_000_000:
            try:
                rec["md5"] = md5_path(p)
            except Exception as e:  # noqa: BLE001
                rec["md5_error"] = f"{type(e).__name__}: {e}"
        out[f"antibody_model_{k}"] = rec
    return out


def _sequential_numbering(seqs, scheme="imgt", allowed_species=None):
    """Label-only sequential numbering shim: identical model input, no ANARCI."""
    return {ch: [((i + 1, " "), aa) for i, aa in enumerate(seqs[ch])] for ch in seqs}


def _init_worker(models):
    global _PREDICTOR, _MODELS
    import torch
    torch.set_num_threads(1)
    from ImmuneBuilder import ABodyBuilder2
    mod = importlib.import_module("ImmuneBuilder.ABodyBuilder2")
    mod.number_sequences = _sequential_numbering
    _MODELS = list(models)
    t0 = time.time()
    _PREDICTOR = ABodyBuilder2(model_ids=_MODELS)
    print(f"[worker {os.getpid()}] loaded models {_MODELS} in {time.time()-t0:.1f}s "
          f"device={_PREDICTOR.device}", flush=True)


def _predict_one(task):
    """task: (cohort, ab_id, vh, vl, outdir, done_models) -> record dict."""
    cohort, ab_id, vh, vl, outdir, done = task
    rec = {"cohort": cohort, "id": ab_id, "models": list(_MODELS)}
    try:
        if done and len(done) == len(_MODELS):
            rec.update({"status": "skipped_existing", "predict_seconds": 0.0})
            return rec
        t0 = time.time()
        ab = _PREDICTOR.predict({"H": vh, "L": vl})
        pred_s = time.time() - t0
        t1 = time.time()
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        saved = []
        for k, mid in enumerate(_MODELS):
            path = outdir / f"{ab_id}_model{mid}.pdb"
            tmp = str(path) + ".tmp"
            ab.save_single_unrefined(tmp, index=k)
            os.replace(tmp, path)
            saved.append({"model": int(mid), "path": str(path),
                          "bytes": int(os.path.getsize(path))})
        save_s = time.time() - t1
        try:
            errs = [float(x) for x in ab.error_estimates.mean(-1).cpu().numpy()]
            rank = [int(x) for x in ab.ranking]
        except Exception:  # noqa: BLE001
            errs, rank = None, None
        rec.update({
            "status": "ok", "predict_seconds": round(pred_s, 3),
            "save_seconds": round(save_s, 3),
            "n_atoms": int(ab.atoms[0].shape[0]),
            "model_mean_error": errs,
            "ranking": rank,
            "saved": saved,
        })
    except Exception as e:  # noqa: BLE001
        rec.update({"status": "error", "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc()[-2000:]})
    return rec


def build_tasks(cohorts, limit=None):
    tasks = []
    if "tg32" in cohorts:
        df = pd.read_csv(TG32_CSV)
        if limit:
            df = df.head(limit)
        for r in df.itertuples(index=False):
            tasks.append(("tg32", str(r.row_id), str(r.heavy).strip().upper(),
                          str(r.light).strip().upper(), str(PDB_DIR / "tg32")))
    if "gdpa3" in cohorts:
        df = pd.read_csv(GDPA3_CSV)
        if limit:
            df = df.head(limit)
        for r in df.itertuples(index=False):
            tasks.append(("gdpa3", str(r.antibody_name), str(r.vh_protein_sequence).strip().upper(),
                          str(r.vl_protein_sequence).strip().upper(), str(PDB_DIR / "gdpa3")))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="1,2,3,4")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cohorts", default="tg32,gdpa3")
    ap.add_argument("--limit", type=int, default=0, help="limit per cohort (testing only)")
    ap.add_argument("--only-ids", default="", help="comma-separated ids to run (testing only)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    models = [int(x) for x in args.models.split(",") if x.strip()]
    cohorts = [c.strip() for c in args.cohorts.split(",") if c.strip()]
    t_all = time.time()
    sha_start = core_check("start predict")
    OUT.mkdir(parents=True, exist_ok=True)

    ws = weights_state()
    print("weights:", json.dumps({k: v.get("bytes") for k, v in ws.items()}), flush=True)
    missing = [m for m in models
               if ws[f"antibody_model_{m}"]["bytes"] < 10_000_000]
    if missing:
        print(f"ERROR: weights missing for models {missing}; refusing to run", flush=True)
        sys.exit(2)

    import torch
    gpu = {"torch": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
           "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
           "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    print("gpu:", json.dumps(gpu), flush=True)

    tasks_all = build_tasks(cohorts, args.limit or None)
    if args.only_ids:
        ids = {x.strip() for x in args.only_ids.split(",") if x.strip()}
        tasks_all = [t for t in tasks_all if t[1] in ids]

    # resume: check per-model PDBs already present
    todo = []
    for (cohort, ab_id, vh, vl, outdir) in tasks_all:
        done = []
        for mid in models:
            p = Path(outdir) / f"{ab_id}_model{mid}.pdb"
            if p.exists() and p.stat().st_size > MIN_PDB_BYTES:
                done.append(mid)
        if len(done) == len(models):
            continue
        todo.append((cohort, ab_id, vh, vl, outdir, done))

    print(f"[predict] total={len(tasks_all)} pending={len(todo)} models={models} "
          f"workers={args.workers}", flush=True)
    records = []
    t0 = time.time()
    if todo:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        nw = max(1, min(args.workers, len(todo)))
        chunks = [todo[i::nw] for i in range(nw)]
        # spawn (not fork): the parent may query CUDA for the manifest, and forking
        # after a CUDA context exists crashes the child workers.
        with ProcessPoolExecutor(max_workers=nw, initializer=_init_worker,
                                 initargs=(tuple(models),),
                                 mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_predict_one, t) for ch in chunks for t in ch]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                records.append(r)
                if r["status"] == "error":
                    print(f"[predict] ERROR {r['cohort']} {r['id']}: {r.get('error')}", flush=True)
                elif i % 10 == 0 or i == len(futs):
                    print(f"[predict] {i}/{len(futs)} done ({time.time()-t0:.0f}s) "
                          f"last={r['cohort']} {r['id']} "
                          f"{r.get('predict_seconds')}s", flush=True)
    wall = time.time() - t0
    ok = [r for r in records if r["status"] == "ok"]
    errs = [r for r in records if r["status"] == "error"]
    secs = [float(r["predict_seconds"]) for r in ok if r.get("predict_seconds", 0) > 0]
    summary = {
        "generated_utc": utc_now(),
        "core_sha_start": sha_start,
        "core_sha_end": core_check("end predict"),
        "gpu": gpu,
        "models_requested": models,
        "workers": args.workers,
        "cohorts": cohorts,
        "n_tasks": len(tasks_all),
        "n_predicted_ok": len(ok),
        "n_skipped_existing": sum(1 for r in records if r["status"] == "skipped_existing"),
        "n_error": len(errs),
        "errors": [{"cohort": r["cohort"], "id": r["id"], "error": r.get("error")} for r in errs],
        "wall_seconds": round(wall, 1),
        "per_antibody_seconds": {
            "n": len(secs),
            "mean": float(np.mean(secs)) if secs else None,
            "median": float(np.median(secs)) if secs else None,
            "min": float(np.min(secs)) if secs else None,
            "max": float(np.max(secs)) if secs else None,
            "total_worker_seconds": float(np.sum(secs)) if secs else None,
        },
        "weights": ws,
        "pdb_dir": str(PDB_DIR),
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    # write prediction log (records for this invocation) and merge manifest
    log_path = OUT / "task_g3_predict_log.json"
    old = []
    if log_path.exists():
        try:
            old = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            old = []
    log_path.write_text(json.dumps({"generated_utc": utc_now(), "models": models,
                                    "cohorts": cohorts, "records": records}, indent=2),
                        encoding="utf-8")
    man_path = OUT / "task_g3_predict_manifest.json"
    man = {}
    if man_path.exists():
        try:
            man = json.loads(man_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            man = {}
    runs = man.get("runs", [])
    runs.append({"generated_utc": utc_now(), "models": models, "cohorts": cohorts,
                 "n_tasks": len(tasks_all), "n_predicted_ok": len(ok),
                 "n_skipped_existing": summary["n_skipped_existing"],
                 "n_error": len(errs), "workers": args.workers,
                 "wall_seconds": round(wall, 1),
                 "per_antibody_seconds": summary["per_antibody_seconds"],
                 "gpu": gpu, "weights": {k: {"bytes": v.get("bytes"), "md5": v.get("md5")}
                                          for k, v in ws.items()}})
    man.update({
        "task": "ECHO v6.3 FINAL GPU Task G3-A ABodyBuilder2 ensemble predictions",
        "generated_utc": utc_now(),
        "core": {"path": str(CORE), "sha256_start": sha_start,
                 "sha256_end": summary["core_sha_end"], "expected": CORE_SHA},
        "method": "ABodyBuilder2 (ImmuneBuilder 1.2), raw unrefined save_single_unrefined per model, "
                  "ANARCI bypassed via label-only sequential numbering shim",
        "weights_dir": str(weights_dir()),
        "weights": ws,
        "runs": runs,
        "pdb_dir": str(PDB_DIR),
        "tg32_csv": str(TG32_CSV),
        "gdpa3_csv": str(GDPA3_CSV),
    })
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps({k: summary[k] for k in
                                  ("n_tasks", "n_predicted_ok", "n_skipped_existing", "n_error",
                                   "wall_seconds", "per_antibody_seconds")}), flush=True)
    print(f"[predict] DONE in {time.time()-t_all:.1f}s; core SHA OK at end", flush=True)


if __name__ == "__main__":
    main()
