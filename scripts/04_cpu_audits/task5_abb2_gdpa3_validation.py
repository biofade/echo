#!/usr/bin/env python3
"""ECHO v6.3 NC-boost Task 5, optional Part 1b probe:
run ABodyBuilder2 single-model model_1 (raw unrefined, CPU ImmuneBuilder) on the
same deterministic 30-mAb GDPa3 subset used for the throughput benchmark, then
compare frozen-core ECHO v6.3 R_LSE_A (whole & CDR) with the EXISTING ABB3
GDPa3 structures (re-scored identically with scaffold standardisation).

Weights inspected (not used): antibody_model_1 61,050,011 B; model_2 122,737,747 B
(non-zero now); model_3 0 B; model_4 0 B -> 4-model ensemble unavailable; only
model_1 is used here (same shim as scripts/echo_v63_package/task2_tg32_3d_pk_immunebuilder.py).

Outputs:
  results/echo_v63_nc_boost/task5_abb2_gdpa3_validation.csv
  results/echo_v63_nc_boost/task5_abb2_gdpa3_summary.json
  results/echo_v63_nc_boost/abb2_gdpa3_pdbs/*.pdb
  results/echo_v63_nc_boost/task5_summary.json   (merged key part1b_abb2_gdpa3_probe)
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# must be set before numpy / torch import in this process
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, pearsonr as _pr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "echo_v63_nc_boost"
PDB_DIR = OUT / "abb2_gdpa3_pdbs"
PDB_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS = OUT / "PROGRESS_LOG.md"
SUMMARY = OUT / "task5_summary.json"
VAL_CSV = OUT / "task5_abb2_gdpa3_validation.csv"
VAL_JSON = OUT / "task5_abb2_gdpa3_summary.json"
PRED_JSON = OUT / "_task5_abb2_gdpa3_predict.json"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
BLIND = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63" / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES"
G3_CSV = BLIND / "phase1_gdpa3_scores.csv"
PRIOR_PATH = ROOT / "results" / "echo_v63" / "natural_prior_v63.json"
MEDIANS_PATH = ROOT / "results" / "echo_v63" / "phase3_scaffold_medians_v63.json"

sys.path.insert(0, str(ROOT / "scripts" / "echo_v63"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v5"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v4"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    line = f"- [{datetime.now().strftime('%H:%M:%S')}] task5-abb2 | {msg}"
    print(line, flush=True)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256_path(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def core_check(stage):
    sha = sha256_path(CORE)
    assert sha == CORE_SHA, f"core SHA mismatch at {stage}: {sha}"
    log(f"core SHA {stage} OK {sha[:16]}...{sha[-6:]}")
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


def update_summary(patch):
    cur = {}
    if SUMMARY.exists():
        try:
            cur = json.loads(SUMMARY.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    cur.update(patch)
    cur["generated_utc"] = utc_now()
    tmp = Path(str(SUMMARY) + ".tmp")
    tmp.write_text(json.dumps(clean(cur), indent=2), encoding="utf-8")
    tmp.replace(SUMMARY)


def select_30():
    from task5_consistency_and_throughput import _select_benchmark
    return _select_benchmark()


# ---------------------------------------------------------------------------
# ABodyBuilder2 model_1 prediction (4 worker processes, 1 torch thread each)
# ---------------------------------------------------------------------------
def _sequential_numbering(seqs, scheme="imgt", allowed_species=None):
    return {ch: [((i + 1, " "), aa) for i, aa in enumerate(seqs[ch])] for ch in seqs}


def _predict_chunk(tasks):
    import importlib
    import torch
    torch.set_num_threads(1)
    from ImmuneBuilder import ABodyBuilder2
    mod = importlib.import_module("ImmuneBuilder.ABodyBuilder2")
    mod.number_sequences = _sequential_numbering
    t0 = time.time()
    predictor = ABodyBuilder2(model_ids=[1])
    init_s = time.time() - t0
    out = []
    for name, vh, vl, path in tasks:
        rec = {"antibody_name": name, "pdb_path": path, "init_seconds": init_s}
        try:
            if os.path.exists(path) and os.path.getsize(path) > 10000:
                rec.update({"status": "skipped_existing", "seconds": 0.0,
                            "bytes": os.path.getsize(path)})
                out.append(rec)
                continue
            t1 = time.time()
            ab = predictor.predict({"H": vh, "L": vl})
            sec = time.time() - t1
            tmp = path + ".tmp"
            ab.save_single_unrefined(tmp, index=0)  # raw model_1 coords; NO OpenMM refinement
            os.replace(tmp, path)
            rec.update({"status": "ok", "seconds": float(sec), "bytes": os.path.getsize(path),
                        "n_atoms": int(ab.atoms[0].shape[0]), "ranking": [int(x) for x in ab.ranking],
                        "model_ids": [1]})
        except Exception as e:  # noqa: BLE001
            rec.update({"status": "error", "error": f"{type(e).__name__}: {e}"})
        out.append(rec)
    return out


def run_predictions(sel):
    tasks = []
    for r in sel.itertuples(index=False):
        name = str(r.antibody_name)
        tasks.append((name, str(r.vh_protein_sequence).strip().upper(),
                      str(r.vl_protein_sequence).strip().upper(),
                      str(PDB_DIR / f"{name}.pdb")))
    todo = [t for t in tasks if not (os.path.exists(t[3]) and os.path.getsize(t[3]) > 10000)]
    log(f"predict: total={len(tasks)} pending={len(todo)} workers=4 (model_1, raw unrefined)")
    results = []
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        nw = min(4, len(todo))
        chunks = [todo[i::nw] for i in range(nw)]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=nw) as ex:
            futs = [ex.submit(_predict_chunk, ch) for ch in chunks]
            for fut in futs:
                results.extend(fut.result())
        log(f"predict finished in {time.time()-t0:.1f}s; errors={sum(1 for r in results if r['status']=='error')}")
    for t in tasks:
        if not any(r["antibody_name"] == t[0] for r in results):
            results.append({"antibody_name": t[0], "pdb_path": t[3], "status": "skipped_existing",
                            "seconds": 0.0})
    errs = [r for r in results if r.get("status") == "error"]
    for r in errs:
        log(f"predict ERROR {r['antibody_name']}: {r.get('error')}")
    return results


# ---------------------------------------------------------------------------
# frozen-core ECHO scoring (scaffold standardisation on both ABB2 and ABB3)
# ---------------------------------------------------------------------------
def _align_pair(q, t, want_map=False):
    from Bio.Align import PairwiseAligner
    al = PairwiseAligner()
    al.mode = "global"
    al.match_score = 2
    al.mismatch_score = -1
    al.open_gap_score = -10
    al.extend_gap_score = -0.5
    q = str(q).strip().upper()
    t = str(t).strip().upper()
    if q == t:
        rec = {"identity": 1.0, "matches": len(q), "columns": len(q), "aligned": len(q)}
        return rec, ({i: i for i in range(len(q))} if want_map else None)
    aln = al.align(q, t)[0]
    counts = aln.counts()
    cols = int(aln.shape[1])
    rec = {"identity": float(counts.identities / cols) if cols else 0.0,
           "matches": int(counts.identities), "columns": cols, "aligned": int(counts.aligned)}
    qmap = None
    if want_map:
        qmap = {}
        for qb, tb in zip(aln.aligned[0], aln.aligned[1]):
            qs, qe, ts = int(qb[0]), int(qb[1]), int(tb[0])
            for k in range(qe - qs):
                qmap[qs + k] = ts + k
    return rec, qmap


def _cdr_mask(st, ranges, vh, vl, expand=1):
    seqs = {}
    for rec in st["recs"]:
        seqs.setdefault(str(rec["chain"]), []).append(str(rec["aa1"]))
    th = "".join(seqs.get("H", []))
    tl = "".join(seqs.get("L", []))
    import echo5_cdr as c5
    if th == vh and tl == vl:
        return c5.cdr_chains_mask(st, ranges, expand=expand), {"H": 1.0, "L": 1.0}, True
    _, mh = _align_pair(vh, th, want_map=True)
    _, ml = _align_pair(vl, tl, want_map=True)
    order = {}
    for i, rec in enumerate(st["recs"]):
        order.setdefault(str(rec["chain"]), []).append(i)
    mask = np.zeros(len(st["recs"]), bool)
    for cdr, (s, e) in ranges.items():
        ch = "H" if cdr.endswith(("-H1", "-H2", "-H3")) else "L"
        qmap = mh if ch == "H" else ml
        for q in range(max(0, int(s) - expand), min(len(qmap) - 1, int(e) + expand) + 1):
            if q in qmap:
                t = qmap[q]
                if 0 <= t < len(order.get(ch, [])):
                    mask[order[ch][t]] = True
    return mask, {"H": _align_pair(vh, th)[0]["identity"], "L": _align_pair(vl, tl)[0]["identity"]}, False


def score_echo_one(pdb_path, vh, vl, prior, medians, e6, c5, e4):
    t0 = time.perf_counter()
    st = e4.load_structure(str(pdb_path))
    ranges = c5.locate(vh, vl)
    cmask, ids, exact = _cdr_mask(st, ranges, vh, vl, expand=1)
    expo = e6.exposure_v61(st)
    ps = e6.protonation_v61(st, 7.4, 0.15, 298.15, True, expo, "HH")
    fc = e6.v63_fields(st, prior, env="PBS_74", cap_c_term=True, prot_mode="HH",
                       center_mask=cmask, expo=expo, prot_state=ps)
    fw = e6.v63_fields(st, prior, env="PBS_74", cap_c_term=True, prot_mode="HH",
                       expo=expo, prot_state=ps)
    rc = e6.standardize_scaffold(e6.stick_dict(fc), medians["cdr"], prior)
    rw = e6.standardize_scaffold(e6.stick_dict(fw), medians["whole"], prior)
    return {
        "n_res": int(len(st["recs"])), "n_cdr_res_expand1": int(cmask.sum()),
        "sequences_exact": bool(exact), "seq_identity_H": float(ids["H"]),
        "seq_identity_L": float(ids["L"]),
        "R_LSE_A_whole_scaf": float(rw["R_LSE_A_scaf"]),
        "R_LSE_A_cdr_scaf": float(rc["R_LSE_A_scaf"]),
        "R_anion_whole_scaf": float(rw["R_anion_scaf"]),
        "R_anion_cdr_scaf": float(rc["R_anion_scaf"]),
        "R_hyd_em_whole_scaf": float(rw["R_hyd_em_scaf"]),
        "R_self_em_whole_scaf": float(rw["R_self_em_scaf"]),
        "stick_anion_whole": float(fw["stick_anion"]),
        "seconds": float(time.perf_counter() - t0),
    }


def _auc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _boot_delta(y, a, b, n_boot=5000, seed=6305):
    rng = np.random.default_rng(seed)
    n = len(y)
    ba, bb, bd = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        va = _auc(yy, a[idx]); vb = _auc(yy, b[idx])
        ba.append(va); bb.append(vb); bd.append(va - vb)
    bd = np.asarray(bd)
    return {
        "abb2_auroc": float(_auc(y, a)), "abb3_auroc": float(_auc(y, b)),
        "delta_abb2_minus_abb3": float(_auc(y, a) - _auc(y, b)),
        "abb2_ci95": [float(np.quantile(ba, 0.025)), float(np.quantile(ba, 0.975))],
        "abb3_ci95": [float(np.quantile(bb, 0.025)), float(np.quantile(bb, 0.975))],
        "delta_ci95": [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        "n_boot_valid": int(len(bd)), "seed": int(seed),
        "p_two_sided": float(min(1.0, 2.0 * min((bd <= 0).mean(), (bd >= 0).mean()))),
    }


def main():
    t_all = time.time()
    sha_start = core_check("start abb2-gdpa3 probe")
    log("START optional Part 1b: ABodyBuilder2 model_1 on deterministic 30 GDPa3 mAbs")
    sel = select_30()
    names = sel["antibody_name"].astype(str).tolist()
    log("30 mAbs = throughput benchmark set: " + ", ".join(names[:5]) + ", ...")
    preds = run_predictions(sel)
    PRED_JSON.write_text(json.dumps(clean(preds), indent=2), encoding="utf-8")
    # weight inspection for the record
    wdir = Path(r"<PYTHON_HOME>\Python312\Lib\site-packages\ImmuneBuilder\trained_model")
    weights = {}
    try:
        for nm in [f"antibody_model_{i}" for i in (1, 2, 3, 4)]:
            p = wdir / nm
            weights[nm] = {"path": str(p), "exists": p.exists(),
                           "bytes": int(p.stat().st_size) if p.exists() else None}
    except Exception as e:  # noqa: BLE001
        weights["error"] = f"{type(e).__name__}: {e}"
    log("weights: " + ", ".join(f"{k}={v.get('bytes')}B" for k, v in weights.items() if isinstance(v, dict)))

    import echo63_core as e6
    import echo5_cdr as c5
    import echo4_core as e4
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    medians = json.loads(MEDIANS_PATH.read_text(encoding="utf-8"))

    # ABB3 = existing GDPa3 PDBs, re-scored identically (_scaf) for a fair same-scale comparison
    rows = []
    t0 = time.time()
    for r in sel.itertuples(index=False):
        name = str(r.antibody_name)
        vh = str(r.vh_protein_sequence).strip().upper()
        vl = str(r.vl_protein_sequence).strip().upper()
        a3 = score_echo_one(r.pdb_path, vh, vl, prior, medians, e6, c5, e4)
        abb2_pdb = PDB_DIR / f"{name}.pdb"
        if abb2_pdb.exists() and abb2_pdb.stat().st_size > 10000:
            a2 = score_echo_one(abb2_pdb, vh, vl, prior, medians, e6, c5, e4)
        else:
            a2 = None
        rows.append({
            "antibody_name": name, "multi_flag": r.multi_flag, "n_flags": r.n_flags,
            "abb3_pdb_path": str(r.pdb_path), "abb2_pdb_path": str(abb2_pdb),
            "abb2_pdb_exists": bool(a2 is not None),
            "abb3_R_LSE_A_whole_scaf": a3["R_LSE_A_whole_scaf"],
            "abb2_R_LSE_A_whole_scaf": a2["R_LSE_A_whole_scaf"] if a2 else np.nan,
            "abb3_R_LSE_A_cdr_scaf": a3["R_LSE_A_cdr_scaf"],
            "abb2_R_LSE_A_cdr_scaf": a2["R_LSE_A_cdr_scaf"] if a2 else np.nan,
            "abb3_R_anion_whole_scaf": a3["R_anion_whole_scaf"],
            "abb2_R_anion_whole_scaf": a2["R_anion_whole_scaf"] if a2 else np.nan,
            "abb3_R_hyd_em_whole_scaf": a3["R_hyd_em_whole_scaf"],
            "abb2_R_hyd_em_whole_scaf": a2["R_hyd_em_whole_scaf"] if a2 else np.nan,
            "abb3_R_self_em_whole_scaf": a3["R_self_em_whole_scaf"],
            "abb2_R_self_em_whole_scaf": a2["R_self_em_whole_scaf"] if a2 else np.nan,
            "abb3_published_PBS_HH_whole_R_LSE_A_jain": float(r.PBS_HH_whole_R_LSE_A_jain),
            "abb3_published_PBS_HH_cdr_R_LSE_A_jain": float(r.PBS_HH_cdr_R_LSE_A_jain),
            "abb2_sequences_exact": bool(a2["sequences_exact"]) if a2 else None,
            "abb2_seq_identity_H": float(a2["seq_identity_H"]) if a2 else None,
            "abb2_seq_identity_L": float(a2["seq_identity_L"]) if a2 else None,
            "abb2_n_res": int(a2["n_res"]) if a2 else None,
            "abb3_n_res": int(a3["n_res"]),
            "abb2_n_cdr_res_expand1": int(a2["n_cdr_res_expand1"]) if a2 else None,
            "abb3_n_cdr_res_expand1": int(a3["n_cdr_res_expand1"]),
            "abb2_score_seconds": round(float(a2["seconds"]), 3) if a2 else None,
            "abb3_score_seconds": round(float(a3["seconds"]), 3),
        })
    vdf = pd.DataFrame(rows)
    vdf.to_csv(VAL_CSV, index=False)
    log(f"scored {len(vdf)} ABB3 + {int(vdf['abb2_pdb_exists'].sum())} ABB2 PDBs in {time.time()-t0:.1f}s -> {VAL_CSV.relative_to(ROOT)}")

    ok = vdf[vdf["abb2_pdb_exists"]].copy()
    stats = {}
    for dom in ("whole", "cdr"):
        x = ok[f"abb2_R_LSE_A_{dom}_scaf"].astype(float).to_numpy()
        y = ok[f"abb3_R_LSE_A_{dom}_scaf"].astype(float).to_numpy()
        pr = pearsonr(x, y); sr = spearmanr(x, y)
        stats[f"R_LSE_A_{dom}"] = {
            "n": int(len(ok)), "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
            "spearman_rho": float(sr.statistic), "spearman_p": float(sr.pvalue),
            "abb2_mean": float(x.mean()), "abb3_mean": float(y.mean()),
            "abb2_sd": float(x.std(ddof=1)), "abb3_sd": float(y.std(ddof=1)),
            "mean_delta_abb2_minus_abb3": float((x - y).mean()),
            "sd_delta": float((x - y).std(ddof=1)),
        }
    for ax in ("anion_whole", "hyd_em_whole", "self_em_whole"):
        x = ok[f"abb2_R_{ax}_scaf"].astype(float).to_numpy()
        y = ok[f"abb3_R_{ax}_scaf"].astype(float).to_numpy()
        pr = pearsonr(x, y); sr = spearmanr(x, y)
        stats[f"R_{ax}"] = {"n": int(len(ok)), "pearson_r": float(pr.statistic),
                            "pearson_p": float(pr.pvalue), "spearman_rho": float(sr.statistic),
                            "spearman_p": float(sr.pvalue)}
    # multi-flag AUROC on this 30-mAb subset (descriptive; small n)
    lab = ok[ok["multi_flag"].notna()].copy()
    y = lab["multi_flag"].astype(int).to_numpy()
    auroc = {}
    for dom in ("whole", "cdr"):
        a = lab[f"abb2_R_LSE_A_{dom}_scaf"].astype(float).to_numpy()
        b = lab[f"abb3_R_LSE_A_{dom}_scaf"].astype(float).to_numpy()
        auroc[f"R_LSE_A_{dom}"] = _boot_delta(y, a, b, n_boot=5000, seed=6305 + (0 if dom == "whole" else 1))
    # cross-check: published ABB3 _jain (affine in raw score) gives same order as re-scored _scaf
    chk = {}
    for dom in ("whole", "cdr"):
        sa = spearmanr(ok[f"abb3_R_LSE_A_{dom}_scaf"], ok[f"abb3_published_PBS_HH_{dom}_R_LSE_A_jain"])
        chk[f"{dom}_scaffold_vs_published_jain_spearman"] = float(sa.statistic)
        chk[f"{dom}_scaffold_vs_published_jain_maxabs_z"] = float(
            np.max(np.abs((ok[f"abb3_R_LSE_A_{dom}_scaf"] - ok[f"abb3_R_LSE_A_{dom}_scaf"].mean()) /
                          ok[f"abb3_R_LSE_A_{dom}_scaf"].std(ddof=1) -
                          (ok[f"abb3_published_PBS_HH_{dom}_R_LSE_A_jain"] -
                           ok[f"abb3_published_PBS_HH_{dom}_R_LSE_A_jain"].mean()) /
                          ok[f"abb3_published_PBS_HH_{dom}_R_LSE_A_jain"].std(ddof=1))))
    pred_ok = [r for r in preds if r.get("status") == "ok"]
    pred_sec = [float(r["seconds"]) for r in pred_ok if r.get("seconds", 0) > 0]
    summary = {
        "generated_utc": utc_now(),
        "core_sha_start": sha_start,
        "core_sha_end": core_check("end abb2-gdpa3 probe"),
        "elapsed_s": round(time.time() - t_all, 1),
        "method": "ABodyBuilder2 single-model model_1, raw unrefined (no OpenMM), CPU ImmuneBuilder; sequential numbering shim (ANARCI bypass) copied from scripts/echo_v63_package/task2_tg32_3d_pk_immunebuilder.py",
        "subset": "same deterministic 30 GDPa3 mAbs as throughput benchmark (sorted antibody_name, unique(round(linspace(0,79,30))))",
        "n_subset": len(sel), "n_abb2_predicted_ok": int(len(pred_ok)),
        "n_abb2_scored": int(len(ok)),
        "prediction_seconds": {"n": len(pred_sec), "mean_s": float(np.mean(pred_sec)) if pred_sec else None,
                               "median_s": float(np.median(pred_sec)) if pred_sec else None,
                               "sd_s": float(np.std(pred_sec, ddof=1)) if len(pred_sec) > 1 else None,
                               "total_worker_s": float(np.sum(pred_sec)) if pred_sec else None,
                               "workers": 4},
        "weights_inspected": weights,
        "weights_note": "antibody_model_1 61,050,011 B and model_2 122,737,747 B are non-zero now; model_3/model_4 are 0 B. Only model_1 was loaded/used; the 4-model ensemble is NOT available and was not run.",
        "abb2_raw_unrefined_caveat": "ABB2 PDBs here are raw model_1 coordinates WITHOUT OpenMM refinement (the Jain137 ABB2 PDBs used in Part 1a were OpenMM-refined); disulfide geometry and relaxation differ, so absolute scores are not expected to match refined ABB2 or ABB3. Compare rank agreement only.",
        "correlations_abb2_vs_abb3_same_30": stats,
        "auroc_multi_flag_same_30": auroc,
        "abb3_rescore_vs_published_jain_check": chk,
        "files": {"validation_csv": str(VAL_CSV), "prediction_json": str(PRED_JSON), "pdb_dir": str(PDB_DIR)},
    }
    VAL_JSON.write_text(json.dumps(clean(summary), indent=2), encoding="utf-8")
    update_summary({"part1b_abb2_gdpa3_probe": summary})
    log("RESULTS Part 1b: " + json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                             for kk, vv in v.items() if kk in ("n", "pearson_r", "spearman_rho")}
                                         for k, v in stats.items()}))
    log("AUROC Part 1b: " + json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                           for kk, vv in v.items() if kk in ("abb2_auroc", "abb3_auroc", "delta_abb2_minus_abb3", "delta_ci95")}
                                       for k, v in auroc.items()}))
    log(f"DONE Part 1b in {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
