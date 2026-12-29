#!/usr/bin/env python3
"""ECHO v6.3 FINAL GPU Task G3-A: frozen-core scoring of ABodyBuilder2 ensemble frames.

For every PDB  results/echo_v63_gpu_final/task_g3_pred_pdbs/<cohort>/<id>_model<k>.pdb
this script computes the frozen ECHO v6.3 score exactly as pre-specified for the
v6.3 task-2 rescoring path:

  PBS_74 / HH / cap_c_term=True / POOL_FREE_JAIN_REF
  standardize_scaffold(sticks, phase3_scaffold_medians_v63[domain], natural_prior_v63)
  whole domain  = all residues
  CDR domain    = cdr_chains_mask mapped by alignment, expand=1 residue
  reported axes = R_LSE_A_scaf, R_anion_scaf, R_hyd_em_scaf, R_self_em_scaf
                  (+ R_LSE_B/C, H_NO_A, other phases as companions)

Outputs:
  task_g3_per_model_scores.csv      one row per (cohort, antibody, model)
  task_g3_score_summary.json        counts, timings, QC, core SHA start/end
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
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
PRIOR_PATH = ROOT / "results" / "echo_v63" / "natural_prior_v63.json"
MEDIANS_PATH = ROOT / "results" / "echo_v63" / "phase3_scaffold_medians_v63.json"

for _p in (ROOT / "scripts" / "echo_v63", ROOT / "scripts" / "echo_v5",
           ROOT / "scripts" / "echo_v4"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import echo63_core as e6  # noqa: E402
import echo5_cdr as c5  # noqa: E402
import echo4_core as e4  # noqa: E402

PHASES = ["anion", "hyd_em", "hyd_ww", "prot_em", "prot_ww", "self_em", "self_ww"]
AXES = ["R_LSE_A_scaf", "R_anion_scaf", "R_hyd_em_scaf", "R_self_em_scaf",
        "R_LSE_B_scaf", "R_LSE_C_scaf", "R_hyd_ww_scaf", "R_prot_em_scaf",
        "R_prot_ww_scaf", "R_self_ww_scaf", "H_NO_A_scaf", "P_fail_A_scaf"]

_PRIOR = None
_MEDIANS = None
_ALIGNER = None
_ALIGN_LOCK = None


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] g3-score | {msg}", flush=True)


def sha256_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def core_check(stage):
    sha = sha256_path(CORE)
    assert sha == CORE_SHA, f"core SHA mismatch at {stage}: {sha}"
    log(f"core SHA {stage} OK {sha[:16]}...")
    return sha


def seq_dict(st):
    seqs = {}
    for rec in st["recs"]:
        seqs.setdefault(str(rec["chain"]), []).append(str(rec["aa1"]))
    return {k: "".join(v) for k, v in seqs.items()}


def align_pair(q, t, want_map=False):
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


def cdr_mask_mapped(st, ranges, vh, vl, th, tl, expand=1):
    _, mh = align_pair(vh, th, want_map=True)
    _, ml = align_pair(vl, tl, want_map=True)
    chain_order = {}
    for i, rec in enumerate(st["recs"]):
        chain_order.setdefault(str(rec["chain"]), []).append(i)
    mask = np.zeros(len(st["recs"]), bool)
    for cdr, (s, e) in ranges.items():
        ch = "H" if cdr.endswith(("-H1", "-H2", "-H3")) else "L"
        qmap = mh if ch == "H" else ml
        for q in range(max(0, int(s) - expand), min(len(qmap) - 1, int(e) + expand) + 1):
            if q in qmap:
                t = qmap[q]
                if 0 <= t < len(chain_order.get(ch, [])):
                    mask[chain_order[ch][t]] = True
    return mask


def locate_ranges(vh, vl):
    """echo5_cdr.locate with a conservative motif fallback for CDR-L3.

    Two GDPa3 VL sequences lack the canonical FG[A-Z]G J-motif; echo5_cdr.locate
    raises IndexError there.  The fallback keeps the identical rule for every
    other CDR and uses the last 'FG' dipeptide as the L3 boundary instead.
    Returns (ranges, fallback_used).
    """
    try:
        return c5.locate(vh, vl), False
    except IndexError:
        pass
    out = {}
    m = list(re.finditer(r"WG[A-Z]G", vh))
    if not m:
        m = list(re.finditer(r"W[A-Z]{2}G", vh))
    w = m[-1]
    cc = list(re.finditer(r"[YF][YF]C", vh[:w.start()]))
    c = cc[-1].start() + 2 if cc else vh.rfind("C", 0, w.start())
    out["CDR-H3"] = (c + 1, w.start() - 1)
    ww = re.search(r"W[VILM]R", vh[28:])
    out["CDR-H1"] = (25, 28 + ww.start() - 3) if ww else (25, 32)
    le = vh.find("LE", 40)
    s = le + 6 if le >= 0 else 50
    j = s + 8
    while j < len(vh) - 2:
        if vh[j] == "Y":
            if vh[j + 1] == "Y":
                j += 1
            break
        j += 1
    e = j - 2
    if not (s + 6 <= e <= s + 11):
        e = s + 7
    out["CDR-H2"] = (s, e)
    # L3 fallback: canonical FG[A-Z]G / FG motifs may be mutated (e.g. IGLJ
    # FETGTK); then use the last F as the J-motif boundary (CDR-L3 = after
    # [YF][YF]C up to that F).
    m = list(re.finditer(r"FG[A-Z]G", vl)) or list(re.finditer(r"FG", vl))
    if m:
        f = m[-1]
    else:
        fs = list(re.finditer(r"F", vl))
        if not fs:
            raise ValueError("cannot locate CDR-L3 boundary in VL")
        f = fs[-1]
    cc = list(re.finditer(r"[YF][YF]C", vl[:f.start()]))
    cL = cc[-1].start() + 2 if cc else vl.rfind("C", 0, f.start())
    out["CDR-L3"] = (cL + 1, f.start() - 1)
    mm = re.search(r"LL", vl[35:])
    if mm:
        l2s = 35 + mm.start() + 4
    else:
        mmy = re.search(r"[LIFV]Y", vl[35:])
        l2s = 35 + mmy.end() if mmy else 49
    out["CDR-L2"] = (l2s, l2s + 2)
    cL1 = vl.rfind("C", 0, l2s)
    wl = re.search(r"W[YF][QL]", vl[cL1:l2s + 5])
    if wl is None:
        wl = re.search(r"W[YF]", vl[cL1:l2s + 5])
    if wl is None:
        wl = re.search(r"W", vl[cL1:l2s + 5])
    if wl is None:
        out["CDR-L1"] = (cL1 + 4, l2s - 7)
    else:
        out["CDR-L1"] = (cL1 + 4, cL1 + wl.start() - 3)
    return out, True


def _init(prior_path, medians_path):
    global _PRIOR, _MEDIANS
    _PRIOR = json.loads(Path(prior_path).read_text(encoding="utf-8"))
    _MEDIANS = json.loads(Path(medians_path).read_text(encoding="utf-8"))


def score_one(task):
    """task: (cohort, ab_id, model, pdb_path, vh, vl) -> dict."""
    cohort, ab_id, model, pdb_path, vh, vl = task
    t0 = time.time()
    try:
        st = e4.load_structure(pdb_path)
        sq = seq_dict(st)
        th = sq.get("H", "")
        tl = sq.get("L", "")
        ranges, locate_fb = locate_ranges(vh, vl)
        cmask = cdr_mask_mapped(st, ranges, vh, vl, th, tl, expand=1)
        expo = e6.exposure_v61(st)
        ps = e6.protonation_v61(st, 7.4, 0.15, 298.15, True, expo, "HH")
        fc = e6.v63_fields(st, _PRIOR, env="PBS_74", cap_c_term=True, prot_mode="HH",
                           center_mask=cmask, expo=expo, prot_state=ps)
        fw = e6.v63_fields(st, _PRIOR, env="PBS_74", cap_c_term=True, prot_mode="HH",
                           expo=expo, prot_state=ps)
        rc = e6.standardize_scaffold(e6.stick_dict(fc), _MEDIANS["cdr"], _PRIOR)
        rw = e6.standardize_scaffold(e6.stick_dict(fw), _MEDIANS["whole"], _PRIOR)
        rec = {"cohort": cohort, "id": ab_id, "model": int(model),
               "pdb_path": pdb_path,
               "pdb_bytes": int(os.path.getsize(pdb_path)),
               "n_res": int(len(st["recs"])),
               "n_res_H": int(len(th)), "n_res_L": int(len(tl)),
               "seq_H_exact": bool(th == vh), "seq_L_exact": bool(tl == vl),
               "n_cdr_res_expand1": int(cmask.sum()),
               "cdr_locate_fallback": bool(locate_fb),
               "n_disulfides": int(expo["is_disulfide"].sum() // 2),
               "tr_iters": int(fw["tr_iters"]),
               "tr_converged": bool(fw["tr_converged"]),
               "tr_maxerr": float(fw["tr_maxerr"]),
               "net_charge_cap": float(fw["net_charge"])}
        for dom, rr, f in (("whole", rw, fw), ("cdr", rc, fc)):
            for ax in AXES:
                rec[f"{dom}_{ax}"] = float(rr[ax])
            for ph in PHASES:
                rec[f"{dom}_stick_{ph}"] = float(f["stick_" + ph])
        rec["score_seconds"] = round(time.time() - t0, 3)
        rec["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        rec = {"cohort": cohort, "id": ab_id, "model": int(model),
               "pdb_path": pdb_path, "status": "error",
               "error": f"{type(e).__name__}: {e}",
               "traceback": traceback.format_exc()[-1500:],
               "score_seconds": round(time.time() - t0, 3)}
    return rec


def build_tasks(cohorts, models, limit=0):
    tasks, meta = [], {}
    if "tg32" in cohorts:
        df = pd.read_csv(TG32_CSV)
        if limit:
            df = df.head(limit)
        meta["tg32"] = len(df)
        for r in df.itertuples(index=False):
            tasks.append(("tg32", str(r.row_id), str(r.heavy).strip().upper(),
                          str(r.light).strip().upper(), r))
    if "gdpa3" in cohorts:
        df = pd.read_csv(GDPA3_CSV)
        if limit:
            df = df.head(limit)
        meta["gdpa3"] = len(df)
        for r in df.itertuples(index=False):
            tasks.append(("gdpa3", str(r.antibody_name), str(r.vh_protein_sequence).strip().upper(),
                          str(r.vl_protein_sequence).strip().upper(), r))
    out = []
    missing = []
    for cohort, ab_id, vh, vl, _ in tasks:
        for m in models:
            p = PDB_DIR / cohort / f"{ab_id}_model{m}.pdb"
            if p.exists() and p.stat().st_size > 5000:
                out.append((cohort, ab_id, m, str(p), vh, vl))
            else:
                missing.append(str(p))
    return out, missing, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="1")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--cohorts", default="tg32,gdpa3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT / "task_g3_per_model_scores.csv"))
    ap.add_argument("--summary", default=str(OUT / "task_g3_score_summary.json"))
    args = ap.parse_args()
    models = [int(x) for x in args.models.split(",") if x.strip()]
    cohorts = [c.strip() for c in args.cohorts.split(",") if c.strip()]

    t_all = time.time()
    sha_start = core_check("start score")
    _init(str(PRIOR_PATH), str(MEDIANS_PATH))
    prior_sha = sha256_path(PRIOR_PATH)
    medians_sha = sha256_path(MEDIANS_PATH)
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    med = json.loads(MEDIANS_PATH.read_text(encoding="utf-8"))
    log(f"prior sha {prior_sha[:12]}  medians sha {medians_sha[:12]}  "
        f"medians keys={sorted(med.keys())}")

    tasks, missing, meta = build_tasks(cohorts, models, args.limit)
    log(f"tasks={len(tasks)} missing_pdbs={len(missing)} models={models} workers={args.workers}")
    if missing:
        log(f"WARNING missing {len(missing)} PDBs e.g. {missing[:3]}")

    rows = []
    t0 = time.time()
    if tasks:
        from concurrent.futures import ProcessPoolExecutor
        nw = max(1, min(args.workers, len(tasks)))
        chunks = [tasks[i::nw] for i in range(nw)]
        with ProcessPoolExecutor(max_workers=nw, initializer=_init,
                                 initargs=(str(PRIOR_PATH), str(MEDIANS_PATH))) as ex:
            futs = [ex.submit(_score_chunk, ch) for ch in chunks]
            for i, fut in enumerate(futs, 1):
                rows.extend(fut.result())
                log(f"chunk {i}/{len(futs)} done ({time.time()-t0:.0f}s)")
    wall = time.time() - t0
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["cohort", "id", "model"]).reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    ok = df[df["status"] == "ok"] if len(df) else df
    errs = df[df["status"] != "ok"] if len(df) else df
    secs = ok["score_seconds"].astype(float).tolist() if len(ok) else []
    summary = {
        "generated_utc": utc_now(),
        "task": "ECHO v6.3 FINAL GPU Task G3-A: frozen-core V6.3 scoring of ABB2 ensemble frames",
        "core": {"path": str(CORE), "sha256_start": sha_start,
                 "sha256_end": core_check("end score"), "expected": CORE_SHA},
        "prior": {"path": str(PRIOR_PATH), "sha256": prior_sha},
        "medians": {"path": str(MEDIANS_PATH), "sha256": medians_sha,
                    "note": "POOL_FREE_JAIN_REF per-domain scaffold medians (whole, cdr)"},
        "settings": {"env": "PBS_74", "prot_mode": "HH", "cap_c_term": True,
                     "R_foot": 7.5, "dr": 2.0, "cdr_expand": 1,
                     "standardization": "R=(stick - phase3_scaffold_medians_v63[domain])/natural_prior_v63 sd; "
                                        "R_LSE_A = logsumexp(Set A=[anion,hyd_em,self_em])-log(3)"},
        "models": models, "cohorts": cohorts, "cohort_counts": meta,
        "n_tasks": len(tasks), "n_missing_pdb": len(missing),
        "n_rows": int(len(df)), "n_ok": int(len(ok)), "n_error": int(len(errs)),
        "errors": errs[["cohort", "id", "model", "error"]].to_dict("records") if len(errs) else [],
        "score_seconds": {"mean": float(np.mean(secs)) if secs else None,
                          "median": float(np.median(secs)) if secs else None,
                          "total_worker": float(np.sum(secs)) if secs else None,
                          "wall": round(wall, 1), "workers": args.workers},
        "qc": {
            "seq_H_exact_all": bool(ok["seq_H_exact"].astype(bool).all()) if len(ok) else None,
            "seq_L_exact_all": bool(ok["seq_L_exact"].astype(bool).all()) if len(ok) else None,
            "n_cdr_res_expand1_min": int(ok["n_cdr_res_expand1"].min()) if len(ok) else None,
            "n_cdr_res_expand1_max": int(ok["n_cdr_res_expand1"].max()) if len(ok) else None,
            "n_res_min": int(ok["n_res"].min()) if len(ok) else None,
            "n_res_max": int(ok["n_res"].max()) if len(ok) else None,
            "n_disulfides_min": int(ok["n_disulfides"].min()) if len(ok) else None,
            "tr_converged_frac": float(ok["tr_converged"].astype(bool).mean()) if len(ok) else None,
        },
        "out_csv": str(args.out),
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"WROTE {Path(args.out).name} rows={len(df)} ok={len(ok)} err={len(errs)} wall={wall:.1f}s")
    print("SUMMARY:", json.dumps({k: summary[k] for k in
                                  ("n_tasks", "n_rows", "n_ok", "n_error", "score_seconds", "qc")}), flush=True)


def _score_chunk(chunk):
    return [score_one(t) for t in chunk]


if __name__ == "__main__":
    main()
