#!/usr/bin/env python
"""ECHO v6.3 NC-boost Task 2: three-phase LSE ablation, phase correlations,
and zero-fit classical (net-charge / pI / SAP10) composites.

Outputs (only these two result files are written):
  results/echo_v63_nc_boost/task2_ablation_and_composite.csv
  results/echo_v63_nc_boost/task2_summary.json
and one progress line is appended to results/echo_v63_nc_boost/PROGRESS_LOG.md.

Design summary
--------------
1. Phase ablation.  The frozen ECHO Set-A operator is
       R_ECHO = log( mean_{c in A} exp(R_c) ) = logsumexp(R_c) - log|A|,
   with A = {anion, hyd_em, self_em}.  All 7 non-empty subsets of A are
   evaluated with the SAME operator (logsumexp - log|S|; singles = R_c).
   Components used are exactly the standardised R values that underlie the
   stored R_LSE_A in each cohort/domain (GDPa1/GDPa3: *_jain; Jain137:
   PBS74_nat_HH_* / R_*; Tg32: primary_plasma_310.15K_HH__*_scaf; SCOPe710:
   natural R_*).  We assert reconstruction of the stored R_LSE_A and report
   the maximum absolute difference.
   Higher R = higher risk-like developability risk (verified against
   multi_flag / rapid clearance / CL).

2. Phase correlations.  3x3 Spearman matrices of R_anion, R_hyd_em, R_self_em
   on SCOPe710 (n=710), Jain137 (n=137), GDPa1 (n=244), GDPa3 (n=80), and
   Tg32 (n=43, supplementary), whole and CDR (SCOPe only whole).

3. Zero-fit classical composites.  Fixed risk orientation (higher = worse)
   for all three classical inputs: net charge, pI, SAP10.  The direction was
   checked empirically in every cohort (raw AUROC > 0.5 for all three in all
   four cohorts).  Three formulas:
       Simple_Charge_SAP10_sum = 0.5*(zNC + zSAP10)
       Simple_Charge_SAP10_LSE = log(0.5*(exp(zNC) + exp(zSAP10)))
       Simple_pI_SAP10_sum     = 0.5*(zPI + zSAP10)
   under three label-free standardisations:
       scope710   : z = (x - mean_SCOPe710)/sd_SCOPe710 (external natural
                    reference; SCOPe710 net_charge, and pI/SAP10 recomputed
                    from the cached SCOPe PDBs with the same definitions).
       cohort_z   : within-source-cohort z (ddof=1); strict-unseen reuses the
                    z's computed on the full 244 GDPa1 cohort (label-free).
       cohort_rank: within-source-cohort percentile rank (rank-1)/(n-1),
                    used in place of z in the same three formulas
                    ("rank-sum"/"rank-LSE").  strict-unseen reuses the
                    full-cohort ranks.
   ECHO whole and ECHO CDR are compared with every composite by paired case
   bootstrap: delta = ECHO - composite (positive = ECHO stronger).

Bootstrap: 5,000 paired case (subject) resamples with replacement, seed
20261229; the same resample indices are used for all scores/domains within an
evaluation cohort x endpoint; percentile 95% CIs; delta p = two-sided paired
bootstrap sign p, floor 1/(B+1).  AUROC = Mann-Whitney with average ranks
(ties get the mean rank; 0.5 credit for tied positive/negative pairs);
Spearman = Pearson correlation of average ranks.  Score ties, including those
created by resampling with replacement, are handled by the same average-rank
rule in every draw.
"""
from __future__ import annotations

import os as _os

_os.environ.setdefault("OMP_NUM_THREADS", "2")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "2")
_os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from scipy.stats import spearmanr
from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "echo_v63", ROOT / "scripts" / "echo_v4",
           ROOT / "scripts" / "echo_v5", ROOT / "scripts" / "echo_ncs"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import echo63_core as e6  # noqa: E402

PKG = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63"
T1_PATH = PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "task1_modern_baselines_scores.csv"
G1_PATH = PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "phase1_gdpa1_scores.csv"
G3_PATH = PKG / "04_EXTERNAL_BLIND_AND_MODERN_BASELINES" / "phase1_gdpa3_scores.csv"
JAIN_PATH = ROOT / "results" / "echo_v63" / "phase2_jain137_v63.csv"
TG_PATH = PKG / "05_CROSS_SCAFFOLD_VHH_AND_3D_PK" / "task3_tg32_3d_scores.csv"
SCOPE_PATH = PKG / "03_LOCAL_BENCHMARKS_V63" / "natural_soluble_v63.csv"
SCOPE_MAN_PATH = ROOT / "results" / "echo_ncs" / "natural_soluble_manifest.csv"
SCOPE_PDB_DIR = Path(r"<LOCAL_PATH>/dsh\work\phase0_rem_polyreactivity\data\scope_1242\pdb")
T1_METRICS_QC = ROOT / "results" / "echo_v63_final" / "task1_metrics.csv"
T3_SUMMARY_QC = PKG / "05_CROSS_SCAFFOLD_VHH_AND_3D_PK" / "task3_summary.json"
OUT_CSV = ROOT / "results" / "echo_v63_nc_boost" / "task2_ablation_and_composite.csv"
OUT_JSON = ROOT / "results" / "echo_v63_nc_boost" / "task2_summary.json"
PROGRESS_LOG = ROOT / "results" / "echo_v63_nc_boost" / "PROGRESS_LOG.md"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA_EXPECTED = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"

SEED = 20261229
B = 5000
TOL = 1e-10
PHASES3 = ["anion", "hyd_em", "self_em"]

SUBSETS = [
    ("LSE_anion", ["anion"]),
    ("LSE_hyd_em", ["hyd_em"]),
    ("LSE_self_em", ["self_em"]),
    ("LSE_anion+hyd_em", ["anion", "hyd_em"]),
    ("LSE_anion+self_em", ["anion", "self_em"]),
    ("LSE_hyd_em+self_em", ["hyd_em", "self_em"]),
    ("LSE_anion+hyd_em+self_em", ["anion", "hyd_em", "self_em"]),
]
SUBSET_NAMES = [s[0] for s in SUBSETS]
FULL = "LSE_anion+hyd_em+self_em"
SINGLES = ["LSE_anion", "LSE_hyd_em", "LSE_self_em"]
PAIRS = ["LSE_anion+hyd_em", "LSE_anion+self_em", "LSE_hyd_em+self_em"]
LOO_LABEL = {
    "LSE_anion+hyd_em": "leave_out_self_em",
    "LSE_anion+self_em": "leave_out_hyd_em",
    "LSE_hyd_em+self_em": "leave_out_anion",
}

VARIANTS = ["scope710", "cohort_z", "cohort_rank"]
FORMULAS = ["Simple_Charge_SAP10_sum", "Simple_Charge_SAP10_LSE", "Simple_pI_SAP10_sum"]
COMP_NAMES = [f"{f}__{v}" for v in VARIANTS for f in FORMULAS]

EVAL_ORDER = ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3", "Jain137", "Tg32"]
BINARY_ENDPOINT = {
    "GDPa1_ALL": "multi_flag",
    "GDPa1_STRICT_UNSEEN": "multi_flag",
    "GDPa3": "multi_flag",
    "Jain137": "multi_flag",
    "Tg32": "rapid_cl_gt_5.4",
}
ENDPOINT_ORDER = {
    "GDPa1_ALL": [("multi_flag", "binary"), ("tier2_mean_z", "continuous")],
    "GDPa1_STRICT_UNSEEN": [("multi_flag", "binary"), ("tier2_mean_z", "continuous")],
    "GDPa3": [("multi_flag", "binary"), ("tier2_mean_z", "continuous")],
    "Jain137": [("multi_flag", "binary"), ("tier2_mean_z", "continuous")],
    "Tg32": [("rapid_cl_gt_5.4", "binary"), ("cl_ml_day_kg", "continuous")],
}
REQ_BIN = ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3", "Tg32"]
REQ_COMP = ["GDPa1_STRICT_UNSEEN", "GDPa3", "Tg32"]

TIER2_COLS = {
    "GDPa1": ["PR_Ova", "PR_CHO", "HIC", "SMAC", "AC-SINS_pH6.0", "AC-SINS_pH7.4"],
    "GDPa3": ["PR_Ova", "PR_CHO", "HIC", "SMAC"],
    "Jain137": ["HIC", "SMAC", "AC_SINS", "PSR", "BVP", "CIC", "ELISA"],
}

ROW_COLS = [
    "block", "dataset", "domain", "endpoint", "endpoint_kind", "feature",
    "feature_i", "feature_j", "family", "standardization", "metric", "n",
    "n_pos", "value", "ci_low", "ci_high", "p_two_sided", "ref_feature", "note",
]


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #
def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def progress(text: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"- {ts} | t2-ablation | {text}"
    print(line, flush=True)
    with open(PROGRESS_LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _new_row(**kw):
    row = {c: "" for c in ROW_COLS}
    row.update({"n": np.nan, "n_pos": np.nan, "value": np.nan, "ci_low": np.nan,
                "ci_high": np.nan, "p_two_sided": np.nan})
    row.update(kw)
    return row


def rank_rows(A):
    """Tie-aware average ranks along axis=1 (1-based), vectorised (task1 code)."""
    A = np.asarray(A, float)
    n = A.shape[1]
    order = np.argsort(A, axis=1, kind="stable")
    sa = np.take_along_axis(A, order, axis=1)
    is_start = np.ones_like(sa, dtype=bool)
    is_start[:, 1:] = sa[:, 1:] != sa[:, :-1]
    pos = np.arange(n)[None, :]
    starts = np.where(is_start, pos, 0)
    starts = np.maximum.accumulate(starts, axis=1)
    ns = np.where(is_start, pos, n)
    cand = np.full_like(ns, n)
    cand[:, :-1] = ns[:, 1:]
    nxt = np.minimum.accumulate(cand[:, ::-1], axis=1)[:, ::-1]
    ends = nxt - 1
    avg = (starts + ends) / 2.0 + 1.0
    out = np.empty_like(avg)
    np.put_along_axis(out, order, avg, axis=1)
    return out


def corr_rows(A, Bm):
    """Row-wise Pearson between A and Bm (both (n_draws, n))."""
    A = np.atleast_2d(A)
    Bm = np.atleast_2d(Bm)
    ac = A - A.mean(axis=1, keepdims=True)
    bc = Bm - Bm.mean(axis=1, keepdims=True)
    num = (ac * bc).sum(axis=1)
    den = np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def auroc_from_ranks(xr, y):
    """AUROC with average ranks; xr (n,) or (B,n); y (n,) or (B,n) binary."""
    xr = np.atleast_2d(xr)
    y = np.atleast_2d(y)
    npos = y.sum(axis=1)
    nneg = y.shape[1] - npos
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = ((xr * y).sum(axis=1) - npos * (npos + 1) / 2.0) / (npos * nneg)
    return np.where((npos > 0) & (nneg > 0), auc, np.nan)


def ci95(boot):
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    if len(b) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def delta_stats(obs1, boot1, obs2, boot2):
    """delta = obs1 - obs2 (paired); percentile CI; two-sided bootstrap sign p."""
    d_obs = float(obs1) - float(obs2)
    d_b = np.asarray(boot1, float) - np.asarray(boot2, float)
    d_b = d_b[np.isfinite(d_b)]
    lo, hi = np.percentile(d_b, [2.5, 97.5])
    p = 2.0 * min(float(np.mean(d_b <= 0)), float(np.mean(d_b >= 0)))
    p = min(1.0, max(p, 1.0 / (B + 1)))
    return d_obs, float(lo), float(hi), float(p)


# --------------------------------------------------------------------------- #
# SCOPe 710 classical reference (pI from sequence; SAP10 from cached PDBs)
# --------------------------------------------------------------------------- #
def _atom_sap(st, sasa_atom, R):
    """Legacy ECHO v3/v4 SAP operationalisation (read-only copy of definition)."""
    coords = np.asarray(st["coords"], float)
    els = np.asarray(st["elements"], object)
    radii = np.asarray(st["radii"], float)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(R, output_type="ndarray")
    h = np.where(np.isin(els, ["C", "S"]), 1.0,
                 np.where(np.isin(els, ["N", "O"]), -1.0, 0.0))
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


def _sap10_one(task):
    """SCOPe domain SAP10 worker (same operationalisation as blind classical)."""
    sid = str(task["sid"])
    try:
        path = SCOPE_PDB_DIR / f"{str(task['pdb']).upper()}.pdb"
        st = e6.load_structure(path, chain_ids=[str(task["chain"])],
                               domain_chain=str(task["chain"]),
                               domain_seq=str(task["sequence"]))
        sasa = e6.sasa_structure(st)
        s10 = _atom_sap(st, sasa["atom_sasa"], 10.0)
        surf = np.asarray(sasa["rsasa"]) >= 0.15
        return {"sid": sid, "status": "ok", "SAP10": float(_top_sap(s10["residue_sap"], surf)),
                "n_res": int(len(st["recs"])), "n_surface": int(surf.sum())}
    except Exception as exc:  # pragma: no cover - defensive
        return {"sid": sid, "status": "error", "error": f"{type(exc).__name__}: {exc}",
                "SAP10": float("nan")}


def build_scope(workers=4):
    """Load SCOPe710 natural table; compute pI + SAP10; return phase/classical/ref."""
    s = pd.read_csv(SCOPE_PATH)
    man = pd.read_csv(SCOPE_MAN_PATH)
    assert len(s) == 710
    sm = s[["sid"]].merge(man[["sid", "pdb", "chain", "sequence"]], on="sid",
                          how="left", validate="one_to_one")
    assert len(sm) == 710 and sm["sequence"].notna().all()
    assert sm["pdb"].astype(str).str.upper().tolist() == s["pdb"].astype(str).str.upper().tolist()
    assert sm["chain"].astype(str).tolist() == s["chain"].astype(str).tolist()
    assert SCOPE_PDB_DIR.exists(), SCOPE_PDB_DIR

    t0 = time.time()
    pi = np.array([float(IsoelectricPoint(str(x)).pi()) for x in sm["sequence"]], float)
    tasks = sm[["sid", "pdb", "chain", "sequence"]].to_dict("records")
    out = {}
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_sap10_one, x) for x in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            out[str(r["sid"])] = r
            if i % 100 == 0:
                print(f"[scope710] SAP10 {i}/710 ({time.time()-t0:.1f}s)", flush=True)
    errs = [sid for sid, r in out.items() if r.get("status") != "ok"]
    sap = np.array([float(out[str(sid)].get("SAP10", np.nan)) for sid in sm["sid"]], float)
    n_ok = int(np.isfinite(sap).sum())
    if errs:
        print(f"[scope710] SAP10 errors: {len(errs)}; first={errs[:5]}", flush=True)
    assert n_ok >= 700, f"SCOPe SAP10 failed: only {n_ok}/710"

    sco = s.copy()
    sco["pI"] = pi
    sco["SAP10"] = sap
    ref = {}
    for key, v in [("net_charge", sco["net_charge"].to_numpy(float)),
                   ("pI", sco["pI"].to_numpy(float)),
                   ("SAP10", sco["SAP10"].to_numpy(float))]:
        vv = v[np.isfinite(v)]
        ref[key] = {"mean": float(vv.mean()), "sd": float(vv.std(ddof=1)),
                    "n": int(len(vv)), "min": float(vv.min()), "max": float(vv.max()),
                    "p05": float(np.percentile(vv, 5)), "p95": float(np.percentile(vv, 95))}
    phase = {"whole": {"anion": s["R_anion"].to_numpy(float),
                       "hyd_em": s["R_hyd_em"].to_numpy(float),
                       "self_em": s["R_self_em"].to_numpy(float),
                       "LSE_A": s["R_LSE_A_nat"].to_numpy(float)}}
    return {"frame": sco, "phase": phase, "ref": ref, "sap_n_ok": n_ok,
            "sap_errors": errs, "pI_time_seconds": float(time.time() - t0)}


# --------------------------------------------------------------------------- #
# build evaluation cohorts
# --------------------------------------------------------------------------- #
def _a(df, col):
    return np.asarray(pd.to_numeric(df[col], errors="coerce"), float)


def _phase_blind(src, dom):
    return {
        "anion": _a(src, f"PBS_HH_{dom}_R_anion_jain"),
        "hyd_em": _a(src, f"PBS_HH_{dom}_R_hyd_em_jain"),
        "self_em": _a(src, f"PBS_HH_{dom}_R_self_em_jain"),
        "LSE_A": _a(src, f"PBS_HH_{dom}_R_LSE_A_jain"),
    }


def _phase_jain(j, dom):
    pre = "" if dom == "whole" else "cdr_"
    return {
        "anion": _a(j, pre + "R_anion"),
        "hyd_em": _a(j, pre + "R_hyd_em"),
        "self_em": _a(j, pre + "R_self_em"),
        "LSE_A": _a(j, pre + "R_LSE_A"),
    }


def _phase_tg(t3, dom):
    pre = f"primary_plasma_310.15K_HH__{dom}__"
    return {
        "anion": _a(t3, pre + "R_anion_scaf"),
        "hyd_em": _a(t3, pre + "R_hyd_em_scaf"),
        "self_em": _a(t3, pre + "R_self_em_scaf"),
        "LSE_A": _a(t3, pre + "R_LSE_A_scaf"),
    }


def _tier2_mean_z(d, cols):
    zs = []
    for c in cols:
        v = _a(d, c)
        mu = float(np.nanmean(v))
        sd = float(np.nanstd(v, ddof=1))
        assert np.isfinite(mu) and np.isfinite(sd) and sd > 0
        zs.append((v - mu) / sd)
    Z = np.column_stack(zs)
    mn = np.nanmean(Z, axis=1)
    return mn


def _mk_cohort(source, ids, phase, classical, y, parent_idx=None):
    return {"source": source, "ids": np.asarray(ids).astype(str), "phase": phase,
            "classical": classical, "y": y, "parent_idx": parent_idx}


def _subset_cohort(parent, mask, source):
    idx = np.where(mask)[0]
    out = {"source": source, "ids": parent["ids"][idx],
           "phase": {dom: {k: v[idx] for k, v in dd.items()} for dom, dd in parent["phase"].items()},
           "classical": {k: v[idx] for k, v in parent["classical"].items()},
           "y": {k: v[idx] for k, v in parent["y"].items()},
           "parent_idx": idx}
    return out


def build_cohorts():
    t1 = pd.read_csv(T1_PATH, low_memory=False)
    g1 = pd.read_csv(G1_PATH, low_memory=False)
    g3 = pd.read_csv(G3_PATH, low_memory=False)
    j = pd.read_csv(JAIN_PATH, low_memory=False)
    t3 = pd.read_csv(TG_PATH, low_memory=False)
    coh = {}

    # ---- GDPa1 (244 rows; 242 evaluable multi_flag) ----
    d = t1[t1["dataset"] == "GDPa1"].reset_index(drop=True)
    src = g1.reset_index(drop=True)
    assert len(d) == len(src) == 244
    assert np.array_equal(d["antibody_id"].astype(str).to_numpy(),
                          src["antibody_id"].astype(str).to_numpy())
    parent = _mk_cohort(
        "GDPa1", d["antibody_id"].to_numpy(),
        {dom: _phase_blind(src, dom) for dom in ["whole", "cdr"]},
        {"net_charge": _a(d, "net_charge_pH74"), "pI": _a(d, "pI"), "SAP10": _a(d, "SAP_R10")},
        {"multi_flag": _a(d, "multi_flag"),
         "tier2_mean_z": _tier2_mean_z(d, TIER2_COLS["GDPa1"])},
    )
    coh["GDPa1_ALL"] = parent
    strict_mask = d["strict_unseen"].astype(bool).to_numpy()
    coh["GDPa1_STRICT_UNSEEN"] = _subset_cohort(parent, strict_mask, "GDPa1")

    # ---- GDPa3 (80) ----
    d = t1[t1["dataset"] == "GDPa3"].reset_index(drop=True)
    src = g3.reset_index(drop=True)
    assert len(d) == len(src) == 80
    assert np.array_equal(d["antibody_id"].astype(str).to_numpy(),
                          src["antibody_id"].astype(str).to_numpy())
    coh["GDPa3"] = _mk_cohort(
        "GDPa3", d["antibody_id"].to_numpy(),
        {dom: _phase_blind(src, dom) for dom in ["whole", "cdr"]},
        {"net_charge": _a(d, "net_charge_pH74"), "pI": _a(d, "pI"), "SAP10": _a(d, "SAP_R10")},
        {"multi_flag": _a(d, "multi_flag"),
         "tier2_mean_z": _tier2_mean_z(d, TIER2_COLS["GDPa3"])},
    )

    # ---- Jain137 (137) ----
    d = t1[t1["dataset"] == "Jain137"].reset_index(drop=True)
    assert len(d) == len(j) == 137
    assert np.array_equal(d["antibody_id"].astype(str).to_numpy(),
                          j["antibody"].astype(str).to_numpy())
    coh["Jain137"] = _mk_cohort(
        "Jain137", d["antibody_id"].to_numpy(),
        {dom: _phase_jain(j, dom) for dom in ["whole", "cdr"]},
        {"net_charge": _a(d, "net_charge_pH74"), "pI": _a(d, "pI"), "SAP10": _a(d, "SAP_R10")},
        {"multi_flag": _a(d, "multi_flag"),
         "tier2_mean_z": _tier2_mean_z(d, TIER2_COLS["Jain137"])},
    )

    # ---- Tg32 (43; rapid CL 26 pos) ----
    coh["Tg32"] = _mk_cohort(
        "Tg32", t3["heavy"].astype(str).to_numpy() + "|" + t3["light"].astype(str).to_numpy(),
        {dom: _phase_tg(t3, dom) for dom in ["whole", "cdr"]},
        {"net_charge": _a(t3, "net_charge"), "pI": _a(t3, "pI"), "SAP10": _a(t3, "SAP10")},
        {"rapid_cl_gt_5.4": _a(t3, "rapid_cl_gt_5.4"),
         "cl_ml_day_kg": _a(t3, "cl_ml_day_kg")},
    )
    return coh


# --------------------------------------------------------------------------- #
# standardisations + composites
# --------------------------------------------------------------------------- #
def add_normalisations(coh, scope_ref):
    for ds in ["GDPa1_ALL", "GDPa3", "Jain137", "Tg32"]:
        C = coh[ds]
        raw = C["classical"]
        n = len(C["ids"])
        norm = {
            "scope710": {k: (v - scope_ref[k]["mean"]) / scope_ref[k]["sd"] for k, v in raw.items()},
            "cohort_z": {k: (v - v.mean()) / v.std(ddof=1) for k, v in raw.items()},
            "cohort_rank": {k: (rank_rows(v[None, :])[0] - 1.0) / (n - 1.0) for k, v in raw.items()},
        }
        C["norm"] = norm
    # strict-unseen inherits full-GDPa1 normalisation (label-free, no refit on subset)
    C = coh["GDPa1_STRICT_UNSEEN"]
    P = coh["GDPa1_ALL"]
    idx = C["parent_idx"]
    C["norm"] = {var: {k: v[idx] for k, v in d.items()} for var, d in P["norm"].items()}
    for ds in EVAL_ORDER:
        make_composites(coh[ds])
    return coh


def make_composites(C):
    comp = {}
    for var in VARIANTS:
        nrm = C["norm"][var]
        zc, zp, zs = nrm["net_charge"], nrm["pI"], nrm["SAP10"]
        comp[f"Simple_Charge_SAP10_sum__{var}"] = 0.5 * (zc + zs)
        comp[f"Simple_Charge_SAP10_LSE__{var}"] = logsumexp(
            np.column_stack([zc, zs]), axis=1) - math.log(2.0)
        comp[f"Simple_pI_SAP10_sum__{var}"] = 0.5 * (zp + zs)
    C["composites"] = comp
    return comp


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def subset_lse(phase_arrays, cols):
    M = np.column_stack([phase_arrays[c] for c in cols])
    return logsumexp(M, axis=1) - math.log(len(cols))


def _prepare_ctx(y, kind, rng):
    mask = np.isfinite(y)
    n = int(mask.sum())
    ym = np.asarray(y, float)[mask]
    idx = rng.integers(0, n, size=(B, n))
    ctx = {"mask": mask, "n": n, "ym": ym, "idx": idx, "kind": kind,
           "n_pos": int(ym.sum()) if kind == "binary" else np.nan}
    if kind == "binary":
        ctx["yb"] = ym[idx].astype(float)
    else:
        ctx["yr"] = rank_rows(ym[None, :])[0]
        ctx["ybr"] = rank_rows(ym[idx])
    return ctx


def eval_metric(xm, ctx):
    """Return (observed metric, bootstrap draws)."""
    xm = np.asarray(xm, float)
    xr = rank_rows(xm[None, :])[0]
    xbr = rank_rows(xm[ctx["idx"]])
    if ctx["kind"] == "binary":
        obs = float(auroc_from_ranks(xr, ctx["ym"])[0])
        boot = auroc_from_ranks(xbr, ctx["yb"])
    else:
        obs = float(corr_rows(xr[None, :], ctx["yr"][None, :])[0])
        boot = corr_rows(xbr, ctx["ybr"])
    return obs, np.asarray(boot, float)


def run_ablation_and_composites(coh):
    rows = []
    OBS = {}
    BOOT = {}
    rng = np.random.default_rng(SEED)
    for ds in EVAL_ORDER:
        C = coh[ds]
        for ep, kind in ENDPOINT_ORDER[ds]:
            ctx = _prepare_ctx(C["y"][ep], kind, rng)
            mask = ctx["mask"]
            n = ctx["n"]
            npos = ctx["n_pos"]
            mname = "auroc" if kind == "binary" else "spearman"
            # ---- 7 LSE phase subsets, whole and CDR ----
            for dom in ["whole", "cdr"]:
                arrs = C["phase"][dom]
                for feat, cols in SUBSETS:
                    xm = subset_lse(arrs, cols)[mask]
                    assert np.isfinite(xm).all(), (ds, ep, dom, feat)
                    obs, boot = eval_metric(xm, ctx)
                    OBS[(ds, ep, dom, feat)] = obs
                    BOOT[(ds, ep, dom, feat)] = boot
                    lo, hi = ci95(boot)
                    rows.append(_new_row(
                        block="phase_ablation", dataset=ds, domain=dom, endpoint=ep,
                        endpoint_kind=kind, feature=feat, family="phase_lse_subset",
                        standardization="na", metric=mname, n=n, n_pos=npos,
                        value=obs, ci_low=lo, ci_high=hi,
                        ref_feature=FULL if feat != FULL else "",
                        note=("LSE subset; " + ("full Set-A reference" if feat == FULL
                                                else f"leave-one-out ({LOO_LABEL[feat]})" if feat in PAIRS
                                                else "single phase"))))
                # paired deltas vs full (delta = subset - full; negative = subset worse)
                for feat, fcols in SUBSETS:
                    if feat == FULL:
                        continue
                    d_obs, d_lo, d_hi, dp = delta_stats(
                        OBS[(ds, ep, dom, feat)], BOOT[(ds, ep, dom, feat)],
                        OBS[(ds, ep, dom, FULL)], BOOT[(ds, ep, dom, FULL)])
                    rows.append(_new_row(
                        block="phase_ablation", dataset=ds, domain=dom, endpoint=ep,
                        endpoint_kind=kind, feature=feat, family="phase_lse_subset",
                        standardization="na", metric=f"delta_{mname}_vs_full",
                        n=n, n_pos=npos, value=d_obs, ci_low=d_lo, ci_high=d_hi,
                        p_two_sided=dp, ref_feature=FULL,
                        note="delta = subset - full; negative = subset weaker than full"))

            # ---- 9 simple composites (classical-only; evaluated once, compared to whole & CDR ECHO) ----
            for comp in COMP_NAMES:
                xm = C["composites"][comp][mask]
                assert np.isfinite(xm).all(), (ds, ep, comp)
                obs, boot = eval_metric(xm, ctx)
                OBS[(ds, ep, "comp", comp)] = obs
                BOOT[(ds, ep, "comp", comp)] = boot
                lo, hi = ci95(boot)
                var = comp.rsplit("__", 1)[1]
                rows.append(_new_row(
                    block="composite_head_to_head", dataset=ds, domain="whole",
                    endpoint=ep, endpoint_kind=kind, feature=comp,
                    family="simple_composite", standardization=var, metric=mname,
                    n=n, n_pos=npos, value=obs, ci_low=lo, ci_high=hi,
                    ref_feature="", note="classical composite (whole-sequence features)"))
                for dom in ["whole", "cdr"]:
                    d_obs, d_lo, d_hi, dp = delta_stats(
                        OBS[(ds, ep, dom, FULL)], BOOT[(ds, ep, dom, FULL)], obs, boot)
                    rows.append(_new_row(
                        block="composite_head_to_head", dataset=ds, domain=dom,
                        endpoint=ep, endpoint_kind=kind, feature=comp,
                        family="simple_composite", standardization=var,
                        metric=f"delta_{mname}_vs_echo_{dom}", n=n, n_pos=npos,
                        value=d_obs, ci_low=d_lo, ci_high=d_hi, p_two_sided=dp,
                        ref_feature=f"ECHO_{dom}_R_LSE_A",
                        note=f"delta = ECHO {dom} - composite; positive = ECHO stronger"))
            print(f"[eval] {ds} {ep} ({n} rows, {npos if kind=='binary' else '-'} pos) done "
                  f"{time.time()-T0:.1f}s", flush=True)
    return rows, OBS, BOOT


def run_correlations(scope, coh):
    rows = []
    mats = {}
    specs = [
        ("SCOPe710", scope["phase"], ["whole"]),
        ("Jain137", coh["Jain137"]["phase"], ["whole", "cdr"]),
        ("GDPa1", coh["GDPa1_ALL"]["phase"], ["whole", "cdr"]),
        ("GDPa3", coh["GDPa3"]["phase"], ["whole", "cdr"]),
        ("Tg32", coh["Tg32"]["phase"], ["whole", "cdr"]),
    ]
    names = ["R_anion", "R_hyd_em", "R_self_em"]
    keys = ["anion", "hyd_em", "self_em"]
    rng = np.random.default_rng(SEED + 1000)
    for ds, phase, doms in specs:
        n = len(phase[doms[0]]["anion"])
        idx = rng.integers(0, n, size=(B, n))
        for dom in doms:
            raw = {nm: phase[dom][k] for nm, k in zip(names, keys)}
            for nm in names:
                assert np.isfinite(raw[nm]).all(), (ds, dom, nm)
            rk_obs = {nm: rank_rows(raw[nm][None, :])[0] for nm in names}
            rk_boot = {nm: rank_rows(raw[nm][idx]) for nm in names}
            mat = np.full((3, 3), np.nan)
            for i in range(3):
                for j in range(3):
                    ni, nj = names[i], names[j]
                    if i == j:
                        rho, lo, hi, p = 1.0, 1.0, 1.0, 0.0
                        note = "diagonal (by definition)"
                    else:
                        rho = float(corr_rows(rk_obs[ni][None, :], rk_obs[nj][None, :])[0])
                        b = corr_rows(rk_boot[ni], rk_boot[nj])
                        lo, hi = ci95(b)
                        p = float(spearmanr(raw[ni], raw[nj]).pvalue)
                        note = "Spearman rho (average ranks); CI = 5000 case bootstrap; p = scipy two-sided"
                    mat[i, j] = rho
                    rows.append(_new_row(
                        block="phase_correlation", dataset=ds, domain=dom,
                        endpoint="na", endpoint_kind="na", feature=f"{ni}|{nj}",
                        feature_i=ni, feature_j=nj, family="phase_correlation",
                        standardization="na", metric="spearman", n=n,
                        value=rho, ci_low=lo, ci_high=hi, p_two_sided=p,
                        ref_feature="", note=note))
            off = [mat[i, j] for i in range(3) for j in range(3) if i != j]
            mats.setdefault(ds, {})[dom] = {
                "order": names,
                "matrix": [[float(x) for x in r] for r in mat],
                "offdiag_min": float(np.min(off)), "offdiag_max": float(np.max(off)),
                "rho_anion_hyd_em": float(mat[0, 1]),
                "rho_anion_self_em": float(mat[0, 2]),
                "rho_hyd_em_self_em": float(mat[1, 2]),
                "n": n,
            }
            print(f"[corr] {ds} {dom} n={n} rho(A,H)={mat[0,1]:+.3f} rho(A,S)={mat[0,2]:+.3f} "
                  f"rho(H,S)={mat[1,2]:+.3f}", flush=True)
    return rows, mats


# --------------------------------------------------------------------------- #
# summary builders
# --------------------------------------------------------------------------- #
def _q(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    return q


def _one(df, **kw):
    q = _q(df, **kw)
    assert len(q) == 1, (kw, len(q))
    return q.iloc[0]


def build_summary(df, coh, scope, mats, rec, orient, elapsed, core_sha_start, core_sha_end):
    # ---------------- cohort info ----------------
    cohort_info = {}
    for ds in EVAL_ORDER:
        C = coh[ds]
        ep_b = BINARY_ENDPOINT[ds]
        yb = C["y"][ep_b]
        cohort_info[ds] = {
            "source_cohort": C["source"],
            "n_rows": int(len(C["ids"])),
            "binary_endpoint": ep_b,
            "n_evaluable_binary": int(np.isfinite(yb).sum()),
            "n_pos_binary": int(np.nansum(yb)),
            "endpoints": {
                ep: {"kind": kind,
                     "n_evaluable": int(np.isfinite(C["y"][ep]).sum()),
                     "n_pos": int(np.nansum(C["y"][ep])) if kind == "binary" else None}
                for ep, kind in ENDPOINT_ORDER[ds]
            },
        }
    # sanity: required n's
    assert cohort_info["GDPa1_ALL"]["n_evaluable_binary"] == 242
    assert cohort_info["GDPa1_STRICT_UNSEEN"]["n_evaluable_binary"] == 110
    assert cohort_info["GDPa3"]["n_evaluable_binary"] == 80
    assert cohort_info["Tg32"]["n_evaluable_binary"] == 43
    assert cohort_info["Tg32"]["n_pos_binary"] == 26

    # ---------------- phase ablation ----------------
    abl_per = {}
    for ds in EVAL_ORDER:
        abl_per[ds] = {}
        for ep, kind in ENDPOINT_ORDER[ds]:
            mname = "auroc" if kind == "binary" else "spearman"
            dd = {"endpoint_kind": kind, "endpoint": ep}
            for dom in ["whole", "cdr"]:
                fmap = {}
                for feat in SUBSET_NAMES:
                    b = _one(df, block="phase_ablation", dataset=ds, domain=dom,
                             endpoint=ep, feature=feat, metric=mname)
                    item = {"value": float(b.value), "ci_low": float(b.ci_low),
                            "ci_high": float(b.ci_high)}
                    if feat != FULL:
                        d = _one(df, block="phase_ablation", dataset=ds, domain=dom,
                                 endpoint=ep, feature=feat, metric=f"delta_{mname}_vs_full")
                        item.update({"delta_vs_full": float(d.value),
                                     "delta_ci_low": float(d.ci_low),
                                     "delta_ci_high": float(d.ci_high),
                                     "p_delta": float(d.p_two_sided)})
                    fmap[feat] = item
                dd[dom] = fmap
            abl_per[ds][ep] = dd

    def _mean_abl(dom):
        fmap = {}
        for feat in SUBSET_NAMES:
            vals, per_ds, deltas, delta_per_ds = [], {}, [], {}
            for ds in REQ_BIN:
                ep = BINARY_ENDPOINT[ds]
                r = abl_per[ds][ep][dom][feat]
                vals.append(r["value"]); per_ds[ds] = r["value"]
                if feat != FULL:
                    deltas.append(r["delta_vs_full"])
                    delta_per_ds[ds] = r["delta_vs_full"]
            item = {"mean_auroc": float(np.mean(vals)), "per_cohort_auroc": per_ds}
            if feat != FULL:
                item["mean_delta_vs_full"] = float(np.mean(deltas))
                item["per_cohort_delta_vs_full"] = delta_per_ds
                item["full_minus_subset_mean"] = float(-np.mean(deltas))
            fmap[feat] = item
        order = sorted(SUBSET_NAMES, key=lambda f: -fmap[f]["mean_auroc"])
        rank = []
        for i, f in enumerate(order, 1):
            x = {"rank": i, "feature": f, "mean_auroc": fmap[f]["mean_auroc"]}
            if f != FULL:
                x["mean_delta_vs_full"] = fmap[f]["mean_delta_vs_full"]
                x["full_minus_subset_mean"] = fmap[f]["full_minus_subset_mean"]
            rank.append(x)
        return fmap, rank

    mean_whole, rank_whole = _mean_abl("whole")
    mean_cdr, rank_cdr = _mean_abl("cdr")

    def _headline_abl(dom):
        fmap = mean_whole if dom == "whole" else mean_cdr
        best_single = max(SINGLES, key=lambda f: fmap[f]["mean_auroc"])
        worst_single = min(SINGLES, key=lambda f: fmap[f]["mean_auroc"])
        best_loo = max(PAIRS, key=lambda f: fmap[f]["mean_auroc"])
        worst_loo = min(PAIRS, key=lambda f: fmap[f]["mean_auroc"])
        full_mean = fmap[FULL]["mean_auroc"]
        n_beat = sum(1 for f in SUBSET_NAMES if f != FULL and fmap[f]["mean_auroc"] > full_mean)
        out = {
            "full_mean_auroc": full_mean,
            "full_rank_by_mean_auroc": 1 + sum(1 for f in SUBSET_NAMES if f != FULL and fmap[f]["mean_auroc"] > full_mean),
            "n_subsets_beating_full": int(n_beat),
            "subsets_beating_full": [f for f in SUBSET_NAMES if f != FULL and fmap[f]["mean_auroc"] > full_mean],
            "best_single_phase": {"feature": best_single, "mean_auroc": fmap[best_single]["mean_auroc"],
                                  "per_cohort_auroc": fmap[best_single]["per_cohort_auroc"],
                                  "mean_delta_vs_full": fmap[best_single]["mean_delta_vs_full"]},
            "worst_single_phase": {"feature": worst_single, "mean_auroc": fmap[worst_single]["mean_auroc"],
                                   "per_cohort_auroc": fmap[worst_single]["per_cohort_auroc"],
                                   "mean_delta_vs_full": fmap[worst_single]["mean_delta_vs_full"]},
            "best_loo": {"feature": best_loo, "loo_label": LOO_LABEL[best_loo],
                         "mean_auroc": fmap[best_loo]["mean_auroc"],
                         "per_cohort_auroc": fmap[best_loo]["per_cohort_auroc"],
                         "mean_delta_vs_full": fmap[best_loo]["mean_delta_vs_full"],
                         "full_minus_loo_mean": fmap[best_loo]["full_minus_subset_mean"],
                         "per_cohort_full_minus_loo": {
                             ds: float(-v) for ds, v in fmap[best_loo]["per_cohort_delta_vs_full"].items()},
                         "n_cohorts_full_gt_loo": int(sum(
                             v < 0 for v in fmap[best_loo]["per_cohort_delta_vs_full"].values()))},
            "worst_loo": {"feature": worst_loo, "loo_label": LOO_LABEL[worst_loo],
                          "mean_auroc": fmap[worst_loo]["mean_auroc"],
                          "per_cohort_auroc": fmap[worst_loo]["per_cohort_auroc"],
                          "mean_delta_vs_full": fmap[worst_loo]["mean_delta_vs_full"],
                          "full_minus_loo_mean": fmap[worst_loo]["full_minus_subset_mean"],
                          "per_cohort_full_minus_loo": {
                              ds: float(-v) for ds, v in fmap[worst_loo]["per_cohort_delta_vs_full"].items()},
                          "n_cohorts_full_gt_loo": int(sum(
                              v < 0 for v in fmap[worst_loo]["per_cohort_delta_vs_full"].values()))},
        }
        return out

    headline_abl = {"whole": _headline_abl("whole"), "cdr": _headline_abl("cdr"),
                    "required_binary_cohorts": REQ_BIN,
                    "note": ("mean AUROC across GDPa1_ALL, GDPa1_STRICT_UNSEEN, GDPa3 and Tg32 rapid "
                             "(binary multi_flag for the first three, rapid_cl_gt_5.4 for Tg32); "
                             "delta = subset - full; full_minus_loo = full - LOO")}

    # ---------------- correlations ----------------
    corr_summary = {}
    for ds, doms in mats.items():
        corr_summary[ds] = doms
    req_corr = ["SCOPe710", "Jain137", "GDPa1", "GDPa3"]
    off_whole = []
    for ds in req_corr:
        m = corr_summary[ds]["whole"]
        off_whole += [m["rho_anion_hyd_em"], m["rho_anion_self_em"], m["rho_hyd_em_self_em"]]
    corr_headline = {
        "required_datasets": req_corr,
        "whole_offdiag_by_dataset": {
            ds: {"rho_anion_hyd_em": corr_summary[ds]["whole"]["rho_anion_hyd_em"],
                 "rho_anion_self_em": corr_summary[ds]["whole"]["rho_anion_self_em"],
                 "rho_hyd_em_self_em": corr_summary[ds]["whole"]["rho_hyd_em_self_em"],
                 "range": [corr_summary[ds]["whole"]["offdiag_min"],
                           corr_summary[ds]["whole"]["offdiag_max"]]}
            for ds in req_corr
        },
        "whole_offdiag_overall_range": [float(np.min(off_whole)), float(np.max(off_whole))],
        "note": ("Spearman (average ranks) on standardised phase components. SCOPe710 whole from "
                 "natural_soluble_v63 R_*; Jain137/GDPa1/GDPa3 whole+CDR; Tg32 supplementary."),
    }

    # ---------------- composites ----------------
    comp_per = {}
    for ds in EVAL_ORDER:
        comp_per[ds] = {}
        for ep, kind in ENDPOINT_ORDER[ds]:
            mname = "auroc" if kind == "binary" else "spearman"
            item = {"endpoint": ep, "endpoint_kind": kind, "composites": {}}
            for comp in COMP_NAMES:
                b = _one(df, block="composite_head_to_head", dataset=ds, domain="whole",
                         endpoint=ep, feature=comp, metric=mname)
                rec_c = {"value": float(b.value), "ci_low": float(b.ci_low),
                         "ci_high": float(b.ci_high)}
                for dom in ["whole", "cdr"]:
                    d = _one(df, block="composite_head_to_head", dataset=ds, domain=dom,
                             endpoint=ep, feature=comp,
                             metric=f"delta_{mname}_vs_echo_{dom}")
                    rec_c[f"delta_vs_echo_{dom}"] = {
                        "delta": float(d.value), "ci_low": float(d.ci_low),
                        "ci_high": float(d.ci_high), "p_two_sided": float(d.p_two_sided)}
                item["composites"][comp] = rec_c
            comp_per[ds][ep] = item

    # mean across required binary cohorts
    comp_mean = {}
    for comp in COMP_NAMES:
        aurocs, per_ds = [], {}
        dw, dc = [], []
        for ds in REQ_COMP:
            ep = BINARY_ENDPOINT[ds]
            r = comp_per[ds][ep]["composites"][comp]
            aurocs.append(r["value"]); per_ds[ds] = r["value"]
            dw.append(r["delta_vs_echo_whole"]["delta"])
            dc.append(r["delta_vs_echo_cdr"]["delta"])
        comp_mean[comp] = {"mean_auroc": float(np.mean(aurocs)),
                           "per_cohort_auroc": per_ds,
                           "mean_delta_vs_echo_whole": float(np.mean(dw)),
                           "mean_delta_vs_echo_cdr": float(np.mean(dc)),
                           "per_cohort_delta_vs_echo_whole": {ds: comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][comp]["delta_vs_echo_whole"]["delta"] for ds in REQ_COMP},
                           "per_cohort_delta_vs_echo_cdr": {ds: comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][comp]["delta_vs_echo_cdr"]["delta"] for ds in REQ_COMP}}
    comp_order = sorted(COMP_NAMES, key=lambda c: -comp_mean[c]["mean_auroc"])
    comp_rank = [{"rank": i + 1, "composite": c,
                  "mean_auroc_required3": comp_mean[c]["mean_auroc"],
                  "mean_delta_vs_echo_whole": comp_mean[c]["mean_delta_vs_echo_whole"],
                  "mean_delta_vs_echo_cdr": comp_mean[c]["mean_delta_vs_echo_cdr"],
                  "per_cohort_auroc": comp_mean[c]["per_cohort_auroc"]}
                 for i, c in enumerate(comp_order)]
    best_comp = comp_order[0]

    # per-variant best (to show effect of standardisation)
    var_best = {}
    for var in VARIANTS:
        cc = [c for c in COMP_NAMES if c.endswith("__" + var)]
        bc = max(cc, key=lambda c: comp_mean[c]["mean_auroc"])
        var_best[var] = {"best_formula": bc.rsplit("__", 1)[0],
                         "best_composite": bc,
                         "mean_auroc_required3": comp_mean[bc]["mean_auroc"]}

    comp_headline = {
        "required_binary_cohorts": REQ_COMP,
        "best_composite_by_mean_auroc": {
            "composite": best_comp,
            "formula": best_comp.rsplit("__", 1)[0],
            "standardization": best_comp.rsplit("__", 1)[1],
            "mean_auroc_required3": comp_mean[best_comp]["mean_auroc"],
            "per_cohort": {ds: {
                "auroc": comp_mean[best_comp]["per_cohort_auroc"][ds],
                "echo_whole_minus_composite": comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][best_comp]["delta_vs_echo_whole"],
                "echo_cdr_minus_composite": comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][best_comp]["delta_vs_echo_cdr"],
            } for ds in REQ_COMP},
        },
        "echo_minus_best_composite_mean": {
            "whole": comp_mean[best_comp]["mean_delta_vs_echo_whole"],
            "cdr": comp_mean[best_comp]["mean_delta_vs_echo_cdr"],
        },
        "echo_mean_auroc_required3": {
            dom: float(np.mean([abl_per[ds][BINARY_ENDPOINT[ds]][dom][FULL]["value"] for ds in REQ_COMP]))
            for dom in ["whole", "cdr"]
        },
        "per_cohort_best_composite": {
            ds: {
                "composite": max(COMP_NAMES, key=lambda c: comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][c]["value"]),
                "auroc": max(comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][c]["value"] for c in COMP_NAMES),
                "echo_whole_minus_composite": comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][
                    max(COMP_NAMES, key=lambda c: comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][c]["value"])
                ]["delta_vs_echo_whole"],
                "echo_cdr_minus_composite": comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][
                    max(COMP_NAMES, key=lambda c: comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][c]["value"])
                ]["delta_vs_echo_cdr"],
            } for ds in REQ_COMP
        },
        "best_per_standardization": var_best,
        "all_composite_delta_ranges": {
            ds: {
                "gamma_whole": [min(comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][c]["delta_vs_echo_whole"]["delta"] for c in COMP_NAMES),
                                max(comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][c]["delta_vs_echo_whole"]["delta"] for c in COMP_NAMES)],
                "gamma_cdr": [min(comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][c]["delta_vs_echo_cdr"]["delta"] for c in COMP_NAMES),
                              max(comp_per[ds][BINARY_ENDPOINT[ds]]["composites"][c]["delta_vs_echo_cdr"]["delta"] for c in COMP_NAMES)],
            } for ds in REQ_COMP
        },
        "note": ("delta = ECHO - composite (positive = ECHO stronger); required cohorts = "
                 "GDPa1_STRICT_UNSEEN, GDPa3, Tg32 rapid; all 5 cohorts in the CSV/per_cohort section. "
                 "Composites are classical-only and evaluated on the whole-sequence features (same for whole & CDR ECHO)."),
    }

    # composite orientation check (raw classical AUROC by cohort)
    orient_comp = {}
    for ds in EVAL_ORDER:
        ep = BINARY_ENDPOINT[ds]
        y = coh[ds]["y"][ep]
        mask = np.isfinite(y)
        ym = y[mask]
        vals = {}
        for k in ["net_charge", "pI", "SAP10"]:
            x = coh[ds]["classical"][k][mask]
            xr = rank_rows(x[None, :])[0]
            vals[k] = float(auroc_from_ranks(xr, ym)[0])
        orient_comp[ds] = {"binary_endpoint": ep, "raw_auroc": vals}
    all_gt_half = all(v > 0.5 for d in orient_comp.values() for v in d["raw_auroc"].values())

    # ---------------- top-level ----------------
    headline = {
        "reconstruction": {"overall_max_abs_diff": rec["overall_max_abs_diff"],
                          "tolerance": TOL, "pass": bool(rec["pass"])},
        "orientation": {"higher_R_is_risk": bool(orient["higher_R_is_risk"]),
                        "full_echo_auroc": orient["full_echo_auroc"],
                        "classical_raw_auroc": orient_comp},
        "phase_ablation": headline_abl,
        "phase_correlations": corr_headline,
        "composites": comp_headline,
    }
    summary = {
        "schema": "echo_v63_nc_boost.task2_ablation_and_simple_composite.v1",
        "task": "ECHO v6.3 NC-boost Task 2: 3-phase LSE ablation, 3x3 phase correlations, zero-fit classical composites",
        "generated_utc": now_utc(),
        "elapsed_seconds": float(elapsed),
        "core_sha256_start": core_sha_start,
        "core_sha256_end": core_sha_end,
        "core_sha256_expected": CORE_SHA_EXPECTED,
        "core_lock_pass": bool(core_sha_start == CORE_SHA_EXPECTED == core_sha_end),
        "seed": SEED,
        "n_boot": B,
        "bootstrap": ("5000 paired case (subject) resamples with replacement per evaluation cohort x endpoint; "
                      "the same resample indices are used across all scores and both domains within a cohort; "
                      "95% percentile CI; delta p = two-sided paired bootstrap sign p, floor 1/(B+1); "
                      "AUROC = Mann-Whitney with average ranks; Spearman = Pearson on average ranks; "
                      "ties (including resampling duplicates) handled by average ranks in every draw."),
        "inputs": {
            "task1_modern_baselines_scores": {"path": str(T1_PATH.relative_to(ROOT)), "sha256": sha256_file(T1_PATH), "n_rows": 461},
            "phase1_gdpa1_scores": {"path": str(G1_PATH.relative_to(ROOT)), "sha256": sha256_file(G1_PATH), "n_rows": 244},
            "phase1_gdpa3_scores": {"path": str(G3_PATH.relative_to(ROOT)), "sha256": sha256_file(G3_PATH), "n_rows": 80},
            "phase2_jain137_v63": {"path": str(JAIN_PATH.relative_to(ROOT)), "sha256": sha256_file(JAIN_PATH), "n_rows": 137},
            "task3_tg32_3d_scores": {"path": str(TG_PATH.relative_to(ROOT)), "sha256": sha256_file(TG_PATH), "n_rows": 43},
            "natural_soluble_v63": {"path": str(SCOPE_PATH.relative_to(ROOT)), "sha256": sha256_file(SCOPE_PATH), "n_rows": 710},
            "natural_soluble_manifest": {"path": str(SCOPE_MAN_PATH.relative_to(ROOT)), "sha256": sha256_file(SCOPE_MAN_PATH), "n_rows": 710},
        },
        "definitions": {
            "lse_operator": "LSE(S) = log(mean_{c in S} exp(R_c)) = logsumexp(R_c) - log(|S|); singles recover R_c exactly (tau=1, equal weights).",
            "R_components": "GDPa1/GDPa3: PBS_HH_{whole,cdr}_R_{anion,hyd_em,self_em}_jain; Jain137: {cdr_}R_*; Tg32: primary_plasma_310.15K_HH__{whole,cdr}__R_*_scaf; SCOPe710: natural R_* (R_LSE_A_nat).",
            "orientation": "Higher R = more risk-like; verified: full ECHO R_LSE_A AUROC > 0.5 for every binary endpoint (all cohorts/domains) and Spearman > 0 with Tg32 CL.",
            "classical_signs": "net_charge +, pI +, SAP10 + (higher = worse) in all three composite formulas; justified empirically by raw AUROC > 0.5 in every cohort (see headline.orientation.classical_raw_auroc).",
            "phase_subsets": "7 non-empty subsets: 3 singles, 3 leave-one-out pairs, full 3-phase Set A; same LSE operator for every subset.",
            "composite_formulas": {
                "Simple_Charge_SAP10_sum": "0.5*(zNC + zSAP10)",
                "Simple_Charge_SAP10_LSE": "log(0.5*(exp(zNC) + exp(zSAP10))) = logsumexp([zNC,zSAP10]) - log(2)",
                "Simple_pI_SAP10_sum": "0.5*(zPI + zSAP10)",
            },
            "standardizations": {
                "scope710": "z=(x-mean_SCOPe710)/sd_SCOPe710 (ddof=1); external unsupervised natural reference; net_charge from natural_soluble_v63; pI = IsoelectricPoint(domain sequence).pi(); SAP10 recomputed from the cached SCOPe PDBs with the same structure-SAP operationalisation (R=10 A, top max(3,ceil(10% surface)) residue mean, 92-pt SASA).",
                "cohort_z": "within-source-cohort z (ddof=1) computed on the full cohort (GDPa1 244, GDPa3 80, Jain137 137, Tg32 43), label-free; GDPa1_STRICT_UNSEEN inherits the full-GDPa1 z (no subset refit).",
                "cohort_rank": "within-source-cohort percentile rank (rank-1)/(n-1) substituted for z in the same formulas ('rank-sum'/'rank-LSE'); strict-unseen inherits full-GDPa1 ranks.",
            },
            "tier2_mean_z": ("secondary continuous endpoint for GDP/Jain cohorts: mean over available Tier-2 assays of within-full-cohort z "
                             "(risk-oriented raw higher=worse; GDPa1: PR_Ova,PR_CHO,HIC,SMAC,AC-SINS_pH6.0,AC-SINS_pH7.4; GDPa3: PR_Ova,PR_CHO,HIC,SMAC; "
                             "Jain137: HIC,SMAC,AC_SINS,PSR,BVP,CIC,ELISA); strict-unseen inherits full-GDPa1 z."),
            "tg32_continuous": "cl_ml_day_kg (identical to 24*cl_ml_h_kg, so Spearman is identical; cl_ml_day_kg used).",
            "tie_handling": "average ranks everywhere (AUROC, Spearman, rank composites); AUROC via ((sum rank_pos)-npos(npos+1)/2)/(npos*nneg).",
            "bootstrap": "paired case bootstrap, 5000 resamples, seed 20261229; delta = feature - reference; CI percentile; p = 2*min(P(delta*<=0),P(delta*>=0)), floor 1/5001.",
            "delta_conventions": {
                "phase_ablation delta_*_vs_full": "subset - full (negative = subset weaker than full)",
                "composite_head_to_head delta_*_vs_echo_whole/cdr": "ECHO - composite (positive = ECHO stronger)",
            },
        },
        "cohorts": cohort_info,
        "reconstruction_check": rec,
        "orientation_check": {
            "higher_R_is_risk": bool(orient["higher_R_is_risk"]),
            "full_echo_auroc": orient["full_echo_auroc"],
            "full_echo_spearman_cl": orient["full_echo_spearman_cl"],
            "classical_raw_auroc": orient_comp,
            "all_classical_raw_auroc_gt_0.5": bool(all_gt_half),
            "note": "Higher R = risk verified against binary risk endpoints (AUROC>0.5) and Tg32 CL (rho>0).",
        },
        "phase_ablation": {
            "mean_across_required": {"whole": mean_whole, "cdr": mean_cdr},
            "ranking_whole": rank_whole,
            "ranking_cdr": rank_cdr,
            "headline": headline_abl,
            "per_cohort": abl_per,
        },
        "phase_correlations": corr_summary,
        "composites": {
            "scope710_reference_stats": scope["ref"],
            "scope710_reference_fields": {
                "net_charge": "natural_soluble_v63 net_charge (PBS_74 HH, cap_c_term=False, natural calibration)",
                "pI": "IsoelectricPoint(SCOPe domain sequence).pi()",
                "SAP10": "structure SAP R=10 A, top max(3,ceil(10% surface residues)) mean, 92-pt SASA, same e6.load_structure/e6.sasa_structure on cached SCOPe PDBs",
                "n_domains": int(scope["sap_n_ok"]),
            },
            "cohort_normalisation_parameters": {
                ds: {
                    var: {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                          for k, v in coh[ds]["norm"][var].items()}
                    for var in ["scope710", "cohort_z"]
                } for ds in ["GDPa1_ALL", "GDPa3", "Jain137", "Tg32"]
            },
            "headline": comp_headline,
            "ranking_by_mean_auroc_required3": comp_rank,
            "per_cohort": comp_per,
        },
        "headline": headline,
        "caveats": [
            "Ablations reuse the frozen per-cohort standardised R components (they are the inputs of the stored R_LSE_A); no refitting/restandardisation of phases was performed, so the full 3-phase row reproduces the published ECHO score exactly.",
            "Single-phase rows are the standardised R_c themselves; because standardisation uses cohort-specific medians (scaffold) for Tg32 and Jain-reference/natural-prior for the others, single-phase AUROCs are not comparable across cohorts in absolute scale, only within-cohort ranking/contrasts are meaningful.",
            "Classical composite z-scores are label-free; SCOPe710 net_charge uses the natural cap_c_term=False convention while antibody net_charge_pH74 uses cap_c_term=True (the same convention gap as the frozen ECHO natural prior), and Tg32 pI is the v5 chain-mean definition; these are documented reference choices, not refits.",
            "cohort_z / cohort_rank use the full source cohort (including the evaluation subset) for unsupervised normalisation only; no labels enter. strict-unseen inherits the full-GDPa1 normalisation.",
            "Tg32 has only 43 antibodies (26 rapid); CIs are wide and paired-bootstrap sign p is not a label-permutation p.",
            "tier2_mean_z is a secondary label-free composite endpoint (mean of available risk-oriented Tier-2 assays); primary inference is the binary multi_flag / rapid_cl_gt_5.4 AUROC.",
            "SCOPe710 pI/SAP10 values were recomputed in this script from cached natural structures; the exact per-domain values are listed in scope710_reference_per_domain.",
        ],
        "scope710_reference_per_domain": [
            {"sid": str(sid), "net_charge": round(float(nc), 6), "pI": round(float(pi), 6),
             "SAP10": round(float(sa), 6)}
            for sid, nc, pi, sa in zip(scope["frame"]["sid"], scope["frame"]["net_charge"],
                                       scope["frame"]["pI"], scope["frame"]["SAP10"])
        ],
        "outputs": {"csv": str(OUT_CSV.relative_to(ROOT)), "summary_json": str(OUT_JSON.relative_to(ROOT))},
    }
    return summary


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
T0 = time.time()


def main():
    global T0
    T0 = time.time()
    core_sha_start = sha256_file(CORE)
    assert core_sha_start == CORE_SHA_EXPECTED, f"core SHA at start {core_sha_start} != expected"
    progress(f"START task2 three-phase ablation + simple composites; core_sha_start={core_sha_start[:16]}...; seed={SEED} B={B}")
    print(f"[start] core SHA ok; {time.time()-T0:.1f}s", flush=True)

    # ---- load evaluation cohorts ----
    coh = build_cohorts()
    print("[load] cohorts built", flush=True)

    # ---- SCOPe710 natural reference (pI, SAP10, net_charge) ----
    workers = int(os.environ.get("TASK2_SAP_WORKERS", "4"))
    scope = build_scope(workers=workers)
    progress(f"SCOPe710 reference ready: n={scope['sap_n_ok']} SAP10 ok; net_charge mean/sd={scope['ref']['net_charge']['mean']:.4f}/{scope['ref']['net_charge']['sd']:.4f}; pI {scope['ref']['pI']['mean']:.4f}/{scope['ref']['pI']['sd']:.4f}; SAP10 {scope['ref']['SAP10']['mean']:.4f}/{scope['ref']['SAP10']['sd']:.4f}; t={time.time()-T0:.1f}s")
    print(f"[scope710] ref stats: {json.dumps(scope['ref'])}", flush=True)

    add_normalisations(coh, scope["ref"])

    # ---- reconstruction + orientation checks ----
    rec = {"tolerance": TOL, "per_dataset": {}, "pass": True, "overall_max_abs_diff": 0.0}
    orient = {"full_echo_auroc": {}, "full_echo_spearman_cl": {}, "higher_R_is_risk": True}
    rows_qc = []
    for ds in EVAL_ORDER:
        C = coh[ds]
        rec["per_dataset"][ds] = {}
        for dom in ["whole", "cdr"]:
            p = C["phase"][dom]
            recon = subset_lse(p, PHASES3)
            stored = p["LSE_A"]
            diff = np.abs(recon - stored)
            mx = float(np.nanmax(diff))
            mn = float(np.nanmean(diff))
            ok = bool(np.isfinite(diff).all() and mx <= TOL)
            rec["per_dataset"][ds][dom] = {"n": int(len(stored)), "max_abs_diff": mx,
                                           "mean_abs_diff": mn, "pass": ok}
            rec["overall_max_abs_diff"] = max(rec["overall_max_abs_diff"], mx)
            rec["pass"] = rec["pass"] and ok
            rows_qc.append(_new_row(
                block="qc_reconstruction", dataset=ds, domain=dom, endpoint="na",
                endpoint_kind="na", feature=FULL, family="qc", standardization="na",
                metric="max_abs_diff_recon_vs_stored_R_LSE_A", n=int(len(stored)),
                value=mx, ref_feature="stored_R_LSE_A",
                note=("logsumexp(R_anion,R_hyd_em,R_self_em)-log(3) vs stored; pass=" + str(ok))))
            assert ok, f"R_ECHO reconstruction failed for {ds} {dom}: max diff {mx}"
    # SCOPe reconstruction too
    recon_s = subset_lse(scope["phase"]["whole"], PHASES3)
    diff_s = np.abs(recon_s - scope["phase"]["whole"]["LSE_A"])
    mx_s = float(np.nanmax(diff_s))
    rec["per_dataset"]["SCOPe710"] = {"whole": {"n": 710, "max_abs_diff": mx_s,
                                                "mean_abs_diff": float(np.nanmean(diff_s)),
                                                "pass": bool(mx_s <= TOL)}}
    rec["overall_max_abs_diff"] = max(rec["overall_max_abs_diff"], mx_s)
    rec["pass"] = rec["pass"] and (mx_s <= TOL)
    rows_qc.append(_new_row(
        block="qc_reconstruction", dataset="SCOPe710", domain="whole", endpoint="na",
        endpoint_kind="na", feature=FULL, family="qc", standardization="na",
        metric="max_abs_diff_recon_vs_stored_R_LSE_A", n=710, value=mx_s,
        ref_feature="stored_R_LSE_A_nat", note="natural R_LSE_A_nat"))
    print(f"[recon] overall max abs diff = {rec['overall_max_abs_diff']:.3e} (tol {TOL}) pass={rec['pass']}", flush=True)

    # orientation / full ECHO metric sanity
    for ds in EVAL_ORDER:
        ep = BINARY_ENDPOINT[ds]
        y = coh[ds]["y"][ep]
        mask = np.isfinite(y)
        ym = y[mask]
        orient["full_echo_auroc"][ds] = {}
        for dom in ["whole", "cdr"]:
            x = coh[ds]["phase"][dom]["LSE_A"][mask]
            xr = rank_rows(x[None, :])[0]
            a = float(auroc_from_ranks(xr, ym)[0])
            orient["full_echo_auroc"][ds][dom] = a
            orient["higher_R_is_risk"] = orient["higher_R_is_risk"] and (a > 0.5)
    ycl = coh["Tg32"]["y"]["cl_ml_day_kg"]
    for dom in ["whole", "cdr"]:
        x = coh["Tg32"]["phase"][dom]["LSE_A"]
        r = float(corr_rows(rank_rows(x[None, :])[0][None, :],
                            rank_rows(ycl[None, :])[0][None, :])[0])
        orient["full_echo_spearman_cl"][dom] = r
        orient["higher_R_is_risk"] = orient["higher_R_is_risk"] and (r > 0)
    print(f"[orient] full ECHO AUROC: {json.dumps(orient['full_echo_auroc'])}", flush=True)
    print(f"[orient] Tg32 CL rho: {json.dumps(orient['full_echo_spearman_cl'])} higher_R_is_risk={orient['higher_R_is_risk']}", flush=True)
    assert orient["higher_R_is_risk"], "orientation check failed: higher R is not risk-like"
    assert rec["pass"], "reconstruction check failed"

    # QC against published point estimates (from task1 metrics / task3 summary) when available
    qc_published = {"available": False}
    try:
        if T1_METRICS_QC.exists():
            m1 = pd.read_csv(T1_METRICS_QC, low_memory=False)
            exp = {}
            for ds in ["GDPa1_ALL", "GDPa1_STRICT_UNSEEN", "GDPa3", "Jain137"]:
                for dom in ["whole", "cdr"]:
                    f = f"echo_{dom}_R_LSE_A"
                    q = m1[(m1.dataset == ds) & (m1.endpoint == "multi_flag") & (m1.feature == f)]
                    if len(q):
                        exp[f"{ds}|{dom}"] = float(q.iloc[0]["auroc"])
            diffs = {k: abs(orient["full_echo_auroc"][k.split("|")[0]][k.split("|")[1]] - v) for k, v in exp.items()}
            qc_published = {"available": True, "task1_metrics_auroc_n": len(exp),
                            "max_abs_diff_vs_task1_metrics": float(max(diffs.values())) if diffs else None,
                            "matches": bool(max(diffs.values()) < 1e-9) if diffs else False}
            assert qc_published["matches"], f"full ECHO AUROC does not match task1 metrics: {diffs}"
        if T3_SUMMARY_QC.exists():
            t3s = json.loads(Path(T3_SUMMARY_QC).read_text(encoding="utf-8"))
            h = t3s["headline"]
            checks = {
                "whole": (orient["full_echo_auroc"]["Tg32"]["whole"], h["primary_echo_whole_R_LSE_A_scaf"]["rapid_AUROC"]),
                "cdr": (orient["full_echo_auroc"]["Tg32"]["cdr"], h["primary_echo_cdr_R_LSE_A_scaf"]["rapid_AUROC"]),
                "whole_cl": (orient["full_echo_spearman_cl"]["whole"], h["primary_echo_whole_R_LSE_A_scaf"]["CL_spearman"]),
                "cdr_cl": (orient["full_echo_spearman_cl"]["cdr"], h["primary_echo_cdr_R_LSE_A_scaf"]["CL_spearman"]),
            }
            diffs = {k: abs(a - b) for k, (a, b) in checks.items()}
            qc_published.update({"task3_available": True,
                                 "max_abs_diff_vs_task3_headline": float(max(diffs.values())),
                                 "task3_matches": bool(max(diffs.values()) < 1e-9)})
            assert qc_published["task3_matches"], f"Tg32 full ECHO mismatch vs task3: {diffs}"
    except AssertionError:
        raise
    except Exception as exc:  # QC references are optional
        qc_published["error"] = f"{type(exc).__name__}: {exc}"
    print(f"[qc] published point-estimate match: {json.dumps(qc_published)}", flush=True)

    # ---- correlations ----
    rows_corr, mats = run_correlations(scope, coh)

    # ---- ablation + composites (bootstrap) ----
    rows_eval, OBS, BOOT = run_ablation_and_composites(coh)

    # ---- assemble long CSV ----
    rows = rows_qc + rows_corr + rows_eval
    df = pd.DataFrame(rows, columns=ROW_COLS)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"[out] wrote {OUT_CSV} rows={len(df)}", flush=True)

    # ---- summary ----
    core_sha_end = sha256_file(CORE)
    assert core_sha_end == CORE_SHA_EXPECTED, f"core SHA at end {core_sha_end} != expected"
    elapsed = time.time() - T0
    summary = build_summary(df, coh, scope, mats, rec, orient, elapsed, core_sha_start, core_sha_end)
    summary["qc_published_point_estimates"] = qc_published
    summary["n_csv_rows"] = int(len(df))
    summary["csv_rows_by_block"] = {k: int(v) for k, v in df.groupby("block").size().items()}
    # core hash / lock (summary built before adding qc key; update lock pass)
    summary["core_lock_pass"] = bool(core_sha_start == CORE_SHA_EXPECTED == core_sha_end)
    OUT_JSON.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[out] wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)", flush=True)

    # compact log line with headline numbers
    ah = summary["headline"]["phase_ablation"]["whole"]
    ch = summary["headline"]["composites"]
    progress(
        f"DONE task2: recon_max|diff|={rec['overall_max_abs_diff']:.2e} pass={rec['pass']}; "
        f"ablation whole meanAUROC full={ah['full_mean_auroc']:.4f} best_single={ah['best_single_phase']['feature']}({ah['best_single_phase']['mean_auroc']:.4f}) "
        f"best_LOO={ah['best_loo']['feature']}({ah['best_loo']['mean_auroc']:.4f}; full-LOO={ah['best_loo']['full_minus_loo_mean']:+.4f}) "
        f"worst_LOO={ah['worst_loo']['feature']}({ah['worst_loo']['mean_auroc']:.4f}; full-LOO={ah['worst_loo']['full_minus_loo_mean']:+.4f}); "
        f"best_composite={ch['best_composite_by_mean_auroc']['composite']}({ch['best_composite_by_mean_auroc']['mean_auroc_required3']:.4f}) "
        f"ECHO-whole minus best mean={ch['echo_minus_best_composite_mean']['whole']:+.4f} ECHO-CDR minus best mean={ch['echo_minus_best_composite_mean']['cdr']:+.4f}; "
        f"csv_rows={len(df)} elapsed={elapsed:.1f}s")
    print(f"[done] elapsed {elapsed:.1f}s", flush=True)
    return summary


if __name__ == "__main__":
    main()
