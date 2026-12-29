"""ECHO v6.3 Phase-2: Jain-137 whole-Fv + CDR-focused scoring / evaluation /
Gate-7 / 0.5 A all-atom perturbation / R_foot-dr stability.

Primary spec locked: PBS_74 + HH + Set A ({anion,hyd_em,self_em}) + LogSumExp
R_LSE_A_scaf (Noisy-OR H_NO_A_scaf companion, z0=0), cap_c_term=True,
R_foot=7.5, dr=2.0, tau=1.0 all phases; atomic L1 area-normalised EM-ASP
primary hydrophobic physics (A_bur_patch=640 A^2), self phase = patch-to-patch
(mu_self_em = N_foot*(cbar_k^T M_PHYS cbar_k) - h_EM; self_ww with h_ww;
dipole unchanged), WW comparator retained.

Stages (CLI):
  core     137 x {PBS_HH, PBS_TR, AM_HH} x whole/CDR; label-free cohort medians
           per env/mode/domain; scaffold-standardised R_*, R_LSE_A/B/C,
           H_NO_A/B/C, P_fail_A/B/C; merge v5 assays/baselines/v5/v6.1 archives;
           5,000-draw paired bootstrap + 5,000-draw label permutation; Gate-7.
  robust   5-seed 0.5 A all-atom perturbation (exposure, charges, TR, cap,
           fields recomputed from scratch) + R_foot/dr sweep; Gate-6.
  finalize analysis-only recompute from saved CSVs.
  all      core -> robust.

ZERO-LEAKAGE: only results/echo_v5, results/echo_v61, results/echo_v62,
results/echo_v63, data_cache/echo_ncs/jain, scripts/echo_v63 core + frozen
natural_prior_v63.json and echo5_cdr are read. No protected blind-test
dataset/file is touched.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "2"

import argparse
import json
import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "echo_v63"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v5"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v4"))
import echo63_core as e6  # noqa: E402
import echo5_cdr as c5  # noqa: E402
from progress_v63 import log  # noqa: E402

RES = ROOT / "results" / "echo_v63"
PDBDIR = ROOT / "data_cache" / "echo_ncs" / "jain" / "fv_structures"
PRIOR_PATH = RES / "natural_prior_v63.json"
V5_CSV = ROOT / "results" / "echo_v5" / "phase2_jain137_v5.csv"
V5_SUM = ROOT / "results" / "echo_v5" / "phase2_jain137_v5_summary.json"
V6_SUM = ROOT / "results" / "echo_v6" / "phase2_summary.json"
V61_SUM = ROOT / "results" / "echo_v61" / "phase2_summary.json"
V61_CSV = ROOT / "results" / "echo_v61" / "phase2_jain137_v61.csv"
V62_SUM = ROOT / "results" / "echo_v62" / "phase2_summary.json"
V62_CSV = ROOT / "results" / "echo_v62" / "phase2_jain137_v62.csv"
V4_SUM = ROOT / "results" / "echo_v4" / "phase2_summary.json"
CSV_OUT = RES / "phase2_jain137_v63.csv"
PERT_OUT = RES / "phase2_perturbation_v63.csv"
RAD_OUT = RES / "phase2_radius_sweep_v63.csv"
SUM_OUT = RES / "phase2_summary.json"

ENVS = ["PBS_74", "HIC_AS15", "ACSINS_LOW"]
MODES = ["HH", "TR"]  # perturbation HH+TR
CORE_MODES = ["PBS_HH", "PBS_TR", "AM_HH"]
CORE_ENV_MODES = [("PBS_74", "HH"), ("PBS_74", "TR"), ("HIC_AS15", "HH"), ("ACSINS_LOW", "HH")]
DOMS = ["whole", "cdr"]
PHASES = list(e6.PHASES)
SEEDS = [11, 22, 33, 44, 55]
# R_foot {6.5,7.0,7.5,8.0,8.5} dr=2.0 + dr {1.6,2.0,2.4} at R_foot=7.5 = 7 unique variants
RADIUS_VARIANTS = [(6.5, 2.0), (7.0, 2.0), (7.5, 2.0), (8.0, 2.0), (8.5, 2.0),
                   (7.5, 1.6), (7.5, 2.4)]
PRIMARY_RADIUS = (7.5, 2.0)

# Which prefixes each (env, mode) scoring block is written under.
WRITE_PREFIXES = {
    ("PBS_74", "HH"): ["PBS_HH", "AM_HH"],
    ("PBS_74", "TR"): ["PBS_TR"],
    ("HIC_AS15", "HH"): ["AM_HH_hic"],
    ("ACSINS_LOW", "HH"): ["AM_HH_acsins"],
}

TARGETS_CONT = ["PSR", "BVP", "HIC", "SMAC", "AC_SINS", "high_risk_count", "CIC", "ELISA"]
TARGETS_BIN = ["multi_flag", "any_flag", "nonapproved"]
TARGETS = TARGETS_CONT + TARGETS_BIN
CLASSICAL_BASELINES = ["net_charge_cap", "net_charge_legacy", "pI", "GRAVY", "SAP_R5", "SAP_R10"]
AGG_METRICS = ["R_LSE_A_scaf", "R_LSE_B_scaf", "R_LSE_C_scaf",
               "H_NO_A_scaf", "H_NO_B_scaf", "H_NO_C_scaf"]
PHASE_METRICS = [f"R_{c}_scaf" for c in PHASES]
EVAL_METRICS = AGG_METRICS + PHASE_METRICS  # 13 per mode/domain
V5_ARCHIVE = ["R_bath_scaf", "cdr_R_bath_scaf", "R_prot_scaf", "cdr_R_prot_scaf",
              "R_anion_scaf", "cdr_R_anion_scaf", "R_self_scaf", "cdr_R_self_scaf",
              "R_ECHO_bath", "cdr_R_ECHO_bath", "R_hyd_self", "cdr_R_hyd_self",
              "R_anion", "cdr_R_anion", "R_prot", "cdr_R_prot",
              "R_self", "cdr_R_self"]
V61_ARCHIVE = ["R_LSE_A_scaf", "H_NO_A_scaf", "R_LSE_B_scaf", "H_NO_B_scaf",
               "R_LSE_C_scaf", "H_NO_C_scaf", "R_anion_scaf", "R_hyd_em_scaf",
               "R_prot_scaf", "R_self_scaf", "R_hyd_ww_scaf"]
V62_ARCHIVE = ["R_LSE_A_scaf", "H_NO_A_scaf", "R_LSE_B_scaf", "H_NO_B_scaf",
               "R_LSE_C_scaf", "H_NO_C_scaf", "R_anion_scaf", "R_hyd_em_scaf",
               "R_prot_em_scaf", "R_self_em_scaf", "R_hyd_ww_scaf"]
ASSAY_KEEP = ["PSR", "BVP", "CIC", "AC_SINS", "HIC", "ELISA", "SMAC",
              "PSR_high_risk", "BVP_high_risk", "CIC_high_risk", "AC_SINS_high_risk",
              "HIC_high_risk", "ELISA_high_risk", "SMAC_high_risk", "high_risk_count",
              "clinical_status", "approved", "nonapproved", "multi_flag", "any_flag",
              "n_flags", "multi3", "net_charge", "pI", "GRAVY", "aromatic_frac",
              "SAP_raw_R5", "SAP_R5", "SAP_raw_R10", "SAP_R10", "whole_Z_stick"]


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _v(ev, method, target, key):
    d = ev.get(method, {}).get(target, {})
    val = d.get(key)
    return float(val) if isinstance(val, (int, float)) and np.isfinite(val) else None


def _metric_val(ev, method, target):
    """AUROC for binary targets, Spearman for continuous targets."""
    d = ev.get(method, {}).get(target, {})
    k = "auroc" if target in TARGETS_BIN else "spearman"
    v = d.get(k)
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None


# --------------------------------------------------------------------------- #
# core scoring workers
# --------------------------------------------------------------------------- #
_G = {}


def _core_init(prior, ann):
    _G["prior"] = prior
    _G["ann"] = ann


def _core_worker(ab):
    t0 = time.time()
    try:
        prior = _G["prior"]
        st = e6.load_structure(PDBDIR / f"{ab}.pdb")
        ex = e6.exposure_v61(st)
        mask = c5.cdr_chains_mask(st, _G["ann"][ab], expand=1)
        out = {"antibody": ab, "status": "ok", "n_res": int(len(st["recs"])),
               "cdr_available": True, "cdr_n_res": int(mask.sum()),
               "cdr_n_patch_centers": int(mask.sum()),
               "n_disulfides": int(ex["is_disulfide"].sum() // 2)}
        for env, mode in CORE_ENV_MODES:
            E = e6.ENVIRONMENTS[env]
            ps = e6.protonation_v61(st, E["pH"], E["I"], E["T_K"], True, ex, mode)
            fw = e6.v63_fields(st, prior, env=env, cap_c_term=True, prot_mode=mode,
                               expo=ex, prot_state=ps)
            fc = e6.v63_fields(st, prior, env=env, cap_c_term=True, prot_mode=mode,
                               center_mask=mask, expo=ex, prot_state=ps)
            mk = f"m|{env}|{mode}|"
            out[mk + "net_charge"] = float(fw["net_charge"])
            out[mk + "sigma_prot_hot"] = float(fw["sigma_prot_hot"])
            out[mk + "cdr_sigma_prot_hot"] = float(fc["sigma_prot_hot"])
            out[mk + "tr_iters"] = int(fw["tr_iters"])
            out[mk + "tr_converged"] = bool(fw["tr_converged"])
            out[mk + "tr_maxerr"] = float(fw["tr_maxerr"])
            out[mk + "Neff_median"] = float(np.nanmedian(fw["Neff"]))
            out[mk + "max_w"] = float(fw["max_w"])
            for dom, f in [("whole", fw), ("cdr", fc)]:
                for c in PHASES:
                    out[f"r|{env}|{mode}|{dom}|{c}"] = float(f["stick_" + c])
                if env == "PBS_74":
                    nat = e6.standardize_natural(f, prior)
                    for k, v in nat.items():
                        out[f"nat|{mode}|{dom}|{k}"] = float(v)
        out["seconds"] = float(time.time() - t0)
        return out
    except Exception as exc:
        return {"antibody": ab, "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": float(time.time() - t0)}


# --------------------------------------------------------------------------- #
# evaluation helpers (identical scheme to v5/v6: paired case bootstrap + label
# permutation, 5,000 draws, shared target draws across methods)
# --------------------------------------------------------------------------- #
def _row_corr(xb, yb):
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    den = np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))
    return np.divide((xc * yc).sum(axis=1), den, out=np.full(len(xb), np.nan), where=den > 1e-12)


def _target_cache(df, B=5000, seed=20261228):
    n = len(df)
    cache = {}
    for ti, tgt in enumerate(TARGETS):
        y = df[tgt].to_numpy(float)
        rng = np.random.default_rng(seed + 1009 * ti + 17 * len(tgt))
        boot = rng.integers(0, n, size=(B, n)).astype(np.int32)
        perm = np.stack([rng.permutation(n) for _ in range(B)]).astype(np.int16)
        d = {"y": y, "boot": boot, "perm": perm, "binary": tgt in TARGETS_BIN, "n": n, "B": B}
        if tgt in TARGETS_BIN:
            yb = y[boot]
            yp = y[perm]
            d["y_boot"] = yb
            d["y_perm"] = yp
            d["n1_boot"] = yb.sum(axis=1)
            d["n1_perm"] = yp.sum(axis=1)
            d["n1"] = int(y.sum())
        else:
            d["ry_boot"] = rankdata(y[boot], axis=1)
            d["ry_perm"] = rankdata(y[perm], axis=1)
        cache[tgt] = d
    return cache


def _evaluate_one(colmap, cache, B, seed, mi):
    """AUROC (binary) / Spearman (continuous), 5,000 paired bootstrap + 5,000
    label-permutation draws.  Two-sided permutation p is primary."""
    ev = {}
    df = _EV["df"]
    for tgt, p in cache.items():
        col = colmap[tgt] if isinstance(colmap, dict) else colmap
        x = df[col].to_numpy(float)
        y = p["y"]
        ok = np.isfinite(x) & np.isfinite(y)
        nn = int(ok.sum())
        if nn < 10:
            ev[tgt] = {"n": nn, "note": "insufficient_finite"}
            continue
        xx = x[ok]
        yy = y[ok]
        if np.std(xx) == 0 or np.std(yy) == 0:
            ev[tgt] = {"n": nn, "note": "constant"}
            continue
        full = bool(ok.all())
        if full:
            boot = p["boot"]
            perm = p["perm"]
        else:
            rng = np.random.default_rng(seed + 7919 * mi + 31 * len(tgt))
            boot = rng.integers(0, nn, size=(B, nn))
            perm = np.stack([rng.permutation(nn) for _ in range(B)])
        if p["binary"]:
            n1 = int(yy.sum())
            n0 = nn - n1
            r = rankdata(xx)
            obs = (float((r * yy).sum()) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
            if full:
                yb = p["y_boot"]
                yp = p["y_perm"]
                n1b = p["n1_boot"]
                n1p = p["n1_perm"]
            else:
                yb = yy[boot]
                yp = yy[perm]
                n1b = yb.sum(axis=1)
                n1p = yp.sum(axis=1)
            rxb = rankdata(xx[boot], axis=1)
            rs = (rxb * yb).sum(axis=1)
            bs = (rs - n1b * (n1b + 1) / 2.0) / (n1b * (nn - n1b))
            rsp = yp @ r
            ps = (rsp - n1p * (n1p + 1) / 2.0) / (n1p * (nn - n1p))
            bs = bs[np.isfinite(bs)]
            ps = ps[np.isfinite(ps)]
            ev[tgt] = {
                "n": nn, "auroc": float(obs),
                "auroc_ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                "permutation_p": float((np.sum(np.abs(ps - 0.5) >= abs(obs - 0.5)) + 1) / (len(ps) + 1)),
                "permutation_p_greater": float((np.sum(ps >= obs) + 1) / (len(ps) + 1)),
                "n_pos": n1, "n_boot": int(len(bs)), "n_perm": int(len(ps)),
                "bootstrap_auroc_mean": float(np.mean(bs)),
            }
        else:
            rx = rankdata(xx)
            ry = rankdata(yy)
            obs = float(_row_corr(rx[None, :], ry[None, :])[0])
            if full:
                ryb = p["ry_boot"]
                ryp = p["ry_perm"]
            else:
                ryb = rankdata(yy[boot], axis=1)
                ryp = rankdata(yy[perm], axis=1)
            rxb = rankdata(xx[boot], axis=1)
            bs = _row_corr(rxb, ryb)
            ps = _row_corr(np.broadcast_to(rx[None, :], ryp.shape), ryp)
            bs = bs[np.isfinite(bs)]
            ps = ps[np.isfinite(ps)]
            ev[tgt] = {
                "n": nn, "spearman": float(obs),
                "bootstrap_spearman_ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                "permutation_p": float((np.sum(np.abs(ps) >= abs(obs)) + 1) / (len(ps) + 1)),
                "permutation_p_greater": float((np.sum(ps >= obs) + 1) / (len(ps) + 1)),
                "n_boot": int(len(bs)), "n_perm": int(len(ps)),
                "bootstrap_spearman_mean": float(np.mean(bs)),
            }
    return ev


_EV = {}


def _eval_init(sub, B, seed):
    _EV["df"] = sub
    _EV["B"] = int(B)
    _EV["seed"] = int(seed)
    _EV["cache"] = _target_cache(sub, B=int(B), seed=int(seed))


def _eval_worker(chunk):
    out = {}
    for mi, name, colmap in chunk:
        out[name] = _evaluate_one(colmap, _EV["cache"], _EV["B"], _EV["seed"], mi)
    return out


# --------------------------------------------------------------------------- #
# core stage
# --------------------------------------------------------------------------- #
def stage_core(workers=4, B=5000):
    t_start = time.time()
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    ann = c5.annotate_all_jain()
    abs_list = sorted(ann)
    assert len(abs_list) == 137, len(abs_list)
    missing = [a for a in abs_list if not (PDBDIR / f"{a}.pdb").exists()]
    assert not missing, missing[:5]
    log("Phase2 v63 core: Jain137 whole+CDR(+-1); modes PBS_HH(PRIMARY)/PBS_TR/AM_HH; "
        "envs PBS_74/HIC_AS15/ACSINS_LOW; cap_c_term=True; R_foot=7.5 dr=2.0; tau=1.0; "
        "A_bur_patch=640; patch-to-patch self; EM-ASP primary, WW comparator; "
        f"workers={min(4, workers)}", "phase2")

    # ---- score all 137 (raw cache allows build/eval retry without rescoring) ----
    raw_cache = RES / "_phase2_v63_raw.csv"
    t0 = time.time()
    raw = None
    if raw_cache.exists():
        try:
            r0 = pd.read_csv(raw_cache)
            if len(r0) == 137 and sorted(r0["antibody"].tolist()) == abs_list:
                raw = r0
                log("Phase2 v63 core: loaded raw scoring cache _phase2_v63_raw.csv", "phase2")
        except Exception:
            raw = None
    if raw is None:
        rows = []
        with ProcessPoolExecutor(max_workers=min(4, workers), initializer=_core_init,
                                 initargs=(prior, ann)) as ex:
            futs = [ex.submit(_core_worker, a) for a in abs_list]
            for i, f in enumerate(as_completed(futs), 1):
                rows.append(f.result())
                if i % 25 == 0 or i == len(abs_list):
                    log(f"Phase2 v63 core scoring {i}/{len(abs_list)} "
                        f"ok={sum(x.get('status') == 'ok' for x in rows)}", "phase2")
        errs = [r for r in rows if r.get("status") != "ok"]
        assert not errs, errs[:3]
        raw = pd.DataFrame(rows).sort_values("antibody").reset_index(drop=True)
        assert len(raw) == 137, len(raw)
        raw.to_csv(raw_cache, index=False)
    t_score = time.time() - t0

    # ---- label-free medians + scaffold standardization ----
    t0 = time.time()
    base_cols = {
        "antibody": raw["antibody"].to_numpy(),
        "model_file": np.array([f"{a}.pdb" for a in raw["antibody"]], dtype=object),
        "n_res": raw["n_res"].to_numpy(int),
        "n_disulfides": raw["n_disulfides"].to_numpy(int),
        "cdr_available": raw["cdr_available"].to_numpy(bool),
        "cdr_n_res": raw["cdr_n_res"].to_numpy(int),
        "cdr_n_patch_centers": raw["cdr_n_patch_centers"].to_numpy(int),
    }
    cols = {}
    meds = {}
    n = len(raw)
    for env, mode in CORE_ENV_MODES:
        for dom in DOMS:
            sticks = {c: raw[f"r|{env}|{mode}|{dom}|{c}"].to_numpy(float) for c in PHASES}
            med = {c: float(np.median(sticks[c])) for c in PHASES}
            meds.setdefault(env, {}).setdefault(mode, {}).setdefault(dom, {}).update(med)
            std_cols = {k: np.empty(n) for k in
                        [f"R_{c}_scaf" for c in PHASES] +
                        [f"R_LSE_{s}_scaf" for s in "ABC"] +
                        [f"H_NO_{s}_scaf" for s in "ABC"] +
                        [f"P_fail_{s}_scaf" for s in "ABC"]}
            for i in range(n):
                st_i = {c: float(sticks[c][i]) for c in PHASES}
                sd = e6.standardize_scaffold(st_i, med, prior)
                for k in std_cols:
                    std_cols[k][i] = float(sd[k])
            for pref in WRITE_PREFIXES[(env, mode)]:
                for c in PHASES:
                    cols[f"{pref}_{dom}_stick_{c}"] = sticks[c]
                for k, arr in std_cols.items():
                    cols[f"{pref}_{dom}_{k}"] = arr
    # per env-mode metadata
    for env, mode in CORE_ENV_MODES:
        for pref in WRITE_PREFIXES[(env, mode)]:
            for key in ["net_charge", "sigma_prot_hot", "cdr_sigma_prot_hot",
                        "tr_iters", "tr_converged", "tr_maxerr",
                        "Neff_median", "max_w"]:
                cols[f"{pref}_{key}"] = raw[f"m|{env}|{mode}|{key}"].to_numpy()
    # natural-standardised PBS_74 R fields (frozen natural prior, no scaffold medians)
    for mode in ["HH", "TR"]:
        for dom in DOMS:
            for k in [k for k in raw.columns if k.startswith(f"nat|{mode}|{dom}|")]:
                kk = k.split("|")[-1]
                cols[f"PBS74_nat_{mode}_{dom}_{kk}"] = raw[k].to_numpy(float)
    # explicit aliases: v5/v6-style PBS_74 primary fields (HH)
    for c in PHASES:
        cols[f"R_{c}"] = cols[f"PBS74_nat_HH_whole_R_{c}"]
        cols[f"cdr_R_{c}"] = cols[f"PBS74_nat_HH_cdr_R_{c}"]
        cols[f"R_{c}_scaf"] = cols[f"PBS_HH_whole_R_{c}_scaf"]
        cols[f"cdr_R_{c}_scaf"] = cols[f"PBS_HH_cdr_R_{c}_scaf"]
    for sn in "ABC":
        for agg in ["R_LSE", "H_NO", "P_fail"]:
            cols[f"{agg}_{sn}"] = cols[f"PBS74_nat_HH_whole_{agg}_{sn}"]
            cols[f"cdr_{agg}_{sn}"] = cols[f"PBS74_nat_HH_cdr_{agg}_{sn}"]
            cols[f"{agg}_{sn}_scaf"] = cols[f"PBS_HH_whole_{agg}_{sn}_scaf"]
            cols[f"cdr_{agg}_{sn}_scaf"] = cols[f"PBS_HH_cdr_{agg}_{sn}_scaf"]
    cols["R_ECHO_bath"] = cols["PBS74_nat_HH_whole_R_LSE_A"]
    cols["cdr_R_ECHO_bath"] = cols["PBS74_nat_HH_cdr_R_LSE_A"]
    cols["R_bath_scaf"] = cols["PBS_HH_whole_R_LSE_A_scaf"]
    cols["cdr_R_bath_scaf"] = cols["PBS_HH_cdr_R_LSE_A_scaf"]
    # v6.3: Set A = EM-ASP primary; Set C = WW comparator
    cols["R_bath3_em_scaf"] = cols["PBS_HH_whole_R_LSE_A_scaf"]
    cols["cdr_R_bath3_em_scaf"] = cols["PBS_HH_cdr_R_LSE_A_scaf"]
    cols["R_bath3_ww_scaf"] = cols["PBS_HH_whole_R_LSE_C_scaf"]
    cols["cdr_R_bath3_ww_scaf"] = cols["PBS_HH_cdr_R_LSE_C_scaf"]

    out = pd.concat([pd.DataFrame(base_cols), pd.DataFrame(cols)], axis=1)

    # ---- merge frozen v5 assays / baselines / archived scores ----
    v5 = pd.read_csv(V5_CSV)
    assert len(v5) == 137, len(v5)
    v5_keep = v5[["antibody"] + ASSAY_KEEP + V5_ARCHIVE].copy()
    v5_keep = v5_keep.rename(columns={c: f"v5_{c}" for c in V5_ARCHIVE})
    v5_keep = v5_keep.rename(columns={"net_charge": "net_charge_legacy"})
    out = out.merge(v5_keep, on="antibody", how="left", validate="one_to_one")
    assert len(out) == 137
    out["net_charge_cap"] = out["PBS_HH_net_charge"]
    out["old_Z_stick"] = out["whole_Z_stick"]

    # ---- merge frozen v6.1 archived scores (primary HH axes) ----
    v61 = pd.read_csv(V61_CSV)
    assert len(v61) == 137, len(v61)
    v61_cols = [f"PBS_HH_{d}_{m}" for d in DOMS for m in V61_ARCHIVE]
    assert all(c in v61.columns for c in v61_cols), [c for c in v61_cols if c not in v61.columns][:5]
    v61_keep = v61[["antibody"] + v61_cols].copy()
    v61_keep = v61_keep.rename(columns={c: f"v61_{c}" for c in v61_cols})
    out = out.merge(v61_keep, on="antibody", how="left", validate="one_to_one")
    assert len(out) == 137

    # ---- merge frozen v6.2 archived scores (HH primary axes) ----
    v62 = pd.read_csv(V62_CSV)
    assert len(v62) == 137, len(v62)
    v62_cols = [f"PBS_HH_{d}_{m}" for d in DOMS for m in V62_ARCHIVE]
    assert all(c in v62.columns for c in v62_cols), [c for c in v62_cols if c not in v62.columns][:5]
    v62_keep = v62[["antibody"] + v62_cols].copy()
    v62_keep = v62_keep.rename(columns={c: f"v62_{c}" for c in v62_cols})
    out = out.merge(v62_keep, on="antibody", how="left", validate="one_to_one")
    assert len(out) == 137

    # sanity
    assert (out["multi_flag"].astype(int) == (out["n_flags"] >= 2).astype(int)).all()
    assert (out["any_flag"].astype(int) == (out["n_flags"] >= 1).astype(int)).all()
    assert (out["nonapproved"].astype(int) == (out["approved"] == 0).astype(int)).all()

    df = out
    df.to_csv(CSV_OUT, index=False)
    t_build = time.time() - t0
    log(f"Phase2 v63 core CSV written: {CSV_OUT.name} rows={len(df)} cols={df.shape[1]} "
        f"score_wall={t_score:.1f}s build_merge={t_build:.1f}s", "phase2")

    # ---- evaluation method specs ----
    specs = {}
    for mode in CORE_MODES:
        for dom in DOMS:
            for met in EVAL_METRICS:
                name = f"{mode}_{dom}_{met}"
                if mode.startswith("AM"):
                    cm = {}
                    for t in TARGETS:
                        if t in ("HIC", "SMAC"):
                            cm[t] = f"{mode}_hic_{dom}_{met}"
                        elif t == "AC_SINS":
                            cm[t] = f"{mode}_acsins_{dom}_{met}"
                        else:
                            cm[t] = f"{mode}_{dom}_{met}"
                    specs[name] = cm
                else:
                    specs[name] = name
    for b in CLASSICAL_BASELINES:
        specs[b] = b
    for vname in V5_ARCHIVE:
        specs[f"v5_{vname}"] = f"v5_{vname}"
    for c in v61_cols:
        specs[f"v61_{c}"] = f"v61_{c}"
    for c in v62_cols:
        specs[f"v62_{c}"] = f"v62_{c}"
    missing_cols = set()
    for name, cm in specs.items():
        if isinstance(cm, dict):
            for c in cm.values():
                if c not in df.columns:
                    missing_cols.add(c)
        elif cm not in df.columns:
            missing_cols.add(cm)
    assert not missing_cols, sorted(missing_cols)[:10]
    methods = {name: (name if not isinstance(cm, dict) else
                      f"assay-matched target-aware: PSR/BVP->PBS_74, HIC/SMAC->HIC_AS15, AC_SINS->ACSINS_LOW, other->PBS_74; base={name}")
               for name, cm in specs.items()}

    log(f"Phase2 v63 evaluation: 5000 bootstrap + 5000 label permutations, "
        f"{len(specs)} methods x {len(TARGETS)} targets, workers={min(4, workers)}", "phase2")
    t0 = time.time()
    items = list(specs.items())
    nch = min(4, max(1, workers))
    chunks = [[] for _ in range(nch)]
    for mi, (nm, cm) in enumerate(items):
        chunks[mi % nch].append((mi, nm, cm))
    ev = {}
    with ProcessPoolExecutor(max_workers=min(4, workers), initializer=_eval_init,
                             initargs=(df, B, 20261228)) as ex:
        futs = [ex.submit(_eval_worker, ch) for ch in chunks if ch]
        for f in as_completed(futs):
            ev.update(f.result())
    ev_time = time.time() - t0
    assert len(ev) == len(specs), (len(ev), len(specs))
    log(f"Phase2 v63 evaluation done in {ev_time:.1f}s "
        f"({len(specs)} methods x {len(TARGETS)} targets)", "phase2")

    v5sum = json.loads(V5_SUM.read_text(encoding="utf-8"))
    v6sum = json.loads(V6_SUM.read_text(encoding="utf-8"))
    v4sum = json.loads(V4_SUM.read_text(encoding="utf-8"))
    v61sum = json.loads(V61_SUM.read_text(encoding="utf-8"))
    v62sum = json.loads(V62_SUM.read_text(encoding="utf-8"))
    g7 = _gate7(ev, v5sum, v6sum, v4sum, v61sum)
    direct = _direct_comparison(ev, v4sum, v5sum, v6sum, v61sum, v62sum)

    summary = {
        "schema": "echo_v63.phase2.jain137.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n": int(len(df)),
        "cohort": {
            "n": int(len(df)), "approved": int(df.approved.sum()),
            "phase2": int((df.clinical_status == "Phase 2").sum()),
            "phase3": int((df.clinical_status == "Phase 3").sum()),
            "nonapproved": int((df.approved == 0).sum()),
            "n_flags_ge2_multi_flag": int(df.multi_flag.sum()),
            "n_flags_ge1_any_flag": int(df.any_flag.sum()),
            "n_flags_mean": float(df.n_flags.mean()),
            "high_risk_count_distribution": {str(k): int(v) for k, v in df.high_risk_count.value_counts().sort_index().items()},
            "cdr_available": int(df.cdr_available.sum()),
            "cdr_n_res_summary": {"min": int(df.cdr_n_res.min()), "median": float(df.cdr_n_res.median()),
                                   "max": int(df.cdr_n_res.max())},
        },
        "prior": {"path": str(PRIOR_PATH), "frozen": True, "n_domains": int(prior.get("n_domains", 710)),
                  "gate4_pass": bool(prior.get("gate4_pass", False)),
                  "sigma_prot_hot_median": prior["sigma_prot_hot"]["median"],
                  "frac_below_sigma_crit": prior["sigma_prot_hot"]["frac_below_sigma_crit"],
                  "size_invariance": prior.get("size_invariance", {})},
        "scoring": {
            "core": "echo63_core.v63_fields + standardize_scaffold; exposure kappa_surf=14, kappa_bur=6.5; tau=1.0 all phases; A_bur_patch=640; self=patch-to-patch (mu_self_em=N_foot*(cbar_k^T M_PHYS cbar_k)-h_EM; self_ww with h_ww; dipole unchanged); EM-ASP primary, WW comparator",
            "primary_spec_locked": "PBS_74 + HH + Set A {anion,hyd_em,self_em} + LogSumExp R_LSE_A_scaf (Noisy-OR H_NO_A_scaf companion, z0=0) + cap_c_term=True + R_foot=7.5 dr=2.0",
            "primary_env": "PBS_74 (pH 7.4, I 0.15, 298.15 K) -- REPORTED FIRST",
            "sets": {"A_primary": ["anion", "hyd_em", "self_em"],
                     "B_prot_em": ["anion", "prot_em", "self_em"],
                     "C_ww_comparator": ["anion", "hyd_ww", "self_ww"]},
            "phases": PHASES,
            "tau": 1.0, "A_bur_patch": 640.0, "N_foot": 16.0,
            "assay_matched_envs": {"HIC": "HIC_AS15 (pH 7.0, I 4.50, 298.15 K)",
                                   "SMAC": "HIC_AS15 (psr/bvp->PBS_74)",
                                   "ACSINS": "ACSINS_LOW (pH 6.0, I 0.02, 298.15 K)",
                                   "PSR/BVP": "PBS_74"},
            "cap_c_term": True, "R_foot": 7.5, "dr": 2.0,
            "self_mode": "patch_to_patch",
            "self_phase_definition": "mu_self_em=N_foot*(cbar_k^T M_PHYS cbar_k)-h_EM; mu_self_ww=N_foot*(cbar_k^T M_PHYS cbar_k)-h_ww; Psi_self=softmin(mu_self)-dipole; cbar_k=sum_j w_kj c_j",
            "cdr_mask": "echo5_cdr.annotate_all_jain() + cdr_chains_mask(st, ranges, expand=1); 137/137",
            "cdr_domain_note": "CDR-focused fields use the same whole-Fv exposure and all-residue footprint; only patch centers are restricted to CDR+-1.",
            "label_free_scaffold_medians": meds,
            "column_naming": ("PBS_HH_*/PBS_TR_* = PBS_74 HH/TR; AM_HH_* = PBS_74 base (PSR/BVP and non-assay targets); "
                              "AM_HH_hic_* = HIC_AS15 (HIC/SMAC); AM_HH_acsins_* = ACSINS_LOW (AC-SINS); "
                              "whole_ vs cdr_ domain tag; R_{phase}_scaf / R_LSE_{A,B,C}_scaf / H_NO_{A,B,C}_scaf / P_fail_{A,B,C}_scaf; "
                              "PBS74_nat_{mode}_{dom}_* = frozen natural-prior standardisation (no scaffold median); "
                              "v61_* = frozen v6.1 archived scores from results/echo_v61/phase2_jain137_v61.csv; "
                              "v62_* = frozen v6.2 archived scores from results/echo_v62/phase2_jain137_v62.csv."),
            "P_fail_note": "P_fail_{A,B,C}_scaf = -expm1(-H_NO_{A,B,C}_scaf); strictly monotone transform, rank metrics identical to H_NO.",
            "v5_R_AC_note": "Requested v5 archived 'R_AC' does not exist in results/echo_v5/phase2_jain137_v5.csv; all available archived aggregates are carried as v5_* (R_bath_scaf,R_prot_scaf,R_anion_scaf,R_self_scaf,R_ECHO_bath,R_hyd_self, whole+CDR). No R_AC was fabricated.",
        },
        "targets": {"continuous": TARGETS_CONT, "binary": TARGETS_BIN,
                    "definitions": {"multi_flag": "n_flags>=2", "any_flag": "n_flags>=1",
                                    "nonapproved": "approved==0 (AUROC equivalent to approved vs phase2/3)",
                                    "high_risk_count": "total n_flags (0-6)"}},
        "methods": methods,
        "method_groups": {
            "primary_whole": ["PBS_HH_whole_R_LSE_A_scaf", "PBS_HH_whole_H_NO_A_scaf"],
            "primary_cdr": ["PBS_HH_cdr_R_LSE_A_scaf", "PBS_HH_cdr_H_NO_A_scaf"],
            "PBS_HH": [m for m in specs if m.startswith("PBS_HH_")],
            "PBS_TR": [m for m in specs if m.startswith("PBS_TR_")],
            "AM_HH": [m for m in specs if m.startswith("AM_HH_")],
            "classical_baselines": CLASSICAL_BASELINES,
            "v5_archive": [f"v5_{v}" for v in V5_ARCHIVE],
            "v61_archive": [f"v61_{c}" for c in v61_cols],
            "v62_archive": [f"v62_{c}" for c in v62_cols],
        },
        "evaluation": ev,
        "gate7_checks": g7,
        "gate7_pass": bool(g7["gate7_pass"]),
        "gate7_note": ("Primary = PBS_74 + HH + Set A (EM-ASP) + LogSumExp R_LSE_A_scaf (whole & CDR). Required: multi-flag AUROC >0.68 whole and "
                       ">0.70 CDR, beating all six classical baselines in both domains; R_anion_scaf-PSR positive permutation p<0.005 "
                       "whole & CDR; R_hyd_em_scaf HIC >=0.48 whole AND >=0.52 CDR, each permutation p<0.0005. "
                       "H_NO_A (z0=0), Set B, Set C (WW comparator), assay-matched E, TR are reported side-by-side and never substituted."),
        "progression_v4_v5_v6_v61_v62_v63": direct,
        "direct_v4_v5_v6_v61_v62": direct,
        "statistics": {
            "n_bootstrap": int(B), "n_permutations": int(B), "seed": 20261228,
            "ci": "percentile 2.5/97.5 of paired case bootstrap",
            "permutation_p": "two-sided label permutation: (#{|stat_perm-null|>=|obs-null|}+1)/(B+1)",
            "permutation_p_greater": "one-sided positive",
            "bootstrap": "paired case resampling (x,y), shared indices per target across methods",
            "permutation": "labels permuted on original sample, shared permutations per target across methods",
            "multiple_comparison_note": "p values are per-method descriptive; no family-wise/multiple-testing correction applied.",
        },
        "runtimes_seconds": {"core_scoring": float(t_score), "build_merge": float(t_build),
                             "core_evaluation": float(ev_time), "core_total": float(time.time() - t_start)},
        "perturbation_0p5A_allatom": None,
        "radius_sweep": None,
        "gate6_checks": None,
        "gate6_pass": None,
        "caveats": [
            "ZERO-LEAKAGE: only results/echo_v5, results/echo_v4, results/echo_v6, results/echo_v61, data_cache/echo_ncs/jain, frozen natural_prior_v63.json (n=710) and echo5_cdr were read; no protected blind-test input touched.",
            "PBS_74 + HH + Set A (EM-ASP) + R_LSE_A_scaf is the locked PRIMARY and is reported first; H_NO_A companion, TR, assay-matched E and sets B/C are explicitly secondary and never substituted.",
            "Frozen natural prior was calibrated with cap_c_term=False (natural domains); here cap_c_term=True for all Jain Fv scoring (v6.1 primary-spec lock retained through v6.3 comparability).",
            "v6.3 changes vs v6.2 (ONLY 3 fixes): R_foot=7.5, dr=2.0 (was 6.5 / 1.8); A_bur_patch=640 A^2 (was 320); self phase is patch-to-patch: mu_self_em=N_foot*(cbar_k^T M_PHYS cbar_k)-h_EM and mu_self_ww with h_ww (was w@(V mu_B)); dipole term unchanged (sqrt(phi_max_pos*phi_max_neg)); everything else identical to v6.2 (7 phases; Sets A/B/C; LSE primary R_LSE_A; H_NO z0=0; HH primary, TR companion; assay-matched; cap_c_term=True).",
            "v6.2 changes vs v6.1: R_foot=6.5, dr=1.8; tau=1.0 ALL phases; atomic L1 area-normalised EM-ASP hydrophobic physics primary (A_bur_patch=320 A^2, mu_hyd_em=-h_EM; mu_prot_em=N_foot*(w@(V mu_p))-h_EM); WW comparator retained (hyd_ww/prot_ww/self_ww); Set A={anion,hyd_em,self_em}, B={anion,prot_em,self_em}, C={anion,hyd_ww,self_ww}; PRIMARY aggregator = LogSumExp R_LSE_A, H_NO_A=sum ln(1+exp(R_c)) at z0=0 companion; P_fail=-expm1(-H).",
            "Scaffold medians are label-free cohort medians over all 137 Jain Fv structures per environment, mode and domain; scores are relative to this cohort. standardize_natural/standardize_scaffold have no prot_mode arg in v6.3; the same frozen natural prior is used for HH and TR companion (TR uses the same phase_reference/SD, with TR-specific phase sticks and scaffold medians).",
            "AM (assay-matched, E) methods are target-aware: PSR/BVP->PBS_74, HIC/SMAC->HIC_AS15, AC_SINS->ACSINS_LOW; non-assay targets (multi_flag, any_flag, high_risk_count, nonapproved, CIC, ELISA) use PBS_74.",
            "CDR-focused scoring restricts patch centers to CDR+-1 while keeping whole-Fv exposure and footprint.",
            "net_charge_cap = v6.3 HH PBS_74 cap_c_term=True whole-Fv net charge; net_charge_legacy = v5 frozen net_charge; pI/GRAVY/SAP_R5/SAP_R10 are v5-frozen.",
            "v5 archived scores are carried as v5_* from frozen results/echo_v5/phase2_jain137_v5.csv; v6.1 archived scores carried as v61_* from results/echo_v61/phase2_jain137_v61.csv; v6.2 archived scores carried as v62_* from results/echo_v62/phase2_jain137_v62.csv; v5 has no R_AC column (see scoring.v5_R_AC_note).",
            "P_fail_A/B/C is a monotone transform of H_NO_A/B/C; rank-based AUROC/Spearman are identical and not re-evaluated separately.",
            "Permutation p values are two-sided; 5,000 draws give minimum attainable p=1/5001=0.0002, hence p<0.0005 means no permutation draw reached the observed statistic.",
            "v6.3 TR companion uses the same frozen natural prior (no TR-specific prior exists); TR fields are secondary diagnostics only.",
            "cdr-focused R_hyd_em_scaf HIC etc use whole-Fv exposure and residue footprint with CDR+-1 patch centers.",
        ],
    }
    SUM_OUT.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log(f"Phase2 v63 core checkpoint: n={len(df)} gate7_pass={summary['gate7_pass']}; "
        f"PBS_HH R_LSE_A_scaf multi AUC whole/cdr={g7['primary_LSE_A']['multi_flag_auroc_whole']:.4f}/"
        f"{g7['primary_LSE_A']['multi_flag_auroc_cdr']:.4f}; "
        f"H_NO_A multi AUC whole/cdr={g7['H_NO_A_companion']['multi_flag_auroc_whole']:.4f}/"
        f"{g7['H_NO_A_companion']['multi_flag_auroc_cdr']:.4f}; "
        f"anion PSR whole/cdr={g7['anion_PSR']['whole']['spearman']:.4f}/{g7['anion_PSR']['cdr']['spearman']:.4f}; "
        f"hyd_em HIC whole/cdr={g7['hyd_em_HIC']['whole']['spearman']:.4f}/{g7['hyd_em_HIC']['cdr']['spearman']:.4f} "
        f"(p {g7['hyd_em_HIC']['whole']['permutation_p']:.4g}/{g7['hyd_em_HIC']['cdr']['permutation_p']:.4g}); "
        f"wall={time.time()-t_start:.1f}s", "phase2")
    return summary


# --------------------------------------------------------------------------- #
# Gate-7 and direct progression
# --------------------------------------------------------------------------- #
def _gate7(ev, v5sum, v6sum, v4sum, v61sum=None):
    g = {}
    def M(dom, met, tag="PBS_HH"):
        return f"{tag}_{dom}_{met}"
    def mval(m, t):
        return _metric_val(ev, m, t)
    def ci(m, t, k="auroc_ci95"):
        return ev.get(m, {}).get(t, {}).get(k)
    def pval(m, t):
        return _v(ev, m, t, "permutation_p")
    def row(m, ts=("multi_flag", "PSR", "HIC", "AC_SINS")):
        return {t: mval(m, t) for t in ts}

    cl = {m: mval(m, "multi_flag") for m in CLASSICAL_BASELINES}
    best = max(cl, key=lambda k: cl[k] if cl[k] is not None else -1)
    g["classical_baselines_multi_flag_auroc"] = cl
    g["best_classical_baseline"] = {"method": best, "multi_flag_auroc": cl[best]}

    # ---------------- PRIMARY: PBS_HH R_LSE_A_scaf (LSE, Set A EM-ASP) --------
    pw, pc = M("whole", "R_LSE_A_scaf"), M("cdr", "R_LSE_A_scaf")
    wa, ca = mval(pw, "multi_flag"), mval(pc, "multi_flag")
    g["primary_LSE_A"] = {
        "method_whole": pw, "method_cdr": pc,
        "spec": "PBS_74 + HH + Set A (anion,hyd_em,self_em) + LogSumExp R_LSE_A_scaf; cap_c_term=True; R_foot=7.5 dr=2.0 tau=1.0; A_bur_patch=640; self=patch-to-patch",
        "multi_flag_auroc_whole": wa, "multi_flag_auroc_whole_ci95": ci(pw, "multi_flag"),
        "multi_flag_perm_p_whole": pval(pw, "multi_flag"), "multi_flag_n_pos": ev[pw]["multi_flag"].get("n_pos"),
        "multi_flag_auroc_cdr": ca, "multi_flag_auroc_cdr_ci95": ci(pc, "multi_flag"),
        "multi_flag_perm_p_cdr": pval(pc, "multi_flag"),
        "whole_gt_0.68": bool(wa is not None and wa > 0.68),
        "cdr_gt_0.70": bool(ca is not None and ca > 0.70),
        "beats_all_six_classical_whole": bool(wa is not None and all(cl[k] is not None and wa > cl[k] for k in CLASSICAL_BASELINES)),
        "beats_all_six_classical_cdr": bool(ca is not None and all(cl[k] is not None and ca > cl[k] for k in CLASSICAL_BASELINES)),
        "best_classical_baseline": {"method": best, "auroc": cl[best]},
        "primary_minus_best_classical_whole": (float(wa - cl[best]) if wa is not None and cl[best] is not None else None),
        "primary_minus_best_classical_cdr": (float(ca - cl[best]) if ca is not None and cl[best] is not None else None),
        "any_flag_auroc_whole": mval(pw, "any_flag"), "any_flag_auroc_cdr": mval(pc, "any_flag"),
        "high_risk_count_spearman_whole": mval(pw, "high_risk_count"),
        "high_risk_count_spearman_cdr": mval(pc, "high_risk_count"),
        "nonapproved_auroc_whole": mval(pw, "nonapproved"), "nonapproved_auroc_cdr": mval(pc, "nonapproved"),
        "PSR_spearman_whole": mval(pw, "PSR"), "PSR_spearman_cdr": mval(pc, "PSR"),
        "HIC_spearman_whole": mval(pw, "HIC"), "HIC_spearman_cdr": mval(pc, "HIC"),
        "AC_SINS_spearman_whole": mval(pw, "AC_SINS"), "AC_SINS_spearman_cdr": mval(pc, "AC_SINS"),
    }

    # ---------------- H_NO_A companion (z0=0) --------------------------------
    hw, hc = M("whole", "H_NO_A_scaf"), M("cdr", "H_NO_A_scaf")
    g["H_NO_A_companion"] = {
        "method_whole": hw, "method_cdr": hc, "z0": 0.0,
        "note": "H_NO_A=sum_c ln(1+exp(R_c)); same Set A; companion only, never substituted for primary R_LSE_A.",
        "multi_flag_auroc_whole": mval(hw, "multi_flag"), "multi_flag_auroc_cdr": mval(hc, "multi_flag"),
        "multi_flag_auroc_whole_ci95": ci(hw, "multi_flag"), "multi_flag_auroc_cdr_ci95": ci(hc, "multi_flag"),
        "multi_flag_perm_p_whole": pval(hw, "multi_flag"), "multi_flag_perm_p_cdr": pval(hc, "multi_flag"),
        "PSR_spearman_whole": mval(hw, "PSR"), "PSR_spearman_cdr": mval(hc, "PSR"),
        "HIC_spearman_whole": mval(hw, "HIC"), "HIC_spearman_cdr": mval(hc, "HIC"),
        "AC_SINS_spearman_whole": mval(hw, "AC_SINS"), "AC_SINS_spearman_cdr": mval(hc, "AC_SINS"),
        "P_fail_definition": "-expm1(-H_NO_A_scaf)",
    }

    # ---------------- Sets A/B/C side-by-side (LSE and H_NO) -----------------
    sets = {}
    for sn in "ABC":
        for dom in DOMS:
            r = {}
            for agg in ["R_LSE", "H_NO"]:
                m = M(dom, f"{agg}_{sn}_scaf")
                r[agg] = {"method": m, "multi_flag_auroc": mval(m, "multi_flag"),
                          "multi_flag_perm_p": pval(m, "multi_flag"),
                          "multi_flag_ci95": ci(m, "multi_flag"),
                          "PSR_spearman": mval(m, "PSR"), "PSR_perm_p": pval(m, "PSR"),
                          "HIC_spearman": mval(m, "HIC"), "HIC_perm_p": pval(m, "HIC"),
                          "AC_SINS_spearman": mval(m, "AC_SINS")}
            sets[f"{sn}_{dom}"] = r
    g["sets_side_by_side"] = sets
    sd = {}
    for dom in DOMS:
        for agg in ["H_NO", "R_LSE"]:
            for t in ["HIC", "multi_flag"]:
                a = mval(M(dom, f"{agg}_A_scaf"), t)
                b = mval(M(dom, f"{agg}_B_scaf"), t)
                c = mval(M(dom, f"{agg}_C_scaf"), t)
                sd[f"{dom}_{agg}_{t}"] = {"A": a, "B": b, "C": c,
                                          "A_minus_B": (a - b if a is not None and b is not None else None),
                                          "A_minus_C": (a - c if a is not None and c is not None else None)}
    g["set_deltas_A_minus_B_C"] = sd

    # ---------------- R_anion_scaf -> PSR ------------------------------------
    an = {}
    for dom in DOMS:
        m = M(dom, "R_anion_scaf")
        rho, p = mval(m, "PSR"), pval(m, "PSR")
        an[dom] = {"method": m, "spearman": rho, "ci95": ci(m, "PSR", "bootstrap_spearman_ci95"),
                   "permutation_p": p, "positive_p005": bool(rho is not None and rho > 0 and p is not None and p < 0.005)}
    for dom in DOMS:
        m = M(dom, "R_anion_scaf", "PBS_TR")
        rho, p = mval(m, "PSR"), pval(m, "PSR")
        an[f"TR_{dom}"] = {"method": m, "spearman": rho, "permutation_p": p,
                           "positive_p005": bool(rho is not None and rho > 0 and p is not None and p < 0.005)}
    an["positive_p005_whole"] = bool(an["whole"]["positive_p005"])
    an["positive_p005_cdr"] = bool(an["cdr"]["positive_p005"])
    g["anion_PSR"] = an

    # ---------------- R_hyd_em_scaf -> HIC -----------------------------------
    v5ev = v5sum.get("evaluation", {})
    v5w = _v(v5ev, "R_prot_scaf", "HIC", "spearman")
    v5c = _v(v5ev, "cdr_R_prot_scaf", "HIC", "spearman")
    hh = {"v5_comparator": {"R_prot_scaf_whole": v5w, "cdr_R_prot_scaf_cdr": v5c,
                            "source": "results/echo_v5/phase2_jain137_v5_summary.json"},
          "thresholds": {"whole_ge_0.48": True, "cdr_ge_0.52": True, "perm_p_lt_0.0005": True},
          "whole": {}, "cdr": {}}
    for dom in DOMS:
        base = v5w if dom == "whole" else v5c
        m = M(dom, "R_hyd_em_scaf")
        rho, p = mval(m, "HIC"), pval(m, "HIC")
        thr = 0.48 if dom == "whole" else 0.52
        hh[dom] = {"method": m, "spearman": rho, "ci95": ci(m, "HIC", "bootstrap_spearman_ci95"),
                   "permutation_p": p, "threshold": thr,
                   "ge_threshold": bool(rho is not None and rho >= thr),
                   "p_lt_0.0005": bool(p is not None and p < 0.0005),
                   "v5_R_prot_scaf_spearman": base,
                   "delta_vs_v5": (float(rho - base) if rho is not None and base is not None else None)}
    hh["whole_ge_0.48"] = hh["whole"]["ge_threshold"]
    hh["cdr_ge_0.52"] = hh["cdr"]["ge_threshold"]
    hh["p_lt_0.0005_whole"] = hh["whole"]["p_lt_0.0005"]
    hh["p_lt_0.0005_cdr"] = hh["cdr"]["p_lt_0.0005"]
    hh["both_pass"] = bool(hh["whole_ge_0.48"] and hh["cdr_ge_0.52"] and hh["p_lt_0.0005_whole"] and hh["p_lt_0.0005_cdr"])
    # all 7 phases on HIC (context)
    hh["all_phase_HIC_spearman"] = {dom: {met: mval(M(dom, met), "HIC") for met in PHASE_METRICS} for dom in DOMS}
    g["hyd_em_HIC"] = hh

    # ---------------- assay-matched E vs PBS ---------------------------------
    am = {}
    for dom in DOMS:
        for met in ["R_LSE_A_scaf", "H_NO_A_scaf", "R_LSE_B_scaf", "H_NO_B_scaf",
                    "R_LSE_C_scaf", "H_NO_C_scaf", "R_anion_scaf", "R_hyd_em_scaf",
                    "R_prot_em_scaf", "R_self_em_scaf", "R_hyd_ww_scaf"]:
            ma, mp = f"AM_HH_{dom}_{met}", f"PBS_HH_{dom}_{met}"
            am[f"{dom}_{met}"] = {
                "assay_matched": {t: mval(ma, t) for t in ["PSR", "BVP", "HIC", "SMAC", "AC_SINS", "multi_flag"]},
                "PBS_default": {t: mval(mp, t) for t in ["PSR", "BVP", "HIC", "SMAC", "AC_SINS", "multi_flag"]},
                "delta_AM_minus_PBS": {t: (float(mval(ma, t) - mval(mp, t)) if mval(ma, t) is not None and mval(mp, t) is not None else None)
                                       for t in ["PSR", "BVP", "HIC", "SMAC", "AC_SINS", "multi_flag"]},
            }
    g["assay_matched_E"] = {"note": "E = assay-matched AM_HH: PSR/BVP->PBS_74, HIC/SMAC->HIC_AS15, AC_SINS->ACSINS_LOW, other->PBS_74. Secondary; never substituted.",
                            "by_domain_metric": am}

    # ---------------- TR companion vs HH ------------------------------------
    tr = {}
    for dom in DOMS:
        for met in ["R_LSE_A_scaf", "H_NO_A_scaf", "R_anion_scaf", "R_hyd_em_scaf",
                    "R_prot_em_scaf", "R_self_em_scaf", "R_hyd_ww_scaf",
                    "R_LSE_B_scaf", "H_NO_B_scaf", "R_LSE_C_scaf", "H_NO_C_scaf"]:
            mh, mt = M(dom, met, "PBS_HH"), M(dom, met, "PBS_TR")
            tr[f"{dom}_{met}"] = {
                "HH": {t: mval(mh, t) for t in ["multi_flag", "PSR", "BVP", "HIC", "SMAC", "AC_SINS", "high_risk_count"]},
                "TR": {t: mval(mt, t) for t in ["multi_flag", "PSR", "BVP", "HIC", "SMAC", "AC_SINS", "high_risk_count"]},
                "delta_TR_minus_HH": {t: (float(mval(mt, t) - mval(mh, t)) if mval(mt, t) is not None and mval(mh, t) is not None else None)
                                      for t in ["multi_flag", "PSR", "BVP", "HIC", "SMAC", "AC_SINS", "high_risk_count"]},
            }
    g["TR_companion"] = {"note": "PBS_TR = PBS_74 Tanford-Roxby self-consistent protonation; same frozen natural prior (no TR-specific prior); secondary companion, never substituted.",
                         "by_domain_metric": tr}

    # ---------------- Noisy-OR vs LSE on all targets -------------------------
    nvl = {}
    for dom in DOMS:
        for sn in "ABC":
            for t in TARGETS:
                a = mval(M(dom, f"H_NO_{sn}_scaf"), t)
                b = mval(M(dom, f"R_LSE_{sn}_scaf"), t)
                nvl[f"{dom}_{sn}_{t}"] = {"H_NO": a, "R_LSE": b,
                                          "delta_HNO_minus_LSE": (a - b if a is not None and b is not None else None)}
    g["noisyor_vs_lse"] = nvl

    # ---------------- required components / pass -----------------------------
    req = {
        "primary_R_LSE_A_multi_flag_auroc_whole_gt_0.68": g["primary_LSE_A"]["whole_gt_0.68"],
        "primary_R_LSE_A_multi_flag_auroc_cdr_gt_0.70": g["primary_LSE_A"]["cdr_gt_0.70"],
        "primary_R_LSE_A_beats_all_six_classical_whole": g["primary_LSE_A"]["beats_all_six_classical_whole"],
        "primary_R_LSE_A_beats_all_six_classical_cdr": g["primary_LSE_A"]["beats_all_six_classical_cdr"],
        "anion_PSR_positive_p005_whole": an["positive_p005_whole"],
        "anion_PSR_positive_p005_cdr": an["positive_p005_cdr"],
        "hyd_em_HIC_ge_0.48_whole": hh["whole_ge_0.48"],
        "hyd_em_HIC_ge_0.52_cdr": hh["cdr_ge_0.52"],
        "hyd_em_HIC_p_lt_0.0005_whole": hh["p_lt_0.0005_whole"],
        "hyd_em_HIC_p_lt_0.0005_cdr": hh["p_lt_0.0005_cdr"],
    }
    g["required_components"] = {k: bool(v) for k, v in req.items()}
    g["all_required_pass"] = bool(all(req.values()))
    g["gate7_pass"] = bool(g["all_required_pass"])
    g["diagnostics_not_required_for_pass"] = [
        "H_NO_A (z0=0) companion diagnostics",
        "Set B and Set C (WW comparator) LSE/H_NO on PSR/HIC/multi",
        "Noisy-OR vs LSE deltas",
        "TR companion vs HH deltas",
        "assay-matched E (AM_HH) HIC/SMAC/AC-SINS vs PBS deltas",
        "all 7 phase-level HIC correlations",
    ]
    g["gate7_summary"] = {
        "primary_LSE_A_multi_auroc_whole": wa, "primary_LSE_A_multi_auroc_cdr": ca,
        "H_NO_A_multi_auroc_whole": mval(hw, "multi_flag"), "H_NO_A_multi_auroc_cdr": mval(hc, "multi_flag"),
        "best_classical_multi_auroc": cl[best], "best_classical_method": best,
        "anion_PSR_whole": an["whole"]["spearman"], "anion_PSR_cdr": an["cdr"]["spearman"],
        "anion_PSR_p_whole": an["whole"]["permutation_p"], "anion_PSR_p_cdr": an["cdr"]["permutation_p"],
        "hyd_em_HIC_whole": hh["whole"]["spearman"], "hyd_em_HIC_cdr": hh["cdr"]["spearman"],
        "hyd_em_HIC_p_whole": hh["whole"]["permutation_p"], "hyd_em_HIC_p_cdr": hh["cdr"]["permutation_p"],
        "v5_R_prot_HIC_whole": v5w, "v5_R_prot_HIC_cdr": v5c,
        "gate7_pass": bool(g["gate7_pass"]),
    }
    return g


def _direct_comparison(ev, v4sum, v5sum, v6sum, v61sum=None, v62sum=None):
    v61sum = v61sum or {}
    v62sum = v62sum or {}
    def gs(summary, m, t, k):
        return _f(summary.get("evaluation", {}).get(m, {}).get(t, {}).get(k))
    def g61(m, t, k):
        return gs(v61sum, m, t, k)
    def g62(m, t, k):
        return gs(v62sum, m, t, k)

    out = {
        "multi_flag_auroc_whole": {
            "v4_R_ECHO_bath": gs(v4sum, "R_ECHO_bath", "multi_flag", "auroc"),
            "v5_R_bath_scaf": gs(v5sum, "R_bath_scaf", "multi_flag", "auroc"),
            "v6_R_bath3_ww_scaf": gs(v6sum, "R_bath3_ww_scaf", "multi_flag", "auroc"),
            "v6.1_R_LSE_A_scaf": g61("PBS_HH_whole_R_LSE_A_scaf", "multi_flag", "auroc"),
            "v6.1_H_NO_A_scaf": g61("PBS_HH_whole_H_NO_A_scaf", "multi_flag", "auroc"),
            "v6.2_R_LSE_A_scaf": g62("PBS_HH_whole_R_LSE_A_scaf", "multi_flag", "auroc"),
            "v6.2_H_NO_A_scaf": g62("PBS_HH_whole_H_NO_A_scaf", "multi_flag", "auroc"),
            "v6.3_R_LSE_A_scaf": _v(ev, "PBS_HH_whole_R_LSE_A_scaf", "multi_flag", "auroc"),
            "v6.3_H_NO_A_scaf": _v(ev, "PBS_HH_whole_H_NO_A_scaf", "multi_flag", "auroc"),
        },
        "multi_flag_auroc_cdr": {
            "v4_cdr_R_ECHO_bath": gs(v4sum, "cdr_R_ECHO_bath", "multi_flag", "auroc"),
            "v5_cdr_R_bath_scaf": gs(v5sum, "cdr_R_bath_scaf", "multi_flag", "auroc"),
            "v6_cdr_R_bath3_ww_scaf": gs(v6sum, "cdr_R_bath3_ww_scaf", "multi_flag", "auroc"),
            "v6.1_cdr_R_LSE_A_scaf": g61("PBS_HH_cdr_R_LSE_A_scaf", "multi_flag", "auroc"),
            "v6.1_cdr_H_NO_A_scaf": g61("PBS_HH_cdr_H_NO_A_scaf", "multi_flag", "auroc"),
            "v6.2_cdr_R_LSE_A_scaf": g62("PBS_HH_cdr_R_LSE_A_scaf", "multi_flag", "auroc"),
            "v6.2_cdr_H_NO_A_scaf": g62("PBS_HH_cdr_H_NO_A_scaf", "multi_flag", "auroc"),
            "v6.3_cdr_R_LSE_A_scaf": _v(ev, "PBS_HH_cdr_R_LSE_A_scaf", "multi_flag", "auroc"),
            "v6.3_cdr_H_NO_A_scaf": _v(ev, "PBS_HH_cdr_H_NO_A_scaf", "multi_flag", "auroc"),
        },
        "PSR_spearman_whole": {
            "v4_R_anion": gs(v4sum, "R_anion", "PSR", "spearman"),
            "v5_R_anion_scaf": gs(v5sum, "R_anion_scaf", "PSR", "spearman"),
            "v6_R_anion_scaf": gs(v6sum, "R_anion_scaf", "PSR", "spearman"),
            "v6.1_R_anion_scaf": g61("PBS_HH_whole_R_anion_scaf", "PSR", "spearman"),
            "v6.2_R_anion_scaf": g62("PBS_HH_whole_R_anion_scaf", "PSR", "spearman"),
            "v6.3_R_anion_scaf": _v(ev, "PBS_HH_whole_R_anion_scaf", "PSR", "spearman"),
        },
        "PSR_spearman_cdr": {
            "v4_cdr_R_anion": gs(v4sum, "cdr_R_anion", "PSR", "spearman"),
            "v5_cdr_R_anion_scaf": gs(v5sum, "cdr_R_anion_scaf", "PSR", "spearman"),
            "v6_cdr_R_anion_scaf": gs(v6sum, "cdr_R_anion_scaf", "PSR", "spearman"),
            "v6.1_cdr_R_anion_scaf": g61("PBS_HH_cdr_R_anion_scaf", "PSR", "spearman"),
            "v6.2_cdr_R_anion_scaf": g62("PBS_HH_cdr_R_anion_scaf", "PSR", "spearman"),
            "v6.3_cdr_R_anion_scaf": _v(ev, "PBS_HH_cdr_R_anion_scaf", "PSR", "spearman"),
        },
        "HIC_spearman_whole": {
            "v4_R_prot": gs(v4sum, "R_prot", "HIC", "spearman"),
            "v5_R_prot_scaf": gs(v5sum, "R_prot_scaf", "HIC", "spearman"),
            "v6_R_prot_scaf": gs(v6sum, "R_prot_scaf", "HIC", "spearman"),
            "v6.1_R_prot_scaf": g61("PBS_HH_whole_R_prot_scaf", "HIC", "spearman"),
            "v6.1_R_hyd_ww_scaf": g61("PBS_HH_whole_R_hyd_ww_scaf", "HIC", "spearman"),
            "v6.1_R_hyd_em_scaf": g61("PBS_HH_whole_R_hyd_em_scaf", "HIC", "spearman"),
            "v6.2_R_hyd_em_scaf": g62("PBS_HH_whole_R_hyd_em_scaf", "HIC", "spearman"),
            "v6.2_R_prot_em_scaf": g62("PBS_HH_whole_R_prot_em_scaf", "HIC", "spearman"),
            "v6.2_R_hyd_ww_scaf": g62("PBS_HH_whole_R_hyd_ww_scaf", "HIC", "spearman"),
            "v6.3_R_hyd_em_scaf": _v(ev, "PBS_HH_whole_R_hyd_em_scaf", "HIC", "spearman"),
            "v6.3_R_prot_em_scaf": _v(ev, "PBS_HH_whole_R_prot_em_scaf", "HIC", "spearman"),
            "v6.3_R_hyd_ww_scaf": _v(ev, "PBS_HH_whole_R_hyd_ww_scaf", "HIC", "spearman"),
        },
        "HIC_spearman_cdr": {
            "v4_cdr_R_prot": gs(v4sum, "cdr_R_prot", "HIC", "spearman"),
            "v5_cdr_R_prot_scaf": gs(v5sum, "cdr_R_prot_scaf", "HIC", "spearman"),
            "v6_cdr_R_prot_scaf": gs(v6sum, "cdr_R_prot_scaf", "HIC", "spearman"),
            "v6.1_cdr_R_prot_scaf": g61("PBS_HH_cdr_R_prot_scaf", "HIC", "spearman"),
            "v6.1_cdr_R_hyd_ww_scaf": g61("PBS_HH_cdr_R_hyd_ww_scaf", "HIC", "spearman"),
            "v6.1_cdr_R_hyd_em_scaf": g61("PBS_HH_cdr_R_hyd_em_scaf", "HIC", "spearman"),
            "v6.2_cdr_R_hyd_em_scaf": g62("PBS_HH_cdr_R_hyd_em_scaf", "HIC", "spearman"),
            "v6.2_cdr_R_prot_em_scaf": g62("PBS_HH_cdr_R_prot_em_scaf", "HIC", "spearman"),
            "v6.2_cdr_R_hyd_ww_scaf": g62("PBS_HH_cdr_R_hyd_ww_scaf", "HIC", "spearman"),
            "v6.3_cdr_R_hyd_em_scaf": _v(ev, "PBS_HH_cdr_R_hyd_em_scaf", "HIC", "spearman"),
            "v6.3_cdr_R_prot_em_scaf": _v(ev, "PBS_HH_cdr_R_prot_em_scaf", "HIC", "spearman"),
            "v6.3_cdr_R_hyd_ww_scaf": _v(ev, "PBS_HH_cdr_R_hyd_ww_scaf", "HIC", "spearman"),
        },
        "AC_SINS_spearman_whole": {
            "v4_R_ECHO_bath": gs(v4sum, "R_ECHO_bath", "AC_SINS", "spearman"),
            "v5_R_bath_scaf": gs(v5sum, "R_bath_scaf", "AC_SINS", "spearman"),
            "v6_R_hyd_em_scaf": gs(v6sum, "R_hyd_em_scaf", "AC_SINS", "spearman"),
            "v6.1_R_hyd_em_scaf": g61("PBS_HH_whole_R_hyd_em_scaf", "AC_SINS", "spearman"),
            "v6.2_R_hyd_em_scaf": g62("PBS_HH_whole_R_hyd_em_scaf", "AC_SINS", "spearman"),
            "v6.2_R_LSE_A_scaf": g62("PBS_HH_whole_R_LSE_A_scaf", "AC_SINS", "spearman"),
            "v6.3_R_hyd_em_scaf": _v(ev, "PBS_HH_whole_R_hyd_em_scaf", "AC_SINS", "spearman"),
            "v6.3_R_LSE_A_scaf": _v(ev, "PBS_HH_whole_R_LSE_A_scaf", "AC_SINS", "spearman"),
        },
        "AC_SINS_spearman_cdr": {
            "v4_cdr_R_ECHO_bath": gs(v4sum, "cdr_R_ECHO_bath", "AC_SINS", "spearman"),
            "v5_cdr_R_bath_scaf": gs(v5sum, "cdr_R_bath_scaf", "AC_SINS", "spearman"),
            "v6_cdr_R_hyd_em_scaf": gs(v6sum, "cdr_R_hyd_em_scaf", "AC_SINS", "spearman"),
            "v6.1_cdr_R_hyd_em_scaf": g61("PBS_HH_cdr_R_hyd_em_scaf", "AC_SINS", "spearman"),
            "v6.2_cdr_R_hyd_em_scaf": g62("PBS_HH_cdr_R_hyd_em_scaf", "AC_SINS", "spearman"),
            "v6.2_cdr_R_LSE_A_scaf": g62("PBS_HH_cdr_R_LSE_A_scaf", "AC_SINS", "spearman"),
            "v6.3_cdr_R_hyd_em_scaf": _v(ev, "PBS_HH_cdr_R_hyd_em_scaf", "AC_SINS", "spearman"),
            "v6.3_cdr_R_LSE_A_scaf": _v(ev, "PBS_HH_cdr_R_LSE_A_scaf", "AC_SINS", "spearman"),
        },
        "gates": {
            "v4": {"gate4_pass": v4sum.get("gate4_pass"), "gate4_cdr_pass": v4sum.get("gate4_cdr_pass")},
            "v5": {"gate4_pass": v5sum.get("gate4_pass"), "gate4_cdr_pass": v5sum.get("gate4_cdr_pass")},
            "v6": {"gate7_pass": v6sum.get("gate7_pass"), "gate6_pass": v6sum.get("gate6_pass")},
            "v6.1": {"gate7_pass": v61sum.get("gate7_pass"), "gate6_pass": v61sum.get("gate6_pass")},
            "v6.2": {"gate7_pass": v62sum.get("gate7_pass"), "gate6_pass": v62sum.get("gate6_pass")},
            "v6.3": {"gate7_pass": None, "gate6_pass": None},
        },
        "note": ("v4/v5/v6/v6.1/v6.2/v6.3 aggregated columns differ (v4 R_ECHO_bath natural LSE; v5 R_bath_scaf 3-phase LSE; "
                 "v6 R_bath3_ww_scaf; v6.1 H_NO_A_scaf Noisy-OR primary; v6.2 R_LSE_A_scaf EM-ASP LSE primary; "
                 "v6.3 R_LSE_A_scaf EM-ASP LSE primary with R_foot=7.5 dr=2.0, A_bur_patch=640, patch-to-patch self). "
                 "v4-v6.2 values are frozen from their phase2_summary.json; v6.3 values from this run."),
    }
    return out


# --------------------------------------------------------------------------- #
# perturbation (0.5 A all-atom, 5 seeds) + radius sweep
# --------------------------------------------------------------------------- #
def _medians_from_df(df):
    med = {}
    for env, mode in [("PBS_74", "HH"), ("PBS_74", "TR")]:
        pref = "PBS_" + mode
        for dom in DOMS:
            med[(mode, env, dom)] = {c: float(np.median(df[f"{pref}_{dom}_stick_{c}"].to_numpy(float)))
                                     for c in PHASES}
    return med


def _pert_init(prior, ann, med):
    _G["prior"] = prior
    _G["ann"] = ann
    _G["med"] = med


def _pert_worker(ab):
    t0 = time.time()
    try:
        prior = _G["prior"]
        med = _G["med"]
        st = e6.load_structure(PDBDIR / f"{ab}.pdb")
        mask = c5.cdr_chains_mask(st, _G["ann"][ab], expand=1)
        rows = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed + 5000 + sum(ord(ch) for ch in ab))
            stp = e6.perturb_structure(st, rng, sigma=0.5)
            ex = e6.exposure_v61(stp)
            row = {"antibody": ab, "seed": int(seed), "sigma_perturb_A": 0.5, "status": "ok",
                   "n_disulfides": int(ex["is_disulfide"].sum() // 2),
                   "n_res": int(len(stp["recs"]))}
            for mode in MODES:
                ps = e6.protonation_v61(stp, 7.4, 0.15, 298.15, True, ex, mode)
                fw = e6.v63_fields(stp, prior, env="PBS_74", cap_c_term=True, prot_mode=mode,
                                   expo=ex, prot_state=ps)
                fc = e6.v63_fields(stp, prior, env="PBS_74", cap_c_term=True, prot_mode=mode,
                                   center_mask=mask, expo=ex, prot_state=ps)
                sw = e6.stick_dict(fw)
                sc = e6.stick_dict(fc)
                rw = e6.standardize_scaffold(sw, med[(mode, "PBS_74", "whole")], prior)
                rc = e6.standardize_scaffold(sc, med[(mode, "PBS_74", "cdr")], prior)
                row[f"{mode}_net_charge"] = float(fw["net_charge"])
                row[f"{mode}_tr_iters"] = int(fw["tr_iters"])
                row[f"{mode}_tr_converged"] = bool(fw["tr_converged"])
                row[f"{mode}_tr_maxerr"] = float(fw["tr_maxerr"])
                row[f"{mode}_sigma_prot_hot"] = float(fw["sigma_prot_hot"])
                row[f"{mode}_cdr_sigma_prot_hot"] = float(fc["sigma_prot_hot"])
                for c in PHASES:
                    row[f"{mode}_whole_stick_{c}"] = float(sw[c])
                    row[f"{mode}_cdr_stick_{c}"] = float(sc[c])
                for k, v in rw.items():
                    row[f"{mode}_whole_{k}"] = float(v)
                for k, v in rc.items():
                    row[f"{mode}_cdr_{k}"] = float(v)
            rows.append(row)
        return {"antibody": ab, "status": "ok", "rows": rows, "seconds": time.time() - t0}
    except Exception as exc:
        return {"antibody": ab, "status": "error",
                "error": f"{type(exc).__name__}: {exc}", "seconds": time.time() - t0}


def _rad_init(prior, ann):
    _G["prior"] = prior
    _G["ann"] = ann


def _rad_worker(ab):
    t0 = time.time()
    try:
        prior = _G["prior"]
        st = e6.load_structure(PDBDIR / f"{ab}.pdb")
        ex = e6.exposure_v61(st)
        mask = c5.cdr_chains_mask(st, _G["ann"][ab], expand=1)
        ps = e6.protonation_v61(st, 7.4, 0.15, 298.15, True, ex, "HH")
        rows = []
        for rf, dr in RADIUS_VARIANTS:
            fw = e6.v63_fields(st, prior, env="PBS_74", cap_c_term=True, prot_mode="HH",
                               R_foot=float(rf), dr=float(dr), expo=ex, prot_state=ps)
            fc = e6.v63_fields(st, prior, env="PBS_74", cap_c_term=True, prot_mode="HH",
                               R_foot=float(rf), dr=float(dr), center_mask=mask, expo=ex, prot_state=ps)
            row = {"antibody": ab, "R_foot": float(rf), "dr": float(dr),
                   "is_primary": bool(rf == PRIMARY_RADIUS[0] and dr == PRIMARY_RADIUS[1]),
                   "status": "ok", "n_disulfides": int(fw["n_disulfides"]),
                   "sigma_prot_hot": float(fw["sigma_prot_hot"]),
                   "cdr_sigma_prot_hot": float(fc["sigma_prot_hot"]),
                   "net_charge": float(fw["net_charge"])}
            for c in PHASES:
                row["stick_" + c] = float(fw["stick_" + c])
                row["cdr_stick_" + c] = float(fc["stick_" + c])
            rows.append(row)
        return {"antibody": ab, "status": "ok", "rows": rows, "seconds": time.time() - t0}
    except Exception as exc:
        return {"antibody": ab, "status": "error",
                "error": f"{type(exc).__name__}: {exc}", "seconds": time.time() - t0}


def _add_radius_scores(rdf, prior):
    for (rf, dr), idx in rdf.groupby(["R_foot", "dr"]).groups.items():
        g = rdf.loc[idx]
        for dom, dp in [("whole", ""), ("cdr", "cdr_")]:
            sticks = {c: g[dp + "stick_" + c].to_numpy(float) for c in PHASES}
            med = {c: float(np.median(sticks[c])) for c in PHASES}
            keys = ([f"R_{c}_scaf" for c in PHASES] + [f"R_LSE_{s}_scaf" for s in "ABC"] +
                    [f"H_NO_{s}_scaf" for s in "ABC"] + [f"P_fail_{s}_scaf" for s in "ABC"])
            arrs = {k: np.empty(len(g)) for k in keys}
            for i in range(len(g)):
                sd = e6.standardize_scaffold({c: float(sticks[c][i]) for c in PHASES}, med, prior)
                for k in keys:
                    arrs[k][i] = float(sd[k])
            for k, arr in arrs.items():
                rdf.loc[idx, dp + k] = arr
    return rdf


def _analyze_perturbation(pdf, df):
    base = df.set_index("antibody")
    mets = ["R_anion_scaf", "R_hyd_em_scaf", "R_prot_em_scaf", "R_self_em_scaf",
            "R_LSE_A_scaf", "H_NO_A_scaf"]
    primary = [f"{dom}_{m}" for dom in DOMS for m in mets]
    out = {"seeds": SEEDS, "sigma_A": 0.5, "n_antibodies": int(pdf.antibody.nunique()),
           "n_rows": int(len(pdf)), "primary_metrics": primary,
           "target": "mean Spearman rho > 0.980 across 5 seeds for ALL 12 primary metrics (HH whole+CDR: R_anion,R_hyd_em,R_prot_em,R_self_em,R_LSE_A,H_NO_A); TR secondary also reported",
           "note": ("Perturbed structures recompute exposure_v63, disulfides, HH/TR protonation, contact cap and all PBS_74 fields from scratch "
                    "(perturb_structure sigma=0.5 A on every heavy atom; seeds 11,22,33,44,55; rng seed=seed+5000+sum(ord(ab))). "
                    "Scaffold medians frozen at unperturbed 137-cohort values; per-seed rho is across 137 antibodies. "
                    "v6.3 fields: EM-ASP primary, R_foot=7.5 dr=2.0, A_bur_patch=640, patch-to-patch self, tau=1.0, cap_c_term=True."),
           "rng": "default_rng(seed + 5000 + sum(ord(ch) for ch in antibody))",
           "modes": MODES}
    for mode in MODES:
        for name in primary:
            dom, m = name.split("_", 1)
            b = base[f"PBS_{mode}_{dom}_{m}"].to_numpy(float)
            pcol = f"{mode}_{name}"
            rhos = []
            for s in SEEDS:
                mm = pdf[pdf.seed == s].set_index("antibody")[pcol]
                bv = base.loc[mm.index, f"PBS_{mode}_{dom}_{m}"].to_numpy(float)
                xv = mm.to_numpy(float)
                ok = np.isfinite(bv) & np.isfinite(xv)
                if ok.sum() < 3 or np.std(bv[ok]) == 0 or np.std(xv[ok]) == 0:
                    rhos.append(float("nan"))
                else:
                    rhos.append(float(spearmanr(bv[ok], xv[ok]).statistic))
            fin = [x for x in rhos if np.isfinite(x)]
            out[f"{mode}_{name}"] = {
                "seed_rho": [None if not np.isfinite(x) else float(x) for x in rhos],
                "mean": float(np.mean(fin)) if fin else None,
                "min": float(np.min(fin)) if fin else None,
                "max": float(np.max(fin)) if fin else None,
                "n_seeds_finite": int(len(fin)),
                "pass_mean_gt_0.980": bool(fin and np.mean(fin) > 0.980),
                "pass_min_gt_0.980": bool(fin and np.min(fin) > 0.980),
            }
            if mode == "HH":
                out[name] = out["HH_" + name]
        out[f"{mode}_all_primary_mean_gt_0.980"] = bool(
            all(out[f"{mode}_{m}"]["pass_mean_gt_0.980"] for m in primary))
        out[f"{mode}_all_primary_min_gt_0.980"] = bool(
            all(out[f"{mode}_{m}"]["pass_min_gt_0.980"] for m in primary))
        out[f"{mode}_failing_mean_gt_0.980"] = [m for m in primary if not out[f"{mode}_{m}"]["pass_mean_gt_0.980"]]
        out[f"{mode}_min_mean_rho"] = float(min(out[f"{mode}_{m}"]["mean"] for m in primary))
    out["all_primary_mean_gt_0.980"] = out["HH_all_primary_mean_gt_0.980"]
    out["all_primary_min_gt_0.980"] = out["HH_all_primary_min_gt_0.980"]
    out["tr_all_primary_mean_gt_0.980"] = out["TR_all_primary_mean_gt_0.980"]
    return out


def _analyze_radius(rdf, df):
    prim = rdf[rdf.is_primary].set_index("antibody")
    mets = ["R_anion_scaf", "R_hyd_em_scaf", "R_prot_em_scaf", "R_self_em_scaf",
            "R_LSE_A_scaf", "H_NO_A_scaf"]
    rows = []
    for (rf, dr), g in rdf.groupby(["R_foot", "dr"]):
        g = g.set_index("antibody")
        r = {"R_foot": float(rf), "dr": float(dr), "n": int(len(g)),
             "is_primary": bool(rf == PRIMARY_RADIUS[0] and dr == PRIMARY_RADIUS[1])}
        for dom, dp in [("whole", ""), ("cdr", "cdr_")]:
            for m in mets:
                a = prim.loc[g.index, dp + m].to_numpy(float)
                b = g[dp + m].to_numpy(float)
                ok = np.isfinite(a) & np.isfinite(b)
                r[f"rho_{dom}_{m}_vs_primary"] = float(spearmanr(a[ok], b[ok]).statistic)
        r["min_rho_primary"] = float(min(r[f"rho_{dom}_{m}_vs_primary"] for dom in DOMS for m in mets))
        rows.append(r)
    sw = pd.DataFrame(rows)
    out = {"primary": {"R_foot": PRIMARY_RADIUS[0], "dr": PRIMARY_RADIUS[1]},
           "grid_R_foot_at_dr_2.0": [6.5, 7.0, 7.5, 8.0, 8.5],
           "grid_dr_at_R_foot_7.5": [1.6, 2.0, 2.4],
           "n_variants": int(len(sw)), "n_rows": int(len(rdf)),
           "primary_metrics": mets,
           "correlations": sw.to_dict("records"),
           "note": ("R_foot {6.5,7.0,7.5,8.0,8.5} at dr=2.0 plus dr {1.6,2.0,2.4} at R_foot=7.5 (7 unique variants x 137). "
                    "Exposure is invariant to R_foot/dr; contact cap and all PBS_74 HH scores recomputed per variant; "
                    "label-free scaffold medians re-derived per variant from all 137 structures; whole and CDR reported.")}
    key = {}
    for _, r in sw.iterrows():
        rf, dr = float(r["R_foot"]), float(r["dr"])
        tag = f"R{rf:g}_dr{dr:g}"
        for dom in DOMS:
            for m in mets:
                key[f"{tag}_{dom}_{m}"] = float(r[f"rho_{dom}_{m}_vs_primary"])
    out["key_correlations"] = key

    in_range = sw[(sw.R_foot >= 6.5) & (sw.R_foot <= 8.5)]
    vals = []
    for _, r in in_range.iterrows():
        for dom in DOMS:
            for m in mets:
                vals.append(float(r[f"rho_{dom}_{m}_vs_primary"]))
    out["R_foot_6p5_8p5_primary_metrics"] = [{"R_foot": float(r.R_foot), "dr": float(r.dr)} for _, r in in_range.iterrows()]
    out["R_foot_6p5_8p5_all_primary_gt_0.92"] = bool(all(x > 0.92 for x in vals))
    out["R_foot_6p5_8p5_min_rho"] = float(min(vals)) if vals else None
    out["R_foot_6p5_8p5_assert_target"] = "rho > 0.92 for all 6 primary metrics (R_anion,R_hyd_em,R_prot_em,R_self_em,R_LSE_A,H_NO_A), whole+CDR, for every variant in R_foot [6.5,8.5]"
    for tag, rr in [("R_foot_6.5_dr2.0", (6.5, 2.0)), ("R_foot_7.0_dr2.0", (7.0, 2.0)),
                    ("R_foot_8.0_dr2.0", (8.0, 2.0)), ("R_foot_8.5_dr2.0", (8.5, 2.0)),
                    ("R_foot_7.5_dr1.6", (7.5, 1.6)), ("R_foot_7.5_dr2.4", (7.5, 2.4))]:
        q = sw[(sw.R_foot == rr[0]) & (sw.dr == rr[1])].iloc[0]
        out[tag + "_min_rho_primary"] = float(q["min_rho_primary"])
    return out, sw


def _gate6(pert, rad):
    hh_primary = pert["primary_metrics"]
    failing = [m for m in hh_primary if not pert[m]["pass_mean_gt_0.980"]]
    tr_failing = [m for m in hh_primary if not pert["TR_" + m]["pass_mean_gt_0.980"]]
    g = {
        "definition": ("Gate-6 robustness: (a) 0.5 A all-atom 5-seed perturbation, mean Spearman >0.980 for ALL 12 primary HH metrics "
                       "(R_anion,R_hyd_em,R_prot_em,R_self_em,R_LSE_A,H_NO_A x whole+CDR); TR secondary also reported; "
                       "(b) R_foot/dr stability, Spearman vs primary (R_foot=7.5,dr=2.0) >0.92 for all 6 primary metrics, whole+CDR, "
                       "across all 7 variants (R_foot 6.5/7.0/7.5/8.0/8.5 at dr=2.0 plus R_foot=7.5 at dr=1.6/2.4)."),
        "perturbation_0p5A": {
            "primary_mode": "HH", "target": pert["target"],
            "all_primary_mean_gt_0.980": bool(pert["all_primary_mean_gt_0.980"]),
            "all_primary_min_gt_0.980": bool(pert["all_primary_min_gt_0.980"]),
            "n_primary_metrics": len(hh_primary),
            "n_primary_metrics_passing_mean_gt_0.980": int(len(hh_primary) - len(failing)),
            "failing_primary_metrics": failing,
            "per_metric": {m: {"mean": pert[m]["mean"], "min": pert[m]["min"], "max": pert[m]["max"],
                               "seed_rho": pert[m]["seed_rho"],
                               "pass_mean_gt_0.980": pert[m]["pass_mean_gt_0.980"],
                               "pass_min_gt_0.980": pert[m]["pass_min_gt_0.980"]} for m in hh_primary},
            "TR_secondary": {
                "all_primary_mean_gt_0.980": bool(pert["TR_all_primary_mean_gt_0.980"]),
                "all_primary_min_gt_0.980": bool(pert["TR_all_primary_min_gt_0.980"]),
                "n_passing": int(len(hh_primary) - len(tr_failing)),
                "failing": tr_failing,
                "min_mean_rho": pert.get("TR_min_mean_rho"),
                "per_metric": {m: {"mean": pert["TR_" + m]["mean"], "min": pert["TR_" + m]["min"],
                                   "pass_mean_gt_0.980": pert["TR_" + m]["pass_mean_gt_0.980"]}
                               for m in hh_primary},
            },
        },
        "radius_stability": {
            "target": rad["R_foot_6p5_8p5_assert_target"],
            "R_foot_6p5_8p5_all_primary_gt_0.92": bool(rad["R_foot_6p5_8p5_all_primary_gt_0.92"]),
            "R_foot_6p5_8p5_min_rho": rad["R_foot_6p5_8p5_min_rho"],
            "R_foot_6.5_dr2.0_min_rho_primary": rad["R_foot_6.5_dr2.0_min_rho_primary"],
            "R_foot_7.0_dr2.0_min_rho_primary": rad["R_foot_7.0_dr2.0_min_rho_primary"],
            "R_foot_8.0_dr2.0_min_rho_primary": rad["R_foot_8.0_dr2.0_min_rho_primary"],
            "R_foot_8.5_dr2.0_min_rho_primary": rad["R_foot_8.5_dr2.0_min_rho_primary"],
            "R_foot_7.5_dr1.6_min_rho_primary": rad["R_foot_7.5_dr1.6_min_rho_primary"],
            "R_foot_7.5_dr2.4_min_rho_primary": rad["R_foot_7.5_dr2.4_min_rho_primary"],
            "correlations": rad["correlations"],
            "key_correlations": rad["key_correlations"],
        },
        "perturbation_pass": bool(pert["all_primary_mean_gt_0.980"]),
        "radius_pass": bool(rad["R_foot_6p5_8p5_all_primary_gt_0.92"]),
    }
    g["all_required_pass"] = bool(g["perturbation_pass"] and g["radius_pass"])
    g["gate6_pass"] = bool(g["all_required_pass"])
    return g


def stage_pert(workers=4):
    """0.5 A all-atom 5-seed perturbation only (full recompute); writes PERT_OUT."""
    t_start = time.time()
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(CSV_OUT)
    ann = c5.annotate_all_jain()
    abs_list = sorted(ann)
    assert len(abs_list) == 137 and len(df) == 137, (len(abs_list), len(df))
    med = _medians_from_df(df)
    log("Phase2 v63 perturbation: 137 Fv x 5 seeds all-atom sigma=0.5 A; exposure/disulfides/HH+TR protonation/cap/fields recomputed from scratch (v6.3 EM-ASP, R_foot=7.5 dr=2.0, A_bur_patch=640, patch-to-patch self, tau=1.0)", "phase2")
    t0 = time.time()
    prows, perrs = [], []
    with ProcessPoolExecutor(max_workers=min(4, workers), initializer=_pert_init,
                             initargs=(prior, ann, med)) as ex:
        futs = [ex.submit(_pert_worker, a) for a in abs_list]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r.get("status") == "ok":
                prows.extend(r["rows"])
            else:
                perrs.append(r)
            if i % 25 == 0 or i == len(abs_list):
                log(f"Phase2 v63 perturbation {i}/{len(abs_list)} ok_rows={len(prows)}", "phase2")
    assert not perrs, perrs[:2]
    pdf = pd.DataFrame(prows).sort_values(["antibody", "seed"]).reset_index(drop=True)
    assert len(pdf) == 137 * 5, len(pdf)
    pdf.to_csv(PERT_OUT, index=False)
    rtm = {"perturbation": float(time.time() - t0), "pert_total": float(time.time() - t_start)}
    (RES / "_v63_rt_pert.json").write_text(json.dumps(rtm), encoding="utf-8")
    log(f"Phase2 v63 perturbation saved {PERT_OUT.name}: rows={len(pdf)} wall={rtm['perturbation']:.1f}s", "phase2")
    return pdf


def stage_rad(workers=4):
    """R_foot/dr sweep only; writes RAD_OUT (label-free medians per variant)."""
    t_start = time.time()
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(CSV_OUT)
    ann = c5.annotate_all_jain()
    abs_list = sorted(ann)
    assert len(abs_list) == 137 and len(df) == 137, (len(abs_list), len(df))
    log("Phase2 v63 R_foot/dr sweep: R_foot {6.5,7,7.5,8,8.5} dr=2.0 + dr {1.6,2.0,2.4} at R_foot=7.5; 7 variants x 137; whole+CDR; label-free medians recomputed per variant", "phase2")
    t0 = time.time()
    rrows, rerrs = [], []
    with ProcessPoolExecutor(max_workers=min(4, workers), initializer=_rad_init,
                             initargs=(prior, ann)) as ex:
        futs = [ex.submit(_rad_worker, a) for a in abs_list]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r.get("status") == "ok":
                rrows.extend(r["rows"])
            else:
                rerrs.append(r)
            if i % 25 == 0 or i == len(abs_list):
                log(f"Phase2 v63 radius sweep {i}/{len(abs_list)} ok_rows={len(rrows)}", "phase2")
    assert not rerrs, rerrs[:2]
    rdf = pd.DataFrame(rrows)
    assert len(rdf) == 137 * len(RADIUS_VARIANTS), len(rdf)
    rdf = _add_radius_scores(rdf, prior)
    rdf = rdf.sort_values(["R_foot", "dr", "antibody"]).reset_index(drop=True)
    rdf.to_csv(RAD_OUT, index=False)
    rtm = {"radius_sweep": float(time.time() - t0), "rad_total": float(time.time() - t_start)}
    (RES / "_v63_rt_rad.json").write_text(json.dumps(rtm), encoding="utf-8")
    log(f"Phase2 v63 radius sweep saved {RAD_OUT.name}: rows={len(rdf)} wall={rtm['radius_sweep']:.1f}s", "phase2")
    return rdf


def stage_robust(workers=4):
    t_start = time.time()
    stage_pert(workers=workers)
    stage_rad(workers=workers)
    stage_finalize()
    log(f"Phase2 v63 robustness complete, wall={time.time()-t_start:.1f}s", "phase2")
    return None


def stage_finalize():
    """Analysis-only recompute from saved CSVs (no rescoring)."""
    t0 = time.time()
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(CSV_OUT)
    pdf = pd.read_csv(PERT_OUT)
    rdf = pd.read_csv(RAD_OUT)
    assert len(df) == 137 and len(pdf) == 137 * len(SEEDS) and len(rdf) == 137 * len(RADIUS_VARIANTS), (
        len(df), len(pdf), len(rdf))
    pert = _analyze_perturbation(pdf, df)
    rad, _ = _analyze_radius(rdf, df)
    s = json.loads(SUM_OUT.read_text(encoding="utf-8"))
    s["perturbation_0p5A_allatom"] = pert
    s["radius_sweep"] = rad
    s["gate6_checks"] = _gate6(pert, rad)
    s["gate6_pass"] = bool(s["gate6_checks"]["gate6_pass"])
    for k in ["progression_v4_v5_v6_v61_v62_v63", "direct_v4_v5_v6_v61_v62"]:
        if k in s and isinstance(s[k], dict) and "gates" in s[k]:
            s[k]["gates"]["v6.3"] = {"gate7_pass": s.get("gate7_pass"), "gate6_pass": s.get("gate6_pass")}
    rt = s.setdefault("runtimes_seconds", {})
    for fn in ["_v63_rt_pert.json", "_v63_rt_rad.json"]:
        fp = RES / fn
        if fp.exists():
            try:
                rt.update(json.loads(fp.read_text(encoding="utf-8")))
            except Exception:
                pass
    if "perturbation" in rt and "radius_sweep" in rt:
        rt["robust_total"] = float(rt["perturbation"] + rt["radius_sweep"])
    rt["finalize"] = float(time.time() - t0)
    rt["wall_seconds_total"] = float(rt.get("core_total", 0.0) + rt.get("robust_total", 0.0) + rt["finalize"])
    s["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    SUM_OUT.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    log(f"Phase2 v63 finalize: gate6_pass={s['gate6_pass']} gate7_pass={s['gate7_pass']}; "
        f"HH perturb all_mean_gt0.98={pert['all_primary_mean_gt_0.980']}; "
        f"radius6.5-8.5={rad['R_foot_6p5_8p5_all_primary_gt_0.92']}", "phase2")
    return pert, rad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "core", "robust", "pert", "rad", "finalize"])
    ap.add_argument("--workers", type=int, default=4, help="capped at min(4, workers) by CPU-lock contract")
    ap.add_argument("--bootstrap", type=int, default=5000)
    args = ap.parse_args()
    t0 = time.time()
    if args.stage in ("all", "core"):
        stage_core(workers=min(4, args.workers), B=args.bootstrap)
    if args.stage in ("all", "robust"):
        stage_robust(workers=min(4, args.workers))
    if args.stage == "pert":
        stage_pert(workers=min(4, args.workers))
    if args.stage == "rad":
        stage_rad(workers=min(4, args.workers))
    if args.stage == "finalize":
        stage_finalize()
    if args.stage in ("all", "finalize"):
        # ensure gate flags in direct comparison are filled
        s = json.loads(SUM_OUT.read_text(encoding="utf-8"))
        for k in ["progression_v4_v5_v6_v61_v62_v63", "direct_v4_v5_v6_v61_v62"]:
            if k in s and isinstance(s[k], dict) and "gates" in s[k]:
                s[k]["gates"]["v6.3"] = {"gate7_pass": s.get("gate7_pass"), "gate6_pass": s.get("gate6_pass")}
        rt = s.setdefault("runtimes_seconds", {})
        if "wall_seconds_total" not in rt:
            rt["wall_seconds_total"] = float(rt.get("core_total", 0.0) + rt.get("robust_total", 0.0))
        SUM_OUT.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    log(f"Phase2 v63 stage={args.stage} finished wall={time.time()-t0:.1f}s", "phase2")


if __name__ == "__main__":
    main()
