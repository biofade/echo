"""Task1 TAP (Raybould et al. 2019 PNAS) descriptors from exact 3D Fv PDBs.

TAP-style implemention using the frozen ECHO v6.3 core read-only
(exposure_v63 / protonation_v63 / channels_v63) and frozen echo5_cdr for CDR
definition.  NO labels are used for scoring; thresholds are 5th/95th percentiles
of the 137 Jain137 structures only (frozen and then transferred unchanged to
GDPa1/GDPa3 zero-shot).

Definitions (documented; see also task1_summary.json tap_implementation):
  CDR definition: echo5_cdr.locate (6 CDR ranges, 0-based inclusive), with the
      documented L3 motif fallback for the 2 PDB sequences where frozen locate
      raises.  CDR+-2 = ranges expanded by 2 on each side.
  Exposure: exposure_v63(st)['s_surf'] >= EXPOSE_CUT (default 0.50); s_surf is
      the frozen v6.3 smooth exposure (mean exp(-n_bur/14) over residue atoms).
      (TAP paper uses side-chain ASArel >= 7.5%; the frozen core has no ASArel.)
  CDR vicinity V: exposed CDR+-2 residues plus every exposed residue having a
      heavy atom within 4.5 A of a heavy atom of an exposed CDR+-2 residue.
  Charges at pH 7.4: protonation_v63(st, 7.4, 0.15, 298.15, cap_c_term=False,
      prot_mode='HH') -> channels_v63(); side-chain q_i = c[:,4]-c[:,5].
      No salt-bridge neutralisation (frozen core has none) and no terminus
      charges (TAP charges side chains only).  H is HH-titrated (~0.04 at 7.4).
  TAP_CDR_len = sum over 6 CDR ranges of (end-start+1).
  TAP_PSH: Kyte-Doolittle normalized to 1..10: H=1+9*(KD-min)/(max-min)
      (task-specified 1..10 rescaling of TAP's 1..2 affine transform);
      sum over ORDERED exposed pairs i!=j in V with CA-CA distance <=7.5 A of
      H_i*H_j/d_ij^2  (TAP adjacency double sum; no self terms).
  TAP_PPC / TAP_PNC: sum over ORDERED pairs i!=j in V within 7.5 A (CA-CA) of
      qpos_i*qpos_j/d^2 (qpos=max(q_side,0)) and qneg_i*qneg_j/d^2
      (qneg=max(-q_side,0)), respectively.
  TAP_SFvCSP = (sum_{exposed H} q_side) * (sum_{exposed L} q_side).
  TAP_n_flags: Jain137 p5/p95 frozen thresholds: CDR_len outside [p5,p95] (2-sided),
      PSH outside [p5,p95] (2-sided), PPC > p95, PNC > p95, SFvCSP < p5
      (TAP Table 1 amber/red flag regions; count 0..5).
  TAP_risk_z = z_Jain(PSH) + z_Jain(PPC) - z_Jain(SFvCSP); higher = more risk-like
      (PSH and PPC high are bad, SFvCSP low is bad).

Callable for other tasks:
    from task1_tap import tap_descriptors, load_thresholds
    d = tap_descriptors(pdb_path, thresholds=load_thresholds())  # dict
    raw = tap_descriptors(pdb_path)                              # raw only
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "scripts" / "echo_v63") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "echo_v63"))
if str(ROOT / "scripts" / "echo_v5") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "echo_v5"))

import echo63_core as e6  # noqa: E402  frozen read-only
import echo5_cdr as c5  # noqa: E402

OUTDIR = ROOT / "results" / "echo_v63_final"
THRESH_JSON = OUTDIR / "task1_tap_thresholds.json"
CACHE = OUTDIR / "task1_tap_cache.csv"
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
      "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
      "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
KD_MIN, KD_MAX = min(KD.values()), max(KD.values())
EXPOSE_CUT = 0.30
NEIGH_R = 4.5
PAIR_R = 7.5
CDR_EXPAND = 2
PH = 7.4
IONIC = 0.15
T_K = 298.15


def kd_h(aa):
    """Kyte-Doolittle hydrophobicity shifted to 1..10 (TAP 1..2 affine rescaling)."""
    return 1.0 + 9.0 * (KD.get(str(aa).upper(), 0.0) - KD_MIN) / (KD_MAX - KD_MIN)


def _locate(vh, vl):
    # documented L3 motif fallback identical to echo_v63_blind phase1
    import re
    try:
        return c5.locate(vh, vl), "frozen_echo5_cdr"
    except Exception:
        out = {}
        m = list(re.finditer(r"WG[A-Z]G", vh)) or list(re.finditer(r"W[A-Z]{2}G", vh))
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
        m = list(re.finditer(r"FG[A-Z]G", vl))
        if m:
            f = m[-1]
        else:
            mb = list(re.finditer(r"[A-Z]G[GS]G|[A-Z]TGT", vl))
            if not mb:
                raise
            f = mb[-1]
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
        wl = (re.search(r"W[YF][QL]", vl[cL1:l2s + 5])
              or re.search(r"W[YF]", vl[cL1:l2s + 5])
              or re.search(r"W", vl[cL1:l2s + 5]))
        out["CDR-L1"] = ((cL1 + 4, cL1 + wl.start() - 3) if wl else (cL1 + 4, l2s - 7))
        return out, "fallback_L3_motif"


def tap_descriptors(pdb_path, thresholds=None, expose_cut=EXPOSE_CUT, verbose=False):
    """TAP descriptors for one Fv PDB (chains H + L).

    Returns dict with TAP_CDR_len, TAP_PSH, TAP_PPC, TAP_PNC, TAP_SFvCSP plus
    (if thresholds given) TAP_n_flags, TAP_risk_z. Extra diagnostics: n_res,
    cdr_n_res, n_exposed_frac, n_cdrvic, cdr_source, n_heavy_H/L etc.
    """
    st = e6.load_structure(str(pdb_path))
    recs = st["recs"]
    chains = []
    for r in recs:
        if r["chain"] not in chains:
            chains.append(r["chain"])
    hseq = "".join(str(r["aa1"]).upper() for r in recs if r["chain"] == "H")
    lseq = "".join(str(r["aa1"]).upper() for r in recs if r["chain"] == "L")
    rng, cdr_src = _locate(hseq, lseq)
    cdr_len = int(sum(int(e) - int(s) + 1 for s, e in rng.values()))
    expo = e6.exposure_v63(st)
    s_surf = np.asarray(expo["s_surf"], float)
    exposed = np.isfinite(s_surf) & (s_surf >= expose_cut)
    prot = e6.protonation_v63(st, PH, IONIC, T_K, cap_c_term=False, expo=expo, prot_mode="HH")
    ch = e6.channels_v63(st, PH, prot)
    qpos = np.maximum(ch[:, 4], 0.0)
    qneg = np.maximum(ch[:, 5], 0.0)
    qside = qpos - qneg
    # CA coords and residue-index masks
    ca = np.asarray([r["ca"] for r in recs], float)
    cdr2 = c5.cdr_chains_mask(st, rng, expand=CDR_EXPAND)
    seed = exposed & cdr2
    # CDR vicinity: exposed CDR+-2 + exposed residues with any heavy atom <=4.5 A of seed heavy atoms
    coords = np.asarray(st["coords"], float)
    atom_res = np.asarray(st["atom_res"], int)
    tree = cKDTree(coords)
    neigh = np.zeros(len(recs), bool)
    for r in np.where(seed)[0]:
        for xyz in coords[atom_res == r]:
            for a in tree.query_ball_point(xyz, NEIGH_R):
                rr = int(atom_res[a])
                if rr >= 0:
                    neigh[rr] = True
    vic = exposed & (cdr2 | neigh)
    vidx = np.where(vic)[0]
    n_vic = int(len(vidx))
    if n_vic >= 2:
        xyz = ca[vidx]
        d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
        pair = (d > 0) & (d <= PAIR_R)
        inv = np.zeros_like(d)
        inv[pair] = 1.0 / (d[pair] ** 2)
        h = np.array([kd_h(recs[i]["aa1"]) for i in vidx], float)
        psh = float(np.sum((h[:, None] * h[None, :]) * inv))
        ppc = float(np.sum((qpos[vidx][:, None] * qpos[vidx][None, :]) * inv))
        pnc = float(np.sum((qneg[vidx][:, None] * qneg[vidx][None, :]) * inv))
    else:
        psh = ppc = pnc = float("nan")
    # SFvCSP over exposed side-chain charges
    qh = float(np.sum(qside[exposed & np.array([r["chain"] == "H" for r in recs])]))
    ql = float(np.sum(qside[exposed & np.array([r["chain"] == "L" for r in recs])]))
    sfvcsp = qh * ql
    out = {"TAP_CDR_len": cdr_len, "TAP_PSH": psh, "TAP_PPC": ppc, "TAP_PNC": pnc,
           "TAP_SFvCSP": float(sfvcsp), "n_res": int(len(recs)),
           "cdr_n_res": int(cdr2.sum()), "n_cdrvic": n_vic,
           "n_exposed": int(exposed.sum()), "frac_exposed": float(exposed.mean()),
           "n_vic_frac": float(n_vic / max(int(exposed.sum()), 1)),
           "SFvCSP_VH_q": qh, "SFvCSP_VL_q": ql,
           "cdr_source": cdr_src, "chains": "".join(chains)}
    if thresholds is not None:
        out.update(tap_flags(out, thresholds))
    return out


def calibrate_thresholds(raw_df):
    """Jain137 5th/95th percentile thresholds + mean/sd moments (label-free)."""
    j = raw_df[raw_df["dataset"] == "Jain137"]
    assert len(j) == 137, len(j)
    t = {"calibration": "Jain137 (n=137) frozen moments/percentiles; no blind labels",
         "expose_cut": EXPOSE_CUT, "neigh_R": NEIGH_R, "pair_R": PAIR_R,
         "cdr_expand": CDR_EXPAND, "pH": PH, "I": IONIC, "T_K": T_K,
         "n": 137, "descriptors": {}}
    for c in ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP"]:
        v = j[c].to_numpy(float)
        t["descriptors"][c] = {"p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                               "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                               "min": float(v.min()), "max": float(v.max())}
    return t


def tap_flags(d, t):
    """TAP n_flags + TAP_risk_z from frozen Jain137 thresholds/moments."""
    ds = t["descriptors"]
    flags = []
    if d["TAP_CDR_len"] < ds["TAP_CDR_len"]["p5"] or d["TAP_CDR_len"] > ds["TAP_CDR_len"]["p95"]:
        flags.append("CDR_len")
    if d["TAP_PSH"] < ds["TAP_PSH"]["p5"] or d["TAP_PSH"] > ds["TAP_PSH"]["p95"]:
        flags.append("PSH")
    if d["TAP_PPC"] > ds["TAP_PPC"]["p95"]:
        flags.append("PPC")
    if d["TAP_PNC"] > ds["TAP_PNC"]["p95"]:
        flags.append("PNC")
    if d["TAP_SFvCSP"] < ds["TAP_SFvCSP"]["p5"]:
        flags.append("SFvCSP")
    z = ((d["TAP_PSH"] - ds["TAP_PSH"]["mean"]) / ds["TAP_PSH"]["sd"]
         + (d["TAP_PPC"] - ds["TAP_PPC"]["mean"]) / ds["TAP_PPC"]["sd"]
         - (d["TAP_SFvCSP"] - ds["TAP_SFvCSP"]["mean"]) / ds["TAP_SFvCSP"]["sd"])
    return {"TAP_n_flags": int(len(flags)), "TAP_flag_list": ";".join(flags),
            "TAP_risk_z": float(z)}


def load_thresholds(path=THRESH_JSON):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_tasks():
    g1 = pd.read_csv(ROOT / "results" / "echo_v63_blind" / "phase1_gdpa1_scores.csv", low_memory=False)
    g3 = pd.read_csv(ROOT / "results" / "echo_v63_blind" / "phase1_gdpa3_scores.csv", low_memory=False)
    j = pd.read_csv(ROOT / "results" / "echo_v63" / "phase2_jain137_v63.csv", low_memory=False)
    tasks = []
    for _, r in g1.iterrows():
        tasks.append({"dataset": "GDPa1", "antibody_id": str(r["antibody_id"]),
                      "pdb_name": str(r["pdb_name"]), "pdb_path": str(r["pdb_path"])})
    for _, r in g3.iterrows():
        tasks.append({"dataset": "GDPa3", "antibody_id": str(r["antibody_id"]),
                      "pdb_name": str(r["pdb_name"]), "pdb_path": str(r["pdb_path"])})
    for _, r in j.iterrows():
        ab = str(r["antibody"])
        tasks.append({"dataset": "Jain137", "antibody_id": ab,
                      "pdb_name": str(r["model_file"]).replace(".pdb", ""),
                      "pdb_path": str(ROOT / "data_cache" / "echo_ncs" / "jain" / "fv_structures" / str(r["model_file"]))})
    assert len(tasks) == 461
    return tasks


def run_all():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks()
    raw = []
    t0 = time.time()
    for i, t in enumerate(tasks):
        r = tap_descriptors(t["pdb_path"])
        r.update({"dataset": t["dataset"], "antibody_id": t["antibody_id"], "pdb_name": t["pdb_name"]})
        raw.append(r)
        if (i + 1) % 50 == 0 or i + 1 == len(tasks):
            print(f"[tap] {i+1}/{len(tasks)} elapsed={time.time()-t0:.1f}s", flush=True)
    df = pd.DataFrame(raw)
    df.to_csv(CACHE, index=False)
    thr = calibrate_thresholds(df)
    THRESH_JSON.write_text(json.dumps(thr, indent=1), encoding="utf-8")
    fl = [tap_flags(r, thr) for r in raw]
    fd = pd.DataFrame(fl)
    df = pd.concat([df, fd], axis=1)
    df.to_csv(CACHE, index=False)
    print("[tap] thresholds:", json.dumps(thr["descriptors"], indent=1), flush=True)
    print("[tap] Jain flag distribution:", df[df.dataset == "Jain137"]["TAP_n_flags"].value_counts().sort_index().to_dict(), flush=True)
    print(f"[tap] wall={time.time()-t0:.1f}s wrote {CACHE}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    if args.smoke:
        tasks = load_tasks()[:args.smoke]
        for t in tasks:
            d = tap_descriptors(t["pdb_path"], verbose=True)
            print(t["dataset"], t["antibody_id"], {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()})
        return
    run_all()


if __name__ == "__main__":
    main()
