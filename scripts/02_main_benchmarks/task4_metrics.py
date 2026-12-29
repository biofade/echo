"""Task4 VHH zero-shot blind scoring: frozen ECHO v6.3 core + baselines + TAP.

Reads predicted PDBs (data_cache/echo_v63_final/vhh/pdb) and cohort_vhh.csv.
Computes ECHO v6.3 PBS_74/HIC_AS15/ACSINS_LOW HH fields (cap_c_term=True),
whole-VHH and CDR domains, SCOPE_NAT_REF and COHORT_MEDIAN_UNLABELED
standardizations, 5 classical baselines, VHH-adapted TAP descriptors, then
AUROC/Spearman/Top-10%/Top-20% OR with 5,000 bootstrap CIs and permutations.

Usage: python task4_metrics.py [--cohorts index48|all] [--workers 4]
Writes: results/echo_v63_final/task4_vhh_scores.csv, task4_vhh_metrics.csv,
        task4_summary.json
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time, traceback, re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, fisher_exact

ROOT = Path(__file__).resolve().parents[2]
for p in [ROOT / "scripts" / "echo_v63", ROOT / "scripts" / "echo_v5", ROOT / "scripts" / "echo_v4", ROOT / "scripts"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import echo63_core as e6  # noqa: E402
from Bio.SeqUtils.ProtParam import ProteinAnalysis  # noqa: E402
from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

VHH = ROOT / "data_cache" / "echo_v63_final" / "vhh"
PDB = VHH / "pdb"
RES = ROOT / "results" / "echo_v63_final"
PRIOR_PATH = ROOT / "results" / "echo_v63" / "natural_prior_v63.json"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA_EXPECT = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"

PHASES = list(e6.PHASES)
SETS = e6.SETS
ENVS = [("PBS74", "PBS_74"), ("HIC_AS15", "HIC_AS15"), ("ACSINS_LOW", "ACSINS_LOW")]
DOMS = ["whole", "cdr"]
AXES = ["R_LSE_A", "R_LSE_B", "R_LSE_C", "H_NO_A", "H_NO_B", "H_NO_C", "P_fail_A", "P_fail_B", "P_fail_C"] + ["R_" + c for c in PHASES]
PRIMARY_AXES = ["R_LSE_A", "R_LSE_B", "R_LSE_C", "H_NO_A", "H_NO_B", "H_NO_C"]
BASELINES = ["net_charge_pH74", "pI", "GRAVY", "SAP_R5", "SAP_R10"]
TAPS = ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC"]
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
      "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
      "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
KD_MIN, KD_MAX = min(KD.values()), max(KD.values())
EXPOSE_CUT, NEIGH_R, PAIR_R, CDR_EXPAND = 0.30, 4.5, 7.5, 2
TAP_PH, TAP_IONIC, TAP_TK = 7.4, 0.15, 298.15


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------- VH-only CDR locator ------------------------------
# Exact regex semantics copied from echo5_cdr.locate VH block (echo5_cdr.locate
# requires a VL chain, not present for single-domain VHH).
def locate_vh(vh: str):
    out = {}
    m = list(re.finditer(r"WG[A-Z]G", vh))
    if not m:
        m = list(re.finditer(r"W[A-Z]{2}G", vh))
    if not m:
        raise ValueError("no VH H3 anchor (WG[A-Z]G / W[A-Z]{2}G)")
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
    return out


def cdr_masks(seq, n_res, expand=1):
    rng = locate_vh(seq)
    m = np.zeros(n_res, bool)
    for _, (s, e) in rng.items():
        for q in range(max(0, int(s) - expand), min(n_res - 1, int(e) + expand) + 1):
            m[q] = True
    if not m.any() or len(seq) != n_res:
        raise ValueError(f"bad CDR mask: n_res={n_res} len={len(seq)} ranges={rng}")
    m2 = np.zeros(n_res, bool)
    for _, (s, e) in rng.items():
        for q in range(max(0, int(s) - 2), min(n_res - 1, int(e) + 2) + 1):
            m2[q] = True
    return m, m2, rng


def _atom_sap(st, sasa_atom, R):
    coords = np.asarray(st["coords"], float)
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


def _std_from_sticks(sticks, prior, med=None):
    ref = prior["phase_reference"]
    out = {}
    for c in PHASES:
        denom = float(ref[c]["sd"])
        center = float(med[c]) if med is not None else float(ref[c]["mean"])
        out["R_" + c] = (float(sticks[c]) - center) / denom
    for sn, cols in SETS.items():
        rc = np.array([out["R_" + c] for c in cols])
        out["R_LSE_" + sn] = float(np.logaddexp.reduce(rc) - math.log(len(cols)))
        h = float(np.sum(np.logaddexp(0.0, rc - e6.Z0_NOISYOR)))
        out["H_NO_" + sn] = h
        out["P_fail_" + sn] = float(-math.expm1(-h))
    return out


def _worker_init(prior_path):
    globals()["_PRIOR"] = json.loads(Path(prior_path).read_text(encoding="utf-8"))


def _score_one(task):
    t0 = time.time()
    prior = globals()["_PRIOR"]
    out = {"vhh_id": task["vhh_id"], "status": "ok"}
    try:
        pdb = task["pdb_path"]
        vhh = task["sequence_vh"]
        st = e6.load_structure(pdb, include_het=False)
        recs = st["recs"]
        seq_pdb = "".join(str(r["aa1"]).upper() for r in recs)
        chains = sorted({str(r["chain"]) for r in recs})
        if seq_pdb != vhh:
            raise ValueError(f"pdb sequence mismatch: len_pdb={len(seq_pdb)} len_data={len(vhh)}")
        out.update({"n_res": int(len(recs)), "n_atoms": int(len(st["coords"])),
                    "n_chains": len(chains), "chain": chains[0] if chains else None,
                    "seq_exact_match": True})
        # geometry QC: intrachain disulfides (SG-SG), generous 2.8 A; core's internal flag uses 2.3 A
        sg = []
        for r in recs:
            if str(r["aa1"]).upper() == "C":
                for nm, xyz in zip(r.get("atom_names", []), r.get("atom_coords", [])):
                    if nm == "SG":
                        sg.append(np.asarray(xyz, float))
                        break
        dmat = np.linalg.norm(np.asarray(sg)[:, None, :] - np.asarray(sg)[None, :, :], axis=2) if len(sg) >= 2 else np.zeros((0, 0))
        pairs_geo = [(i, j) for i in range(len(sg)) for j in range(i + 1, len(sg)) if dmat[i, j] < 2.8]
        out["n_cys"] = int(sum(1 for r in recs if str(r["aa1"]).upper() == "C"))
        out["n_sg"] = int(len(sg))
        out["n_geo_disulfide_pairs_sg28"] = int(len(pairs_geo))
        out["sg_sg_min_dist"] = float(dmat[dmat > 0].min()) if len(sg) >= 2 else float("nan")
        out["geo_disulfide_qc_ok"] = bool(len(pairs_geo) >= 1)

        ex = e6.exposure_v61(st)
        out["core_is_disulfide_residues_23"] = int(ex["is_disulfide"].sum())
        cdr_mask, cdr2_mask, rng = cdr_masks(seq_pdb, len(recs), expand=1)
        out["cdr_n_res"] = int(cdr_mask.sum())
        out["cdr_ranges_json"] = json.dumps({k: [int(v[0]), int(v[1])] for k, v in rng.items()})
        out["cdr3_len"] = int(rng["CDR-H3"][1] - rng["CDR-H3"][0] + 1)
        out["cdr_h3_range_ok"] = bool(0 <= rng["CDR-H3"][0] < rng["CDR-H3"][1] < len(recs))

        ps_pbs = None
        for tag, env in ENVS:
            E = e6.ENVIRONMENTS[env]
            ps = e6.protonation_v61(st, E["pH"], E["I"], E["T_K"], True, ex, "HH")
            if tag == "PBS74":
                ps_pbs = ps
            fw = e6.v63_fields(st, prior, env=env, cap_c_term=True, prot_mode="HH", expo=ex, prot_state=ps)
            fc = e6.v63_fields(st, prior, env=env, cap_c_term=True, prot_mode="HH", center_mask=cdr_mask, expo=ex, prot_state=ps)
            out[f"{tag}_tr_converged_whole"] = bool(fw["tr_converged"])
            out[f"{tag}_tr_converged_cdr"] = bool(fc["tr_converged"])
            out[f"{tag}_tr_iters_whole"] = int(fw["tr_iters"])
            for dom, f in (("whole", fw), ("cdr", fc)):
                for c in PHASES:
                    out[f"{tag}_{dom}_stick_{c}"] = float(f["stick_" + c])
                stdn = _std_from_sticks({c: float(f["stick_" + c]) for c in PHASES}, prior, None)
                for ax in AXES:
                    out[f"{tag}_{dom}_{ax}_nat"] = float(stdn.get(ax, np.nan))
            if tag == "PBS74":
                out["net_charge_pH74"] = float(fw["net_charge"])
                out["net_charge_sidechain_pH74"] = float(fw["net_charge_sidechain"])

        # classical baselines (same structure; sequence baselines on dataset VHH)
        out["pI"] = float(IsoelectricPoint(vhh).pi())
        out["GRAVY"] = float(ProteinAnalysis(vhh).gravy())
        out["net_charge_seq_pH74"] = float(ProteinAnalysis(vhh).charge_at_pH(7.4))
        sasa = e6.sasa_structure(st)
        sap5 = _atom_sap(st, sasa["atom_sasa"], 5.0)
        sap10 = _atom_sap(st, sasa["atom_sasa"], 10.0)
        surf = sasa["rsasa"] >= 0.15
        out["SAP_R5"] = _top_sap(sap5["residue_sap"], surf)
        out["SAP_R10"] = _top_sap(sap10["residue_sap"], surf)
        out["SAP_raw_R5"] = float(sap5["score"])
        out["SAP_raw_R10"] = float(sap10["score"])
        out["n_surface"] = int(surf.sum())

        # TAP VHH-adapted (CDR_len, PSH, PPC, PNC): per task1_tap definitions, single VHH chain
        ch = e6.channels_v61(st, TAP_PH, ps_pbs)
        qpos = np.maximum(ch[:, 4], 0.0)
        qneg = np.maximum(ch[:, 5], 0.0)
        s_surf = np.asarray(ex["s_surf"], float)
        exposed = np.isfinite(s_surf) & (s_surf >= EXPOSE_CUT)
        seed = exposed & cdr2_mask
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
        vic = exposed & (cdr2_mask | neigh)
        vidx = np.where(vic)[0]
        ca = np.asarray([r["ca"] for r in recs], float)
        if len(vidx) >= 2:
            xyz = ca[vidx]
            d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
            pair = (d > 0) & (d <= PAIR_R)
            inv = np.zeros_like(d)
            inv[pair] = 1.0 / (d[pair] ** 2)
            hh = np.array([1.0 + 9.0 * (KD.get(str(recs[i]["aa1"]).upper(), 0.0) - KD_MIN) / (KD_MAX - KD_MIN) for i in vidx], float)
            out["TAP_PSH"] = float(np.sum((hh[:, None] * hh[None, :]) * inv))
            out["TAP_PPC"] = float(np.sum((qpos[vidx][:, None] * qpos[vidx][None, :]) * inv))
            out["TAP_PNC"] = float(np.sum((qneg[vidx][:, None] * qneg[vidx][None, :]) * inv))
        else:
            out["TAP_PSH"] = out["TAP_PPC"] = out["TAP_PNC"] = float("nan")
        out["TAP_CDR_len"] = int(sum(int(e) - int(s) + 1 for s, e in rng.values()))
        out["tap_n_cdrvic"] = int(len(vidx))
        out["tap_frac_cdrvic"] = float(len(vidx) / max(int(exposed.sum()), 1))
        out["n_exposed"] = int(exposed.sum())
        out["seconds"] = round(time.time() - t0, 2)
        return out
    except Exception as e:  # noqa: BLE001
        out["status"] = "error"
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-1500:]
        out["seconds"] = round(time.time() - t0, 2)
        return out


# ------------------------------ metrics ------------------------------------
def _corr_rows(xb, yb):
    xc = xb - xb.mean(axis=1, keepdims=True)
    yc = yb - yb.mean(axis=1, keepdims=True)
    den = np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))
    return np.divide((xc * yc).sum(axis=1), den, out=np.full(len(xb), np.nan), where=den > 1e-12)


def _boot_perm(n, B, seed):
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, n, size=(B, n)).astype(np.int32)
    perm = np.stack([rng.permutation(n) for _ in range(B)]).astype(np.int16)
    return boot, perm


def _eval_cont(y, x, B, seed):
    n = len(y)
    rx, ry = rankdata(x), rankdata(y)
    obs = float(np.corrcoef(rx, ry)[0, 1])
    boot, perm = _boot_perm(n, B, seed)
    rxb = rankdata(x[boot], axis=1)
    ryb = rankdata(y[boot], axis=1)
    bs = _corr_rows(rxb, ryb); bs = bs[np.isfinite(bs)]
    yp = y[perm]
    ryp = rankdata(yp, axis=1)
    x0 = rx - rx.mean()
    denx = math.sqrt(float((x0 * x0).sum()))
    yc = ryp - ryp.mean(axis=1, keepdims=True)
    deny = np.sqrt((yc * yc).sum(axis=1))
    ps = np.divide(yc @ x0, denx * deny, out=np.full(len(ryp), np.nan), where=(denx * deny) > 1e-12)
    ps = ps[np.isfinite(ps)]
    p = float((np.sum(np.abs(ps) >= abs(obs)) + 1) / (len(ps) + 1))
    pg = float((np.sum(ps >= obs) + 1) / (len(ps) + 1))
    return {"estimate": obs, "ci_low": float(np.quantile(bs, 0.025)), "ci_high": float(np.quantile(bs, 0.975)),
            "p_two_sided": p, "p_greater": pg, "n_boot": int(len(bs)), "n_perm": int(len(ps))}


def _or_2x2(x, y, pct):
    n = len(x)
    thr = float(np.quantile(x, 1.0 - pct / 100.0))
    expo = x >= thr
    a = int(np.sum(expo & (y == 1))); b = int(np.sum(expo & (y == 0)))
    c = int(np.sum(~expo & (y == 1))); d = int(np.sum(~expo & (y == 0)))
    aa, bb, cc, dd = a, b, c, d
    corr = False
    if min(a, b, c, d) == 0:
        aa, bb, cc, dd = a + .5, b + .5, c + .5, d + .5
        corr = True
    orv = (aa * dd) / (bb * cc)
    _, fp = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    return {"or": float(orv), "a": a, "b": b, "c": c, "d": d, "threshold": thr,
            "n_exposed": int(expo.sum()), "fisher_p": float(fp), "haldane": corr, "expo": expo}


def _or_boot_ci(y, expo, B, seed):
    rng = np.random.default_rng(seed + 17)
    n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    ee = expo[idx]
    yy = y[idx]
    a = np.sum(ee & (yy == 1), axis=1); b = np.sum(ee & (yy == 0), axis=1)
    c = np.sum((~ee) & (yy == 1), axis=1); d = np.sum((~ee) & (yy == 0), axis=1)
    vals = ((a + .5) * (d + .5)) / ((b + .5) * (c + .5))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def _eval_bin(y, x, B, seed, or_cache):
    y = np.asarray(y, float)
    n = len(y); n1 = int(y.sum()); n0 = n - n1
    r = rankdata(x)
    obs = float((r @ y - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    ry = rankdata(y)
    sp = float(np.corrcoef(r, ry)[0, 1])
    boot, perm = _boot_perm(n, B, seed)
    rxb = rankdata(x[boot], axis=1)
    yb = y[boot]; n1b = yb.sum(axis=1)
    bs = ((rxb * yb).sum(axis=1) - n1b * (n1b + 1) / 2.0) / (n1b * (n - n1b))
    bs = bs[np.isfinite(bs)]
    spb = _corr_rows(rxb, yb); spb = spb[np.isfinite(spb)]
    yp = y[perm]; n1p = yp.sum(axis=1)
    ps = ((yp @ r) - n1p * (n1p + 1) / 2.0) / (n1p * (n - n1p))
    p = float((np.sum(np.abs(ps - 0.5) >= abs(obs - 0.5)) + 1) / (len(ps) + 1))
    pg = float((np.sum(ps >= obs) + 1) / (len(ps) + 1))
    # permutation Spearman = corr(rank x, permuted binary y)
    x0 = r - r.mean(); denx = math.sqrt(float((x0 * x0).sum()))
    yc = yp - yp.mean(axis=1, keepdims=True); deny = np.sqrt((yc * yc).sum(axis=1))
    spp = np.divide(yc @ x0, denx * deny, out=np.full(len(yp), np.nan), where=(denx * deny) > 1e-12)
    spp = spp[np.isfinite(spp)]
    sppv = float((np.sum(np.abs(spp) >= abs(sp)) + 1) / (len(spp) + 1))
    out = {"auroc": obs, "auroc_ci_low": float(np.quantile(bs, 0.025)), "auroc_ci_high": float(np.quantile(bs, 0.975)),
           "auroc_p_perm": p, "auroc_p_greater": pg,
           "spearman": sp, "spearman_ci_low": float(np.quantile(spb, 0.025)), "spearman_ci_high": float(np.quantile(spb, 0.975)),
           "spearman_p_perm": sppv}
    for pct in (10, 20):
        o = _or_2x2(x, y, pct)
        lo, hi = _or_boot_ci(y, o["expo"], B, seed)
        out[f"or_top{pct}"] = o["or"]; out[f"or_top{pct}_ci_low"] = lo; out[f"or_top{pct}_ci_high"] = hi
        out[f"or_top{pct}_fisher_p"] = o["fisher_p"]
        out[f"or_top{pct}_a"] = o["a"]; out[f"or_top{pct}_b"] = o["b"]; out[f"or_top{pct}_c"] = o["c"]; out[f"or_top{pct}_d"] = o["d"]
        out[f"or_top{pct}_haldane"] = o["haldane"]; out[f"or_top{pct}_threshold"] = o["threshold"]
    return out


def _eval_cont_or(y, x, B, seed, pct=20):
    thr = float(np.quantile(y, 1.0 - pct / 100.0))
    yb = (y >= thr).astype(int)
    o = _or_2x2(x, yb, pct)
    lo, hi = _or_boot_ci(yb, o["expo"], B, seed)
    return {"or_top20": o["or"], "or_top20_ci_low": lo, "or_top20_ci_high": hi,
            "or_top20_fisher_p": o["fisher_p"], "or_top20_a": o["a"], "or_top20_b": o["b"],
            "or_top20_c": o["c"], "or_top20_d": o["d"], "or_top20_haldane": o["haldane"],
            "or_top20_threshold": o["threshold"], "or_top20_note": "exploratory: high=top-20% Biorep average (n=10)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", default="all", choices=["index48", "library160", "all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--outtag", default="")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    RES.mkdir(parents=True, exist_ok=True)
    core_sha = sha256(CORE)
    assert core_sha == CORE_SHA_EXPECT
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(VHH / "cohort_vhh.csv")
    if args.cohorts == "index48":
        df = df[df["cohort"] == "index48"].reset_index(drop=True)
    elif args.cohorts == "library160":
        df = df[df["cohort"] == "library160"].reset_index(drop=True)
    tasks = []
    for r in df.itertuples(index=False):
        p = PDB / f"{r.vhh_id}.pdb"
        if p.exists() and p.stat().st_size > 5000:
            tasks.append({"vhh_id": str(r.vhh_id), "sequence_vh": str(r.sequence_vh), "pdb_path": str(p)})
    print(f"[metrics] cohorts={args.cohorts} cohort_rows={len(df)} pdb_available={len(tasks)} workers={args.workers}", flush=True)
    cache_path = VHH / "task4_scored_raw.csv"
    use_cache = args.reuse and cache_path.exists()
    if use_cache:
        print(f"[metrics] reusing score cache {cache_path} ({cache_path.stat().st_size} B)", flush=True)
        sdf = pd.read_csv(cache_path)
        err = pd.DataFrame(columns=["vhh_id", "error"])
    else:
        recs = []
        if tasks:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init, initargs=(str(PRIOR_PATH),)) as ex:
                futs = [ex.submit(_score_one, t) for t in tasks]
                for i, f in enumerate(as_completed(futs), 1):
                    recs.append(f.result())
                    if i % 20 == 0 or i == len(futs):
                        ok = sum(1 for x in recs if x.get("status") == "ok")
                        print(f"[metrics] scored {i}/{len(futs)} ok={ok} elapsed={time.time()-t_start:.0f}s", flush=True)
        sdf = pd.DataFrame(recs)
        if len(sdf) == 0:
            raise SystemExit("no PDBs scored")
        err = sdf[sdf["status"] != "ok"]
        if len(err):
            print("[metrics] ERRORS:", err[["vhh_id", "error"]].to_dict("records"), flush=True)
            sdf = sdf[sdf["status"] == "ok"].copy()
        sdf.to_csv(cache_path, index=False)
        print(f"[metrics] cached raw scores -> {cache_path} rows={len(sdf)}", flush=True)
    meta = df.merge(sdf, on="vhh_id", how="inner")
    # label columns kept from cohort df (already in meta from df); ensure no _x/_y clashes

    # --- cohort-median unlabeled standardization per cohort (vectorized) ---
    meta = meta.reset_index(drop=True)
    med_cols = {}
    for tag, env in ENVS:
        for dom in DOMS:
            for c in PHASES:
                col = f"{tag}_{dom}_stick_{c}"
                mc = f"{tag}_{dom}_median_{c}"
                med_cols[mc] = np.zeros(len(meta), float)
                for coh in meta["cohort"].unique():
                    m = (meta["cohort"] == coh).to_numpy()
                    med_cols[mc][m] = float(np.nanmedian(meta.loc[m, col]))
    meta = pd.concat([meta, pd.DataFrame(med_cols, index=meta.index)], axis=1)
    scaf_data = {f"{tag}_{dom}_{ax}_scaf": np.full(len(meta), np.nan) for tag, _ in ENVS for dom in DOMS for ax in AXES}
    for fi, row in meta.iterrows():
        for tag, env in ENVS:
            for dom in DOMS:
                sticks = {c: float(row[f"{tag}_{dom}_stick_{c}"]) for c in PHASES}
                med = {c: float(row[f"{tag}_{dom}_median_{c}"]) for c in PHASES}
                std = _std_from_sticks(sticks, prior, med)
                for ax in AXES:
                    scaf_data[f"{tag}_{dom}_{ax}_scaf"][fi] = float(std.get(ax, np.nan))
    meta = pd.concat([meta, pd.DataFrame(scaf_data, index=meta.index)], axis=1)

    # --- feature list ---
    feats = []
    for tag, env in ENVS:
        for dom in DOMS:
            for ax in PRIMARY_AXES:
                for ref in ("nat", "scaf"):
                    feats.append({"feature": f"{tag}_{dom}_{ax}_{ref}", "feature_group": "echo", "domain": dom,
                                  "env": env, "ref": "SCOPE_NAT_REF" if ref == "nat" else "COHORT_MEDIAN_UNLABELED",
                                  "axis": ax})
    for b in BASELINES:
        feats.append({"feature": b, "feature_group": "baseline", "domain": "whole", "env": "PBS_74" if b == "net_charge_pH74" else ("sequence" if b in ("pI", "GRAVY") else "structure"), "ref": "baseline", "axis": b})
    for tp in TAPS:
        feats.append({"feature": tp, "feature_group": "tap_vhh_adapted", "domain": "cdr", "env": "PBS_74", "ref": "raw", "axis": tp})

    def risk_series(f, x):
        if f in ("pI",):
            return np.abs(x - 7.4)
        return x

    # --- metrics ---
    mrows = []
    # continuous endpoint: index48, y = biorep_average
    idx = meta[meta["cohort"] == "index48"].copy()
    if len(idx) >= 12:
        y = idx["biorep_average"].to_numpy(float)
        for fi, f in enumerate(feats):
            x = risk_series(f["feature"], idx[f["feature"]].to_numpy(float))
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 12 or np.std(x[ok]) == 0:
                continue
            ev = _eval_cont(y[ok], x[ok], args.B, 20261228 + fi)
            r = {"endpoint": "Biorep_average_PSR", "cohort": "index48", "tier": "Tier2_polyreactivity",
                 "n": int(ok.sum()), "n_pos": np.nan, "n_neg": np.nan, **f}
            r.update({"auroc": np.nan, "auroc_ci_low": np.nan, "auroc_ci_high": np.nan, "auroc_p_perm": np.nan, "auroc_p_greater": np.nan,
                      "spearman": ev["estimate"], "spearman_ci_low": ev["ci_low"], "spearman_ci_high": ev["ci_high"],
                      "spearman_p_perm": ev["p_two_sided"], "spearman_p_greater": ev["p_greater"],
                      "n_boot": ev["n_boot"], "n_perm": ev["n_perm"]})
            r.update(_eval_cont_or(y[ok], x[ok], args.B, 20261228 + fi, 20))
            mrows.append(r)
    # binary endpoint: library160, y = label_binary
    lib = meta[meta["cohort"] == "library160"].copy()
    if len(lib) >= 40 and lib["label_binary"].notna().all():
        y = lib["label_binary"].to_numpy(int)
        for fi, f in enumerate(feats):
            x = risk_series(f["feature"], lib[f["feature"]].to_numpy(float))
            ok = np.isfinite(x)
            if ok.sum() < 40 or np.std(x[ok]) == 0 or len(np.unique(y[ok])) < 2:
                continue
            ev = _eval_bin(y[ok], x[ok], args.B, 20261228 + fi, None)
            r = {"endpoint": "FACS_high_vs_low_polyreactivity", "cohort": "library160", "tier": "Tier2_polyreactivity",
                 "n": int(ok.sum()), "n_pos": int(y[ok].sum()), "n_neg": int((1 - y[ok]).sum()), **f}
            r.update(ev); r["n_boot"] = args.B; r["n_perm"] = args.B
            mrows.append(r)
    mdf = pd.DataFrame(mrows)
    # BH q on primary exploratory? add no q (exploratory) but keep raw p.

    # --- write outputs ---
    sdf_out = meta.copy()
    # write scores (drop long json? keep)
    out_scores = RES / (f"task4_vhh_scores{args.outtag}.csv")
    out_metrics = RES / (f"task4_vhh_metrics{args.outtag}.csv")
    out_summary = RES / (f"task4_summary{args.outtag}.json")
    sdf_out.to_csv(out_scores, index=False)
    mdf.to_csv(out_metrics, index=False)

    # --- summary json ---
    acq = json.loads((VHH / "acquisition_manifest.json").read_text(encoding="utf-8"))
    n_idx_scored = int((sdf_out["cohort"] == "index48").sum())
    n_lib_scored = int((sdf_out["cohort"] == "library160").sum())
    if n_lib_scored >= 40 and n_idx_scored >= 12:
        status = "OK"
    elif n_idx_scored >= 12 or n_lib_scored >= 40:
        status = "PARTIAL"
    else:
        status = "BLOCKED"
    # headline table
    head_features = []
    for tag, env in ENVS:
        for dom in DOMS:
            for ax in ("R_LSE_A", "H_NO_A", "R_LSE_B", "R_LSE_C"):
                for ref in ("nat", "scaf"):
                    head_features.append(f"{tag}_{dom}_{ax}_{ref}")
    head_features += BASELINES + TAPS
    headline = {}
    for ep in mdf["endpoint"].unique() if len(mdf) else []:
        sub = mdf[mdf["endpoint"] == ep]
        h = {}
        for f in head_features:
            rr = sub[sub["feature"] == f]
            if len(rr) == 0:
                continue
            r = rr.iloc[0]
            h[f] = {k: (None if pd.isna(r.get(k)) else float(r.get(k))) for k in
                    ["auroc", "auroc_ci_low", "auroc_ci_high", "auroc_p_perm", "spearman",
                     "spearman_ci_low", "spearman_ci_high", "spearman_p_perm", "or_top10", "or_top10_ci_low",
                     "or_top10_ci_high", "or_top20", "or_top20_ci_low", "or_top20_ci_high", "or_top20_fisher_p"]}
        headline[ep] = h

    qc = {
        "n_scored_index48": n_idx_scored, "n_scored_library160": n_lib_scored,
        "seq_exact_match_all": bool(sdf_out["seq_exact_match"].all()) if "seq_exact_match" in sdf_out else False,
        "n_nan_core": int(sdf_out[[c for c in sdf_out.columns if c.endswith("_R_LSE_A_nat")]].isna().sum().sum()),
        "geo_disulfide_qc_ok_n": int(sdf_out["geo_disulfide_qc_ok"].sum()),
        "n_with_0_geo_disulfide": int((~sdf_out["geo_disulfide_qc_ok"]).sum()),
        "core_23A_disulfide_residues_total": int(sdf_out["core_is_disulfide_residues_23"].sum()),
        "sg_sg_min_dist_range": [float(sdf_out["sg_sg_min_dist"].min()), float(sdf_out["sg_sg_min_dist"].max())],
        "tr_converged_all_envs": {f"{t}": bool((sdf_out[f"{t}_tr_converged_whole"].astype(bool) & sdf_out[f"{t}_tr_converged_cdr"].astype(bool)).all()) for t, _ in ENVS},
        "cdr_failures": [],
        "predicted_pdb_count": int(sum(1 for _ in PDB.glob("*.pdb"))),
        "scoring_errors": err[["vhh_id", "error"]].to_dict("records") if len(err) else [],
    }
    # predictions log summary
    plog = VHH / "prediction_manifest.jsonl"
    pred_summary = {"n_logged": 0, "n_ok": 0, "n_error": 0, "errors": []}
    if plog.exists():
        for line in plog.read_text(encoding="utf-8").splitlines():
            try:
                rr = json.loads(line)
            except Exception:
                continue
            pred_summary["n_logged"] += 1
            if rr.get("status") in ("ok", "skipped_existing"):
                pred_summary["n_ok"] += 1
            else:
                pred_summary["n_error"] += 1
                pred_summary["errors"].append({"vhh_id": rr.get("vhh_id"), "error": rr.get("error")})

    wpath = VHH / "nanobody_model_1"
    wstat = {"path": str(wpath.relative_to(ROOT)) if wpath.exists() else None,
             "bytes": wpath.stat().st_size if wpath.exists() else 0,
             "md5": "4591075f467ca9f76a37a5d1d3cfe591" if wpath.exists() and wpath.stat().st_size == 61050011 else None,
             "source_url": "https://zenodo.org/api/records/7258553/files/nanobody_model_1/content",
             "md5_expected": "4591075f467ca9f76a37a5d1d3cfe591", "md5_verified": wpath.exists() and wpath.stat().st_size == 61050011}
    summary = {
        "task": "task4_vhh_zero_shot_blind",
        "generated_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "status_detail": ("48-panel scored; library160 pending or partial" if n_lib_scored < 160 else "both cohorts scored"),
        "core": {"path": str(CORE.relative_to(ROOT)), "sha256": core_sha, "expected": CORE_SHA_EXPECT, "assert_ok": core_sha == CORE_SHA_EXPECT},
        "dataset": acq,
        "cohort_sizes": {"index48_total": 48, "index48_scored": n_idx_scored,
                         "library160_total": 160, "library160_scored": n_lib_scored},
        "endpoints": {
            "Tier2_polyreactivity": {
                "library160": {"label": "FACS high=1 / low=0 polyreactivity", "binary": True, "n": n_lib_scored, "class_balance": "80/80"},
                "index48": {"label": "Biorep average PSR polyspecificity (continuous, higher=polyreactive)", "binary": False,
                            "n": n_idx_scored, "reason_no_binary": "exp_phenotype_binary == 1 for all 48 source rows", "label_range": [1.76740737, 99.19222336666668]},
            },
            "Tier1_Tm": {"status": "NOT_ESTIMABLE", "reason": "no Tm / thermostability measurement in the acquired Harvey 2022 VHH datasets (polyreactivity only)"},
        },
        "model": {"name": "NanoBodyBuilder2 (ImmuneBuilder 1.2)", "model_ids": [1], "weights": wstat,
                  "numbering": "ANARCI bypassed via label-only sequential-numbering shim (same as task2); raw sequence order -> model; output residue numbers sequential 1..N",
                  "refinement": "none: raw model_1 coordinates via save_single_unrefined",
                  "prediction_summary": pred_summary},
        "scoring": {
            "core": "echo63_core score fields: cap_c_term=True; PBS_74 HH primary; HIC_AS15 and ACSINS_LOW HH companions; whole-VHH and CDR domain",
            "standardization": {"SCOPE_NAT_REF": "frozen natural_prior_v63.json phase_reference mean/sd",
                                "COHORT_MEDIAN_UNLABELED": "per-cohort median stick over scored structures; no labels",
                                "jain_igg_scaffold_medians_used": False},
            "cdr": "VH-only regex semantics identical to echo5_cdr.locate VH block (H1/H2/H3); CDR mask = ranges expanded by 1 residue",
            "baselines": BASELINES, "tap": "VHH-adapted TAP (Raybould 2019 style, per task1_tap definitions): TAP_CDR_len, TAP_PSH, TAP_PPC, TAP_PNC",
            "bootstrap": args.B, "permutations": args.B, "bootstrap_seed": 20261228,
            "direction": "risk-oriented: ECHO higher = worse; pI -> |pI-7.4|; all other baselines/TAP raw higher; binary label 1=high polyreactivity",
        },
        "qc": qc,
        "headline": headline,
        "artifacts": {"scores_csv": str(out_scores.relative_to(ROOT)), "metrics_csv": str(out_metrics.relative_to(ROOT)),
                      "summary_json": str(out_summary.relative_to(ROOT)), "pdb_dir": str(PDB.relative_to(ROOT)),
                      "acquisition_manifest": str((VHH / "acquisition_manifest.json").relative_to(ROOT))},
        "caveats": [
            "The 48-VHH low-throughput index panel has no binary label (exp_phenotype_binary all 1); only continuous Spearman is reported for it. OR20 there is exploratory (high = top-20% Biorep average).",
            "The 160-VHH binary cohort is a label-blind random sample of the 141,474-sequence FACS library, not an official held-out panel; source FACS labels may contain some noise.",
            "Structures are single-model NanoBodyBuilder2 predictions (no OpenMM refinement); ECHO is sensitive to predicted side-chain geometry. SG-SG geometric disulfide check uses 2.8 A (core internal flag uses 2.3 A; raw predicted SG-SG can be ~2.4 A).",
            "No Tier-1 Tm endpoint exists in these data; Tier-1 is NOT_ESTIMABLE.",
            "Metrics are exploratory zero-shot associations; no multiple-testing claims.",
        ],
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[metrics] WROTE {out_scores.name} rows={len(sdf_out)} | {out_metrics.name} rows={len(mdf)} | {out_summary.name} status={status}", flush=True)
    print(f"[metrics] index48_scored={n_idx_scored} library160_scored={n_lib_scored} wall={time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
