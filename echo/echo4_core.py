"""ECHO 4.0 core physics (pure CPU, NumPy/SciPy/gemmi).

Implements Formula Blocks A-E of the ECHO 4.0 contract:
  A. C-infinity all-heavy-atom smooth exposure field
  B. multiscale Cauchy footprint kernel and decoupled xi_env=3.8 A background
  C. 6-channel chemistry, M_PHYS and H_WW_SURF
  D. multi-phase asymmetric physiological bath (anion / proteome / self)
  E. intensity-normalized dielectric focusing, Forward-REM, smooth dewetting
     and a deterministic, clash-pushed sidechain mutator for true per-mutation
     structural operators.

The existing, validated PDB/mmCIF parser and 92-point SASA implementation from
scripts/echo_ncs/echo_core.py are reused read-only for structure IO and for
the independent SASA comparison in Phase-0 Test 1.  All ECHO 4.0 operators in
this file are newly implemented from the v4 contract; no v3 patch-REM energy
is used in the primary v4 scores.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "2"

import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "echo_ncs"))
import echo_core as _old  # noqa: E402

load_structure = _old.load_structure
sasa_structure = _old.sasa_structure

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
AA1_SET = set(AA_ORDER)
AA3_TO_1 = dict(_old.AA3_TO_1)
AA1_TO_3 = {v: k for k, v in AA3_TO_1.items()}

# ---------------------------------------------------------------------------
# Formula Block C: chemistry and physical aqueous kBT scales
# ---------------------------------------------------------------------------
HYDROPHOBIC = set("AVILMFWYC")
AROMATIC = set("FWYH")
HBOND_DONOR = set("RKNQHSTYW")
HBOND_ACCEPTOR = set("DENQHSTY")
POS_CHARGE = set("KR")
NEG_CHARGE = set("DE")

CHANNEL_NAMES = ["hyd", "aro", "don", "acc", "pos", "neg"]


def channel_vector(aa: str) -> np.ndarray:
    aa = str(aa).upper()
    return np.array([
        1.0 if aa in HYDROPHOBIC else 0.0,
        1.0 if aa in AROMATIC else 0.0,
        1.0 if aa in HBOND_DONOR else 0.0,
        1.0 if aa in HBOND_ACCEPTOR else 0.0,
        1.0 if aa in POS_CHARGE else (0.1 if aa == "H" else 0.0),
        1.0 if aa in NEG_CHARGE else 0.0,
    ], dtype=np.float64)


M_PHYS = 0.30 * np.array([
    [-0.80, -0.95, 0.45, 0.45, 0.75, 0.75],
    [-0.95, -1.20, -0.10, -0.10, -0.45, 0.55],
    [0.45, -0.10, 0.30, -0.85, 0.35, -0.55],
    [0.45, -0.10, -0.85, 0.30, -0.55, 0.35],
    [0.75, -0.45, 0.35, -0.55, 1.25, -1.45],
    [0.75, 0.55, -0.55, 0.35, -1.45, 1.25],
], dtype=np.float64)

# Wimley-White whole-residue octanol-water transfer free energy (kBT;
# positive=hydrophobic), zero-centred with Gly=0, then bounded surface scale.
H_WW_KBT = {
    "W": 3.51, "F": 2.87, "L": 2.10, "I": 1.88, "Y": 1.19,
    "M": 1.12, "V": 0.77, "C": 0.03, "A": -0.84, "T": -0.42,
    "S": -0.77, "G": 0.00, "P": -0.23, "H": -1.96, "Q": -1.29,
    "N": -1.43, "E": -6.09, "D": -6.11, "K": -4.70, "R": -3.04,
}
H_WW_SURF = {a: float(np.clip(v * 0.25, -1.0, 1.0)) for a, v in H_WW_KBT.items()}

# ECHO 4.0 constants
SIGMA_CRIT = float(math.sqrt(2.0 * math.log(500.0)))  # 3.5255...
M_EFF = 500.0
TAU_PHASE = 1.0
TAU_ANION = 1.0
TAU_PROT = 1.0
TAU_SELF = 1.0
TAU_SIGMA_HOT = 0.5  # hotspot (soft-max) aggregation, matching v3 convention
R_FOOT_PRIMARY = 7.0
BAND_HALF_WIDTH = 2.0
N_FOOT_PRIMARY = 16.0
XI_ENV = 3.8
LB_BJERRUM = 7.14
LAMBDA_D = 7.8
EPS_IN = 4.0
EPS_OUT = 78.5
COULOMB_KCAL = 332.06
REFF2 = 4.0

TERMINAL_CHARGE_ATOM = {
    "K": ("NZ", 1.0), "R": ("CZ", 1.0), "D": ("CG", -1.0),
    "E": ("CD", -1.0), "H": ("NE2", 0.1),
}


def softmax_tau(x: np.ndarray, tau: float = 0.5) -> float:
    """tau * log(mean(exp(x/tau))), the hotspot (soft-max) aggregation."""
    x = np.asarray(x, float)
    if x.size == 0:
        return float("nan")
    m = float(np.max(x))
    return float(m + tau * math.log(float(np.mean(np.exp((x - m) / tau)))))


def _hotspot(weights: np.ndarray, value: np.ndarray, tau: float, mode: str = "softmax") -> float:
    """Weighted hotspot aggregate with stable log-sum-exp.

    mode='softmax' : tau * log( sum w exp(x/tau) / sum w )   (old v3 convention)
    mode='softmin' : -tau * log( sum w exp(-x/tau) / sum w )  (binding hotspot)
    """
    w = np.asarray(weights, float)
    x = np.asarray(value, float)
    ok = w > 0
    w, x = w[ok], x[ok]
    if len(w) == 0:
        return float("nan")
    logw = np.log(w)
    if mode == "softmax":
        return float(tau * (logsumexp(logw + x / tau) - logsumexp(logw)))
    if mode == "softmin":
        return float(-tau * (logsumexp(logw - x / tau) - logsumexp(logw)))
    raise ValueError(mode)


def _as_prior(prior: Dict) -> Dict:
    return {
        "mu_prot": np.asarray(prior.get("mu_prot", prior.get("mu_env")), float),
        "Sigma_prot": np.asarray(prior.get("Sigma_prot", prior.get("sigma_env")), float),
    }


def _aa_task(st: Dict) -> np.ndarray:
    return np.asarray([r["aa1"] for r in st["recs"]], dtype=object)


def _anchor_positions(st: Dict) -> np.ndarray:
    return np.vstack([np.asarray(r["sc"], float) for r in st["recs"]])


def _channels(st: Dict) -> np.ndarray:
    return np.vstack([channel_vector(str(r["aa1"])) for r in st["recs"]])


def _hww(st: Dict) -> np.ndarray:
    return np.asarray([H_WW_SURF.get(str(r["aa1"]), 0.0) for r in st["recs"]], float)


# ---------------------------------------------------------------------------
# Formula Block A: C-infinity smooth continuous exposure
# ---------------------------------------------------------------------------


def smooth_exposure_from_coords(
    coords: np.ndarray,
    atom_res: np.ndarray,
    n_res: int,
    cutoff: float = 9.0,
    mid: float = 4.8,
    width: float = 0.6,
    k_bur: float = 14.0,
) -> Dict[str, np.ndarray]:
    """All-heavy-atom smooth exposure.

    N_bur,a = sum_{b not in residue(a), d_ab<9} 1/(1+exp((d-4.8)/0.6));
    e_a = exp(-N_bur,a/14); s_i = mean_{a in i} e_a.
    """
    coords = np.asarray(coords, float)
    atom_res = np.asarray(atom_res, int)
    n_at = len(coords)
    n_bur = np.zeros(n_at, float)
    if n_at == 0:
        raise ValueError("empty coordinates")
    tree = cKDTree(coords)
    # Vectorised pair accumulation (much faster than a Python per-atom loop).
    pairs = tree.query_pairs(float(cutoff), output_type="ndarray")
    if len(pairs):
        i = pairs[:, 0].astype(int); j = pairs[:, 1].astype(int)
        keep = ~((atom_res[i] == atom_res[j]) & (atom_res[i] >= 0))
        i, j = i[keep], j[keep]
        d = np.linalg.norm(coords[i] - coords[j], axis=1)
        val = 1.0 / (1.0 + np.exp((d - mid) / width))
        np.add.at(n_bur, i, val)
        np.add.at(n_bur, j, val)
    atom_e = np.exp(-n_bur / k_bur)
    res_s = np.full(n_res, np.nan, float)
    for i in range(n_res):
        m = atom_res == i
        if m.any():
            res_s[i] = float(np.mean(atom_e[m]))
    return {"atom_e": atom_e, "res_s": res_s, "n_bur": n_bur}


def smooth_exposure(st: Dict, **kw) -> Dict[str, np.ndarray]:
    return smooth_exposure_from_coords(st["coords"], st["atom_res"], len(st["recs"]), **kw)


def smooth_exposure_group(st: Dict, chains: Sequence[str], **kw) -> Dict[str, np.ndarray]:
    """Smooth exposure of polymer (plus chain-associated hetero) atoms of a group.

    Returns arrays over the global atom order (NaN outside the group) and the
    global residue order (NaN for residues outside the group).
    """
    chains = set(str(c) for c in chains)
    recs = st["recs"]
    ar = st["atom_res"]
    ac = st["atom_chain"]
    sel = np.zeros(len(ar), bool)
    for j, r in enumerate(ar):
        if r >= 0:
            sel[j] = recs[int(r)]["chain"] in chains
        else:
            sel[j] = str(ac[j]) in chains
    sub = smooth_exposure_from_coords(st["coords"][sel], ar[sel], len(recs), **kw)
    full_e = np.full(len(ar), np.nan, float)
    full_e[sel] = sub["atom_e"]
    return {"atom_e": full_e, "res_s": sub["res_s"], "n_bur": sub["n_bur"]}


# ---------------------------------------------------------------------------
# Formula Block B: multiscale Cauchy footprint / decoupled environment
# ---------------------------------------------------------------------------


def footprint_kernel(sc: np.ndarray, r0: float = 7.0, band: bool = True) -> np.ndarray:
    """Multiscale Cauchy footprint (band {r0-2,r0,r0+2}) or single Cauchy at r0."""
    d = np.linalg.norm(sc[:, None, :] - sc[None, :, :], axis=2)
    if band:
        rps = [max(1.0, r0 - BAND_HALF_WIDTH), r0, r0 + BAND_HALF_WIDTH]
        K = np.zeros_like(d)
        for rp in rps:
            K += 1.0 / (1.0 + (d / rp) ** 2)
        K /= float(len(rps))
    else:
        K = 1.0 / (1.0 + (d / r0) ** 2)
    return K


def env_kernel(sc: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(sc[:, None, :] - sc[None, :, :], axis=2)
    return np.exp(-(d ** 2) / (2.0 * XI_ENV ** 2))


def patch_weights(
    sc: np.ndarray,
    s_cont: np.ndarray,
    r0: float = R_FOOT_PRIMARY,
    band: bool = True,
    n_foot: float = N_FOOT_PRIMARY,
    min_weight: float = 1e-4,
) -> Dict[str, np.ndarray]:
    """Intensive row-normalized footprint weights n_ki and patch kernel."""
    s = np.asarray(s_cont, float).copy()
    s[~np.isfinite(s)] = 0.0
    # Contract: skip only residues with s_cont < 1e-4 for speed; all others
    # participate continuously.  They remain in arrays but get zero weight.
    s_eff = np.where(s >= min_weight, s, 0.0)
    if float(s_eff.sum()) <= 0:
        s_eff = np.maximum(s, 0.0)
    K = footprint_kernel(sc, r0=r0, band=band)
    raw = s_eff[None, :] * K
    denom = raw.sum(axis=1, keepdims=True)
    if np.any(denom <= 0):
        raise ValueError("zero Cauchy footprint denominator")
    w = raw / denom
    n = n_foot * w
    assert np.allclose(n.sum(axis=1), n_foot, atol=1e-10)
    return {"w": w, "n": n, "K": K, "s_eff": s_eff, "denom": denom[:, 0]}


# ---------------------------------------------------------------------------
# Charge atom table and Formula Block D multi-phase bath
# ---------------------------------------------------------------------------


def charge_atom_table(st: Dict, res_mask: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    recs = st["recs"]
    coords, qs, rids = [], [], []
    for i, r in enumerate(recs):
        if res_mask is not None and not bool(res_mask[i]):
            continue
        tt = TERMINAL_CHARGE_ATOM.get(str(r["aa1"]))
        if tt is None:
            continue
        aname, qv = tt
        for nm, xyz in zip(r["atom_names"], r["atom_coords"]):
            if nm == aname:
                coords.append(xyz); qs.append(qv); rids.append(i)
                break
    return {
        "coords": np.asarray(coords, float).reshape(-1, 3),
        "q": np.asarray(qs, float),
        "res": np.asarray(rids, int),
    }


def residue_charge(st: Dict) -> np.ndarray:
    q = np.zeros(len(st["recs"]), float)
    for i in range(len(q)):
        tt = TERMINAL_CHARGE_ATOM.get(str(st["recs"][i]["aa1"]))
        if tt is not None:
            q[i] += tt[1]
    return q


def bath_fields(
    st: Dict,
    s_cont: np.ndarray,
    prior: Dict,
    r0: float = R_FOOT_PRIMARY,
    band: bool = True,
    n_foot: float = N_FOOT_PRIMARY,
    center_mask: Optional[np.ndarray] = None,
    tau_phase: float = TAU_PHASE,
    detach_priors: bool = False,
) -> Dict[str, object]:
    """Formula Blocks B-D for one structure (or a surface subset).

    center_mask restricts patch centers k used in phase aggregation, while all
    residues still contribute to each footprint (used for CDR-focused scoring).
    """
    prior = _as_prior(prior)
    mu_p, Sig_p = prior["mu_prot"], prior["Sigma_prot"]
    sc = _anchor_positions(st)
    c = _channels(st)
    hww = _hww(st)
    n_res = len(sc)
    pw = patch_weights(sc, s_cont, r0=r0, band=band, n_foot=n_foot)
    w = pw["w"]; n = pw["n"]; s_eff = pw["s_eff"]
    # active residue mask for patch weights; centers may be subset
    active = s_eff > 0
    if center_mask is None:
        cmask = active.copy()
    else:
        cmask = np.asarray(center_mask, bool) & active
        if cmask.sum() == 0:
            cmask = active.copy()
    cw = s_eff[cmask]
    cw_norm = cw / cw.sum()

    # --- Phase 1: polyanionic bath ---
    ch = charge_atom_table(st)
    if len(ch["q"]) > 0:
        dd = np.linalg.norm(sc[:, None, :] - ch["coords"][None, :, :], axis=2)
        phi = LB_BJERRUM * np.sum(
            ch["q"][None, :] / np.sqrt(dd ** 2 + REFF2) * np.exp(-dd / LAMBDA_D), axis=1
        )
    else:
        phi = np.zeros(n_res, float)
    mu_anion = -(w @ phi)  # = -(1/N_foot) n @ phi
    psi_anion_hot = _hotspot(cw, mu_anion[cmask], TAU_ANION, "softmin")
    logw_full = np.log(np.maximum(s_eff, 1e-300) / n_foot)
    psi_anion_full = float(-TAU_ANION * logsumexp(
        logw_full[cmask] - mu_anion[cmask] / TAU_ANION
    )) if cmask.any() else float("nan")
    phi_surf_mean = float(np.sum(s_eff * phi) / max(s_eff.sum(), 1e-300))
    phi_bar = w @ phi

    # --- Phase 2: hydrophobic / neutral proteome bath ---
    V = c @ M_PHYS  # rows v_i^T = c_i^T M_PHYS
    t1 = V @ mu_p  # per residue c_i^T M mu
    mu_prot_k = (n @ t1) - (n @ hww)
    G = V @ Sig_p @ V.T
    Kenv = env_kernel(sc)
    var_k = np.einsum("ki,ij,kj->k", n, Kenv * G, n, optimize=True)
    if float(np.min(var_k)) < -1e-8:
        # numerical PSD clipping only
        var_k = np.maximum(var_k, 0.0)
    else:
        var_k = np.maximum(var_k, 0.0)
    sig_k = np.sqrt(var_k)
    sig_hot = softmax_tau(sig_k[cmask], TAU_SIGMA_HOT) if cmask.any() else float("nan")
    eeff = np.where(
        sig_k < SIGMA_CRIT,
        mu_prot_k - 0.5 * sig_k ** 2 - math.log(M_EFF),
        mu_prot_k - sig_k * math.sqrt(2.0 * math.log(M_EFF)),
    )
    psi_prot_hot = _hotspot(cw, eeff[cmask], TAU_PROT, "softmin")

    # --- Phase 3: self-association ---
    mu_B = (s_eff @ c) / max(s_eff.sum(), 1e-300)
    t1_self = V @ mu_B
    mu_self_k = (n @ t1_self) - (n @ hww)
    psi_self_chem = _hotspot(cw, mu_self_k[cmask], TAU_SELF, "softmin")
    phi_c = phi_bar[cmask]
    phi_max_pos = float(max(0.0, np.max(phi_c))) if len(phi_c) else 0.0
    phi_max_neg = float(max(0.0, np.max(-phi_c))) if len(phi_c) else 0.0
    psi_self_hot = float(psi_self_chem - math.sqrt(phi_max_pos * phi_max_neg))

    out = {
        "n_res": int(n_res), "n_patch_centers": int(cmask.sum()),
        "r0": float(r0), "band": bool(band), "n_foot": float(n_foot),
        "w": w, "n": n, "s_eff": s_eff, "center_mask": cmask,
        "phi": phi, "phi_bar": phi_bar, "phi_surf_mean": phi_surf_mean,
        "mu_anion": mu_anion, "Psi_anion_hot": float(psi_anion_hot), "Psi_anion_full": float(psi_anion_full),
        "mu_prot": mu_prot_k, "sigma_k_prot": sig_k, "E_eff_prot": eeff,
        "Psi_prot_hot": float(psi_prot_hot), "sigma_prot_hot": float(sig_hot),
        "mu_self": mu_self_k, "Psi_self_chem_hot": float(psi_self_chem),
        "Psi_self_hot": float(psi_self_hot),
        "phi_max_pos": phi_max_pos, "phi_max_neg": phi_max_neg,
        "stick_anion": float(-psi_anion_hot),
        "stick_prot": float(-psi_prot_hot),
        "stick_self": float(-psi_self_hot),
        "net_charge": float(np.sum(residue_charge(st))),
    }
    return out


def add_standardized_risk(fields: Dict, natural_ref: Dict) -> Dict:
    """Add R_anion/R_prot/R_self/R_ECHO_bath using the SCOPe natural reference."""
    ref = natural_ref["phase_reference"]
    out = dict(fields)
    rs = []
    for c, key in [("anion", "stick_anion"), ("prot", "stick_prot"), ("self", "stick_self")]:
        z = (float(fields[key]) - float(ref[c]["mean"])) / float(ref[c]["sd"])
        out[f"R_{c}"] = float(z); rs.append(float(z))
    out["R_ECHO_bath"] = float(logsumexp(np.asarray(rs)) - math.log(3.0))
    out["R_anion"] = float(out.get("R_anion", float("nan")))
    # hyd/self combined risk used by Plane A
    out["R_hyd_self"] = float(logsumexp(np.asarray([out["R_prot"], out["R_self"]])) - math.log(2.0))
    return out


# ---------------------------------------------------------------------------
# Formula Block E: dielectric focusing, forward REM, smooth dewetting
# ---------------------------------------------------------------------------


def chain_res_mask(st: Dict, chains: Sequence[str]) -> np.ndarray:
    ch = set(str(c) for c in chains)
    return np.asarray([str(r["chain"]) in ch for r in st["recs"]], bool)


def chain_atom_mask(st: Dict, chains: Sequence[str]) -> np.ndarray:
    ch = set(str(c) for c in chains)
    return np.asarray([str(c) in ch for c in st["atom_chain"]], bool)


def interface_count(st: Dict, g1: Sequence[str], g2: Sequence[str], cutoff: float = 8.0) -> Dict[str, object]:
    a1 = np.where(chain_atom_mask(st, g1))[0]
    a2 = np.where(chain_atom_mask(st, g2))[0]
    if len(a1) == 0 or len(a2) == 0:
        return {"n_iface_res": 0, "n_iface_res_1": 0, "n_iface_res_2": 0, "min_dist": float("nan")}
    tree = cKDTree(st["coords"][a2])
    nb = tree.query_ball_point(st["coords"][a1], r=cutoff)
    r1 = set(); r2 = set(); mind = float("inf")
    ar = st["atom_res"]
    for aa, lst in zip(a1, nb):
        if len(lst):
            d = np.linalg.norm(st["coords"][a2[lst]] - st["coords"][aa], axis=1)
            mind = min(mind, float(d.min()))
            if ar[aa] >= 0:
                r1.add(int(ar[aa]))
            for j in lst:
                if ar[a2[j]] >= 0:
                    r2.add(int(ar[a2[j]]))
    return {"n_iface_res": len(r1 | r2), "n_iface_res_1": len(r1), "n_iface_res_2": len(r2),
            "res_1": sorted(r1), "res_2": sorted(r2), "min_dist": mind if math.isfinite(mind) else float("nan")}


def electrostatics_focus(
    st: Dict,
    s_comp: np.ndarray,
    g1: Sequence[str],
    g2: Sequence[str],
    lambda_D: float = LAMBDA_D,
) -> Dict[str, float]:
    """Dielectric-focused + fixed-eps20 electrostatics using smooth burial.

    eps_eff = eps_out * (eps_in/eps_out)^(0.5*(b_i+b_j)*exp(-d/lambda_D)),
    b_i = 1 - s_i^cont,complex.  U_elec^focus includes that dielectric
    focusing and the same screened Coulomb kernel; fixed20 uses eps=20.
    """
    recs = st["recs"]
    m1 = chain_res_mask(st, g1); m2 = chain_res_mask(st, g2)
    c1 = charge_atom_table(st, m1); c2 = charge_atom_table(st, m2)
    if len(c1["q"]) == 0 or len(c2["q"]) == 0:
        return {"U_elec_focus": float("nan"), "U_elec_fixed20": float("nan"),
                "dipole_align": float("nan"), "global_charge_product": float("nan"),
                "n_charge_atoms_1": int(len(c1["q"])), "n_charge_atoms_2": int(len(c2["q"]))}
    b = 1.0 - np.asarray(s_comp, float)
    d = np.linalg.norm(c1["coords"][:, None, :] - c2["coords"][None, :, :], axis=2)
    bi = b[c1["res"]][:, None]; bj = b[c2["res"]][None, :]
    eps = EPS_OUT * (EPS_IN / EPS_OUT) ** (0.5 * (bi + bj) * np.exp(-d / lambda_D))
    qq = c1["q"][:, None] * c2["q"][None, :]
    base = COULOMB_KCAL * qq / np.sqrt(d ** 2 + REFF2) * np.exp(-d / lambda_D)
    u_focus = float(np.sum(base / eps))
    u_fixed = float(np.sum(base / 20.0))
    # literal interface dipole cosine (no antiparallel sign flip)
    cen1 = np.average(c1["coords"], axis=0, weights=np.abs(c1["q"]) + 1e-12)
    cen2 = np.average(c2["coords"], axis=0, weights=np.abs(c2["q"]) + 1e-12)
    d1 = (c1["q"][:, None] * (c1["coords"] - cen1)).sum(axis=0)
    d2 = (c2["q"][:, None] * (c2["coords"] - cen2)).sum(axis=0)
    n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
    dip = float(d1 @ d2 / (n1 * n2)) if n1 > 0 and n2 > 0 else float("nan")
    q1, q2 = float(c1["q"].sum()), float(c2["q"].sum())
    return {"U_elec_focus": u_focus, "U_elec_fixed20": u_fixed,
            "dipole_align": dip, "global_charge_product": float(q1 * q2),
            "charge_net_1": q1, "charge_net_2": q2,
            "n_charge_atoms_1": int(len(c1["q"])), "n_charge_atoms_2": int(len(c2["q"]))}


def forward_rem(
    st: Dict,
    s_comp: np.ndarray,
    prior: Dict,
    g_binder: Sequence[str],
    g_target: Sequence[str],
    p_var: Optional[np.ndarray] = None,
    min_weight: float = 1e-4,
) -> Dict[str, float]:
    """ECHO 4.0 Forward-REM with all residues weighted continuously by s_cont.

    h_i = - sum_j p_var_ij f_cut(d_ij) exp(-(d_ij^2+4)/64) M_PHYS c_T,j
    E = sum_i s_B,i h_i . c_B,i ; mu = sum_i s_B,i h_i . mu_prot ;
    var = sum_i s_B,i^2 h_i^T Sigma_prot h_i ; z=(E-mu)/sqrt(var+1e-6).
    f_cut is the smooth C^1 3-15 A cosine taper.
    """
    prior = _as_prior(prior)
    mu_p, Sig_p = prior["mu_prot"], prior["Sigma_prot"]
    mu_p = np.asarray(mu_p, float); Sig_p = np.asarray(Sig_p, float)
    recs = st["recs"]
    sb = np.asarray(s_comp, float).copy()
    mB = chain_res_mask(st, g_binder); mT = chain_res_mask(st, g_target)
    b_idx = np.where(mB & (sb >= min_weight))[0]
    t_idx = np.where(mT & (sb >= min_weight))[0]
    if len(b_idx) == 0 or len(t_idx) == 0:
        return {"z_REM_to": float("nan"), "E_forward": float("nan"), "mu_T": float("nan"),
                "v_T": float("nan"), "n_binder": int(len(b_idx)), "n_target": int(len(t_idx))}
    rb = _anchor_positions(st)[b_idx]
    rt = _anchor_positions(st)[t_idx]
    cb = _channels(st)[b_idx]; ct = _channels(st)[t_idx]
    wb = sb[b_idx]; wt = sb[t_idx]
    d = np.linalg.norm(rb[:, None, :] - rt[None, :, :], axis=2)
    fcut = np.where(d <= 3.0, 1.0, np.where(d >= 15.0, 0.0,
                    0.5 * (1.0 + np.cos(np.pi * (d - 3.0) / 12.0))))
    gauss = np.exp(-(d ** 2 + REFF2) / 64.0)
    pv = np.ones_like(d) if p_var is None else np.asarray(p_var, float)
    assert pv.shape == d.shape
    W = pv * fcut * gauss * wt[None, :]
    mcT = ct @ M_PHYS.T
    h = -(W @ mcT)  # nB x 6
    e = np.einsum("ij,ij->i", h, cb)
    E = float(np.sum(wb * e))
    mu = float(np.sum(wb * (h @ mu_p)))
    v = float(np.sum((wb ** 2) * np.einsum("ij,jk,ik->i", h, Sig_p, h)))
    z = (E - mu) / math.sqrt(max(v, 0.0) + 1e-6)
    return {"z_REM_to": float(z), "E_forward": E, "mu_T": mu, "v_T": v,
            "n_binder": int(len(b_idx)), "n_target": int(len(t_idx))}


def smooth_dewetting(
    st: Dict,
    atom_e_comp: np.ndarray,
    atom_e_mono_list: Sequence[np.ndarray],
    g1: Sequence[str],
    g2: Sequence[str],
    interface_cut: float = 5.0,
    hbond_cut: float = 3.5,
    wrap_cut: float = 6.0,
    delta_cut: float = 0.15,
) -> Dict[str, float]:
    """Smooth polar dewetting using atom burial change Delta e_a.

    Interface polar N/O atoms: within 5.0 A of opposite partner and
    Delta e = e_mono - e_comp > 0.15.  Satisfied if an opposite N/O atom is
    within 3.5 A; its positive weight is Delta e * local carbon wrapping
    fraction (nC/(nC+nN+nO) within 6 A); unsatisfied contributes -Delta e.
    z_dewet = (pos - neg)/sqrt(pos + neg + 1).
    """
    coords = st["coords"]; els = np.asarray(st["elements"], object)
    ar = st["atom_res"]
    a1 = np.where(chain_atom_mask(st, g1))[0]
    a2 = np.where(chain_atom_mask(st, g2))[0]
    if len(a1) == 0 or len(a2) == 0:
        return {"z_dewet": 0.0, "pos": 0.0, "neg": 0.0, "n_interface_polar": 0, "n_satisfied": 0, "n_unsatisfied": 0}
    # map atom -> group index for monomer exposure arrays
    atom_to_group = np.full(len(ar), -1, int)
    for gi, gg in enumerate([g1, g2]):
        atom_to_group[chain_atom_mask(st, gg)] = gi
    e_mono = np.full(len(coords), np.nan)
    for gi, em in enumerate(atom_e_mono_list):
        m = atom_to_group == gi
        e_mono[m] = em[m]
    delta = e_mono - atom_e_comp  # >0 means buried on binding
    is_polar = np.isin(els, ["N", "O"])
    tree2 = cKDTree(coords[a2]); tree1 = cKDTree(coords[a1])
    all_tree = cKDTree(coords)
    pos = 0.0; neg = 0.0; nsat = 0; nunsat = 0; npolar = 0
    # consider both directions
    for own, opp, own_tree, opp_tree in [(a1, a2, tree1, tree2), (a2, a1, tree2, tree1)]:
        own_p = own[is_polar[own] & np.isfinite(delta[own]) & (delta[own] > delta_cut)]
        if len(own_p) == 0:
            continue
        near_any = opp_tree.query_ball_point(coords[own_p], r=interface_cut)
        for j, nb_any in zip(own_p, near_any):
            if not len(nb_any):
                continue
            npolar += 1
            if np.any(is_polar[opp[nb_any]]):
                # distance from j to closest opposite polar atom
                opp_pol = opp[is_polar[opp]]
                dd = np.linalg.norm(coords[opp_pol] - coords[j], axis=1)
                if float(dd.min()) <= hbond_cut:
                    nsat += 1
                    nb6 = all_tree.query_ball_point(coords[j], r=wrap_cut)
                    ee = els[np.asarray(nb6, int)]
                    nC = float(np.sum(ee == "C")); nNO = float(np.sum(np.isin(ee, ["N", "O"])))
                    wrap = nC / max(nC + nNO, 1.0)
                    pos += float(delta[j]) * wrap
                else:
                    nunsat += 1; neg += float(delta[j])
            else:
                nunsat += 1; neg += float(delta[j])
    z = (pos - neg) / math.sqrt(pos + neg + 1.0)
    return {"z_dewet": float(z), "pos": float(pos), "neg": float(neg),
            "n_interface_polar": int(npolar), "n_satisfied": int(nsat), "n_unsatisfied": int(nunsat)}


# ---------------------------------------------------------------------------
# Deterministic CPU sidechain mutator
# ---------------------------------------------------------------------------

# Sidechain atom names in a deterministic construction order.  Backbone
# N,CA,C,O are always preserved; CB is placed first for every non-Gly residue.
_SC_ATOMS = {
    "G": [],
    "A": [("CB", "C")],
    "S": [("CB", "C"), ("OG", "O")],
    "C": [("CB", "C"), ("SG", "S")],
    "T": [("CB", "C"), ("OG1", "O"), ("CG2", "C")],
    "V": [("CB", "C"), ("CG1", "C"), ("CG2", "C")],
    "L": [("CB", "C"), ("CG", "C"), ("CD1", "C"), ("CD2", "C")],
    "I": [("CB", "C"), ("CG1", "C"), ("CG2", "C"), ("CD1", "C")],
    "P": [("CB", "C"), ("CG", "C"), ("CD", "C")],
    "D": [("CB", "C"), ("CG", "C"), ("OD1", "O"), ("OD2", "O")],
    "N": [("CB", "C"), ("CG", "C"), ("OD1", "O"), ("ND2", "N")],
    "E": [("CB", "C"), ("CG", "C"), ("CD", "C"), ("OE1", "O"), ("OE2", "O")],
    "Q": [("CB", "C"), ("CG", "C"), ("CD", "C"), ("OE1", "O"), ("NE2", "N")],
    "M": [("CB", "C"), ("CG", "C"), ("SD", "S"), ("CE", "C")],
    "K": [("CB", "C"), ("CG", "C"), ("CD", "C"), ("CE", "C"), ("NZ", "N")],
    "R": [("CB", "C"), ("CG", "C"), ("CD", "C"), ("NE", "N"), ("CZ", "C"), ("NH1", "N"), ("NH2", "N")],
    "H": [("CB", "C"), ("CG", "C"), ("ND1", "N"), ("CD2", "C"), ("CE1", "C"), ("NE2", "N")],
    "F": [("CB", "C"), ("CG", "C"), ("CD1", "C"), ("CD2", "C"), ("CE1", "C"), ("CE2", "C"), ("CZ", "C")],
    "Y": [("CB", "C"), ("CG", "C"), ("CD1", "C"), ("CD2", "C"), ("CE1", "C"), ("CE2", "C"), ("CZ", "C"), ("OH", "O")],
    "W": [("CB", "C"), ("CG", "C"), ("CD1", "C"), ("CD2", "C"), ("NE1", "N"), ("CE2", "C"),
          ("CE3", "C"), ("CZ2", "C"), ("CZ3", "C"), ("CH2", "C")],
}
_CHARGE_NAME = {"K": "NZ", "R": "CZ", "D": "CG", "E": "CD", "H": "NE2"}


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0])
    return v / n


def _perp_basis(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.8 else np.array([0.0, 1.0, 0.0])
    v = _unit(np.cross(u, ref)); w = _unit(np.cross(u, v))
    return v, w


def _build_sidechain_coords(aa: str, ca: np.ndarray, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> Tuple[List[str], List[str], np.ndarray]:
    """Coarse deterministic heavy-atom sidechain along CA->CB direction.

    The geometry places residue-specific atom names/elements at standard side-
    chain reach (1.5-8.0 A from CA), with ring-like perpendicular offsets for
    aromatic/charged termini.  It is intentionally a bead-level placement, not
    a full rotamer library; all chemistry enters via residue identity and the
    exact terminal charge atoms.  Caller applies steric pushing.
    """
    atoms = _SC_ATOMS.get(aa, [("CB", "C")])
    if not atoms:
        return [], [], np.zeros((0, 3))
    names = [a[0] for a in atoms]; els = [a[1] for a in atoms]
    n = len(atoms)
    out = np.zeros((n, 3), float)
    for j, (nm, el) in enumerate(atoms):
        if nm == "CB":
            r = 1.53; off = 0.0
        else:
            # standard reach increases with atom index; terminal charged atoms
            # use chemically sensible reach
            frac = (j - 0.0) / max(n - 1, 1)
            r = 1.53 + frac * {"K": 4.8, "R": 5.3, "D": 2.4, "E": 3.0, "H": 2.5, "W": 6.0, "Y": 5.4, "F": 4.6}.get(aa, 3.2)
            if nm in ("NZ", "CZ", "CG", "CD") and aa in ("K", "R", "D", "E"):
                r = {"NZ": 6.0, "CZ": 6.0, "CG": 3.7, "CD": 3.9}.get(nm, r)
            off = 0.55 + 0.28 * (j % 3)
            if aa in ("F", "Y", "W", "H") and j >= 2:
                r = 1.53 + 2.1 + 0.62 * j  # ring spread
        ang = 2.0 * math.pi * (j % 4) / 4.0 + 0.63 * j
        out[j] = ca + u * r + (v * math.cos(ang) + w * math.sin(ang)) * off
    return names, els, out


def _atom_clash_min(xyz: np.ndarray, others: np.ndarray, exclude_res_atoms: Optional[np.ndarray] = None) -> float:
    if len(others) == 0:
        return float("inf")
    d = np.linalg.norm(others - xyz[None, :], axis=1)
    return float(d.min())


def mutate_structure(st: Dict, mutations: Sequence[Dict]) -> Tuple[Dict, List[Dict]]:
    """Return a mutated copy of an ECHO-loaded structure and audit records.

    mutations: dicts with chain,resseq,icode,wt,mut (icode may be '' or '-').
    Backbone N,CA,C,O are preserved; the mutant sidechain is built along the
    CA->CB direction (or the local CA backbone bisector for Gly->X), then each
    new sidechain heavy atom is sterically pushed away from any non-self heavy
    atom closer than 2.2 A until no clash <1.8 A remains (deterministic).
    """
    # shallow copy of st and deep-enough copy of recs/atom lists
    import copy
    out = dict(st)
    out["recs"] = [dict(r) for r in st["recs"]]
    out["recs"] = [{"chain": r["chain"], "resseq": int(r["resseq"]),
                    "icode": str(r.get("icode", "")), "resname": r["resname"],
                    "aa1": r["aa1"], "ca": np.asarray(r["ca"], float).copy(),
                    "sc": np.asarray(r["sc"], float).copy(),
                    "atom_names": list(r["atom_names"]),
                    "atom_coords": np.asarray(r["atom_coords"], float).copy(),
                    "atom_elements": list(r["atom_elements"])} for r in st["recs"]]
    audit = []
    for mut in mutations:
        ch = str(mut["chain"]); rs = int(mut["resseq"]); ic = str(mut.get("icode", "") or "")
        if ic == "-":
            ic = ""
        wt = str(mut["wt"]).upper(); mt = str(mut["mut"]).upper()
        cand = [i for i, r in enumerate(out["recs"]) if r["chain"] == ch and int(r["resseq"]) == rs
                and (str(r.get("icode", "")) == ic or (ic == "" and str(r.get("icode", "")) in ("", "-")))]
        if len(cand) == 0:
            raise KeyError(f"mutation residue not found: {ch}:{wt}{rs}{ic}")
        # prefer residue with matching WT identity
        rid = next((i for i in cand if out["recs"][i]["aa1"] == wt), cand[0])
        r = out["recs"][rid]
        if r["aa1"] != wt:
            raise ValueError(f"WT mismatch at {ch}:{rs}{ic}: expected {wt}, found {r['aa1']}")
        coords = np.asarray(r["atom_coords"], float)
        names = list(r["atom_names"])
        els = list(r["atom_elements"])
        bbone = {nm: coords[j] for j, nm in enumerate(names) if nm in ("N", "CA", "C", "O", "OXT")}
        if "CA" not in bbone:
            raise ValueError(f"no CA at {ch}:{rs}{ic}")
        ca = bbone["CA"].copy()
        if "CB" in names and mt != "G":
            u = _unit(coords[names.index("CB")] - ca)
        else:
            # Gly or missing CB: outward bisector of CA->N and CA->C
            a = _unit(ca - bbone.get("N", ca + np.array([1.0, 0, 0])))
            b = _unit(ca - bbone.get("C", ca + np.array([0, 1.0, 0])))
            u = _unit(a + b) if np.linalg.norm(a + b) > 0.2 else _unit(np.array([1.0, 0.0, 0.0]))
        v, w = _perp_basis(u)
        # all other heavy atoms in current structure (excluding this residue)
        other = []
        for j, rr in enumerate(out["recs"]):
            if j == rid:
                # include own backbone as possible clash partners for new sidechain? no: only backbone below retained separately
                continue
            other.append(rr["atom_coords"])
        # include hetero blockers
        het = st.get("_hetero_coords", None)
        if het is None:
            ar_old = st["atom_res"]; ac_old = st["atom_chain"]
            hm = ar_old < 0
            het = np.asarray(st["coords"])[hm] if hm.any() else np.zeros((0, 3))
            out["_hetero_coords"] = het
            out["_hetero_elements"] = [st["elements"][j] for j in np.where(hm)[0]]
            out["_hetero_names"] = [st["atom_names"][j] for j in np.where(hm)[0]]
            out["_hetero_chains"] = [st["atom_chain"][j] for j in np.where(hm)[0]]
        if len(het):
            other.append(het)
        other_arr = np.vstack(other) if other else np.zeros((0, 3))
        if mt == "G":
            new_names = list(bbone.keys()); new_coords = np.vstack([bbone[k] for k in new_names]); new_els = []
            for k in new_names:
                idx = names.index(k) if k in names else 0
                new_els.append(els[idx] if k in names else ({"N": "N", "C": "C", "O": "O", "S": "S"}.get(k[0], "C")))
        else:
            snames, sels, scoords = _build_sidechain_coords(mt, ca, u, v, w)
            # steric push: new atoms are pushed away from nearest other atom until >= 2.2 A; final check >=1.8
            for jj in range(len(scoords)):
                p = scoords[jj]
                for _ in range(16):
                    d_other = np.linalg.norm(other_arr - p[None, :], axis=1) if len(other_arr) else np.array([])
                    if len(d_other) == 0 or d_other.min() >= 2.2:
                        break
                    k = int(np.argmin(d_other)); vec = p - other_arr[k]
                    nv = float(np.linalg.norm(vec))
                    if nv < 1e-6:
                        vec = u; nv = 1.0
                    p = p + (vec / nv) * (2.2 - float(d_other.min()) + 0.08)
                scoords[jj] = p
            new_names = list(bbone.keys()) + snames
            new_coords = np.vstack([bbone[k] for k in bbone] + [scoords[j] for j in range(len(snames))])
            new_els = []
            for k in bbone.keys():
                j = names.index(k) if k in names else 0
                new_els.append(els[j] if k in names else {"N": "N", "C": "C", "O": "O", "S": "S"}.get(k[0], "C"))
            new_els += sels
        # clash audit: introduced sidechain atoms vs all other residues
        sc_idx = [j for j, nm in enumerate(new_names) if nm not in ("N", "CA", "C", "O", "OXT")]
        mind = float("inf")
        if sc_idx and len(other_arr):
            scxyz = np.asarray(new_coords)[sc_idx]
            dmat = np.linalg.norm(scxyz[:, None, :] - other_arr[None, :, :], axis=2)
            mind = float(dmat.min())
        r["atom_names"] = new_names; r["atom_coords"] = new_coords; r["atom_elements"] = new_els
        r["aa1"] = mt; r["resname"] = AA1_TO_3.get(mt, r.get("resname", "UNK"))
        r["ca"] = ca.copy()
        sc_coords = np.asarray(new_coords)[sc_idx] if sc_idx else ca[None, :]
        r["sc"] = sc_coords.mean(axis=0) if len(sc_coords) else ca.copy()
        audit.append({"chain": ch, "resseq": rs, "icode": ic, "wt": wt, "mut": mt,
                      "residue_index": int(rid), "min_heavy_distance_to_other_residue_A": mind,
                      "n_sidechain_atoms": int(len(sc_idx))})
    refresh_structure(out)
    return out, audit


def refresh_structure(st: Dict) -> Dict:
    """Rebuild global atom arrays from recs + hetero blockers after mutation."""
    recs = st["recs"]
    coords = []; elements = []; atom_res = []; atom_names = []; atom_chain = []
    for i, r in enumerate(recs):
        for nm, el, xyz in zip(r["atom_names"], r["atom_elements"], r["atom_coords"]):
            coords.append(xyz); elements.append(el); atom_res.append(i); atom_names.append(nm); atom_chain.append(r["chain"])
    het = st.get("_hetero_coords", None)
    if het is None:
        ar = st["atom_res"]; ac = st["atom_chain"]
        m = np.asarray(ar) < 0
        het = np.asarray(st["coords"])[m] if m.any() else np.zeros((0, 3))
        st["_hetero_coords"] = het
        st["_hetero_elements"] = [st["elements"][j] for j in np.where(m)[0]] if m.any() else []
        st["_hetero_names"] = [st["atom_names"][j] for j in np.where(m)[0]] if m.any() else []
        st["_hetero_chains"] = [st["atom_chain"][j] for j in np.where(m)[0]] if m.any() else []
    he = st.get("_hetero_elements", [])
    hn = st.get("_hetero_names", [])
    hc = st.get("_hetero_chains", [])
    for j, xyz in enumerate(het):
        coords.append(np.asarray(xyz, float)); elements.append(str(he[j]) if j < len(he) else "C")
        atom_res.append(-1); atom_names.append(str(hn[j]) if j < len(hn) else "X")
        atom_chain.append(str(hc[j]) if j < len(hc) else "")
    st["coords"] = np.asarray(coords, float)
    st["elements"] = list(elements)
    st["radii"] = np.asarray([_old.VDW_RADII.get(e, _old.OTHER_VDW) for e in elements], float)
    st["atom_res"] = np.asarray(atom_res, int)
    st["atom_names"] = list(atom_names)
    st["atom_chain"] = np.asarray(atom_chain, dtype=object)
    return st


def perturb_structure(st: Dict, rng: np.random.Generator, sigma: float = 0.5) -> Dict:
    """Deep-ish copy with independent N(0,sigma) noise on EVERY heavy atom.

    Backbone, sidechain, anchors and hetero blocker coordinates are all
    perturbed; residue identities are unchanged.  s_cont and every ECHO field
    must be recomputed afterwards from scratch.
    """
    out = dict(st)
    out["recs"] = []
    for r in st["recs"]:
        rr = {"chain": r["chain"], "resseq": int(r["resseq"]), "icode": str(r.get("icode", "")),
              "resname": r["resname"], "aa1": r["aa1"],
              "ca": np.asarray(r["ca"], float).copy(), "sc": np.asarray(r["sc"], float).copy(),
              "atom_names": list(r["atom_names"]),
              "atom_coords": np.asarray(r["atom_coords"], float).copy(),
              "atom_elements": list(r["atom_elements"])}
        xyz = rr["atom_coords"] + rng.normal(0.0, sigma, rr["atom_coords"].shape)
        rr["atom_coords"] = xyz
        if "CA" in rr["atom_names"]:
            rr["ca"] = xyz[rr["atom_names"].index("CA")].copy()
        sc_idx = [j for j, nm in enumerate(rr["atom_names"]) if nm not in ("N", "CA", "C", "O", "OXT")]
        if rr["aa1"] == "G" or not sc_idx:
            rr["sc"] = rr["ca"].copy()
        else:
            rr["sc"] = xyz[sc_idx].mean(axis=0)
        out["recs"].append(rr)
    # hetero blockers
    if "_hetero_coords" not in out:
        ar = np.asarray(st["atom_res"]); m = ar < 0
        out["_hetero_coords"] = np.asarray(st["coords"])[m].copy() if m.any() else np.zeros((0, 3))
        out["_hetero_elements"] = [st["elements"][j] for j in np.where(m)[0]]
        out["_hetero_names"] = [st["atom_names"][j] for j in np.where(m)[0]]
        out["_hetero_chains"] = [st["atom_chain"][j] for j in np.where(m)[0]]
    het = np.asarray(out["_hetero_coords"], float)
    if len(het):
        out["_hetero_coords"] = het + rng.normal(0.0, sigma, het.shape)
    refresh_structure(out)
    return out


def parse_skempi_mutations(row) -> List[Dict]:
    """Parse the semicolon/comma fields of the frozen SKEMPI 1037 table."""
    def split(v):
        s = "" if (v is None or (isinstance(v, float) and not np.isfinite(v))) else str(v)
        return [x.strip() for x in s.replace(";", "|").split("|")]
    chains = split(row["mut_chain"])
    res = split(row["mut_resseq_cleaned"])
    ics = split(row.get("mut_icode", "")) if "mut_icode" in row else []
    wts = split(row["wt_aa"]); mts = split(row["mut_aa"])
    n = int(row.get("n_mutations", len(wts)))
    out = []
    for j in range(n):
        ic = ics[j] if j < len(ics) else ""
        if ic in ("-", "nan", "None"):
            ic = ""
        out.append({"chain": chains[j] if j < len(chains) else chains[0],
                    "resseq": int(float(res[j])),
                    "icode": ic, "wt": wts[j], "mut": mts[j]})
    return out


# ---------------------------------------------------------------------------
# Generic full profile for a monomer (or complex treated as one object)
# ---------------------------------------------------------------------------


def standardize_from_natural(fields: Dict, natural_ref: Dict) -> Dict:
    return add_standardized_risk(fields, natural_ref)


def simple_bath_only_metrics(fields: Dict) -> Dict:
    return {k: fields[k] for k in ["Psi_anion_hot", "Psi_prot_hot", "Psi_self_hot",
                                   "stick_anion", "stick_prot", "stick_self",
                                   "sigma_prot_hot", "R_anion", "R_prot", "R_self",
                                   "R_ECHO_bath", "R_hyd_self"] if k in fields}
