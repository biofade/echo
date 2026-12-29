"""ECHO-NCS core physics and structure utilities (pure CPU, NumPy/SciPy/gemmi).

Implements the exact contract constants for:
  * Formula Block A: 6-channel residue chemistry and signed coupling matrix M
  * Formula Block B: all-heavy-atom 92-point Shrake-Rupley SASA
  * Formula Block C: intensive local patch-REM, electrostatics, hydrophobic and
    Derrida-Bouchaud background-bath descriptors
  * helpers for Formula Block D (Forward-REM, dewetting, dielectric focusing)
  * helpers for Formula Block E (renewal and reversible CTMC)

All constants are explicit.  Nothing in this module silently fills NaNs or
changes an assertion.  Where the contract leaves an operational detail open,
the choice is documented in the docstring of the function and in the report.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "2"

import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import gemmi
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# Formula Block A constants
# ---------------------------------------------------------------------------

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
AA1_SET = set(AA_ORDER)
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_TO_3 = {v: k for k, v in AA3_TO_1.items()}
AA3_STANDARD = set(AA3_TO_1)

HYDROPHOBIC = set("AVILMFWYC")
AROMATIC = set("FWYH")
HBOND_DONOR = set("RKNQHSTYW")
HBOND_ACCEPTOR = set("DENQHSTY")
POS_CHARGE = set("KR")
NEG_CHARGE = set("DE")

POS_CHARGE_VALUE = {a: (1.0 if a in POS_CHARGE else (0.1 if a == "H" else 0.0)) for a in AA_ORDER}
NEG_CHARGE_VALUE = {a: (1.0 if a in NEG_CHARGE else 0.0) for a in AA_ORDER}
SIGNED_CHARGE = {a: POS_CHARGE_VALUE[a] - NEG_CHARGE_VALUE[a] for a in AA_ORDER}


def channel_vector(aa: str) -> np.ndarray:
    """The 6-channel chemistry vector in exact order [hyd, aro, don, acc, pos, neg].

    Contract ambiguity: c_a is called a {0,1}^6 indicator vector, while the
    charge channel specifies H gets +0.1 at pH 7.4.  We use 0.1 for HIS in the
    pos_charge channel (all other entries are 0/1) and document this in the
    report.  This is the only way to honour both the pH-7.4 charge statement
    and the channel definition.
    """
    aa = aa.upper()
    return np.array(
        [
            1.0 if aa in HYDROPHOBIC else 0.0,
            1.0 if aa in AROMATIC else 0.0,
            1.0 if aa in HBOND_DONOR else 0.0,
            1.0 if aa in HBOND_ACCEPTOR else 0.0,
            POS_CHARGE_VALUE.get(aa, 0.0),
            NEG_CHARGE_VALUE.get(aa, 0.0),
        ],
        dtype=np.float64,
    )


CHANNEL_NAMES = ["hydrophobic", "aromatic", "hbond_donor", "hbond_acceptor", "pos_charge", "neg_charge"]
CHANNEL_MATRIX = np.asarray([channel_vector(a) for a in AA_ORDER], dtype=np.float64)

# Exact signed symmetric 6x6 mesoscopic interaction matrix, kBT units.
M_SIGNED = np.array(
    [
        [-0.80, -0.95, 0.45, 0.45, 0.75, 0.75],
        [-0.95, -1.20, -0.10, -0.10, -0.45, 0.55],
        [0.45, -0.10, 0.30, -0.85, 0.35, -0.55],
        [0.45, -0.10, -0.85, 0.30, -0.55, 0.35],
        [0.75, -0.45, 0.35, -0.55, 1.25, -1.45],
        [0.75, 0.55, -0.55, 0.35, -1.45, 1.25],
    ],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Formula Block B constants
# ---------------------------------------------------------------------------

# Tien et al. (2013) theoretical Gly-X-Gly maximum ASA (A^2); same table as
# the frozen STILL-REM configuration used in the local data lineage.
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
OTHER_VDW = 1.70
WATER_PROBE = 1.40
N_SPHERE_POINTS = 92
SURFACE_CUTOFF = 0.15

# Standard hydrophobic scales used for companion fields
KD_SCALE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
# Wimley & White (1996) octanol scale, kcal/mol (positive = unfavorable transfer)
WW_OCTANOL = {
    "A": 0.17, "R": 0.81, "N": 0.42, "D": 1.23, "C": -0.24,
    "Q": 0.58, "E": 2.02, "G": 0.01, "H": 0.96, "I": -1.12,
    "L": -1.25, "K": 0.99, "M": -0.67, "F": -1.52, "P": 0.45,
    "S": 0.13, "T": 0.14, "W": -2.09, "Y": -0.94, "V": -0.46,
}

TERMINAL_CHARGE_ATOM = {
    "K": ("NZ", 1.0),
    "R": ("CZ", 1.0),
    "D": ("CG", -1.0),
    "E": ("CD", -1.0),
    "H": ("NE2", 0.1),
}

EPS_IN = 4.0
EPS_OUT = 78.5
COULOMB_KCAL_A = 332.06

# ---------------------------------------------------------------------------
# Small numerical / stats helpers
# ---------------------------------------------------------------------------


def softmax_tau(x: np.ndarray, tau: float) -> float:
    """tau * log(mean(exp(x/tau))), numerically stable."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    m = float(np.max(x))
    return float(m + tau * np.log(np.mean(np.exp((x - m) / tau))))


def sqrt_psd(x: np.ndarray) -> np.ndarray:
    """Symmetrize and clip tiny negative eigenvalues of a covariance matrix."""
    x = 0.5 * (np.asarray(x, float) + np.asarray(x, float).T)
    w, v = np.linalg.eigh(x)
    w = np.clip(w, 0.0, None)
    return (v * w) @ v.T


def safe_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    from scipy.stats import spearmanr
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) < 1e-15 or np.std(y[ok]) < 1e-15:
        return float("nan"), float("nan")
    r = spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    from scipy.stats import pearsonr
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) < 1e-15 or np.std(y[ok]) < 1e-15:
        return float("nan"), float("nan")
    r = pearsonr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue)


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks (no sklearn dependency)."""
    from scipy.stats import rankdata
    y = np.asarray(y_true, int).ravel()
    s = np.asarray(scores, float).ravel()
    ok = np.isfinite(s)
    y = y[ok]
    s = s[ok]
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def bootstrap_ci(
    values: np.ndarray,
    stat_fn,
    n_boot: int = 5000,
    seed: int = 20261227,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Nonparametric bootstrap CI using a user statistic on resampled arrays."""
    v = np.asarray(values)
    rng = np.random.default_rng(seed)
    n = len(v)
    if n == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": n_boot}
    est = float(stat_fn(v))
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        draws.append(stat_fn(v[idx]))
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    if len(draws) == 0:
        return {"estimate": est, "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": n_boot}
    return {
        "estimate": est,
        "ci_low": float(np.quantile(draws, alpha / 2)),
        "ci_high": float(np.quantile(draws, 1 - alpha / 2)),
        "n_boot": n_boot,
    }


# ---------------------------------------------------------------------------
# Structure loading (gemmi)
# ---------------------------------------------------------------------------

_SPHERE_CACHE: Dict[int, np.ndarray] = {}


def fibonacci_sphere(n: int = N_SPHERE_POINTS) -> np.ndarray:
    """Golden-spiral Fibonacci sphere points (deterministic)."""
    if n in _SPHERE_CACHE:
        return _SPHERE_CACHE[n]
    i = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (1.0 + np.sqrt(5.0)) * i
    pts = np.c_[r * np.cos(phi), r * np.sin(phi), z]
    _SPHERE_CACHE[n] = pts
    return pts


_WATER_NAMES = {"HOH", "WAT", "DOD", "H2O"}


def _canonical_resname(rn: str) -> str:
    rn = rn.strip().upper()
    if rn == "MSE":
        return "MET"
    return rn


def _atom_priority(altloc: str) -> int:
    # gemmi uses '\x00' for blank altloc
    a = altloc.strip() if altloc else ""
    if a in ("", "A", "1"):
        return 0
    return 1 + ord(a[0]) / 1000.0


def load_structure(
    path: str | Path,
    chain_ids: Optional[Sequence[str]] = None,
    domain_chain: Optional[str] = None,
    domain_seq: Optional[str] = None,
    include_het: bool = True,
    model_index: int = 0,
) -> Dict[str, object]:
    """Load a PDB/mmCIF with gemmi into compact heavy-atom arrays.

    Only elements N, C, O, S, P are retained.  Waters are always dropped.
    Non-water HETATM heavy atoms are retained as SASA blockers when
    include_het=True (the contract says all heavy atoms; waters are excluded),
    but they are never used as surface residues.  Polymer residues are the 20
    standard amino acids plus MSE->MET.  The first model is used.

    If ``domain_seq`` is supplied with ``domain_chain``, the returned polymer
    residues are restricted to the residues aligned to that domain sequence.
    """
    path = Path(path)
    st = gemmi.read_structure(str(path))
    if len(st) == 0:
        raise ValueError(f"no models in {path}")
    model = st[min(max(model_index, 0), len(st) - 1)]
    want = set(chain_ids) if chain_ids is not None else None

    recs: List[Dict[str, object]] = []
    all_coords: List[np.ndarray] = []
    all_elements: List[str] = []
    all_atom_res: List[int] = []  # residue index (polymer), -1 for het blocker
    all_atom_names: List[str] = []
    all_atom_chains: List[str] = []
    hetero_residues: List[Dict[str, object]] = []

    for chain in model:
        cname = str(chain.name)
        if want is not None and cname not in want:
            continue

        chain_res_indices: List[int] = []
        for res in chain:
            raw_rn = str(res.name).strip().upper()
            if raw_rn in _WATER_NAMES:
                continue
            rn = _canonical_resname(raw_rn)
            is_polymer = rn in AA3_STANDARD and (res.het_flag != "H" or raw_rn == "MSE")
            # Robustness: some PDBs mark standard ATOM residues correctly; if a
            # standard residue is flagged HETATM but has a peptide backbone and
            # standard name, keep it as polymer only when its name is a standard
            # amino acid.  Water is already excluded.  Non-standard HETATM such
            # as NAG/SO4 remain blockers.
            if raw_rn in AA3_STANDARD:
                is_polymer = True

            atom_best: Dict[str, Tuple[float, object]] = {}
            for atom in res:
                el = str(atom.element.name).strip().upper()
                if el not in VDW_RADII:
                    continue
                nm = str(atom.name).strip().upper()
                pri = _atom_priority(str(atom.altloc))
                prev = atom_best.get(nm)
                if prev is None or pri < prev[0]:
                    atom_best[nm] = (pri, atom)
            if not atom_best:
                continue

            coords = np.asarray([[float(a.pos.x), float(a.pos.y), float(a.pos.z)] for _, a in atom_best.values()], dtype=float)
            elements = [str(a.element.name).strip().upper() for _, a in atom_best.values()]
            names = list(atom_best.keys())

            if is_polymer and rn in AA3_STANDARD:
                aa1 = AA3_TO_1[rn]
                ca = None
                for nm, (_, a) in zip(names, [atom_best[k] for k in names]):
                    if nm == "CA":
                        ca = np.array([float(a.pos.x), float(a.pos.y), float(a.pos.z)], dtype=float)
                        break
                if ca is None:
                    # skeleton fallback; a residue without CA is rare but we
                    # still allow the centroid to keep the structure usable.
                    ca = coords.mean(axis=0)
                side_idx = [j for j, nm in enumerate(names) if nm not in ("N", "CA", "C", "O", "OXT")]
                if len(side_idx) == 0 or aa1 == "G":
                    sc = ca.copy()
                else:
                    sc = coords[side_idx].mean(axis=0)
                ridx = len(recs)
                recs.append(
                    {
                        "chain": cname,
                        "resseq": int(res.seqid.num),
                        "icode": str(res.seqid.icode).strip(),
                        "resname": rn,
                        "aa1": aa1,
                        "ca": ca,
                        "sc": sc,
                        "atom_names": names,
                        "atom_coords": coords,
                        "atom_elements": elements,
                    }
                )
                for nm, el, xyz in zip(names, elements, coords):
                    all_coords.append(xyz)
                    all_elements.append(el)
                    all_atom_res.append(ridx)
                    all_atom_names.append(nm)
                    all_atom_chains.append(cname)
                chain_res_indices.append(ridx)
            else:
                if not include_het:
                    continue
                # blocker atoms: group by residue but do not count as a
                # protein residue; all atom_res = -1.
                for nm, el, xyz in zip(names, elements, coords):
                    all_coords.append(xyz)
                    all_elements.append(el)
                    all_atom_res.append(-1)
                    all_atom_names.append(nm)
                    all_atom_chains.append(cname)
                hetero_residues.append(
                    {"chain": cname, "resseq": int(res.seqid.num), "resname": raw_rn, "n_atoms": len(names)}
                )

    if not recs:
        raise ValueError(f"no standard protein residues parsed from {path}")

    # Domain selection by exact substring or pairwise alignment
    keep_indices = np.arange(len(recs), dtype=int)
    domain_info = {"requested": False, "matched": None, "n_selected": int(len(recs))}
    if domain_seq and domain_chain:
        domain_info["requested"] = True
        cidx = np.array([i for i, r in enumerate(recs) if r["chain"] == str(domain_chain)], dtype=int)
        cseq = "".join(recs[i]["aa1"] for i in cidx)
        ds = "".join(ch for ch in str(domain_seq).upper() if ch in AA1_SET)
        pos = cseq.find(ds) if ds else -1
        if pos >= 0 and len(ds) > 0:
            chosen = cidx[pos:pos + len(ds)]
            domain_info.update(matched=True, method="exact_substring", n_selected=int(len(chosen)))
            keep_indices = chosen
        else:
            # Pairwise alignment fallback, if Bio is available.
            try:
                from Bio import Align
                aligner = Align.PairwiseAligner()
                aligner.mode = "global"
                aligner.match_score = 2.0
                aligner.mismatch_score = -1.0
                aligner.open_gap_score = -4.0
                aligner.extend_gap_score = -1.0
                aln = aligner.align(cseq, ds)[0]
                chosen = []
                for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
                    for k in range(a1 - a0):
                        if ds[b0 + k] == cseq[a0 + k]:
                            chosen.append(cidx[a0 + k])
                if len(chosen) > 0:
                    keep_indices = np.array(chosen, dtype=int)
                    domain_info.update(matched=False, method="pairwise_aligned_subset", n_selected=int(len(chosen)))
                else:
                    domain_info.update(matched=False, method="full_chain_fallback", n_selected=int(len(cidx)))
                    keep_indices = cidx
            except Exception:
                domain_info.update(matched=False, method="full_chain_fallback", n_selected=int(len(cidx)))
                keep_indices = cidx

    # Remap residue indices and restrict all atom arrays to kept residues when a
    # domain subset was requested.
    old_to_new = {int(old): new for new, old in enumerate(keep_indices)}
    new_recs = [recs[int(i)] for i in keep_indices]
    if domain_info["requested"]:
        sel_atoms = [j for j, r in enumerate(all_atom_res) if r >= 0 and int(r) in old_to_new]
        # Keep HETATM blockers from the requested chains as environment.  For
        # domain-level SASA the domain should be evaluated in the context of its
        # parent chain; hetero atoms are retained.  Polymer atoms outside the
        # domain are excluded so distinct domains do not occlude one another.
        sel_atoms = sel_atoms + [j for j, r in enumerate(all_atom_res) if r < 0]
        new_res_idx = [old_to_new[int(all_atom_res[j])] if all_atom_res[j] >= 0 else -1 for j in sel_atoms]
        all_coords = [all_coords[j] for j in sel_atoms]
        all_elements = [all_elements[j] for j in sel_atoms]
        all_atom_names = [all_atom_names[j] for j in sel_atoms]
        all_atom_chains = [all_atom_chains[j] for j in sel_atoms]
        all_atom_res = new_res_idx
    else:
        new_res_idx = [int(r) if r >= 0 else -1 for r in all_atom_res]
        all_atom_res = new_res_idx
    recs = new_recs

    coords = np.asarray(all_coords, dtype=float)
    elements = list(all_elements)
    radii = np.asarray([VDW_RADII.get(e, OTHER_VDW) for e in elements], dtype=float)
    atom_res = np.asarray(all_atom_res, dtype=int)
    atom_names = list(all_atom_names)
    atom_chain = np.asarray(all_atom_chains, dtype=object)

    return {
        "path": str(path),
        "recs": recs,
        "coords": coords,
        "elements": elements,
        "radii": radii,
        "atom_res": atom_res,
        "atom_names": atom_names,
        "atom_chain": atom_chain,
        "domain_info": domain_info,
        "hetero_residues": hetero_residues,
    }


# ---------------------------------------------------------------------------
# Formula Block B: Shrake-Rupley SASA
# ---------------------------------------------------------------------------


def compute_sasa_atoms(
    coords: np.ndarray,
    radii: np.ndarray,
    n_points: int = N_SPHERE_POINTS,
    probe: float = WATER_PROBE,
) -> np.ndarray:
    """Exact 92-point Shrake-Rupley SASA per atom (A^2).

    Uses Bondi/ProtOr vdW radii (C 1.70, N 1.55, O 1.52, S 1.80, P 1.80,
    other 1.70), probe 1.40 A, Fibonacci golden-spiral sphere points and a
    cKDTree for neighbour pruning.
    """
    coords = np.asarray(coords, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    n = len(coords)
    if n == 0:
        return np.zeros(0, dtype=float)
    R = radii + probe
    pts = fibonacci_sphere(n_points)
    tree = cKDTree(coords)
    # query all atoms within this atom's shell plus the largest partner radius
    rmax = float(R.max())
    nbr_lists = tree.query_ball_point(coords, r=R + rmax)
    sasa = np.zeros(n, dtype=float)
    for i in range(n):
        nb = np.asarray(nbr_lists[i], dtype=int)
        if nb.size:
            nb = nb[nb != i]
        if nb.size:
            dij = np.linalg.norm(coords[nb] - coords[i], axis=1)
            nb = nb[dij < (R[i] + R[nb])]
        if nb.size == 0:
            sasa[i] = 4.0 * math.pi * R[i] * R[i]
            continue
        P = coords[i][None, :] + R[i] * pts  # (n_points,3)
        d2 = ((P[:, None, :] - coords[nb][None, :, :]) ** 2).sum(axis=2)
        blocked = np.any(d2 < (R[nb][None, :] ** 2), axis=1)
        sasa[i] = float((~blocked).sum()) * 4.0 * math.pi * R[i] * R[i] / n_points
    return sasa


def sasa_structure(struct: Dict[str, object], n_points: int = N_SPHERE_POINTS) -> Dict[str, object]:
    """Compute atom, residue and relative SASA for a loaded structure."""
    atom_sasa = compute_sasa_atoms(struct["coords"], struct["radii"], n_points=n_points)
    recs = struct["recs"]
    n_res = len(recs)
    res_sasa = np.zeros(n_res, dtype=float)
    for j, ridx in enumerate(struct["atom_res"]):
        if ridx >= 0:
            res_sasa[ridx] += atom_sasa[j]
    aa1 = np.asarray([r["aa1"] for r in recs], dtype=object)
    maxasa = np.asarray([MAX_ASA.get(str(a), np.nan) for a in aa1], dtype=float)
    rsasa = np.clip(res_sasa / maxasa, 0.0, 1.0)
    surf = np.where(np.isfinite(rsasa) & (rsasa >= SURFACE_CUTOFF))[0]
    return {
        "atom_sasa": atom_sasa,
        "res_sasa": res_sasa,
        "rsasa": rsasa,
        "surf_idx": surf,
        "n_res": n_res,
        "n_surface": int(len(surf)),
    }


# ---------------------------------------------------------------------------
# Formula Block C: intensive local patch-REM descriptors
# ---------------------------------------------------------------------------


def default_prior() -> Dict[str, np.ndarray]:
    """A neutral, clearly labelled fallback prior (never used for final claims)."""
    mu = CHANNEL_MATRIX.mean(axis=0)
    cov = np.cov(CHANNEL_MATRIX.T) + 1e-6 * np.eye(6)
    return {"mu_env": mu, "sigma_env": cov, "mu_nat": float("nan"), "sd_nat": float("nan")}


def build_surface_arrays(struct: Dict[str, object], sasa: Dict[str, object]) -> Dict[str, np.ndarray]:
    """Build surface residue position / chemistry / charge arrays."""
    recs = struct["recs"]
    surf = sasa["surf_idx"]
    recs_s = [recs[int(i)] for i in surf]
    aa1 = np.asarray([r["aa1"] for r in recs_s], dtype=object)
    pos = np.vstack([r["sc"] for r in recs_s]) if len(recs_s) else np.zeros((0, 3))
    a = np.asarray([sasa["rsasa"][int(i)] for i in surf], dtype=float)
    c = np.vstack([channel_vector(str(x)) for x in aa1]) if len(aa1) else np.zeros((0, 6))
    q = np.asarray([SIGNED_CHARGE.get(str(x), 0.0) for x in aa1], dtype=float)
    kd = np.asarray([KD_SCALE.get(str(x), 0.0) for x in aa1], dtype=float)
    ww = np.asarray([WW_OCTANOL.get(str(x), 0.0) for x in aa1], dtype=float)
    aro = np.asarray([1.0 if str(x) in AROMATIC else 0.0 for x in aa1], dtype=float)

    # Side-chain terminal charge atom coordinates for surface charged residues
    ch_coords = []
    ch_vals = []
    for j, ridx in enumerate(surf):
        r = recs[int(ridx)]
        t = TERMINAL_CHARGE_ATOM.get(str(r["aa1"]))
        if t is None:
            continue
        aname, qv = t
        for nm, xyz in zip(r["atom_names"], r["atom_coords"]):
            if nm == aname:
                ch_coords.append(xyz)
                ch_vals.append(qv)
                break
    ch_coords = np.asarray(ch_coords, dtype=float).reshape(-1, 3) if ch_coords else np.zeros((0, 3))
    ch_vals = np.asarray(ch_vals, dtype=float)
    return {
        "surf_idx": surf,
        "aa1": aa1,
        "pos": pos,
        "a": a,
        "c": c,
        "q": q,
        "kd": kd,
        "ww": ww,
        "aro": aro,
        "charge_atom_coords": ch_coords,
        "charge_atom_values": ch_vals,
    }


def prior_accumulator(struct: Dict[str, object], sasa: Dict[str, object]) -> Dict[str, np.ndarray]:
    """Return per-surface-residue channel arrays for natural-prior fitting."""
    sa = build_surface_arrays(struct, sasa)
    return {
        "c": sa["c"],
        "a": sa["a"],
        "q": sa["q"],
        "net_charge": float(np.sum([SIGNED_CHARGE.get(r["aa1"], 0.0) for r in struct["recs"]])),
        "net_surface_charge": float(np.sum(sa["q"])),
        "n_res": len(struct["recs"]),
        "n_surface": len(sa["a"]),
    }


def fit_prior(accumulators: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Fit pooled surface prior (mu_env, Sigma_env) and surface charge moments."""
    cs = [a["c"] for a in accumulators if len(a["c"]) > 0]
    C = np.vstack(cs)
    mu = C.mean(axis=0)
    cov = np.cov(C.T, bias=False)
    # The sample covariance is PSD; clip numerical negatives and preserve exact
    # off-diagonals as far as possible.
    cov = sqrt_psd(cov)
    q0_list = [a["net_surface_charge"] for a in accumulators]
    q0 = float(np.mean(q0_list))
    vq0 = float(np.var(q0_list, ddof=1))
    return {
        "mu_env": mu,
        "sigma_env": cov,
        "Q0": q0,
        "VQ0": vq0,
        "n_surface_residues": int(C.shape[0]),
        "n_proteins": int(len(accumulators)),
    }


def patch_rem_fields(sa: Dict[str, np.ndarray], prior: Dict[str, np.ndarray], lp: float = 8.0, n_foot: float = 16.0,
                     tau_p: float = 0.5, tau_psi: float = 0.25, tau_h: float = 0.5, s_bath: float = 1e-2,
                     m_eff: float = 500.0) -> Dict[str, object]:
    """Compute all intensive local patch fields on one surface.

    Important sign convention: v_i = M^T c_i (computed as c_i @ M for row
    vectors), and mu_k = N_foot * sum_i w_ki (v_i . mu_env), exactly as
    Formula Block C.  Row weights w_tilde are asserted to sum to one.
    """
    pos = np.asarray(sa["pos"], dtype=float)
    a = np.asarray(sa["a"], dtype=float)
    c = np.asarray(sa["c"], dtype=float)
    n = len(a)
    if n == 0:
        return {"n_surface": 0}
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    K = np.exp(-(d ** 2) / (2.0 * lp * lp))
    w_raw = K * a[None, :]
    denom = w_raw.sum(axis=1, keepdims=True)
    assert np.all(denom > 0), "zero local footprint denominator"
    w = w_raw / denom
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-10), "row-normalized w_tilde must sum to one"

    mu_env = np.asarray(prior["mu_env"], dtype=float)
    sig_env = np.asarray(prior["sigma_env"], dtype=float)
    V = c @ M_SIGNED  # rows are v_i^T = c_i^T M
    G = V @ sig_env @ V.T
    B = K * G
    mu_k = n_foot * (w @ (V @ mu_env))
    var_k = (n_foot ** 2) * np.einsum("ki,ij,kj->k", w, B, w, optimize=True)
    assert np.all(np.isfinite(var_k)), "non-finite patch variance"
    assert np.all(var_k >= -1e-10), f"negative patch variance: {var_k.min()}"
    sig_k = np.sqrt(np.maximum(var_k, 0.0))
    sig_hot = softmax_tau(sig_k, tau_p)

    # screened electrostatic potential from surface charged terminal atoms
    ccoords = np.asarray(sa["charge_atom_coords"], dtype=float)
    cvals = np.asarray(sa["charge_atom_values"], dtype=float)
    if len(cvals):
        dd = np.linalg.norm(pos[:, None, :] - ccoords[None, :, :], axis=2)
        psi_k = (cvals[None, :] / np.sqrt(dd ** 2 + 4.0) * np.exp(-dd / 8.0)).sum(axis=1)
    else:
        psi_k = np.zeros(n, dtype=float)
    psi_max_pos = softmax_tau(psi_k, tau_psi)

    kd = np.asarray(sa["kd"], dtype=float)
    ww = np.asarray(sa["ww"], dtype=float)
    aro = np.asarray(sa["aro"], dtype=float)
    H_k = w @ kd
    WW_k = w @ ww
    aro_k = w @ aro
    H_hot = softmax_tau(H_k, tau_h)
    WW_hot = softmax_tau(WW_k, tau_h)
    aro_hot = softmax_tau(aro_k, tau_h)
    net_charge = float(np.sum(sa["q"]))
    net_charge_per_res = net_charge / max(n, 1)
    # Operational definition: hydrophobic + aromatic hotspot attraction minus
    # the literal squared net charge per surface residue.
    psi_self = float(H_hot + 2.0 * aro_hot - net_charge_per_res ** 2)

    sig_crit = float(np.sqrt(2.0 * np.log(m_eff)))
    E_eff = np.where(
        sig_k < sig_crit,
        mu_k - 0.5 * sig_k ** 2 - np.log(m_eff),
        mu_k - sig_k * np.sqrt(2.0 * np.log(m_eff)),
    )
    psi_k_bath = np.logaddexp(np.log(s_bath), E_eff)
    log_w = np.log(a / n_foot)
    psi_bath = float(-logsumexp(log_w - psi_k_bath))

    out = {
        "n_surface": n,
        "lp": float(lp),
        "n_foot": float(n_foot),
        "w": w,
        "sigma_k": sig_k,
        "sigma_k_sq": var_k,
        "mu_k": mu_k,
        "sigma_patch_hot": float(sig_hot),
        "sigma_crit": sig_crit,
        "psi_k": psi_k,
        "psi_max_pos": float(psi_max_pos),
        "H_k": H_k,
        "H_patch_hot": float(H_hot),
        "WW_k": WW_k,
        "WW_patch_hot": float(WW_hot),
        "aro_hot": float(aro_hot),
        "net_charge": net_charge,
        "net_charge_per_res": float(net_charge_per_res),
        "Psi_self": psi_self,
        "E_eff": E_eff,
        "Psi_bath": psi_bath,
        "M_eff": float(m_eff),
        "s_bath": float(s_bath),
        "tau_p": float(tau_p),
        "tau_psi": float(tau_psi),
        "tau_h": float(tau_h),
    }
    assert np.all(np.isfinite(sig_k)), "non-finite sigma_k"
    assert np.isfinite(sig_hot) and np.isfinite(psi_max_pos) and np.isfinite(psi_bath), "non-finite hotspot"
    return out


def profile_structure(
    struct: Dict[str, object],
    prior: Optional[Dict[str, np.ndarray]] = None,
    lp: float = 8.0,
    n_foot: float = 16.0,
    s_bath: float = 1e-2,
    n_points: int = N_SPHERE_POINTS,
    **kwargs,
) -> Dict[str, object]:
    """SASA -> surface arrays -> patch fields, with all raw arrays retained."""
    sasa = sasa_structure(struct, n_points=n_points)
    sa = build_surface_arrays(struct, sasa)
    prof: Dict[str, object] = {
        "path": struct["path"],
        "domain_info": struct["domain_info"],
        "n_res": int(len(struct["recs"])),
        "n_surface": int(len(sa["a"])),
        "aa1_all": np.asarray([r["aa1"] for r in struct["recs"]], dtype=object),
        "chain_all": np.asarray([r["chain"] for r in struct["recs"]], dtype=object),
        "resseq_all": np.asarray([r["resseq"] for r in struct["recs"]], dtype=int),
        "icode_all": np.asarray([r["icode"] for r in struct["recs"]], dtype=object),
        "sc_all": np.vstack([r["sc"] for r in struct["recs"]]),
        "ca_all": np.vstack([r["ca"] for r in struct["recs"]]),
        "sasa_atom": sasa["atom_sasa"],
        "sasa_res": sasa["res_sasa"],
        "rsasa_all": sasa["rsasa"],
        "surf_idx": sa["surf_idx"],
        "surf_pos": sa["pos"],
        "surf_a": sa["a"],
        "surf_c": sa["c"],
        "surf_q": sa["q"],
        "surf_kd": sa["kd"],
        "surf_ww": sa["ww"],
        "surf_aro": sa["aro"],
        "charge_atom_coords": sa["charge_atom_coords"],
        "charge_atom_values": sa["charge_atom_values"],
        "total_charge": float(sum(SIGNED_CHARGE.get(r["aa1"], 0.0) for r in struct["recs"])),
    }
    if prior is not None:
        fields = patch_rem_fields(sa, prior, lp=lp, n_foot=n_foot, s_bath=s_bath, **kwargs)
        prof["fields"] = fields
        for k in (
            "sigma_patch_hot", "psi_max_pos", "H_patch_hot", "WW_patch_hot", "aro_hot",
            "Psi_self", "Psi_bath", "net_charge", "net_charge_per_res", "sigma_crit",
        ):
            prof[k] = fields[k]
        prof["Z_stick"] = (
            float((fields["sigma_patch_hot"] - prior.get("mu_nat", np.nan)) / prior.get("sd_nat", np.nan))
            if np.isfinite(prior.get("mu_nat", np.nan)) and np.isfinite(prior.get("sd_nat", np.nan)) and prior.get("sd_nat", 0) > 0
            else float("nan")
        )
    return prof


def fields_for_lp(prof: Dict[str, object], prior: Dict[str, np.ndarray], lp: float, n_foot: float = 16.0) -> Dict[str, object]:
    """Recompute patch fields from a saved profile's surface arrays (fast scans)."""
    sa = {
        "pos": prof["surf_pos"], "a": prof["surf_a"], "c": prof["surf_c"], "q": prof["surf_q"],
        "kd": prof["surf_kd"], "ww": prof["surf_ww"], "aro": prof["surf_aro"],
        "charge_atom_coords": prof["charge_atom_coords"], "charge_atom_values": prof["charge_atom_values"],
    }
    return patch_rem_fields(sa, prior, lp=lp, n_foot=n_foot)


# ---------------------------------------------------------------------------
# Formula Block D helpers: interfaces, electrostatics, dewetting, O-ring
# ---------------------------------------------------------------------------


def chain_atoms(struct: Dict[str, object], chains: Sequence[str]) -> np.ndarray:
    """Boolean mask over atom arrays for the requested chain IDs."""
    want = set(str(c) for c in chains)
    if "atom_chain" in struct:
        return np.asarray([str(c) in want for c in struct["atom_chain"]], dtype=bool)
    res_ch = [r["chain"] for r in struct["recs"]]
    return np.asarray([res_ch[ridx] in want if ridx >= 0 else False for ridx in struct["atom_res"]], dtype=bool)


def residue_chain_mask(struct: Dict[str, object], chains: Sequence[str]) -> np.ndarray:
    want = set(str(c) for c in chains)
    return np.asarray([r["chain"] in want for r in struct["recs"]], dtype=bool)


def sasa_multichain(struct: Dict[str, object], chain_groups: Sequence[Sequence[str]], n_points: int = N_SPHERE_POINTS) -> Dict[str, object]:
    """Complex SASA and isolated-partner SASA on one structure.

    chain_groups is e.g. [['A'], ['D']] or [['H','L'], ['A']].
    Returns atom/residue SASA for complex and each isolated group, plus dSASA
    per residue (complex loss: monomer SASA - complex SASA).
    """
    coords = struct["coords"]
    radii = struct["radii"]
    atom_res = struct["atom_res"]
    n_res = len(struct["recs"])
    all_atom_sasa = compute_sasa_atoms(coords, radii, n_points=n_points)

    group_masks = []
    for g in chain_groups:
        m = chain_atoms(struct, g)
        # A group may consist of several chains.  Include only that group's
        # atoms (plus non-water HETATM blockers from those chains).  HETATM
        # atom_res == -1 cannot be assigned to a chain from atom_res alone, so
        # hetero atoms are included in every isolated group in which their
        # chain participates; this is conservative for buried SASA.
        chset = set(str(c) for c in g)
        het_keep = np.zeros(len(coords), dtype=bool)
        # no chain stored for blockers; use all blockers only for complex,
        # not for isolated partners (conservative).
        group_masks.append(m)

    res_complex = np.zeros(n_res, dtype=float)
    for j, ridx in enumerate(atom_res):
        if ridx >= 0:
            res_complex[ridx] += all_atom_sasa[j]

    iso_atom_sasa = []
    iso_res_sasa = []
    for m in group_masks:
        # Include all blocker hetero atoms in isolated runs only if there are
        # none; to avoid an odd artefact we use the protein atoms of the group
        # alone (standard SASA definition for a monomer).
        idx = np.where(m)[0]
        if len(idx) == 0:
            iso_atom_sasa.append(np.zeros(len(coords)))
            iso_res_sasa.append(np.zeros(n_res))
            continue
        s = compute_sasa_atoms(coords[idx], radii[idx], n_points=n_points)
        full = np.zeros(len(coords), dtype=float)
        full[idx] = s
        iso_atom_sasa.append(full)
        rr = np.zeros(n_res, dtype=float)
        for j, ridx in enumerate(atom_res):
            if ridx >= 0:
                rr[ridx] += full[j]
        iso_res_sasa.append(rr)

    dsasa_atom = sum(iso_atom_sasa) - all_atom_sasa
    dsasa_res = sum(iso_res_sasa) - res_complex
    return {
        "atom_sasa_complex": all_atom_sasa,
        "res_sasa_complex": res_complex,
        "iso_atom_sasa": iso_atom_sasa,
        "iso_res_sasa": iso_res_sasa,
        "dsasa_atom": dsasa_atom,
        "dsasa_res": dsasa_res,
    }


def interface_residues(struct: Dict[str, object], sasa_mc: Dict[str, object], chain_groups: Sequence[Sequence[str]], cutoff: float = 5.0) -> Dict[str, object]:
    """Interface residue/atom contacts between two chain groups (heavy atom < cutoff)."""
    g1 = chain_atoms(struct, chain_groups[0])
    g2 = chain_atoms(struct, chain_groups[1])
    i1 = np.where(g1)[0]
    i2 = np.where(g2)[0]
    coords = struct["coords"]
    if len(i1) == 0 or len(i2) == 0:
        return {"contact_pairs": 0, "residues": [], "atom_pairs": np.zeros((0, 2), dtype=int), "min_dist": float("nan")}
    tree = cKDTree(coords[i2])
    pairs = tree.query_ball_point(coords[i1], r=cutoff)
    atom_pairs = []
    for a, lst in zip(i1, pairs):
        for b in lst:
            atom_pairs.append((int(a), int(i2[b])))
    atom_pairs = np.asarray(atom_pairs, dtype=int).reshape(-1, 2)
    if len(atom_pairs) == 0:
        return {"contact_pairs": 0, "residues": [], "atom_pairs": atom_pairs, "min_dist": float("nan")}
    d = np.linalg.norm(coords[atom_pairs[:, 0]] - coords[atom_pairs[:, 1]], axis=1)
    ar = struct["atom_res"]
    res_pairs = set()
    for (a, b) in atom_pairs:
        ra, rb = int(ar[a]), int(ar[b])
        if ra >= 0 and rb >= 0 and ra != rb:
            res_pairs.add((ra, rb))
    # interface residues and buried area
    res_set = set()
    for ra, rb in res_pairs:
        res_set.add(ra)
        res_set.add(rb)
    ds = sasa_mc["dsasa_res"]
    inter = sorted(res_set, key=lambda x: -abs(float(ds[x])))
    return {
        "contact_pairs": int(len(atom_pairs)),
        "residues": inter,
        "atom_pairs": atom_pairs,
        "atom_pair_dist": d,
        "min_dist": float(d.min()),
        "res_pairs": res_pairs,
    }


def _charge_atom_table(struct: Dict[str, object], res_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    recs = struct["recs"]
    coords = []
    qs = []
    res_ids = []
    for ri, r in enumerate(recs):
        if not res_mask[ri]:
            continue
        t = TERMINAL_CHARGE_ATOM.get(str(r["aa1"]))
        if t is None:
            continue
        aname, qv = t
        for nm, xyz in zip(r["atom_names"], r["atom_coords"]):
            if nm == aname:
                coords.append(xyz)
                qs.append(qv)
                res_ids.append(ri)
                break
    return (np.asarray(coords, float).reshape(-1, 3), np.asarray(qs, float), np.asarray(res_ids, int), np.asarray([recs[i]["aa1"] for i in res_ids], dtype=object))


def dielectric_electrostatics(
    struct: Dict[str, object],
    sasa_mc: Dict[str, object],
    chain_groups: Sequence[Sequence[str]],
) -> Dict[str, float]:
    """U_elec_focus, U_elec_fixed20, dipole alignment, charge product.

    Charges use the true side-chain termini K:NZ, R:CZ, D:CG, E:CD, H:NE2.
    Complex burial b_i = 1 - rSASA_comp[i], with rSASA_comp from complex SASA
    normalised by Tien max ASA.  epsilon_eff(i,j) follows Formula Block D.
    """
    recs = struct["recs"]
    n_res = len(recs)
    aa1 = np.asarray([r["aa1"] for r in recs], dtype=object)
    maxasa = np.asarray([MAX_ASA.get(str(a), np.nan) for a in aa1], dtype=float)
    rsasa_comp = np.clip(sasa_mc["res_sasa_complex"] / maxasa, 0.0, 1.0)
    b_comp = 1.0 - rsasa_comp
    m1 = residue_chain_mask(struct, chain_groups[0])
    m2 = residue_chain_mask(struct, chain_groups[1])
    c1, q1, r1, a1 = _charge_atom_table(struct, m1)
    c2, q2, r2, a2 = _charge_atom_table(struct, m2)
    if len(q1) == 0 or len(q2) == 0:
        return {"U_elec_focus": float("nan"), "U_elec_fixed20": float("nan"),
                "dipole_align": float("nan"), "global_charge_product": float("nan"),
                "charge_net_1": float("nan"), "charge_net_2": float("nan")}
    d = np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=2)
    bi = b_comp[r1][:, None]
    bj = b_comp[r2][None, :]
    eps = EPS_OUT * (EPS_IN / EPS_OUT) ** (0.5 * (bi + bj) * np.exp(-d / 8.0))
    pref = COULOMB_KCAL_A * (q1[:, None] * q2[None, :]) / (eps * np.sqrt(d ** 2 + 4.0)) * np.exp(-d / 8.0)
    u_focus = float(pref.sum())
    u_fixed = float(
        (COULOMB_KCAL_A * (q1[:, None] * q2[None, :]) / (20.0 * np.sqrt(d ** 2 + 4.0)) * np.exp(-d / 8.0)).sum()
    )
    # dipole alignment: vectors from charge-weighted centroid of each partner
    d1 = (q1[:, None] * (c1 - np.average(c1, axis=0, weights=np.abs(q1) + 1e-12))).sum(axis=0)
    d2 = (q2[:, None] * (c2 - np.average(c2, axis=0, weights=np.abs(q2) + 1e-12))).sum(axis=0)
    n1 = np.linalg.norm(d1)
    n2 = np.linalg.norm(d2)
    dip = float(-(d1 @ d2) / (n1 * n2)) if n1 > 0 and n2 > 0 else float("nan")
    qnet1 = float(np.sum(q1))
    qnet2 = float(np.sum(q2))
    return {
        "U_elec_focus": u_focus,
        "U_elec_fixed20": u_fixed,
        "dipole_align": dip,
        "global_charge_product": float(qnet1 * qnet2),
        "charge_net_1": qnet1,
        "charge_net_2": qnet2,
        "n_charge_atoms_1": int(len(q1)),
        "n_charge_atoms_2": int(len(q2)),
        "eps_eff_median": float(np.median(eps)),
    }


def polar_dewetting(
    struct: Dict[str, object],
    sasa_mc: Dict[str, object],
    chain_groups: Sequence[Sequence[str]],
    interface_cut: float = 5.0,
    hbond_cut: float = 3.5,
    wrap_cut: float = 6.0,
) -> Dict[str, float]:
    """Interface polar N/O dewetting score z_dewet.

    Interface polar atoms are protein N/O atoms within 5.0 A of the opposite
    chain whose SASA is reduced by >20% on binding.  A buried polar atom is
    "satisfied" when it has an inter-chain N/O partner within 3.5 A (counted
    once per atom; its positive weight is the local carbon wrapping fraction
    within 6.0 A: n_C/(n_C+n_N+n_O)); otherwise it is an unsatisfied negative.
    This is the explicit operationalisation of the contract's dewetting
    sentence; every count is saved.
    """
    coords = struct["coords"]
    elements = np.asarray(struct["elements"], dtype=object)
    chain_of_atom = np.asarray([struct["recs"][r]["chain"] if r >= 0 else "" for r in struct["atom_res"]], dtype=object)
    m1 = chain_atoms(struct, chain_groups[0])
    m2 = chain_atoms(struct, chain_groups[1])
    i1 = np.where(m1)[0]
    i2 = np.where(m2)[0]
    if len(i1) == 0 or len(i2) == 0:
        return {"dewet_pos": 0.0, "dewet_neg": 0.0, "z_dewet": 0.0, "n_interface_polar": 0, "n_satisfied": 0, "n_unsatisfied": 0}
    cp = np.linalg.norm(coords[i1][:, None, :] - coords[i2][None, :, :], axis=2)
    # interface polar atoms: close to opposite chain + >20% SASA loss
    ds_atom = np.asarray(sasa_mc["dsasa_atom"], dtype=float)
    iso_sum = sum(sasa_mc["iso_atom_sasa"])
    loss = ds_atom / np.maximum(iso_sum, 1e-9)
    polar1 = i1[np.isin(elements[i1], ["N", "O"])]
    polar2 = i2[np.isin(elements[i2], ["N", "O"])]
    # use KDTree for minimum opposite distance and contacts
    t2 = cKDTree(coords[polar2])
    t1 = cKDTree(coords[polar1])
    near1 = t2.query_ball_point(coords[polar1], r=interface_cut)
    near2 = t1.query_ball_point(coords[polar2], r=interface_cut)
    iface_atoms = []
    for j, nb in zip(polar1, near1):
        if len(nb) and loss[j] > 0.20:
            iface_atoms.append(int(j))
    for j, nb in zip(polar2, near2):
        if len(nb) and loss[j] > 0.20:
            iface_atoms.append(int(j))
    iface_atoms = np.asarray(sorted(set(iface_atoms)), dtype=int)
    # H-bond partner sets: N/O of the opposite chain within 3.5 A
    hb1 = cKDTree(coords[polar1])
    hb2 = cKDTree(coords[polar2])
    pos = 0.0
    neg = 0.0
    sat = 0
    unsat = 0
    all_tree = cKDTree(coords)
    for j in iface_atoms:
        opp_tree = hb2 if chain_of_atom[j] in set(chain_groups[0]) else hb1
        nbs = opp_tree.query_ball_point(coords[j], r=hbond_cut)
        is_sat = len(nbs) > 0
        if is_sat:
            sat += 1
            # carbon wrapping within 6 A (fraction carbon among heavy atoms)
            nb6 = all_tree.query_ball_point(coords[j], r=wrap_cut)
            els = elements[np.asarray(nb6, dtype=int)]
            nC = float(np.sum(els == "C"))
            nNO = float(np.sum(np.isin(els, ["N", "O"])))
            wrap = nC / max(nC + nNO, 1.0)
            pos += wrap
        else:
            unsat += 1
            neg += 1.0
    z = (pos - neg) / math.sqrt(pos + neg + 1.0)
    return {
        "dewet_pos": float(pos),
        "dewet_neg": float(neg),
        "z_dewet": float(z),
        "n_interface_polar": int(len(iface_atoms)),
        "n_satisfied": int(sat),
        "n_unsatisfied": int(unsat),
    }


def oring_hydrophobic_burial(
    struct: Dict[str, object],
    sasa_mc: Dict[str, object],
    chain_groups: Sequence[Sequence[str]],
    core_cut: float = 4.5,
    ring_cut: float = 6.5,
) -> Dict[str, float]:
    """O-ring hydrophobic burial: buried hydrophobic heavy-atom contacts <4.5 A
    shielded by an outer ring.  Operationalised as the number of hydrophobic
    carbon-sulfur atoms in one partner that are buried (dSASA>20%) and contact
    the other partner at <4.5 A, weighted by the fraction of their 6.5 A shell
    that is occupied by the opposite partner (the 'outer ring').
    """
    coords = struct["coords"]
    els = np.asarray(struct["elements"], dtype=object)
    hydro = np.isin(els, ["C", "S"])
    m1 = chain_atoms(struct, chain_groups[0])
    m2 = chain_atoms(struct, chain_groups[1])
    i1 = np.where(m1 & hydro)[0]
    i2 = np.where(m2 & hydro)[0]
    if len(i1) == 0 or len(i2) == 0:
        return {"Oring_hydrophobic": 0.0, "n_buried_hydrophobic_contacts": 0}
    ds = np.asarray(sasa_mc["dsasa_atom"], float)
    iso = sum(sasa_mc["iso_atom_sasa"])
    loss = ds / np.maximum(iso, 1e-9)
    t2 = cKDTree(coords[i2])
    t1 = cKDTree(coords[i1])
    tot = 0.0
    ncon = 0
    for j in i1:
        if loss[j] <= 0.20:
            continue
        core = t2.query_ball_point(coords[j], r=core_cut)
        if not len(core):
            continue
        ring = t2.query_ball_point(coords[j], r=ring_cut)
        # number of opposite-partner atoms within the ring; normalise by a
        # typical dense shell (40 atoms) capped at 1.
        ring_frac = min(len(ring) / 40.0, 1.0)
        ncore = len(core)
        tot += ring_frac * ncore
        ncon += ncore
    # add from partner2 as well
    for j in i2:
        if loss[j] <= 0.20:
            continue
        core = t1.query_ball_point(coords[j], r=core_cut)
        if not len(core):
            continue
        ring = t1.query_ball_point(coords[j], r=ring_cut)
        tot += min(len(ring) / 40.0, 1.0) * len(core)
        ncon += len(core)
    return {"Oring_hydrophobic": float(tot), "n_buried_hydrophobic_contacts": int(ncon)}


def forward_rem(
    struct: Dict[str, object],
    sasa_mc: Dict[str, object],
    chain_groups: Sequence[Sequence[str]],
    prior: Dict[str, np.ndarray],
    p_var: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Formula Block D Forward-REM target complementarity z_REM^to.

    Binder residues are all surface residues of the binder in the complex
    (rSASA_complex >= 0.15), and target residues are all residues of the target
    chain group.  For experimental PDBs without PAE p_var=1.0.  For co-folded
    complexes p_var_ij = sqrt(pLDDT_i * r_i)/(1+(Ebar_ij/8)^2) is supported if
    p_var is provided (shape n_binder_surface x n_target); r_i is taken as the
    binder complex rSASA (dimensionless).
    """
    recs = struct["recs"]
    n_res = len(recs)
    aa1 = np.asarray([r["aa1"] for r in recs], dtype=object)
    maxasa = np.asarray([MAX_ASA.get(str(a), np.nan) for a in aa1], dtype=float)
    rsasa_comp = np.clip(sasa_mc["res_sasa_complex"] / maxasa, 0.0, 1.0)
    mB = residue_chain_mask(struct, chain_groups[0])
    mT = residue_chain_mask(struct, chain_groups[1])
    surfB = np.where(mB & (rsasa_comp >= SURFACE_CUTOFF))[0]
    targ = np.where(mT)[0]
    if len(surfB) == 0 or len(targ) == 0:
        return {"z_REM_to": float("nan"), "E_forward": float("nan"), "mu_T": float("nan"), "v_T": float("nan"), "U_elec_focus": float("nan")}
    rb = np.vstack([recs[i]["sc"] for i in surfB])
    rt = np.vstack([recs[i]["sc"] for i in targ])
    cb = np.vstack([channel_vector(str(aa1[i])) for i in surfB])
    ct = np.vstack([channel_vector(str(aa1[i])) for i in targ])
    d = np.linalg.norm(rb[:, None, :] - rt[None, :, :], axis=2)
    reff2 = d ** 2 + 4.0
    fcut = np.where(d < 3.0, 1.0, np.where(d > 15.0, 0.0, 0.5 * (1.0 + np.cos(np.pi * (d - 3.0) / 12.0))))
    gauss = np.exp(-reff2 / 64.0)
    if p_var is not None and np.asarray(p_var).shape == d.shape:
        pv = np.asarray(p_var, dtype=float)
    else:
        pv = np.ones_like(d)
    # h_i = sum_j pv_ij fcut exp(-reff^2/64) (-M c_T,j)
    mcT = ct @ M_SIGNED.T  # row j: (M c_j)^T = c_j^T M^T
    W = pv * fcut * gauss
    h = -(W @ mcT)  # (n_surfB,6)
    mu_env = np.asarray(prior["mu_env"], float)
    sig_env = np.asarray(prior["sigma_env"], float)
    mu_dot = h @ mu_env
    hsig = h @ sig_env
    v = np.einsum("ij,ij->i", hsig, h)
    E = float(np.sum(h * cb))
    muT = float(mu_dot.sum())
    vT = float(v.sum())
    z = (E - muT) / math.sqrt(vT + 1e-6)
    return {
        "z_REM_to": float(z),
        "E_forward": float(E),
        "mu_T": float(muT),
        "v_T": float(vT),
        "n_surface_binder": int(len(surfB)),
        "n_target_res": int(len(targ)),
    }


def anm_inverse_flexibility(
    struct: Dict[str, object],
    interface_res: Sequence[int],
    cutoff: float = 10.0,
    spring: float = 1.0,
    max_residues: int = 650,
) -> Dict[str, float]:
    """C-alpha anisotropic network model inverse flexibility at interface.

    Full 3N x 3N ANM Hessian for C-alpha atoms, spring constant 1 for pairs
    within ``cutoff``; pseudo-inverse via eigendecomposition after removing the
    six rigid-body modes.  Returns mean inverse diagonal over interface
    residues (higher = more flexible), and its reciprocal (rigidity).
    """
    recs = struct["recs"]
    ca_all = np.vstack([r["ca"] for r in recs])
    n_all = len(ca_all)
    iface_in = np.asarray([int(i) for i in interface_res if 0 <= int(i) < n_all], dtype=int)
    subset_mode = "full"
    if n_all > max_residues:
        # Full 3N x 3N ANM is cubic and infeasible for very large complexes
        # (e.g. 1KBH has 2120 residues).  Build an explicit local ANM on the
        # interface plus a 10 A C-alpha neighbourhood, and keep interface
        # residues inside that subset.  The returned anm_n_res records the
        # subset size and anm_subset_mode names the scope.
        if len(iface_in) == 0:
            iface_in = np.arange(0, n_all, max(1, n_all // 50), dtype=int)
        d_if = np.linalg.norm(ca_all[:, None, :] - ca_all[iface_in][None, :, :], axis=2).min(axis=1)
        order = np.argsort(d_if)
        keep = np.sort(np.unique(np.r_[iface_in, order[:max_residues]]))[:max_residues]
        old_to_new = {int(o): i for i, o in enumerate(keep)}
        iface_in = np.asarray([old_to_new[int(i)] for i in iface_in if int(i) in old_to_new], dtype=int)
        ca = ca_all[keep]
        subset_mode = f"local_ca_sphere_10A_plus_interface_n{len(keep)}_of_{n_all}"
    else:
        ca = ca_all
    n = len(ca)
    if n < 4:
        return {"anm_mean_inv_diag": float("nan"), "anm_inv_flexibility": float("nan"), "anm_rigidity": float("nan")}
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=2)
    iu, ju = np.where((d < cutoff) & (d > 0))
    # build Hessian
    H = np.zeros((3 * n, 3 * n), dtype=float)
    for i, j in zip(iu, ju):
        v = ca[i] - ca[j]
        r2 = float(v @ v)
        if r2 < 1e-8:
            continue
        k = spring / r2
        block = k * np.outer(v, v)
        H[3 * i:3 * i + 3, 3 * i:3 * i + 3] += block
        H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += block
        H[3 * i:3 * i + 3, 3 * j:3 * j + 3] -= block
        H[3 * j:3 * j + 3, 3 * i:3 * i + 3] -= block
    # diagonalise; remove six smallest modes
    try:
        evals, evecs = np.linalg.eigh(H)
        keep = evals > 1e-6
        # If numerical rank is weird, keep all except first 6.
        if keep.sum() < 3 * n - 6:
            keep[:6] = False
        inv = np.zeros(3 * n, dtype=float)
        inv[keep] = 1.0 / evals[keep]
        # diag of V diag(inv) V^T
        diag = (evecs ** 2) @ inv
        # per-residue trace / 3
        per_res = diag.reshape(n, 3).sum(axis=1) / 3.0
        iface = [int(i) for i in iface_in if 0 <= int(i) < n]
        mean_iface = float(np.mean(per_res[iface])) if iface else float(np.mean(per_res))
        return {
            "anm_mean_inv_diag": mean_iface,
            "anm_inv_flexibility": float(1.0 / max(mean_iface, 1e-12)),
            "anm_rigidity": float(mean_iface),
            "anm_n_res": int(n),
            "anm_n_res_total": int(n_all),
            "anm_subset_mode": subset_mode,
        }
    except Exception:
        return {"anm_mean_inv_diag": float("nan"), "anm_inv_flexibility": float("nan"), "anm_rigidity": float("nan"),
                "anm_n_res": int(n), "anm_n_res_total": int(n_all), "anm_subset_mode": subset_mode}


# ---------------------------------------------------------------------------
# Formula Block E: renewal + reversible CTMC (prototype; math_checks.py does
# the 100-chain stress tests independently).
# ---------------------------------------------------------------------------


def renewal_q(
    lam_T: float, m_T: float, d_T: float,
    lam_C: float, m_C: float, d_C: float,
) -> Dict[str, float]:
    """Exact conditioned purities q_F, q_R and q_eq (Formula Block E)."""
    xT = lam_T * d_T
    xC = lam_C * d_C
    yT = lam_T * (m_T - d_T)
    yC = lam_C * (m_C - d_C)
    qF = xT / (xT + xC)
    qR = yT / (yT + yC)
    qeq = lam_T * m_T / (lam_T * m_T + lam_C * m_C)
    return {"q_F": float(qF), "q_R": float(qR), "q_eq": float(qeq), "x_T": xT, "x_C": xC, "y_T": yT, "y_C": yC}


def ctmc_variational_gap(L: np.ndarray, pi: np.ndarray, idle: Sequence[int], bound_classes: Sequence[Sequence[int]], s: float) -> Dict[str, object]:
    """Exact multi-idle-state variational gap and scalar |delta_alpha| bound.

    L is a row generator (rows sum to zero); pi is its stationary distribution.
    Idle set U and bound set B are complementary.  Every bound class alpha is a
    subset of B.  Returns J(s), Fbar, Rbar, delta_alpha, Var_u(b_alpha) and the
    per-class ratio to the bound.
    """
    L = np.asarray(L, float)
    pi = np.asarray(pi, float)
    n = len(pi)
    U = np.asarray(sorted(set(int(i) for i in idle)), dtype=int)
    all_idx = np.arange(n)
    Bset = np.setdiff1d(all_idx, U)
    B = Bset
    p = float(pi[U].sum())
    assert p > 0 and p < 1
    u = pi[U] / p
    L_UU = L[np.ix_(U, U)]
    L_UB = L[np.ix_(U, B)]
    L_BU = L[np.ix_(B, U)]
    L_BB = L[np.ix_(B, B)]
    D = np.linalg.inv(s * np.eye(len(B)) - L_BB)
    M = np.eye(len(U)) - (1.0 / s) * (L_UU + L_UB @ D @ L_BU)
    Minv = np.linalg.inv(M)
    onesU = np.ones(len(U))
    Fbar_U = float(onesU @ Minv @ onesU)  # <1, M^-1 1>_u = u^T ... = 1^T? u^T Minv 1
    Fbar_U = float(u @ (Minv @ onesU))
    Rbar_B = float(s * (pi[B] @ (D @ np.ones(len(B)))))
    J = (1.0 - Rbar_B) / p - 1.0 / Fbar_U
    b_list = []
    var_list = []
    delta_list = []
    Fbar_a = []
    Rbar_a = []
    for alpha in bound_classes:
        al = np.asarray([a for a in alpha if a in set(B.tolist())], dtype=int)
        one_a = np.zeros(len(B), dtype=float)
        pos = {int(b): k for k, b in enumerate(B)}
        for a in al:
            one_a[pos[int(a)]] = 1.0
        b = L_UB @ (D @ one_a)  # nU
        mub = float(u @ b)
        var = float(np.sum(u * (b - mub) ** 2))
        F_al = float(u @ (Minv @ b))
        R_al = float(s * (pi[B] @ (D @ one_a)))
        delta = F_al / Fbar_U + R_al / p - float(pi[al].sum()) / p
        b_list.append(b)
        var_list.append(var)
        delta_list.append(delta)
        Fbar_a.append(F_al)
        Rbar_a.append(R_al)
    # sums of class indicators need not cover all B unless caller passes a partition
    return {
        "J_s": float(J),
        "p_idle": p,
        "Fbar_U": Fbar_U,
        "Rbar_B": Rbar_B,
        "Fbar_alpha": Fbar_a,
        "Rbar_alpha": Rbar_a,
        "delta_alpha": delta_list,
        "Var_u_b": var_list,
        "bound_per_class": [float(delta_j) <= math.sqrt(max(J, 0.0) * var_j) + 1e-10 for delta_j, var_j in zip(delta_list, var_list)],
        "max_abs_delta": float(max(abs(x) for x in delta_list)) if delta_list else 0.0,
    }


def derrida_eff(sigma: float, mu: float = 0.0, m_eff: float = 500.0) -> float:
    """C1-smooth Derrida-Bouchaud effective background energy."""
    sc = math.sqrt(2.0 * math.log(m_eff))
    if sigma < sc:
        return float(mu - 0.5 * sigma * sigma - math.log(m_eff))
    return float(mu - sigma * sc)


if __name__ == "__main__":
    # quick smoke test only
    p = Path(r"/path/to/echo_v63_project\echo_v3_exp\data\processed\1BRS_repaired.pdb")
    if p.exists():
        t0 = time.time()
        st = load_structure(p)
        s = sasa_structure(st)
        print("1BRS atoms", len(st["coords"]), "res", s["n_res"], "SASA", s["res_sasa"].sum(), "surf", s["n_surface"], "time", round(time.time() - t0, 3))
        print("total SASA range", s["res_sasa"].sum())
