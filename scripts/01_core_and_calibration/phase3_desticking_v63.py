"""ECHO v6.3 Phase 3: Tier-1 x Tier-2 pI-guarded de-sticking redesign.

PRIMARY scoring = PBS_74, HH protonation, cap_c_term=True, R_foot=7.5, dr=2.0,
tau=1.0, A_bur_patch=640; v6.3 natural prior (710 SCOPe domains,
natural_prior_v63.json, flat mu_prot/Sigma_prot/phase_reference over 7 phases).
PRIMARY risk = CDR R_LSE_A_scaf = LogSumExp over Set A {anion, hyd_em, self_em};
H_NO_A_scaf is the reported Noisy-OR companion. Label-free cohort medians over
all 137 Jain Fv per phase and domain (whole vs CDR-focused).

Stages (CLI):
  cohort    score all 137 Jain Fv whole+CDR with v6.3 fields; select 20 flagged
            (n_flags>=2) highest CDR R_LSE_A_scaf, tie CDR H_NO_A_scaf.
  redesign  Tier-1 SolubleMPNN site-log-prob gated greedy de-sticking, pI guard.
  beam      beam-6 fallback for antibodies where greedy stalls below 3 muts.
  audit     independent clash / SAP 5A-10A / HH pI / net charge / v6.3 risk
            recompute and WT/final PDB export.
  mpnn      independent paired-noise vanilla & soluble ProteinMPNN audit.
  summary   merge + Gate-9 booleans + exact counts.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint

ROOT = Path(__file__).resolve().parents[2]
for p in [ROOT / "scripts" / "echo_v63", ROOT / "scripts" / "echo_v5", ROOT / "scripts" / "echo_ncs"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import echo63_core as e6  # noqa: E402
import echo5_cdr as cdr  # noqa: E402
import phase3_mpnn_audit_v63 as mpnn  # noqa: E402
from phase3_mpnn_audit_v63 import AA_IDX, AA20  # noqa: E402

RES = ROOT / "results" / "echo_v63"
JAIN = ROOT / "data_cache" / "echo_ncs" / "jain"
PDB_DIR = JAIN / "fv_structures"
ASSAYS = JAIN / "jain137_assays.csv"
PRIOR_PATH = RES / "natural_prior_v63.json"
MEDIANS_PATH = RES / "phase3_scaffold_medians_v63.json"
COHORT_PATH = RES / "phase3_jain137_v63_selected.csv"
SELECTED_PATH = RES / "phase3_selected20_v63.csv"
TRAJ_GREEDY = RES / "phase3_trajectories_greedy_v63.json"
TRAJ_BEAM = RES / "phase3_trajectories_beam_v63.json"
TRAJ_FINAL = RES / "phase3_trajectories_final_v63.json"
DESTICK_CSV = RES / "phase3_desticking_v63.csv"
MPNN_JSON = RES / "phase3_mpnn_audit_v63.json"
MPNN_CSV = RES / "phase3_mpnn_per_residue_v63.csv"
TIER1_JSON = RES / "phase3_tier1_gate_v63.json"
REDESIGN_PDB_DIR = RES / "redesign_pdbs"

ENV = "PBS_74"
PROT_MODE = "HH"
CAP_C_TERM = True           # v6.3 primary spec: PBS_74 + HH + cap_c_term=True
PHASES = list(e6.PHASES)
SET_A = list(e6.SETS["A"])
ALLOWED_BASE = "STQNADE"    # {S,T,Q,N,A,D,E}
ALLOWED_KR = "KR"           # only when WT pI < 7.0
AA_ORDER = ALLOWED_BASE + ALLOWED_KR
LOCK_AA = set("CPG")
EXPOSE_MIN = 0.25
TOL = 1e-9
PHASE_SLACK = 0.005        # allowed CDR single-phase z worsening (zero meaningful worsening)
MAX_MUT = 5
TARGET_MIN_MUT = 3
N_SELECT = 20
N_FLAGS_MIN = 2
TOP_K_POS = 10              # per-step exact-evaluation shortlist (top exposed mutable positions)
TOP_K_POS_BEAM = 8
BEAM_WIDTH = 6
BEAM_BRANCH = 4
PI_LO, PI_HI = 7.0, 8.5
PI_FLOOR_MARGIN = 0.10
SEED = 101
TIER1_DELTA_MAIN = -0.05
TIER1_DELTA_TOP5 = -0.20

_PRIOR = None
_ANN = None
_MEDIANS = None
_MODELS = {}


def _log(msg):
    try:
        from progress_v63 import log
        log(msg, "phase3-destick")
    except Exception:
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# pI / charge helpers
# ---------------------------------------------------------------------------

def pi_bio(seq):
    return float(IsoelectricPoint(str(seq)).pi())


def hh_charge(seq, pH, n_chains=2):
    q = sum(e6.hh_charge_sidechain(a, pH) for a in str(seq))
    nt, ct = e6.hh_terminus(pH)
    return float(q + n_chains * (nt + ct))


def hh_pi(seq, n_chains=2):
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if hh_charge(seq, mid, n_chains) > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def n_chains_of(st):
    return len({str(r["chain"]) for r in st["recs"]})


def pi_guard_ok(wt_pi, cur_pi, new_pi):
    """Non-deadlocking pI guard (Biopython IsoelectricPoint primary).

    WT pI >= 7.0: every accepted step stays >=7.0; if current >8.5 it must not
    increase (moves toward [7,8.5]); when current is already in [7,8.5] a step
    may not jump above 8.5 (keeps the target range achievable).
    WT pI < 7.0: only a floor WT-0.10 is enforced; steps are NOT forced upward,
    neutral polar / acidic residues remain allowed, K/R are candidates; pI may
    rise toward 7.0 but not exceed 8.5.
    """
    if wt_pi >= PI_LO:
        if new_pi < PI_LO - 1e-12:
            return False
        if cur_pi > PI_HI + 1e-12:
            return new_pi <= cur_pi + 1e-12
        return new_pi <= PI_HI + 1e-12
    if new_pi < wt_pi - PI_FLOOR_MARGIN - 1e-12:
        return False
    if new_pi > PI_HI + 1e-12:
        return False
    if cur_pi > PI_HI + 1e-12 and new_pi > cur_pi + 1e-12:
        return False
    return True


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def domain_masks(st, ranges):
    n = len(st["recs"])
    aa = np.asarray([r["aa1"] for r in st["recs"]], dtype=object)
    cdr0 = cdr.cdr_chains_mask(st, ranges, expand=0)
    cdr1 = cdr.cdr_chains_mask(st, ranges, expand=1)
    nonh3 = {k: v for k, v in ranges.items() if k != "CDR-H3"}
    five1 = cdr.cdr_chains_mask(st, nonh3, expand=1) if nonh3 else np.zeros(n, bool)
    h3_0 = cdr.cdr_chains_mask(st, {"CDR-H3": ranges["CDR-H3"]}, expand=0)
    h3_1 = cdr.cdr_chains_mask(st, {"CDR-H3": ranges["CDR-H3"]}, expand=1)
    five_flank = five1 & (~cdr0) & (~h3_1)
    framework = (~cdr1) & (~h3_1)
    return {"cdr0": cdr0, "cdr1": cdr1, "h3_0": h3_0, "h3_1": h3_1,
            "five_flank": five_flank, "framework": framework,
            "allowed_region": framework | five_flank, "aa": aa}


def mutable_mask_info(st, ranges, s_cont, is_dis, expo=None):
    """v6 rule: allowed region (framework outside all 6 CDR +/-1, or +/-1
    flank of CDR-H1/H2/L1/L2/L3 outside loops and outside CDR-H3 +/-1) AND WT
    v6.3 (same as v6.2) s_cont>0.25 AND WT not in {C,P,G} AND not a disulfide Cys.
    CDR loops, CDR-H3 core and its +/-1 flanks are locked."""
    n = len(st["recs"])
    dm = domain_masks(st, ranges)
    aa = dm["aa"]
    surface = np.asarray(s_cont, float) > EXPOSE_MIN
    not_lock = ~np.isin(aa, list(LOCK_AA))
    not_dis = ~np.asarray(is_dis, bool)
    m = dm["allowed_region"] & surface & not_lock & not_dis
    info = {
        "n_res": int(n), "n_cdr_loop_all6": int(dm["cdr0"].sum()),
        "n_cdr_expand1": int(dm["cdr1"].sum()), "n_h3_core": int(dm["h3_0"].sum()),
        "n_h3_plus1_locked": int(dm["h3_1"].sum()),
        "n_allowed_region": int(dm["allowed_region"].sum()),
        "n_allowed_and_surface_gt_0.25": int((dm["allowed_region"] & surface).sum()),
        "n_locked_CPG_in_allowed_region": int((dm["allowed_region"] & np.isin(aa, list(LOCK_AA))).sum()),
        "n_locked_disulfide_in_allowed_region": int((dm["allowed_region"] & np.asarray(is_dis, bool)).sum()),
        "n_mutable": int(m.sum()),
        "n_mutable_framework": int((m & dm["framework"]).sum()),
        "n_mutable_cdr_flank": int((m & dm["five_flank"]).sum()),
    }
    return m, info, dm


# ---------------------------------------------------------------------------
# Shared scoring
# ---------------------------------------------------------------------------

def _init_worker(prior_path, medians_path=None, load_soluble=False):
    global _PRIOR, _ANN, _MEDIANS, _MODELS
    _PRIOR = json.loads(Path(prior_path).read_text(encoding="utf-8"))
    _ANN = cdr.annotate_all_jain()
    if medians_path is not None and Path(medians_path).exists():
        _MEDIANS = json.loads(Path(medians_path).read_text(encoding="utf-8"))
    if load_soluble and "soluble" not in _MODELS:
        _MODELS["soluble"] = mpnn.load_model("soluble", 2)


def eval_state(st, ex, cdr_mask, medians, prior):
    fc = e6.v63_fields(st, prior, env=ENV, cap_c_term=CAP_C_TERM, prot_mode=PROT_MODE,
                       center_mask=cdr_mask, expo=ex)
    fw = e6.v63_fields(st, prior, env=ENV, cap_c_term=CAP_C_TERM, prot_mode=PROT_MODE, expo=ex)
    rc = e6.standardize_scaffold(e6.stick_dict(fc), medians["cdr"], prior)
    rw = e6.standardize_scaffold(e6.stick_dict(fw), medians["whole"], prior)
    return rc, rw


def risk_flat(rc, rw):
    out = {}
    for k, v in rc.items():
        out["cdr_" + k] = float(v)
    for k, v in rw.items():
        out["whole_" + k] = float(v)
    return out


def dR_dict(rc, r0):
    d = {p: float(rc[f"R_{p}_scaf"] - r0[f"R_{p}_scaf"]) for p in PHASES}
    d["R_LSE_A"] = float(rc["R_LSE_A_scaf"] - r0["R_LSE_A_scaf"])
    d["H_NO_A"] = float(rc["H_NO_A_scaf"] - r0["H_NO_A_scaf"])
    d["R_LSE_B"] = float(rc["R_LSE_B_scaf"] - r0["R_LSE_B_scaf"])
    d["H_NO_B"] = float(rc["H_NO_B_scaf"] - r0["H_NO_B_scaf"])
    d["R_LSE_C"] = float(rc["R_LSE_C_scaf"] - r0["R_LSE_C_scaf"])
    d["H_NO_C"] = float(rc["H_NO_C_scaf"] - r0["H_NO_C_scaf"])
    return d


def _mut_key(m):
    return (int(m["index"]), str(m["mut"]))


# ---------------------------------------------------------------------------
# Stage 1: cohort scoring & selection
# ---------------------------------------------------------------------------

def cohort_worker(row):
    t0 = time.time()
    ab = str(row["antibody"])
    try:
        st = e6.load_structure(PDB_DIR / str(row["model_file"]))
        rng = _ANN[ab]
        dm = domain_masks(st, rng)
        ex = e6.exposure_v61(st)
        fw = e6.v63_fields(st, _PRIOR, env=ENV, cap_c_term=CAP_C_TERM, prot_mode=PROT_MODE, expo=ex)
        fc = e6.v63_fields(st, _PRIOR, env=ENV, cap_c_term=CAP_C_TERM, prot_mode=PROT_MODE,
                           center_mask=dm["cdr1"], expo=ex)
        sw = e6.stick_dict(fw)
        sc = e6.stick_dict(fc)
        mut, minfo, _ = mutable_mask_info(st, rng, ex["s_surf"], ex["is_disulfide"], ex)
        seq = "".join(str(r["aa1"]) for r in st["recs"])
        nch = n_chains_of(st)
        out = {
            "antibody": ab, "status": "ok", "model_file": str(row["model_file"]),
            "n_res": int(len(st["recs"])), "n_chains": int(nch),
            "n_surface_025": int((ex["s_surf"] > EXPOSE_MIN).sum()),
            "n_disulfides": int(ex["is_disulfide"].sum() // 2),
            "n_mutable": int(mut.sum()),
            "n_mutable_framework": int(minfo["n_mutable_framework"]),
            "n_mutable_cdr_flank": int(minfo["n_mutable_cdr_flank"]),
            "n_cdr_loop": int(dm["cdr0"].sum()), "n_cdr_expand1": int(dm["cdr1"].sum()),
            "n_h3": int(dm["h3_0"].sum()),
            "pI_bio_wt": pi_bio(seq), "pI_hh_wt": hh_pi(seq, nch),
            "net_charge_hh_wt": hh_charge(seq, 7.4, nch),
            "wt_seq": seq,
            "cdr_n_patch_centers": int(fc["n_centers"]),
            "whole_n_patch_centers": int(fw["n_centers"]),
            "seconds": float(time.time() - t0),
        }
        for c in PHASES:
            out[f"whole_stick_{c}"] = float(sw[c])
            out[f"cdr_stick_{c}"] = float(sc[c])
        return out
    except Exception as exc:
        return {"antibody": ab, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def stage_cohort(workers=4):
    t0 = time.time()
    _log("Phase3 v63 cohort START: scoring 137 Jain Fv whole+CDR with PBS_74 HH cap_c_term=True, exposure, label-free medians")
    rows = pd.read_csv(ASSAYS).to_dict("records")
    out = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(str(PRIOR_PATH),)) as ex:
        futs = [ex.submit(cohort_worker, r) for r in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            out.append(fut.result())
            if i % 25 == 0 or i == len(futs):
                _log(f"Phase3 v63 cohort scoring {i}/{len(futs)}")
    errs = [o for o in out if o.get("status") != "ok"]
    if errs:
        raise RuntimeError(f"cohort errors: {errs[:3]}")
    coh = pd.DataFrame(out).sort_values("antibody").reset_index(drop=True)
    assays = pd.read_csv(ASSAYS)
    keep = ["antibody", "PSR", "BVP", "CIC", "AC_SINS", "HIC", "ELISA", "SMAC",
            "high_risk_count", "model_file"]
    keep = [c for c in keep if c in assays.columns]
    coh = coh.merge(assays[keep], on="antibody", how="left", suffixes=("", "_assay"))
    if "model_file_assay" in coh.columns:
        coh["model_file"] = coh["model_file_assay"]
    coh["n_flags"] = coh["high_risk_count"].astype(int)

    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    medians = {"whole": {}, "cdr": {}, "n_cohort": int(len(coh)),
               "anchor": "median of stick_c over the 137 Jain Fv (whole Fv or CDR-focused domain); natural_prior_v63 HH sd"}
    for c in PHASES:
        medians["whole"][c] = float(np.median(coh[f"whole_stick_{c}"].to_numpy(float)))
        medians["cdr"][c] = float(np.median(coh[f"cdr_stick_{c}"].to_numpy(float)))
    for dom in ["whole", "cdr"]:
        for c in PHASES:
            sd = float(prior["phase_reference"][c]["sd"])
            coh[f"{dom}_R_{c}_scaf"] = (coh[f"{dom}_stick_{c}"] - medians[dom][c]) / sd
        for sn, cols in e6.SETS.items():
            z = coh[[f"{dom}_R_{c}_scaf" for c in cols]].to_numpy(float)
            coh[f"{dom}_R_LSE_{sn}_scaf"] = e6.logsumexp(z, axis=1) - math.log(len(cols))
            rc = z
            h = np.sum(np.logaddexp(0.0, rc - e6.Z0_NOISYOR), axis=1)
            coh[f"{dom}_H_NO_{sn}_scaf"] = h
            coh[f"{dom}_P_fail_{sn}_scaf"] = -np.expm1(-h)
    coh["eligible_flagged"] = coh["n_flags"] >= N_FLAGS_MIN
    cand = coh[coh["eligible_flagged"]].copy()
    # v6.3 PRIMARY ranking: highest CDR R_LSE_A_scaf (LogSumExp risk), tie by
    # CDR H_NO_A_scaf (Noisy-OR companion), then whole R_LSE_A, then antibody.
    cand = cand.sort_values(["cdr_R_LSE_A_scaf", "cdr_H_NO_A_scaf", "whole_R_LSE_A_scaf", "antibody"],
                            ascending=[False, False, False, True], kind="mergesort")
    cand["risk_rank"] = np.arange(1, len(cand) + 1)
    coh["risk_rank"] = np.nan
    coh.loc[cand.index, "risk_rank"] = cand["risk_rank"].to_numpy()
    sel = cand.head(N_SELECT).copy()
    coh["selected"] = 0
    coh.loc[sel.index, "selected"] = 1
    coh = coh.sort_values(["selected", "risk_rank", "antibody"], ascending=[False, True, True]).reset_index(drop=True)

    MEDIANS_PATH.write_text(json.dumps(medians, indent=1), encoding="utf-8")
    coh.to_csv(COHORT_PATH, index=False)
    sel_cols = ["antibody", "model_file", "n_flags", "PSR", "HIC", "AC_SINS", "SMAC",
                "pI_bio_wt", "pI_hh_wt", "net_charge_hh_wt", "n_mutable",
                "cdr_R_LSE_A_scaf", "cdr_R_LSE_B_scaf", "cdr_R_LSE_C_scaf",
                "cdr_H_NO_A_scaf", "cdr_H_NO_B_scaf", "cdr_H_NO_C_scaf",
                "cdr_P_fail_A_scaf", "cdr_dR_LSE_A_unused"] + [] + \
               [f"cdr_R_{c}_scaf" for c in PHASES] + \
               ["whole_R_LSE_A_scaf", "whole_H_NO_A_scaf", "whole_P_fail_A_scaf"] + \
               ["n_cdr_loop", "n_h3", "risk_rank", "wt_seq"]
    sel[[c for c in sel_cols if c in sel.columns]].to_csv(SELECTED_PATH, index=False)

    _log(f"Phase3 v63 cohort done in {time.time()-t0:.1f}s: n={len(coh)}, flagged>=2={int(coh.eligible_flagged.sum())}, "
         f"selected={len(sel)}; CDR H_NO_A {sel.cdr_H_NO_A_scaf.min():.3f}..{sel.cdr_H_NO_A_scaf.max():.3f}; "
         f"CDR R_LSE_A {sel.cdr_R_LSE_A_scaf.min():.3f}..{sel.cdr_R_LSE_A_scaf.max():.3f}; "
         f"WT pI {sel.pI_bio_wt.min():.2f}..{sel.pI_bio_wt.max():.2f} (n<7={int((sel.pI_bio_wt<7).sum())}, n>8.5={int((sel.pI_bio_wt>8.5).sum())}); "
         f"mutables {sel.n_mutable.min()}..{sel.n_mutable.max()}")
    return coh, sel, medians


# ---------------------------------------------------------------------------
# Tier-1 evaluation
# ---------------------------------------------------------------------------

def tier1_evaluate(lp, seq_cur, mut_mask, used, allowed):
    """Evaluate SolubleMPNN site-level delta-LL for every allowed candidate."""
    rows = []
    n_pass = 0
    n_pass_main = 0
    n_pass_top5 = 0
    pos_has_pass = set()
    for i in np.where(mut_mask)[0]:
        i = int(i)
        if i in used:
            continue
        wt = seq_cur[i]
        wi = AA_IDX[wt]
        order = np.argsort(-lp[i, :20])
        top5 = set(int(x) for x in order[:5])
        for a in allowed:
            if a == wt:
                continue
            ai = AA_IDX[a]
            dll = float(lp[i, ai] - lp[i, wi])
            is_top5 = bool(ai in top5)
            pass_main = bool(dll >= TIER1_DELTA_MAIN - 1e-12)
            pass_top5 = bool(is_top5 and dll >= TIER1_DELTA_TOP5 - 1e-12)
            passed = bool(pass_main or pass_top5)
            if passed:
                n_pass += 1
                if pass_main:
                    n_pass_main += 1
                else:
                    n_pass_top5 += 1
                pos_has_pass.add(i)
            rows.append({"index": i, "wt": wt, "mut": a, "soluble_dLL_site": dll,
                         "top5": is_top5, "passed": passed,
                         "pass_main": pass_main, "pass_top5": pass_top5})
    n_total = len(rows)
    stats = {
        "n_candidates_total": int(n_total),
        "n_tier1_passed": int(n_pass),
        "n_tier1_blocked": int(n_total - n_pass),
        "n_pass_by_dLL_ge_-0.05": int(n_pass_main),
        "n_pass_top5_only_dLL_ge_-0.20": int(n_pass_top5),
        "thresholds": {"main_delta_LL": TIER1_DELTA_MAIN, "top5_delta_LL": TIER1_DELTA_TOP5,
                       "top5_definition": "5 highest SolubleMPNN amino-acid log-probs at that site"},
        "n_positions_with_passing_candidate": int(len(pos_has_pass)),
    }
    return rows, stats


# ---------------------------------------------------------------------------
# Greedy redesign
# ---------------------------------------------------------------------------

def _tie_pi_bonus(wt_pi, cur_pi, new_pi):
    """Small secondary preference only for exact objective ties: move pI toward
    [7,8.5] (0 = no preference)."""
    if wt_pi < PI_LO:
        return -max(0.0, new_pi - cur_pi)
    if cur_pi > PI_HI:
        return max(0.0, cur_pi - new_pi)
    if new_pi < PI_LO:
        return new_pi - PI_LO
    return 0.0


def _cand_rank_key(r, wt_pi, cur_pi):
    # minimize CDR R_LSE_A_scaf (primary); tie by CDR H_NO_A (companion)
    return (round(float(r["dR_LSE_A_scaf_cdr"]), 6),
            round(float(r["dH_NO_A_scaf_cdr"]), 6),
            -_tie_pi_bonus(wt_pi, cur_pi, float(r["pI_after"])),
            int(r["index"]), AA_ORDER.index(r["mut"]))


def _best_admissible(recs, wt_pi, cur_pi):
    pool = [r for r in recs if r["admissible"]]
    if not pool:
        return None
    return sorted(pool, key=lambda x: _cand_rank_key(x, wt_pi, cur_pi))[0]


def _rank_admissible(recs, wt_pi, cur_pi):
    pool = [r for r in recs if r["admissible"]]
    return sorted(pool, key=lambda x: _cand_rank_key(x, wt_pi, cur_pi))


def scan_candidates(st, mut_mask, used, cdr_mask, prior, medians, wt_pi, cur_pi,
                    seq_cur, r0c, r0w, tier1_rows, allowed, pos_subset,
                    return_states=False):
    """Exact admissibility scan for Tier-1-passing candidates at pos_subset.

    v6.3 order of filters: Tier-1 SolubleMPNN gate -> pI guard -> mutator
    heavy-atom distance >=2.0A -> CDR all-7-phase non-worsening (dR_c <= +0.005)
    + CDR primary R_LSE_A_scaf strictly lowered -> whole-Fv R_LSE_A_scaf guard
    (non-increase, dR_LSE_A <= 0).
    """
    t1map = {(int(r["index"]), str(r["mut"])): r for r in tier1_rows if r["passed"]}
    recs = []
    counts = {"n_positions_scanned": 0, "n_substitutions_scanned": 0,
              "n_tier1_blocked": 0, "n_pI_blocked": 0, "n_clash_blocked": 0,
              "n_cdr_evaluated": 0, "n_cdr_phase_blocked": 0,
              "n_obj_not_lowered": 0, "n_cdr_ok": 0,
              "n_whole_evaluated": 0, "n_whole_guard_blocked": 0,
              "n_admissible": 0}
    blocked_t1, blocked_pi, blocked_clash = [], [], []
    aa_cur = [str(r["aa1"]) for r in st["recs"]]
    for i in pos_subset:
        i = int(i)
        if i in used:
            continue
        if aa_cur[i] != str(st["recs"][i]["aa1"]):
            continue
        rec = st["recs"][i]
        wt = aa_cur[i]
        counts["n_positions_scanned"] += 1
        for a in allowed:
            if a == wt:
                continue
            counts["n_substitutions_scanned"] += 1
            t1 = t1map.get((i, a))
            if t1 is None:
                counts["n_tier1_blocked"] += 1
                blocked_t1.append({"index": i, "wt": wt, "mut": a})
                continue
            m = {"chain": str(rec["chain"]), "resseq": int(rec["resseq"]),
                 "icode": str(rec.get("icode", "")), "wt": wt, "mut": a,
                 "index": int(i)}
            seq2 = list(seq_cur)
            seq2[i] = a
            seq2s = "".join(seq2)
            pI2 = pi_bio(seq2s)
            if not pi_guard_ok(wt_pi, cur_pi, pI2):
                counts["n_pI_blocked"] += 1
                blocked_pi.append({"index": int(i), "chain": str(rec["chain"]),
                                   "resseq": int(rec["resseq"]), "wt": wt, "mut": a,
                                   "pI_after": float(pI2)})
                continue
            st2, aud = e6.mutate_structure(st, [m])
            mind = float(aud[0]["min_heavy_distance_to_other_residue_A"])
            if mind < 2.0 - 1e-12:
                counts["n_clash_blocked"] += 1
                blocked_clash.append({"index": int(i), "chain": str(rec["chain"]),
                                      "resseq": int(rec["resseq"]), "wt": wt, "mut": a,
                                      "min_heavy_distance_A": mind})
                continue
            ex2 = e6.exposure_v61(st2)
            fc = e6.v63_fields(st2, prior, env=ENV, cap_c_term=CAP_C_TERM,
                               center_mask=cdr_mask, expo=ex2)
            rc = e6.standardize_scaffold(e6.stick_dict(fc), medians["cdr"], prior)
            dc = dR_dict(rc, r0c)
            phase_ok = all(dc[p] <= PHASE_SLACK + 1e-12 for p in PHASES)
            obj_ok = dc["R_LSE_A"] <= -TOL
            cdr_ok = bool(phase_ok and obj_ok)
            counts["n_cdr_evaluated"] += 1
            if not phase_ok:
                counts["n_cdr_phase_blocked"] += 1
            if not obj_ok:
                counts["n_obj_not_lowered"] += 1
            if cdr_ok:
                counts["n_cdr_ok"] += 1
            out = {
                "index": int(i), "chain": str(rec["chain"]), "resseq": int(rec["resseq"]),
                "icode": str(rec.get("icode", "")), "wt": wt, "mut": a,
                "pI_after": float(pI2),
                "min_heavy_distance_A": float(mind),
                "soluble_dLL_site": float(t1["soluble_dLL_site"]),
                "soluble_top5": bool(t1["top5"]),
                "H_NO_A_scaf_cdr_after": float(rc["H_NO_A_scaf"]),
                "R_LSE_A_scaf_cdr_after": float(rc["R_LSE_A_scaf"]),
                "dH_NO_A_scaf_cdr": float(dc["H_NO_A"]),
                "dR_LSE_A_scaf_cdr": float(dc["R_LSE_A"]),
                "cdr_phase_ok": bool(phase_ok), "cdr_obj_ok": bool(obj_ok),
                "cdr_ok": bool(cdr_ok),
            }
            for sn in ["A", "B", "C"]:
                out[f"R_LSE_{sn}_scaf_cdr_after"] = float(rc[f"R_LSE_{sn}_scaf"])
                out[f"H_NO_{sn}_scaf_cdr_after"] = float(rc[f"H_NO_{sn}_scaf"])
                out[f"P_fail_{sn}_scaf_cdr_after"] = float(rc[f"P_fail_{sn}_scaf"])
                out[f"dR_LSE_{sn}_scaf_cdr"] = float(dc[f"R_LSE_{sn}"])
                out[f"dH_NO_{sn}_scaf_cdr"] = float(dc[f"H_NO_{sn}"])
            for p in PHASES:
                out[f"R_{p}_scaf_cdr"] = float(rc[f"R_{p}_scaf"])
                out[f"dR_{p}_scaf_cdr"] = float(dc[p])
            whole_ok = False
            if cdr_ok:
                fw = e6.v63_fields(st2, prior, env=ENV, cap_c_term=CAP_C_TERM, expo=ex2)
                rw = e6.standardize_scaffold(e6.stick_dict(fw), medians["whole"], prior)
                dw = dR_dict(rw, r0w)
                whole_ok = bool(dw["R_LSE_A"] <= TOL)
                counts["n_whole_evaluated"] += 1
                if not whole_ok:
                    counts["n_whole_guard_blocked"] += 1
                out["H_NO_A_scaf_whole_after"] = float(rw["H_NO_A_scaf"])
                out["dH_NO_A_scaf_whole"] = float(dw["H_NO_A"])
                out["R_LSE_A_scaf_whole_after"] = float(rw["R_LSE_A_scaf"])
                out["dR_LSE_A_scaf_whole"] = float(dw["R_LSE_A"])
                for sn in ["A", "B", "C"]:
                    out[f"dR_LSE_{sn}_scaf_whole"] = float(dw[f"R_LSE_{sn}"])
                    out[f"dH_NO_{sn}_scaf_whole"] = float(dw[f"H_NO_{sn}"])
                for p in PHASES:
                    out[f"dR_{p}_scaf_whole"] = float(dw[p])
                    out[f"R_{p}_scaf_whole_after"] = float(rw[f"R_{p}_scaf"])
            admissible = bool(cdr_ok and whole_ok)
            out["whole_ok"] = bool(whole_ok)
            out["admissible"] = admissible
            if admissible:
                counts["n_admissible"] += 1
                if return_states:
                    out["_st2"] = st2
                    out["_ex2"] = ex2
                    out["_rc2"] = rc
                    out["_rw2"] = rw
                    out["_seq2"] = seq2s
            recs.append(out)
    return recs, counts, blocked_t1, blocked_pi, blocked_clash


def _candidate_public(recs, n=12):
    keep = ["index", "chain", "resseq", "icode", "wt", "mut", "pI_after",
            "min_heavy_distance_A", "soluble_dLL_site", "soluble_top5",
            "H_NO_A_scaf_cdr_after", "R_LSE_A_scaf_cdr_after",
            "dH_NO_A_scaf_cdr", "dR_LSE_A_scaf_cdr", "dR_hyd_em_scaf_cdr",
            "dR_anion_scaf_cdr", "dR_self_em_scaf_cdr",
            "H_NO_A_scaf_whole_after", "R_LSE_A_scaf_whole_after",
            "dH_NO_A_scaf_whole", "dR_LSE_A_scaf_whole",
            "cdr_phase_ok", "cdr_obj_ok", "cdr_ok", "whole_ok", "admissible"]
    keep += [f"dR_{p}_scaf_cdr" for p in PHASES]
    keep += [f"R_{p}_scaf_cdr" for p in PHASES]
    keep += [f"dR_LSE_{sn}_scaf_cdr" for sn in ["A", "B", "C"]]
    keep += [f"dR_LSE_{sn}_scaf_whole" for sn in ["A", "B", "C"]]
    keep += [f"dH_NO_{sn}_scaf_cdr" for sn in ["A", "B", "C"]]
    return [{k: r.get(k) for k in keep} for r in recs[:n]]


def _strip_state(r):
    return {k: v for k, v in r.items() if not str(k).startswith("_")}


def _setup_ab(ab, sel_row):
    st0 = e6.load_structure(PDB_DIR / str(sel_row["model_file"]))
    rng = _ANN[ab]
    dm = domain_masks(st0, rng)
    cdr_mask = dm["cdr1"]
    ex0 = e6.exposure_v61(st0)
    mut_mask, minfo, _ = mutable_mask_info(st0, rng, ex0["s_surf"], ex0["is_disulfide"], ex0)
    wt_seq = "".join(str(r["aa1"]) for r in st0["recs"])
    nch = n_chains_of(st0)
    wt_pi = pi_bio(wt_seq)
    r0c, r0w = eval_state(st0, ex0, cdr_mask, _MEDIANS, _PRIOR)
    template = mpnn.template_from_st(st0, name=str(ab))
    template_ok = bool(mpnn.template_ok(template, wt_seq) and mpnn.template_matches_wt(template, wt_seq))
    return st0, rng, dm, cdr_mask, ex0, mut_mask, minfo, wt_seq, nch, wt_pi, r0c, r0w, template, template_ok


def greedy_worker(ab, sel_row):
    t0 = time.time()
    try:
        (st0, rng, dm, cdr_mask, ex0, mut_mask, minfo, wt_seq, nch, wt_pi,
         r0c, r0w, template, template_ok) = _setup_ab(ab, sel_row)
        if not template_ok:
            raise RuntimeError("MPNN template sequence order mismatch")
        model = _MODELS["soluble"]
        allowed = list(ALLOWED_BASE) + (list(ALLOWED_KR) if wt_pi < PI_LO else [])
        wt_risk = risk_flat(r0c, r0w)
        st, ex, rc, rw = st0, ex0, r0c, r0w
        cur_pi = wt_pi
        seq_cur = wt_seq
        used = set()
        muts = []
        traj = []
        for step in range(1, MAX_MUT + 1):
            lp = mpnn.seq_site_logprobs(model, template, seq_cur, SEED)
            t1rows, t1stats = tier1_evaluate(lp, seq_cur, mut_mask, used, allowed)
            pass_pos = sorted({int(r["index"]) for r in t1rows if r["passed"]},
                              key=lambda i: (-float(ex0["s_surf"][i]), i))
            recs, all_bcounts = [], None
            bpi, bcl, bt1 = [], [], []
            n_batches = 0
            shortlisted = []
            for start in range(0, len(pass_pos), TOP_K_POS):
                batch = pass_pos[start:start + TOP_K_POS]
                if not batch:
                    continue
                r_b, c_b, bt1_b, bpi_b, bcl_b = scan_candidates(
                    st, mut_mask, used, cdr_mask, _PRIOR, _MEDIANS, wt_pi, cur_pi,
                    seq_cur, rc, rw, t1rows, allowed, batch, return_states=True)
                n_batches += 1
                shortlisted.extend(batch)
                recs.extend(r_b)
                bt1.extend(bt1_b); bpi.extend(bpi_b); bcl.extend(bcl_b)
                for k, v in c_b.items():
                    if all_bcounts is None:
                        all_bcounts = dict(c_b)
                        break
                if all_bcounts is not None and all_bcounts is not c_b:
                    # aggregate all count keys (max/unique handled below)
                    pass
                if _best_admissible(recs, wt_pi, cur_pi) is not None:
                    break
            # recompute aggregate counts exactly from the accumulated records
            agg = {"n_positions_scanned": int(len(shortlisted)),
                   "n_positions_available": int(len(pass_pos)),
                   "n_substitutions_scanned": int(sum(1 for r in t1rows if r["index"] in set(shortlisted))),
                   "n_tier1_blocked": int(len(bt1)),
                   "n_pI_blocked": int(len(bpi)),
                   "n_clash_blocked": int(len(bcl)),
                   "n_cdr_evaluated": int(len(recs)),
                   "n_cdr_phase_blocked": int(sum(1 for r in recs if not r["cdr_phase_ok"])),
                   "n_obj_not_lowered": int(sum(1 for r in recs if not r["cdr_obj_ok"])),
                   "n_cdr_ok": int(sum(1 for r in recs if r["cdr_ok"])),
                   "n_whole_evaluated": int(sum(1 for r in recs if r.get("dH_NO_A_scaf_whole") is not None)),
                   "n_whole_guard_blocked": int(sum(1 for r in recs if r["cdr_ok"] and not r["whole_ok"])),
                   "n_admissible": int(sum(1 for r in recs if r["admissible"])),
                   "n_batches_scanned": int(n_batches),
                   "shortlist_top_k_positions": int(TOP_K_POS),
                   "shortlist_rule": ("Tier-1-passing candidates at top-exposed mutable positions "
                                      "(WT s_cont desc, batches of TOP_K_POS); extend in rank order only "
                                      "when no admissible mutation is found; exact full-field evaluation "
                                      "for every Tier-1-passing substitution at shortlisted positions")}
            agg.update(t1stats)
            adm_ranked = _rank_admissible(recs, wt_pi, cur_pi)
            best = adm_ranked[0] if adm_ranked else None
            payload = {
                "step": int(step),
                "state": {"cdr_R_LSE_A_scaf": float(rc["R_LSE_A_scaf"]),
                          "cdr_R_LSE_B_scaf": float(rc["R_LSE_B_scaf"]),
                          "cdr_R_LSE_C_scaf": float(rc["R_LSE_C_scaf"]),
                          "cdr_H_NO_A_scaf": float(rc["H_NO_A_scaf"]),
                          "cdr_P_fail_A_scaf": float(rc["P_fail_A_scaf"]),
                          "whole_R_LSE_A_scaf": float(rw["R_LSE_A_scaf"]),
                          "whole_H_NO_A_scaf": float(rw["H_NO_A_scaf"]),
                          "pI_bio": float(cur_pi)},
                "tier1": t1stats,
                "counts": agg,
                "shortlist_positions": [int(i) for i in shortlisted],
                "n_tier1_blocked_examples": bt1[:8],
                "n_pI_blocked_examples": bpi[:8],
                "n_clash_blocked_examples": bcl[:5],
                "best_candidates": _candidate_public(adm_ranked + sorted(
                    [r for r in recs if not r["admissible"]],
                    key=lambda x: (x["dR_LSE_A_scaf_cdr"], x["dH_NO_A_scaf_cdr"], x["index"])), 12),
                "chosen": (_strip_state(best) if best is not None else None),
                "stop_reason": (None if best is not None else "no admissible Tier-1-passing lowering mutation in full available scan"),
                "n_batches_scanned": int(n_batches),
            }
            traj.append(payload)
            if best is None:
                _log(f"Phase3 v63 {ab} step {step}: STOP no admissible; scanned {agg['n_positions_scanned']}/{agg['n_positions_available']} pos, "
                     f"Tier1 pass {t1stats['n_tier1_passed']}/{t1stats['n_candidates_total']}, pIblock={agg['n_pI_blocked']}, "
                     f"phaseblock={agg['n_cdr_phase_blocked']}, wholeblock={agg['n_whole_guard_blocked']}")
                break
            m = {"chain": best["chain"], "resseq": int(best["resseq"]), "icode": best["icode"],
                 "wt": best["wt"], "mut": best["mut"]}
            st = best["_st2"]; ex = best["_ex2"]; rc = best["_rc2"]; rw = best["_rw2"]
            seq_cur = best["_seq2"]; cur_pi = float(best["pI_after"])
            used.add(int(best["index"]))
            muts.append(m)
            _log(f"Phase3 v63 {ab} step {step}/{MAX_MUT}: {best['chain']}:{best['wt']}{best['resseq']}{best['mut']} "
                 f"pI {wt_pi:.2f}->{cur_pi:.2f} dR_LSE_A {best['dR_LSE_A_scaf_cdr']:.4f} "
                 f"dH_NO_A {best['dH_NO_A_scaf_cdr']:.4f} Sol_dLL {best['soluble_dLL_site']:.3f} "
                 f"adm={agg['n_admissible']}/{agg['n_cdr_evaluated']}eval; state R_LSE_A {rc['R_LSE_A_scaf']:.3f}")
        final_seq = seq_cur
        final_risk = risk_flat(rc, rw)
        out = {
            "antibody": ab, "status": "ok", "n_mut": int(len(muts)),
            "mutations": muts, "wt_seq": wt_seq, "final_seq": final_seq,
            "wt_risk": wt_risk, "final_risk": final_risk,
            "delta": {k: float(final_risk[k] - wt_risk[k]) for k in wt_risk},
            "n_mutable": int(mut_mask.sum()), "mask_counts": minfo,
            "mutable_mask_detail": [
                {"index": int(i), "chain": str(st0["recs"][i]["chain"]),
                 "resseq": int(st0["recs"][i]["resseq"]), "wt": str(st0["recs"][i]["aa1"]),
                 "s_cont_wt": float(ex0["s_surf"][i]),
                 "region": ("CDR-flank" if dm["five_flank"][i] else "framework")}
                for i in np.where(mut_mask)[0]],
            "pI": {"wt_bio": float(wt_pi), "wt_hh": float(hh_pi(wt_seq, nch)),
                   "final_bio": float(cur_pi), "final_hh": float(hh_pi(final_seq, nch)),
                   "rule": "Biopython IsoelectricPoint(VH+VL); exact HH pI reported too",
                   "wt_in_sweet_spot": bool(PI_LO <= wt_pi <= PI_HI),
                   "final_in_sweet_spot": bool(PI_LO <= cur_pi <= PI_HI)},
            "allowed_substitutions": allowed,
            "tier1_gate": {"model": "SolubleMPNN v_48_020", "delta_LL_main": TIER1_DELTA_MAIN,
                           "delta_LL_top5": TIER1_DELTA_TOP5,
                           "protocol": "per-state single forward, full [L,21] log-softmax, paired decoder noise seed 101; dLL_site = logp(mut)-logp(wt); pass if dLL_site>=-0.05 or (mut in top-5 AAs at site and dLL_site>=-0.20)"},
            "trajectory": traj, "design_method": "greedy_pI_guarded",
            "seconds": float(time.time() - t0),
        }
        return out
    except Exception as exc:
        import traceback
        return {"antibody": ab, "status": "error", "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(), "seconds": float(time.time() - t0)}


def stage_redesign(workers=4, only=""):
    t0 = time.time()
    sel = pd.read_csv(SELECTED_PATH)
    abs_list = list(sel["antibody"])
    if only:
        abs_list = [a for a in abs_list if a in set(only.split(","))]
    _log(f"Phase3 v63 redesign START: {len(abs_list)} antibodies; Tier-1 SolubleMPNN site gate, greedy, pI guard, top-{TOP_K_POS} shortlist")
    rows = {str(r["antibody"]): r for r in sel.to_dict("records")}
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(str(PRIOR_PATH), str(MEDIANS_PATH), True)) as ex:
        futs = {ex.submit(greedy_worker, ab, rows[ab]): ab for ab in abs_list}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            if r.get("status") == "ok":
                _log(f"Phase3 v63 greedy DONE {r['antibody']}: n_mut={r['n_mut']} "
                     f"dR_LSE_A={r['delta'].get('cdr_R_LSE_A_scaf', float('nan')):.4f} "
                     f"dH_NO_A={r['delta'].get('cdr_H_NO_A_scaf', float('nan')):.4f} "
                     f"pI {r['pI']['wt_bio']:.2f}->{r['pI']['final_bio']:.2f} ({r['seconds']:.1f}s)")
            else:
                _log(f"Phase3 v63 greedy ERROR {r['antibody']}: {r.get('error')}")
    results = sorted(results, key=lambda x: abs_list.index(x["antibody"]))
    TRAJ_GREEDY.write_text(json.dumps(results, indent=1), encoding="utf-8")
    ok = [r for r in results if r.get("status") == "ok"]
    counts = {str(k): sum(1 for r in ok if r["n_mut"] == k) for k in range(0, MAX_MUT + 1)}
    _log(f"Phase3 v63 greedy done in {time.time()-t0:.1f}s: ok={len(ok)}/{len(abs_list)} counts={counts} "
         f"stalled<3={[r['antibody'] for r in ok if r['n_mut'] < TARGET_MIN_MUT]}")
    return results


# ---------------------------------------------------------------------------
# Beam-6 fallback
# ---------------------------------------------------------------------------

def beam_worker(ab, sel_row, width=BEAM_WIDTH, branch=BEAM_BRANCH):
    t0 = time.time()
    try:
        (st0, rng, dm, cdr_mask, ex0, mut_mask, minfo, wt_seq, nch, wt_pi,
         r0c, r0w, template, template_ok) = _setup_ab(ab, sel_row)
        if not template_ok:
            raise RuntimeError("MPNN template sequence order mismatch")
        model = _MODELS["soluble"]
        allowed = list(ALLOWED_BASE) + (list(ALLOWED_KR) if wt_pi < PI_LO else [])
        front = [{"muts": [], "used": set(), "st": st0, "ex": ex0, "rc": r0c, "rw": r0w,
                  "pI": wt_pi, "seq": wt_seq, "path": []}]
        best_terminal = None
        level_log = []
        for depth in range(1, MAX_MUT + 1):
            nxt = {}
            n_scan = 0
            n_adm_total = 0
            for state in front:
                lp = mpnn.seq_site_logprobs(model, template, state["seq"], SEED)
                t1rows, t1stats = tier1_evaluate(lp, state["seq"], mut_mask, state["used"], allowed)
                pass_pos = sorted({int(r["index"]) for r in t1rows if r["passed"]},
                                  key=lambda i: (-float(ex0["s_surf"][i]), i))[:TOP_K_POS_BEAM]
                recs, counts, _bt1, _bpi, _bcl = scan_candidates(
                    state["st"], mut_mask, state["used"], cdr_mask, _PRIOR, _MEDIANS,
                    wt_pi, state["pI"], state["seq"], state["rc"], state["rw"],
                    t1rows, allowed, pass_pos, return_states=True)
                n_scan += counts["n_substitutions_scanned"]
                adm = _rank_admissible(recs, wt_pi, state["pI"])
                n_adm_total += len(adm)
                for r in adm[:branch]:
                    mk = (int(r["index"]), str(r["mut"]))
                    key = frozenset(set(state["used"]) | {int(r["index"])})
                    key2 = frozenset(tuple(sorted((k[0], k[1]) for k in (state.get("mutkeys", set()) | {mk}))))
                    child = {
                        "muts": state["muts"] + [{"chain": r["chain"], "resseq": int(r["resseq"]),
                                                   "icode": r["icode"], "wt": r["wt"], "mut": r["mut"]}],
                        "used": set(state["used"]) | {int(r["index"])},
                        "mutkeys": set(state.get("mutkeys", set())) | {mk},
                        "st": r["_st2"], "ex": r["_ex2"], "rc": r["_rc2"], "rw": r["_rw2"],
                        "pI": float(r["pI_after"]), "seq": r["_seq2"],
                        "path": state["path"] + [_strip_state(r)],
                    }
                    if key2 not in nxt or child["rc"]["R_LSE_A_scaf"] < nxt[key2]["rc"]["R_LSE_A_scaf"]:
                        nxt[key2] = child
            front = sorted(nxt.values(), key=lambda s: (s["rc"]["R_LSE_A_scaf"], s["rc"]["H_NO_A_scaf"],
                                                        s["rw"]["R_LSE_A_scaf"], -len(s["muts"]), s["seq"]))[:width]
            level_log.append({"depth": depth, "n_subs_scanned": int(n_scan),
                              "n_admissible_from_frontier": int(n_adm_total),
                              "n_unique_children": int(len(nxt)), "n_kept": int(len(front)),
                              "best_cdr_R_LSE_A_scaf": (float(front[0]["rc"]["R_LSE_A_scaf"]) if front else None),
                              "best_cdr_H_NO_A_scaf": (float(front[0]["rc"]["H_NO_A_scaf"]) if front else None)})
            if depth >= TARGET_MIN_MUT and front:
                best_terminal = front[0]
                break
            if not front:
                break
        if best_terminal is None:
            return {"antibody": ab, "status": "no_terminal", "beam_log": level_log,
                    "beam_width": int(width), "beam_branch_limit": int(branch),
                    "seconds": float(time.time() - t0)}
        st = best_terminal["st"]
        final_seq = best_terminal["seq"]
        final_risk = risk_flat(best_terminal["rc"], best_terminal["rw"])
        out = {
            "antibody": ab, "status": "ok", "n_mut": int(len(best_terminal["muts"])),
            "mutations": best_terminal["muts"], "wt_seq": wt_seq, "final_seq": final_seq,
            "wt_risk": risk_flat(r0c, r0w), "final_risk": final_risk,
            "delta": {k: float(final_risk[k] - risk_flat(r0c, r0w)[k]) for k in final_risk},
            "n_mutable": int(mut_mask.sum()), "mask_counts": minfo,
            "pI": {"wt_bio": float(wt_pi), "wt_hh": float(hh_pi(wt_seq, nch)),
                   "final_bio": float(best_terminal["pI"]),
                   "final_hh": float(hh_pi(final_seq, nch)),
                   "rule": "Bio.SeqUtils.IsoelectricPoint(VH+VL); exact HH pI reported too",
                   "wt_in_sweet_spot": bool(PI_LO <= wt_pi <= PI_HI),
                   "final_in_sweet_spot": bool(PI_LO <= best_terminal["pI"] <= PI_HI)},
            "allowed_substitutions": allowed,
            "trajectory": [{"step": k + 1, "chosen": rec,
                            "note": "beam-6 admissible path step (exact recomputation)"}
                           for k, rec in enumerate(best_terminal["path"])],
            "beam_log": level_log, "beam_width": int(width), "beam_branch_limit": int(branch),
            "design_method": "beam6_fallback",
            "mutable_mask_detail": [
                {"index": int(i), "chain": str(st0["recs"][i]["chain"]),
                 "resseq": int(st0["recs"][i]["resseq"]), "wt": str(st0["recs"][i]["aa1"]),
                 "s_cont_wt": float(ex0["s_surf"][i]),
                 "region": ("CDR-flank" if dm["five_flank"][i] else "framework")}
                for i in np.where(mut_mask)[0]],
            "seconds": float(time.time() - t0),
        }
        return out
    except Exception as exc:
        import traceback
        return {"antibody": ab, "status": "error", "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(), "seconds": float(time.time() - t0)}


def stage_beam(workers=2, width=BEAM_WIDTH):
    t0 = time.time()
    greedy = json.loads(TRAJ_GREEDY.read_text(encoding="utf-8"))
    sel = pd.read_csv(SELECTED_PATH)
    rows = {str(r["antibody"]): r for r in sel.to_dict("records")}
    stalled = [r["antibody"] for r in greedy if r.get("status") != "ok" or r.get("n_mut", 0) < TARGET_MIN_MUT]
    _log(f"Phase3 v63 beam fallback START: stalled={stalled}; width={width}, branch={BEAM_BRANCH}, shortlist={TOP_K_POS_BEAM}")
    beam_res = []
    if stalled:
        with ProcessPoolExecutor(max_workers=min(workers, len(stalled)), initializer=_init_worker,
                                 initargs=(str(PRIOR_PATH), str(MEDIANS_PATH), True)) as ex:
            futs = {ex.submit(beam_worker, ab, rows[ab], width, BEAM_BRANCH): ab for ab in stalled}
            for fut in as_completed(futs):
                ab = futs[fut]
                r = fut.result()
                beam_res.append(r)
                _log(f"Phase3 v63 beam {ab}: status={r.get('status')} n_mut={r.get('n_mut')} log={r.get('beam_log')} ({r.get('seconds', 0):.1f}s)")
    beam_res = sorted(beam_res, key=lambda x: stalled.index(x["antibody"]) if x["antibody"] in stalled else 999)
    TRAJ_BEAM.write_text(json.dumps(beam_res, indent=1), encoding="utf-8")
    bby = {r["antibody"]: r for r in beam_res}
    final = []
    for r in greedy:
        ab = r["antibody"]
        b = bby.get(ab)
        if r.get("status") == "ok" and r["n_mut"] < TARGET_MIN_MUT and b is not None:
            if b.get("status") == "ok" and b.get("n_mut", 0) >= TARGET_MIN_MUT:
                b["greedy_attempt"] = {"n_mut": r["n_mut"], "mutations": r["mutations"],
                                       "stop_reason": (r["trajectory"][-1].get("stop_reason") if r["trajectory"] else None),
                                       "delta": r["delta"], "pI": r["pI"]}
                b["n_mutable"] = r.get("n_mutable", b.get("n_mutable"))
                b["mask_counts"] = r.get("mask_counts", b.get("mask_counts"))
                b["mutable_mask_detail"] = r.get("mutable_mask_detail", b.get("mutable_mask_detail"))
                final.append(b)
                continue
            r["beam_attempt"] = b
            r["design_method"] = "greedy_only_no_3step_admissible_path"
        elif r.get("status") == "ok":
            r["design_method"] = "greedy_pI_guarded"
        final.append(r)
    final = sorted(final, key=lambda x: list(sel["antibody"]).index(x["antibody"]))
    TRAJ_FINAL.write_text(json.dumps(final, indent=1), encoding="utf-8")
    counts = {str(k): sum(1 for r in final if r.get("status") == "ok" and r["n_mut"] == k) for k in range(0, MAX_MUT + 1)}
    _log(f"Phase3 v63 beam/merge done in {time.time()-t0:.1f}s: counts={counts}; methods="
         f"{{r['antibody']: r.get('design_method') for r in final if r.get('design_method') != 'greedy_pI_guarded'}}")
    return final


# ---------------------------------------------------------------------------
# Audit utilities (independent of optimization)
# ---------------------------------------------------------------------------

def pdb_text_seq_renumber(st):
    lines = []
    ser = 1
    prev = None
    counters = {}
    for rec in st["recs"]:
        ch = str(rec["chain"])
        if prev is not None and ch != prev:
            lines.append("TER")
        prev = ch
        counters[ch] = counters.get(ch, 0) + 1
        rs = counters[ch]
        rn = str(rec["resname"])
        for nm, el, xyz in zip(rec["atom_names"], rec["atom_elements"], rec["atom_coords"]):
            nm = str(nm)
            name = (" " + nm) if len(nm) < 4 else nm
            lines.append(
                f"ATOM  {ser:5d} {name:<4s} {rn:>3s} {ch:1s}{rs:4d}{' ':1s}   "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{0.0:6.2f}          {str(el):>2s}")
            ser += 1
    lines += ["TER", "END"]
    return "\n".join(lines) + "\n"


def _atom_sap_v4(st, sasa_atom, R):
    coords = st["coords"]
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


def _top_sap_v4(res_sap, surf_mask):
    v = np.sort(res_sap[surf_mask])[::-1]
    k = max(3, int(math.ceil(0.10 * len(v)))) if len(v) else 0
    return float(v[:k].mean()) if k else 0.0


def _clash_audit(st, st0, muts):
    coords = np.asarray(st["coords"], float)
    res = np.asarray(st["atom_res"], int)
    chains = np.asarray(st["atom_chain"], dtype=object)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(2.0, output_type="ndarray")
    nbad = 0
    mind = float("inf")
    if len(pairs):
        for a, b in pairs:
            ra, rb = int(res[a]), int(res[b])
            if ra < 0 or rb < 0 or ra == rb:
                continue
            if chains[a] == chains[b] and abs(ra - rb) == 1:
                continue
            nbad += 1
            d = float(np.linalg.norm(coords[a] - coords[b]))
            mind = min(mind, d)
    mutated_idx = [i for i in range(min(len(st0["recs"]), len(st["recs"])))
                   if st0["recs"][i]["aa1"] != st["recs"][i]["aa1"]]
    sc_min = float("inf")
    sc_nbad = 0
    for i in mutated_idx:
        rec = st["recs"][i]
        names = rec["atom_names"]
        sc_mask = np.asarray([nm not in ("N", "CA", "C", "O", "OXT") for nm in names], bool)
        if not sc_mask.any():
            continue
        sc_xyz = np.asarray(rec["atom_coords"], float)[sc_mask]
        other_mask = res != i
        if other_mask.any():
            d = np.linalg.norm(sc_xyz[:, None, :] - coords[other_mask][None, :, :], axis=2)
            sc_min = min(sc_min, float(d.min()))
            sc_nbad += int((d < 2.0).sum())
    return {"n_nonbonded_pairs_lt_2A": int(nbad),
            "min_nonbonded_distance_A": (float(mind) if nbad else None),
            "mutated_sidechain_min_distance_A": (float(sc_min) if mutated_idx and sc_min < 1e9 else None),
            "mutated_sidechain_pairs_lt_2A": int(sc_nbad),
            "n_mutated_residues": int(len(mutated_idx))}


def stage_audit():
    t0 = time.time()
    _log("Phase3 v63 audit START: independent clash/SAP5-10/HH-pI/net-charge + v6.3 risk recompute, PDB export")
    final = json.loads(TRAJ_FINAL.read_text(encoding="utf-8"))
    sel = pd.read_csv(SELECTED_PATH).set_index("antibody")
    medians = json.loads(MEDIANS_PATH.read_text(encoding="utf-8"))
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    ann = cdr.annotate_all_jain()
    REDESIGN_PDB_DIR.mkdir(parents=True, exist_ok=True)
    rows, recomputed = [], []
    for r in final:
        ab = r["antibody"]
        model_file = str(sel.loc[ab, "model_file"])
        st0 = e6.load_structure(PDB_DIR / model_file)
        st = st0
        for m in r["mutations"]:
            st, _aud = e6.mutate_structure(st, [m])
        (REDESIGN_PDB_DIR / f"{ab}_wt.pdb").write_text(pdb_text_seq_renumber(st0), encoding="utf-8")
        (REDESIGN_PDB_DIR / f"{ab}_redesign.pdb").write_text(pdb_text_seq_renumber(st), encoding="utf-8")
        wt_seq = "".join(str(x["aa1"]) for x in st0["recs"])
        fin_seq = "".join(str(x["aa1"]) for x in st["recs"])
        assert wt_seq == r["wt_seq"], ab
        assert fin_seq == r["final_seq"], ab
        diff = [(i, wt_seq[i], fin_seq[i]) for i in range(len(wt_seq)) if wt_seq[i] != fin_seq[i]]
        assert len(diff) == r["n_mut"], (ab, len(diff), r["n_mut"])
        cm = domain_masks(st0, ann[ab])["cdr1"]
        ex0 = e6.exposure_v61(st0)
        rc0, rw0 = eval_state(st0, ex0, cm, medians, prior)
        ex1 = e6.exposure_v61(st)
        rc1, rw1 = eval_state(st, ex1, cm, medians, prior)
        flat0 = risk_flat(rc0, rw0); flat1 = risk_flat(rc1, rw1)
        for k in flat0:
            if r.get("status") == "ok":
                assert abs(flat0[k] - r["wt_risk"][k]) < 1e-5, (ab, k, flat0[k], r["wt_risk"][k])
                assert abs(flat1[k] - r["final_risk"][k]) < 1e-5, (ab, k, flat1[k], r["final_risk"][k])
        sasa0 = e6.sasa_structure(st0); sasa1 = e6.sasa_structure(st)
        surf0 = sasa0["rsasa"] >= 0.15; surf1 = sasa1["rsasa"] >= 0.15
        sap5_0 = _atom_sap_v4(st0, sasa0["atom_sasa"], 5.0); sap5_1 = _atom_sap_v4(st, sasa1["atom_sasa"], 5.0)
        sap10_0 = _atom_sap_v4(st0, sasa0["atom_sasa"], 10.0); sap10_1 = _atom_sap_v4(st, sasa1["atom_sasa"], 10.0)
        SAP5_0 = _top_sap_v4(sap5_0["residue_sap"], surf0); SAP5_1 = _top_sap_v4(sap5_1["residue_sap"], surf1)
        SAP10_0 = _top_sap_v4(sap10_0["residue_sap"], surf0); SAP10_1 = _top_sap_v4(sap10_1["residue_sap"], surf1)
        nch = n_chains_of(st)
        pI_bio_0 = pi_bio(wt_seq); pI_bio_1 = pi_bio(fin_seq)
        pI_hh_0 = hh_pi(wt_seq, nch); pI_hh_1 = hh_pi(fin_seq, nch)
        q_hh_0 = hh_charge(wt_seq, 7.4, nch); q_hh_1 = hh_charge(fin_seq, 7.4, nch)
        cl0 = _clash_audit(st0, st0, []); cl1 = _clash_audit(st, st0, r["mutations"])
        d = {k: float(flat1[k] - flat0[k]) for k in flat0}
        row = {
            "antibody": ab, "n_flags": int(sel.loc[ab, "n_flags"]), "model_file": model_file,
            "n_mut": int(r["n_mut"]),
            "mutations": ",".join(f"{m['chain']}:{m['wt']}{m['resseq']}{m['mut']}" for m in r["mutations"]),
            "design_method": r.get("design_method", "greedy_pI_guarded"),
            "n_mutable": int(r.get("n_mutable", np.nan)),
            "cdr_R_LSE_A_scaf_before": flat0["cdr_R_LSE_A_scaf"],
            "cdr_R_LSE_A_scaf_after": flat1["cdr_R_LSE_A_scaf"],
            "cdr_dR_LSE_A_scaf": d["cdr_R_LSE_A_scaf"],
            "cdr_H_NO_A_scaf_before": flat0["cdr_H_NO_A_scaf"],
            "cdr_H_NO_A_scaf_after": flat1["cdr_H_NO_A_scaf"],
            "cdr_dH_NO_A_scaf": d["cdr_H_NO_A_scaf"],
            "cdr_P_fail_A_scaf_before": flat0["cdr_P_fail_A_scaf"],
            "cdr_P_fail_A_scaf_after": flat1["cdr_P_fail_A_scaf"],
            "cdr_dP_fail_A_scaf": flat1["cdr_P_fail_A_scaf"] - flat0["cdr_P_fail_A_scaf"],
            "whole_R_LSE_A_scaf_before": flat0["whole_R_LSE_A_scaf"],
            "whole_R_LSE_A_scaf_after": flat1["whole_R_LSE_A_scaf"],
            "whole_dR_LSE_A_scaf": d["whole_R_LSE_A_scaf"],
            "whole_H_NO_A_scaf_before": flat0["whole_H_NO_A_scaf"],
            "whole_H_NO_A_scaf_after": flat1["whole_H_NO_A_scaf"],
            "whole_dH_NO_A_scaf": d["whole_H_NO_A_scaf"],
            "whole_P_fail_A_scaf_before": flat0["whole_P_fail_A_scaf"],
            "whole_P_fail_A_scaf_after": flat1["whole_P_fail_A_scaf"],
            "whole_dP_fail_A_scaf": flat1["whole_P_fail_A_scaf"] - flat0["whole_P_fail_A_scaf"],
            "pI_wt": pI_bio_0, "pI_mut": pI_bio_1, "d_pI": pI_bio_1 - pI_bio_0,
            "pI_hh_wt": pI_hh_0, "pI_hh_mut": pI_hh_1, "d_pI_hh": pI_hh_1 - pI_hh_0,
            "net_charge_wt": q_hh_0, "net_charge_mut": q_hh_1, "d_net_charge": q_hh_1 - q_hh_0,
            "pI_final_in_sweet_spot": bool(PI_LO <= pI_bio_1 <= PI_HI),
            "pI_wt_in_sweet_spot": bool(PI_LO <= pI_bio_0 <= PI_HI),
            "sap_R5_wt": SAP5_0, "sap_R5_mut": SAP5_1, "sap_dR5": SAP5_1 - SAP5_0,
            "sap_R10_wt": SAP10_0, "sap_R10_mut": SAP10_1, "sap_dR10": SAP10_1 - SAP10_0,
            "sap_raw5_wt": sap5_0["score"], "sap_raw5_mut": sap5_1["score"],
            "sap_raw10_wt": sap10_0["score"], "sap_raw10_mut": sap10_1["score"],
            "clash_nonbonded_pairs_wt": cl0["n_nonbonded_pairs_lt_2A"],
            "clash_nonbonded_pairs_mut": cl1["n_nonbonded_pairs_lt_2A"],
            "clash_min_nonbonded_mut_A": cl1["min_nonbonded_distance_A"],
            "mutated_sidechain_min_distance_A": cl1["mutated_sidechain_min_distance_A"],
            "mutated_sidechain_pairs_lt_2A": cl1["mutated_sidechain_pairs_lt_2A"],
        }
        for p in PHASES:
            row[f"cdr_R_{p}_scaf_before"] = flat0[f"cdr_R_{p}_scaf"]
            row[f"cdr_R_{p}_scaf_after"] = flat1[f"cdr_R_{p}_scaf"]
            row[f"cdr_dR_{p}_scaf"] = d[f"cdr_R_{p}_scaf"]
            row[f"whole_R_{p}_scaf_before"] = flat0[f"whole_R_{p}_scaf"]
            row[f"whole_R_{p}_scaf_after"] = flat1[f"whole_R_{p}_scaf"]
            row[f"whole_dR_{p}_scaf"] = d[f"whole_R_{p}_scaf"]
        for sn in ["A", "B", "C"]:
            row[f"cdr_R_LSE_{sn}_scaf_before"] = flat0[f"cdr_R_LSE_{sn}_scaf"]
            row[f"cdr_R_LSE_{sn}_scaf_after"] = flat1[f"cdr_R_LSE_{sn}_scaf"]
            row[f"cdr_dR_LSE_{sn}_scaf"] = d[f"cdr_R_LSE_{sn}_scaf"]
            row[f"cdr_H_NO_{sn}_scaf_before"] = flat0[f"cdr_H_NO_{sn}_scaf"]
            row[f"cdr_H_NO_{sn}_scaf_after"] = flat1[f"cdr_H_NO_{sn}_scaf"]
            row[f"cdr_dH_NO_{sn}_scaf"] = d[f"cdr_H_NO_{sn}_scaf"]
            row[f"cdr_P_fail_{sn}_scaf_before"] = flat0[f"cdr_P_fail_{sn}_scaf"]
            row[f"cdr_P_fail_{sn}_scaf_after"] = flat1[f"cdr_P_fail_{sn}_scaf"]
            row[f"cdr_dP_fail_{sn}_scaf"] = flat1[f"cdr_P_fail_{sn}_scaf"] - flat0[f"cdr_P_fail_{sn}_scaf"]
            row[f"whole_R_LSE_{sn}_scaf_before"] = flat0[f"whole_R_LSE_{sn}_scaf"]
            row[f"whole_R_LSE_{sn}_scaf_after"] = flat1[f"whole_R_LSE_{sn}_scaf"]
            row[f"whole_dR_LSE_{sn}_scaf"] = d[f"whole_R_LSE_{sn}_scaf"]
            row[f"whole_H_NO_{sn}_scaf_before"] = flat0[f"whole_H_NO_{sn}_scaf"]
            row[f"whole_H_NO_{sn}_scaf_after"] = flat1[f"whole_H_NO_{sn}_scaf"]
            row[f"whole_dH_NO_{sn}_scaf"] = d[f"whole_H_NO_{sn}_scaf"]
            row[f"whole_P_fail_{sn}_scaf_before"] = flat0[f"whole_P_fail_{sn}_scaf"]
            row[f"whole_P_fail_{sn}_scaf_after"] = flat1[f"whole_P_fail_{sn}_scaf"]
        # per-step Tier-1 evidence
        tr = r.get("trajectory", [])
        dlls = []
        for stp in tr:
            ch = stp.get("chosen")
            if ch is not None and ch.get("soluble_dLL_site") is not None:
                dlls.append(float(ch["soluble_dLL_site"]))
        row["tier1_soluble_dLL_site_min"] = (min(dlls) if dlls else None)
        row["tier1_soluble_dLL_site_sum"] = (sum(dlls) if dlls else None)
        row["tier1_top5_only_count"] = int(sum(1 for stp in tr if stp.get("chosen") is not None
                                                and not (float(stp["chosen"].get("soluble_dLL_site", 0)) >= -0.05)))
        rows.append(row)
        rr = dict(r)
        rr["audit"] = {"clash": cl1, "sap": {"R5_wt": SAP5_0, "R5_mut": SAP5_1, "R10_wt": SAP10_0, "R10_mut": SAP10_1},
                       "pI_bio": [pI_bio_0, pI_bio_1], "pI_hh": [pI_hh_0, pI_hh_1],
                       "net_charge_hh": [q_hh_0, q_hh_1], "recomputed": True}
        recomputed.append(rr)
        _log(f"Phase3 v63 audit {ab}: n_mut={r['n_mut']} dR_LSE_A={d['cdr_R_LSE_A_scaf']:.4f} "
             f"dH_NO_A={d['cdr_H_NO_A_scaf']:.4f} pI {pI_bio_0:.2f}->{pI_bio_1:.2f} "
             f"Q {q_hh_0:.2f}->{q_hh_1:.2f} SAP5 {SAP5_0:.2f}->{SAP5_1:.2f} clash={cl1['n_nonbonded_pairs_lt_2A']}")
    df = pd.DataFrame(rows)
    df.to_csv(DESTICK_CSV, index=False)
    TRAJ_FINAL.write_text(json.dumps(recomputed, indent=1), encoding="utf-8")
    _log(f"Phase3 v63 audit done in {time.time()-t0:.1f}s: rows={len(df)}")
    return df


def stage_mpnn(workers=4):
    t0 = time.time()
    final = json.loads(TRAJ_FINAL.read_text(encoding="utf-8"))
    sel = pd.read_csv(SELECTED_PATH).set_index("antibody")
    templates = {}
    for r in final:
        if r.get("status") != "ok":
            continue
        ab = r["antibody"]
        st0 = e6.load_structure(PDB_DIR / str(sel.loc[ab, "model_file"]))
        t = mpnn.template_from_st(st0, name=ab)
        assert mpnn.template_ok(t, r["wt_seq"]), ab
        templates[ab] = t
    _log(f"Phase3 v63 independent MPNN audit START: {len(final)} antibodies, vanilla + soluble, paired noise seed {SEED}")
    audit = mpnn.run_mpnn_audit(final, REDESIGN_PDB_DIR, MPNN_JSON, MPNN_CSV, workers=workers,
                                seeds=(SEED,), templates=templates)
    per = pd.DataFrame(audit["per_antibody"])
    pv = per[per["model"] == "vanilla"]; ps = per[per["model"] == "soluble"]
    _log(f"Phase3 v63 MPNN audit done in {time.time()-t0:.1f}s: vanilla mean dLL/res={pv['dLL_per_res'].mean():.4f} "
         f"(n>-0.15={int((pv['dLL_per_res']>-0.15).sum())}/20); soluble mean dLL/res={ps['dLL_per_res'].mean():.4f} "
         f"(n>=0={int((ps['dLL_per_res']>=0).sum())}/20); mut-site mean vanilla={pv['mut_site_mean_dLL'].mean():.4f} "
         f"soluble={ps['mut_site_mean_dLL'].mean():.4f}")
    return audit


# ---------------------------------------------------------------------------
# Summary / Gate-9
# ---------------------------------------------------------------------------

def stage_summary():
    t0 = time.time()
    df = pd.read_csv(DESTICK_CSV)
    med = json.loads(MEDIANS_PATH.read_text(encoding="utf-8"))
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    sel = pd.read_csv(SELECTED_PATH)
    cohort = pd.read_csv(COHORT_PATH)
    final = json.loads(TRAJ_FINAL.read_text(encoding="utf-8"))
    greedy = json.loads(TRAJ_GREEDY.read_text(encoding="utf-8"))
    beam_res = json.loads(TRAJ_BEAM.read_text(encoding="utf-8")) if TRAJ_BEAM.exists() else []
    audit = json.loads(MPNN_JSON.read_text(encoding="utf-8")) if MPNN_JSON.exists() else None

    mpnn_info = {"status": "not_run"}
    if audit is not None:
        per = pd.DataFrame(audit["per_antibody"])
        pv = per[per["model"] == "vanilla"].set_index("antibody")
        ps = per[per["model"] == "soluble"].set_index("antibody")
        for tag, p in [("mpnn", pv), ("soluble", ps)]:
            for col in ["dLL_per_res", "dLL_sum", "mut_site_mean_dLL", "wt_mean_LL", "mut_mean_LL", "n_res", "n_seeds"]:
                if col in p.columns:
                    df[f"{tag}_{col}"] = df["antibody"].map(p[col])
        df.to_csv(DESTICK_CSV, index=False)
        vanilla_mean = float(pv["dLL_per_res"].mean()) if len(pv) else None
        soluble_mean = float(ps["dLL_per_res"].mean()) if len(ps) else None
        mpnn_info = {
            "status": audit.get("status", "ok"),
            "vanilla_mean_dLL_per_res": vanilla_mean,
            "soluble_mean_dLL_per_res": soluble_mean,
            "vanilla_dLL_sum_mean": float(pv["dLL_sum"].mean()) if len(pv) else None,
            "soluble_dLL_sum_mean": float(ps["dLL_sum"].mean()) if len(ps) else None,
            "vanilla_mut_site_mean_dLL": float(pv["mut_site_mean_dLL"].mean()) if len(pv) else None,
            "soluble_mut_site_mean_dLL": float(ps["mut_site_mean_dLL"].mean()) if len(ps) else None,
            "n_vanilla_dLL_per_res_gt_minus_0.15": int((pv["dLL_per_res"] > -0.15).sum()) if len(pv) else 0,
            "n_soluble_dLL_per_res_ge_0": int((ps["dLL_per_res"] >= 0).sum()) if len(ps) else 0,
            "vanilla_20_of_20_gt_minus_0.15": bool(len(pv) == 20 and (pv["dLL_per_res"] > -0.15).all()),
            "soluble_mean_ge_0": bool(soluble_mean is not None and soluble_mean >= 0.0),
            "n_scored_per_model": int(len(pv)),
            "noise_seeds": audit.get("noise_seeds"),
            "definition": ("mean over 20 antibodies of per-antibody mean per-residue LL(mut)-LL(WT); "
                           "LL = log p(native AA | backbone, paired decoder noise seed 101); WT and mutant share "
                           "the WT backbone and identical noise tensor; positive = mutant more native-like. "
                           "Vanilla ProteinMPNN was never used in optimization; SolubleMPNN is the Tier-1 model."),
        }
    else:
        mpnn_info = {"status": "not_run"}

    n = int(len(df))
    n_3to5 = int(((df["n_mut"] >= 3) & (df["n_mut"] <= 5)).sum())
    counts = {str(k): int((df["n_mut"] == k).sum()) for k in sorted(df["n_mut"].unique())}
    clash_zero = bool((df["clash_nonbonded_pairs_mut"].fillna(0) == 0).all()
                      and (df["mutated_sidechain_pairs_lt_2A"].fillna(0) == 0).all()
                      and (df["mutated_sidechain_min_distance_A"].dropna() >= 2.0).all())
    mean_pI_final = float(df["pI_mut"].mean()); mean_pI_wt = float(df["pI_wt"].mean())
    mean_pI_hh_final = float(df["pI_hh_mut"].mean()); mean_pI_hh_wt = float(df["pI_hh_wt"].mean())
    pI_mean_ok = bool(PI_LO <= mean_pI_final <= PI_HI)
    pI_mean_hh_ok = bool(PI_LO <= mean_pI_hh_final <= PI_HI)
    r_lowered = int((df["cdr_dR_LSE_A_scaf"] < -TOL).sum())
    hno_lowered = int((df["cdr_dH_NO_A_scaf"] < -TOL).sum())
    whole_ok_n = int(((df["whole_dR_LSE_A_scaf"] <= TOL)).sum())
    all_phase_ok = bool(all((df[f"cdr_dR_{p}_scaf"] <= PHASE_SLACK + TOL).all() for p in PHASES)) if n else False
    whole_phase_worse = int(sum((df[f"whole_dR_{p}_scaf"] > PHASE_SLACK + TOL).sum() for p in PHASES))
    cdr_phase_worse = int(sum((df[f"cdr_dR_{p}_scaf"] > PHASE_SLACK + TOL).sum() for p in PHASES))
    n_phase_strict_worse = int(sum((df[f"cdr_dR_{p}_scaf"] > TOL).sum() for p in PHASES))

    # step pI-guard and step-constraint verification from trajectories
    pi_guard_fail = []
    n_steps = 0
    n_whole_step_fail = 0
    n_phase_step_fail = 0
    n_obj_step_fail = 0
    for r in final:
        wt_pi = float(r["pI"]["wt_bio"]); cur = wt_pi
        for stp in r.get("trajectory", []):
            ch = stp.get("chosen")
            if ch is None:
                continue
            pnew = ch.get("pI_after")
            if pnew is None:
                continue
            n_steps += 1
            pnew = float(pnew)
            if not pi_guard_ok(wt_pi, cur, pnew):
                pi_guard_fail.append({"antibody": r["antibody"], "step": stp.get("step"),
                                      "pI_before": cur, "pI_after": pnew})
            cur = pnew
            if ch.get("dR_LSE_A_scaf_cdr", 0.0) > TOL:
                n_obj_step_fail += 1
            if any(ch.get(f"dR_{p}_scaf_cdr", 0.0) > PHASE_SLACK + TOL for p in PHASES):
                n_phase_step_fail += 1
            if ch.get("dR_LSE_A_scaf_whole", 0.0) > TOL:
                n_whole_step_fail += 1

    # Tier-1 aggregate counts
    agg = {"n_steps": 0, "n_candidates_total": 0, "n_tier1_passed": 0, "n_tier1_blocked": 0,
           "n_pass_by_dLL_ge_-0.05": 0, "n_pass_top5_only_dLL_ge_-0.20": 0,
           "n_pI_blocked": 0, "n_clash_blocked": 0, "n_cdr_evaluated": 0,
           "n_cdr_phase_blocked": 0, "n_obj_not_lowered": 0, "n_whole_guard_blocked": 0,
           "n_admissible": 0, "n_shortlisted_positions": 0, "n_positions_available": 0}
    tier1_steps = []
    for r in final:
        for stp in r.get("trajectory", []):
            t1 = stp.get("tier1"); cc = stp.get("counts") or {}
            if t1 is None:
                continue
            agg["n_steps"] += 1
            for k in ["n_candidates_total", "n_tier1_passed", "n_tier1_blocked",
                      "n_pass_by_dLL_ge_-0.05", "n_pass_top5_only_dLL_ge_-0.20"]:
                agg[k] += int(t1.get(k, 0))
            for k in ["n_pI_blocked", "n_clash_blocked", "n_cdr_evaluated", "n_cdr_phase_blocked",
                      "n_obj_not_lowered", "n_whole_guard_blocked", "n_admissible"]:
                agg[k] += int(cc.get(k, 0))
            agg["n_shortlisted_positions"] += int(cc.get("n_positions_scanned", 0))
            agg["n_positions_available"] += int(cc.get("n_positions_available", 0))
            tier1_steps.append({"antibody": r["antibody"], "step": stp.get("step"),
                                "state_pI": (stp.get("state") or {}).get("pI_bio"),
                                "tier1": t1, "counts": cc,
                                "chosen": ({"wt": stp["chosen"]["wt"], "mut": stp["chosen"]["mut"],
                                            "chain": stp["chosen"]["chain"], "resseq": stp["chosen"]["resseq"],
                                            "soluble_dLL_site": stp["chosen"].get("soluble_dLL_site"),
                                            "soluble_top5": stp["chosen"].get("soluble_top5")}
                                           if stp.get("chosen") else None)})
    TIER1_JSON.write_text(json.dumps({
        "status": "ok", "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "SolubleMPNN v_48_020", "noise_seed": SEED,
        "exact_protocol": ("one SolubleMPNN forward per optimization state on the current backbone "
                           "(WT N,CA,C,O; mutator only replaces side chains) with current sequence and decoder "
                           "noise seed 101; full [L,21] log-softmax; dLL_site=logp(mut)-logp(wt) from the same "
                           "forward; top-5 = five highest-probability amino acids at the site (WT included if "
                           "applicable); pass iff dLL_site>=-0.05 OR (mut in top5 AND dLL_site>=-0.20). "
                           "Tier-1 is only a guidance filter; ranking objective is CDR R_LSE_A_scaf (primary), H_NO_A_scaf companion."),
        "thresholds": {"main_delta_LL": TIER1_DELTA_MAIN, "top5_delta_LL": TIER1_DELTA_TOP5},
        "aggregate_counts": agg,
        "per_step": tier1_steps,
        "note": ("Candidate scan per step was capped at top-exposed mutable positions with Tier-1-passing "
                 f"substitutions (TOP_K_POS={TOP_K_POS}, beam TOP_K_POS_BEAM={TOP_K_POS_BEAM}); rank by WT exposure, "
                 "extend in order until at least one admissible move is found; exact full-field evaluation for every "
                 "Tier-1-passing substitution at shortlisted positions. All accepted mutations are exact."),
    }, indent=1), encoding="utf-8")

    counts_greedy = {str(k): sum(1 for r in greedy if r.get("status") == "ok" and r["n_mut"] == k) for k in range(0, MAX_MUT + 1)}
    stalled = [r["antibody"] for r in greedy if r.get("status") != "ok" or r.get("n_mut", 0) < TARGET_MIN_MUT]
    below = df.loc[df["n_mut"] < TARGET_MIN_MUT, ["antibody", "n_mut", "design_method"]].to_dict("records")
    below_reason = []
    for r in final:
        if r.get("n_mut", 0) < TARGET_MIN_MUT:
            s0 = {"antibody": r["antibody"], "n_mut": r["n_mut"], "design_method": r.get("design_method"),
                  "stop_reason": None, "greedy_stop_reason": None, "beam_log": r.get("beam_log")}
            if r.get("trajectory"):
                s0["stop_reason"] = r["trajectory"][-1].get("stop_reason")
                s0["last_step_counts"] = r["trajectory"][-1].get("counts")
                s0["first_step_admissible"] = r["trajectory"][0].get("counts", {}).get("n_admissible")
            ga = r.get("greedy_attempt")
            if ga:
                s0["greedy_stop_reason"] = ga.get("stop_reason")
            ba = r.get("beam_attempt")
            if ba is not None:
                s0["beam_attempt_status"] = ba.get("status")
            below_reason.append(s0)

    gate_criteria = {
        "G1_20_of_20_redesigned_3_to_5_muts": bool(n == 20 and n_3to5 == 20),
        "G2_zero_clashes_lt_2A": bool(clash_zero),
        "G3_mean_final_pI_in_7.0_8.5": bool(pI_mean_ok),
        "G4_cdr_R_LSE_A_scaf_lowered_20_of_20": bool(r_lowered == 20 and n == 20),
        "G5_soluble_mean_dLL_per_res_ge_0": bool(mpnn_info.get("soluble_mean_ge_0", False)),
        "G6_vanilla_20_of_20_dLL_per_res_gt_minus_0.15": bool(mpnn_info.get("vanilla_20_of_20_gt_minus_0.15", False)),
        "G7_whole_R_LSE_A_scaf_guard_20_of_20": bool(whole_ok_n == 20 and n == 20),
        "G8_cdr_all7_phases_nonworsening_20_of_20": bool(all_phase_ok),
        "G9_step_pI_guard_no_violations": bool(len(pi_guard_fail) == 0),
    }
    gate_pass = bool(all(gate_criteria.values()))
    gate = {
        "gate9_criteria": gate_criteria,
        "G1_detail": {"n_rows": n, "n_with_3_to_5": n_3to5, "counts": counts, "below_3": below,
                      "below_3_reasons": below_reason, "greedy_counts": counts_greedy, "stalled_greedy": stalled},
        "G2_detail": {"n_nonbonded_pairs_total": int(df["clash_nonbonded_pairs_mut"].sum()),
                      "min_mutated_sidechain_distance_A": float(df["mutated_sidechain_min_distance_A"].min()),
                      "n_mutated_sidechain_pairs_lt_2A_total": int(df["mutated_sidechain_pairs_lt_2A"].sum()),
                      "clash_nonbonded_pairs_wt_total": int(df["clash_nonbonded_pairs_wt"].sum())},
        "G3_detail": {"pI_method": "Bio.SeqUtils.IsoelectricPoint on concatenated VH+VL; exact HH pI cross-check",
                      "pI_wt_mean": mean_pI_wt, "pI_final_mean": mean_pI_final,
                      "pI_hh_wt_mean": mean_pI_hh_wt, "pI_hh_final_mean": mean_pI_hh_final,
                      "pI_hh_mean_in_7.0_8.5": pI_mean_hh_ok,
                      "min_final_pI": float(df["pI_mut"].min()), "max_final_pI": float(df["pI_mut"].max()),
                      "min_final_pI_hh": float(df["pI_hh_mut"].min()), "max_final_pI_hh": float(df["pI_hh_mut"].max()),
                      "n_final_pI_inside_7.0_8.5": int(df["pI_final_in_sweet_spot"].sum()),
                      "n_wt_pI_inside_7.0_8.5": int(df["pI_wt_in_sweet_spot"].sum()),
                      "n_pI_guard_fail_steps": int(len(pi_guard_fail)), "pI_guard_failures": pi_guard_fail[:20]},
        "G4_detail": {"n_cdr_R_LSE_A_lowered": r_lowered,
                      "n_cdr_H_NO_A_lowered_companion": hno_lowered,
                      "mean_dR_LSE_A_scaf_cdr": float(df["cdr_dR_LSE_A_scaf"].mean()),
                      "median_dR_LSE_A_scaf_cdr": float(df["cdr_dR_LSE_A_scaf"].median()),
                      "worst_dR_LSE_A_scaf_cdr": float(df["cdr_dR_LSE_A_scaf"].max()),
                      "mean_dH_NO_A_scaf_cdr": float(df["cdr_dH_NO_A_scaf"].mean()),
                      "median_dH_NO_A_scaf_cdr": float(df["cdr_dH_NO_A_scaf"].median()),
                      "mean_dP_fail_A_scaf_cdr": float(df["cdr_dP_fail_A_scaf"].mean()),
                      "mean_dR_LSE_B_scaf_cdr": float(df["cdr_dR_LSE_B_scaf"].mean()),
                      "mean_dR_LSE_C_scaf_cdr": float(df["cdr_dR_LSE_C_scaf"].mean()),
                      "mean_dR_LSE_A_scaf_whole": float(df["whole_dR_LSE_A_scaf"].mean()),
                      "n_whole_guard_ok": whole_ok_n,
                      "all_cdr_7_phases_nonworsening_final": all_phase_ok,
                      "n_cdr_phase_worsened_final": cdr_phase_worse,
                      "n_cdr_phase_strict_worsened_final": n_phase_strict_worse,
                      "phase_slack": PHASE_SLACK},
        "G5_detail": mpnn_info,
        "G6_detail": mpnn_info,
        "G7_detail": {"n_whole_R_LSE_A_guard_ok": whole_ok_n,
                      "n_whole_step_guard_fail": int(n_whole_step_fail),
                      "whole_R_LSE_A_scaf_wt_mean": float(df["whole_R_LSE_A_scaf_before"].mean()),
                      "whole_R_LSE_A_scaf_mut_mean": float(df["whole_R_LSE_A_scaf_after"].mean()),
                      "mean_whole_dR_LSE_A_scaf": float(df["whole_dR_LSE_A_scaf"].mean()),
                      "n_whole_H_NO_A_decreased": int((df["whole_dH_NO_A_scaf"] < 0).sum()),
                      "n_whole_phase_worsened_final": whole_phase_worse},
        "G8_detail": {"phase_keys": PHASES,
                      "phase_slack": PHASE_SLACK,
                      "n_cdr_phase_worsened_final": cdr_phase_worse,
                      "n_step_phase_fail": int(n_phase_step_fail),
                      "n_step_obj_fail": int(n_obj_step_fail)},
        "G9_detail": {"n_steps_checked": int(n_steps), "n_violations": int(len(pi_guard_fail)),
                      "violations": pi_guard_fail[:20]},
        "verdict": "PASS" if gate_pass else "FAIL",
        "verdict_note": ("All Gate-9 criteria satisfied." if gate_pass else
                         "Gate-9 FAIL on: " + ", ".join([k for k, v in gate_criteria.items() if not v]) + ". No rule was relaxed."),
    }

    v63_before_after = {
        "cdr_R_LSE_A_scaf_wt_mean": float(df["cdr_R_LSE_A_scaf_before"].mean()),
        "cdr_R_LSE_A_scaf_mut_mean": float(df["cdr_R_LSE_A_scaf_after"].mean()),
        "cdr_mean_dR_LSE_A_scaf": float(df["cdr_dR_LSE_A_scaf"].mean()),
        "cdr_median_dR_LSE_A_scaf": float(df["cdr_dR_LSE_A_scaf"].median()),
        "cdr_worst_dR_LSE_A_scaf": float(df["cdr_dR_LSE_A_scaf"].max()),
        "cdr_H_NO_A_scaf_wt_mean": float(df["cdr_H_NO_A_scaf_before"].mean()),
        "cdr_H_NO_A_scaf_mut_mean": float(df["cdr_H_NO_A_scaf_after"].mean()),
        "cdr_mean_dH_NO_A_scaf": float(df["cdr_dH_NO_A_scaf"].mean()),
        "cdr_median_dH_NO_A_scaf": float(df["cdr_dH_NO_A_scaf"].median()),
        "cdr_worst_dH_NO_A_scaf": float(df["cdr_dH_NO_A_scaf"].max()),
        "cdr_P_fail_A_scaf_wt_mean": float(df["cdr_P_fail_A_scaf_before"].mean()),
        "cdr_P_fail_A_scaf_mut_mean": float(df["cdr_P_fail_A_scaf_after"].mean()),
        "whole_R_LSE_A_scaf_wt_mean": float(df["whole_R_LSE_A_scaf_before"].mean()),
        "whole_R_LSE_A_scaf_mut_mean": float(df["whole_R_LSE_A_scaf_after"].mean()),
        "whole_mean_dR_LSE_A_scaf": float(df["whole_dR_LSE_A_scaf"].mean()),
        "whole_H_NO_A_scaf_wt_mean": float(df["whole_H_NO_A_scaf_before"].mean()),
        "whole_H_NO_A_scaf_mut_mean": float(df["whole_H_NO_A_scaf_after"].mean()),
        "whole_mean_dH_NO_A_scaf": float(df["whole_dH_NO_A_scaf"].mean()),
        "n_cdr_R_LSE_A_decreased": r_lowered,
        "n_cdr_H_NO_A_decreased": hno_lowered,
        "n_whole_R_LSE_A_decreased": int((df["whole_dR_LSE_A_scaf"] < 0).sum()),
        "n_whole_H_NO_A_decreased": int((df["whole_dH_NO_A_scaf"] < 0).sum()),
        "n_cdr_any_phase_increased_final": cdr_phase_worse,
        "n_cdr_any_phase_strictly_increased_final": n_phase_strict_worse,
        "n_whole_any_phase_increased_final": whole_phase_worse,
        "set_deltas_cdr_mean": {sn: {"dR_LSE": float(df[f"cdr_dR_LSE_{sn}_scaf"].mean()),
                                     "dH_NO": float(df[f"cdr_dH_NO_{sn}_scaf"].mean())} for sn in ["A", "B", "C"]},
    }

    summary = {
        "phase": "ECHO v6.3 Phase 3: Tier-1 SolubleMPNN x Tier-2 pI-guarded de-sticking redesign + independent audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "primary_model": {"environment": ENV, "protonation": PROT_MODE, "cap_c_term": CAP_C_TERM,
                          "R_foot": e6.R_FOOT, "dr": e6.DR, "tau": e6.TAU, "A_bur_patch": e6.A_BUR_PATCH,
                          "phases": PHASES, "sets": e6.SETS,
                          "aggregator": "PRIMARY R_LSE_A_scaf = LogSumExp over Set A {anion,hyd_em,self_em}; H_NO_A_scaf (Noisy-OR, z0=0) companion",
                          "note": "v6.3 primary spec: PBS_74 pH7.4 I0.15 T298.15, HH, cap_c_term=True, R_foot=7.5, dr=2.0, tau=1.0, A_bur_patch=640, self=patch-to-patch"},
        "selection": {
            "rule": ("all 137 Jain Fv scored whole+CDR with PBS_74 HH cap_c_term=True v6.3 fields; label-free cohort medians "
                     "over 137 per phase/domain; among n_flags=high_risk_count>=2, rank by CDR R_LSE_A_scaf desc, "
                     "tie CDR H_NO_A_scaf desc, then whole R_LSE_A_scaf desc, then antibody; top 20"),
            "n_selected": 20, "n_cohort": int(len(cohort)),
            "n_flagged_ge2": int((cohort["n_flags"] >= 2).sum()),
            "cohort_scaffold_medians": med, "selected20": list(sel["antibody"]),
            "selected20_pI_bio": {str(r["antibody"]): float(r["pI_bio_wt"]) for r in sel.to_dict("records")},
            "selected20_cdr_R_LSE_A_scaf": {str(r["antibody"]): float(r["cdr_R_LSE_A_scaf"]) for r in sel.to_dict("records")},
        },
        "redesign": {
            "objective": "minimize CDR R_LSE_A_scaf = LogSumExp(R_anion_scaf, R_hyd_em_scaf, R_self_em_scaf) - log(3) (primary); H_NO_A_scaf companion reported",
            "constraints": ("CDR all-7-phase R_c_scaf non-worsening within tolerance (dR_c <= +0.005); CDR primary "
                            "R_LSE_A_scaf strictly lowered (dR_LSE_A <= -1e-9); whole-Fv R_LSE_A_scaf guard (non-increase <= +1e-9); "
                            "mutator heavy-atom min distance >=2.0 A; each position mutated at most once; 3-5 mutations target; "
                            "Tier-1 SolubleMPNN gate; pI guard per accepted step (Biopython IsoelectricPoint VH+VL)."),
            "allowed_substitutions": {"always": list(ALLOWED_BASE), "K_R_only_if_WT_pI_lt_7.0": list(ALLOWED_KR)},
            "mutable_mask_rule": ("WT v6.3 s_cont>0.25 AND WT not Cys/Pro/Gly AND not disulfide AND "
                                  "(framework outside all six CDR loops +/-1 OR +/-1 flank of CDR-H1/H2/L1/L2/L3 "
                                  "outside loops and outside CDR-H3 +/-1). CDR loops, H3 core and its +/-1 flanks locked."),
            "n_mutable_per_antibody": {str(r["antibody"]): int(r["n_mutable"]) for r in final if "n_mutable" in r},
            "mask_counts_per_antibody": {str(r["antibody"]): r.get("mask_counts") for r in final if r.get("mask_counts")},
            "tier1": {"model": "SolubleMPNN v_48_020", "main_dLL_site": TIER1_DELTA_MAIN,
                      "top5_dLL_site": TIER1_DELTA_TOP5,
                      "protocol": ("per-state SolubleMPNN forward on current backbone/sequence, noise seed 101, "
                                   "full [L,21] log-softmax; dLL_site = logp(mut)-logp(wt); pass iff dLL_site >= -0.05 "
                                   "OR (mut in top-5 AAs at site AND dLL_site >= -0.20); guidance filter only"),
                      "aggregate_counts": agg},
            "pI_guard": {"range": [PI_LO, PI_HI], "floor_margin_if_WT_below_7": PI_FLOOR_MARGIN,
                         "method": "Biopython IsoelectricPoint(VH+VL) for step guard; exact HH pI cross-check in audit",
                         "rule": ("WT pI>=7: every step stays >=7.0; current>8.5 must not increase; current in [7,8.5] "
                                  "may not jump above 8.5. WT pI<7: only pI >= WT-0.10 floor, no forced upward step; "
                                  "K/R allowed; pI capped <=8.5 for target range."),
                         "WT_inside_count": int(df["pI_wt_in_sweet_spot"].sum()),
                         "WT_outside_count": int((~df["pI_wt_in_sweet_spot"]).sum()),
                         "final_inside_count": int(df["pI_final_in_sweet_spot"].sum())},
            "greedy": (f"each step: Tier-1 SolubleMPNN site gate -> pI guard -> clash -> exact v6.3 CDR fields -> "
                       f"all-7-phase non-worsening (<=+0.005) + CDR R_LSE_A lowering -> whole R_LSE_A guard; shortlist = "
                       f"Tier-1-passing candidates at top-{TOP_K_POS} exposed mutable positions, extended in exposure order "
                       f"if no admissible move; best admissible by Delta R_LSE_A_scaf(CDR), tie Delta H_NO_A_scaf; up to 5 steps."),
            "beam_fallback": (f"for greedy stalled <3: admissible beam search width={BEAM_WIDTH}, branch={BEAM_BRANCH}, "
                              f"per-state shortlist TOP_K_POS_BEAM={TOP_K_POS_BEAM}, depth<=5, stop at first terminal depth>=3; "
                              f"same admissibility rule; best terminal by CDR R_LSE_A_scaf."),
            "n_mutations_total": int(df["n_mut"].sum()), "n_mut_counts": counts,
            "n_3_to_5": n_3to5, "n_below_3": int((df["n_mut"] < 3).sum()),
            "below_3_detail": below_reason,
            "methods": {str(r["antibody"]): r.get("design_method") for r in final},
        },
        "audit": {
            "independent_components": ["all-heavy-atom clash geometry", "v4/v5 legacy all-heavy-atom SAP 5A & 10A",
                                       "exact HH pI & net charge pH 7.4 on VH+VL", "Biopython IsoelectricPoint pI",
                                       "ProteinMPNN vanilla & soluble v_48_020 per-residue log-likelihood"],
            "SAP_definition": ("v4/v5: h=+1 C/S, -1 N/O; field=sum h exp(-(d/2.5)^2) d<R; SAP_i=(1-exposure_i)*max(field_i,0); "
                               "residue sum; mean of top max(3,ceil(10% surface residues)) with rsasa>=0.15; SASA 92-pt"),
            "clash_definition": ("non-bonded heavy-atom pairs in different residues excluding sequential neighbours within a chain; "
                                 "<2.0 A flagged; also mutated sidechain heavy atoms vs all other residues"),
            "charge_definition": "exact HH net charge at pH 7.4 = sum hh_charge_sidechain + 2 N-termini + 2 C-termini (VH+VL)",
            "pI_definition": "Biopython IsoelectricPoint(VH+VL) primary + exact HH pI bisection cross-check",
            "mpnn": mpnn_info,
            "v63_before_after": v63_before_after,
            "SAP_summary": {
                "SAP_R5_wt_mean": float(df["sap_R5_wt"].mean()), "SAP_R5_mut_mean": float(df["sap_R5_mut"].mean()),
                "n_SAP_R5_improved": int((df["sap_dR5"] < 0).sum()),
                "SAP_R10_wt_mean": float(df["sap_R10_wt"].mean()), "SAP_R10_mut_mean": float(df["sap_R10_mut"].mean()),
                "n_SAP_R10_improved": int((df["sap_dR10"] < 0).sum())},
            "pI_summary": {
                "pI_wt_mean": mean_pI_wt, "pI_mut_mean": mean_pI_final,
                "pI_hh_wt_mean": mean_pI_hh_wt, "pI_hh_mut_mean": mean_pI_hh_final,
                "n_final_inside": int(df["pI_final_in_sweet_spot"].sum()),
                "n_wt_inside": int(df["pI_wt_in_sweet_spot"].sum()),
                "max_abs_pI_bio_vs_hh_final": float((df["pI_mut"] - df["pI_hh_mut"]).abs().max())},
            "charge_summary": {
                "net_charge_wt_mean": float(df["net_charge_wt"].mean()),
                "net_charge_mut_mean": float(df["net_charge_mut"].mean()),
                "mean_d_net_charge": float(df["d_net_charge"].mean()),
                "n_net_charge_decreased": int((df["d_net_charge"] < 0).sum())},
            "step_pI_guard": {"n_steps_checked": int(n_steps), "n_violations": int(len(pi_guard_fail)),
                              "n_step_obj_fail": int(n_obj_step_fail),
                              "n_step_phase_fail": int(n_phase_step_fail),
                              "n_whole_step_guard_fail": int(n_whole_step_fail)},
        },
        "gate9": gate,
        "outputs": ["phase3_jain137_v63_selected.csv", "phase3_scaffold_medians_v63.json", "phase3_selected20_v63.csv",
                    "phase3_trajectories_greedy_v63.json", "phase3_trajectories_beam_v63.json", "phase3_trajectories_final_v63.json",
                    "phase3_tier1_gate_v63.json", "phase3_desticking_v63.csv", "phase3_mpnn_audit_v63.json",
                    "phase3_mpnn_per_residue_v63.csv", "phase3_summary.json", "redesign_pdbs/"],
        "caveats": [
            "Redesign is in the v6.3 coarse-grained bead/chemical-potential model (R_foot=7.5, dr=2.0, A_bur_patch=640, patch-to-patch self term; deterministic e4 sidechain placement); not experimental developability.",
            "Tier-1 SolubleMPNN is a guidance filter only; ranking objective is CDR R_LSE_A_scaf (Set A LogSumExp, primary), H_NO_A_scaf is companion.",
            "CDR single-phase constraint allows a +0.005 z tolerance (zero meaningful worsening); every accepted mutation is exact.",
            "Candidate exact evaluation is shortlisted to top-exposed mutable positions; every accepted mutation is exact; see redesign.greedy and phase3_tier1_gate_v63.json.",
            "CDR annotations are echo5_cdr.annotate_all_jain conserved-motif locator; only 62/137 have SAbDab ground truth.",
            "pI guard uses Biopython IsoelectricPoint(VH+VL); exact HH pI is reported as cross-check; cap_c_term=True is the v6.3 primary spec.",
        ],
    }
    (RES / "phase3_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    _log(f"Phase3 v63 summary: verdict={gate['verdict']} criteria={gate_criteria}; mean dR_LSE_A={df.cdr_dR_LSE_A_scaf.mean():.4f}; "
         f"mean dH_NO_A={df.cdr_dH_NO_A_scaf.mean():.4f}; mean pI={mean_pI_final:.3f}; mean HH pI={mean_pI_hh_final:.3f}; counts={counts}; "
         f"vanilla mean={mpnn_info.get('vanilla_mean_dLL_per_res')}; soluble mean={mpnn_info.get('soluble_mean_dLL_per_res')}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cohort", "redesign", "beam", "audit", "mpnn", "summary", "all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--width", type=int, default=BEAM_WIDTH)
    args = ap.parse_args()
    if args.stage == "cohort":
        stage_cohort(args.workers)
    elif args.stage == "redesign":
        stage_redesign(args.workers, args.only)
    elif args.stage == "beam":
        stage_beam(min(2, args.workers), args.width)
    elif args.stage == "audit":
        stage_audit()
    elif args.stage == "mpnn":
        stage_mpnn(args.workers)
    elif args.stage == "summary":
        stage_summary()
    elif args.stage == "all":
        stage_cohort(args.workers)
        stage_redesign(args.workers, args.only)
        stage_beam(min(2, args.workers), args.width)
        stage_audit()
        stage_mpnn(args.workers)
        stage_summary()
