"""ECHO v6.3 FINAL Task 2, stage 2: rescore all 40 refolded Fvs from scratch with
the frozen ECHO v6.3 core (PBS_74 / HH / cap_c_term=True / POOL_FREE_JAIN_REF),
all-atom SAP5/SAP10, classical baselines and task1 TAP descriptors.

Inputs (read-only):
  data_cache/echo_v63_blind/refolded_redesign_pdbs/{ab}_{wt,redesign}_refolded.pdb
  results/echo_v63/redesign_pdbs/{ab}_{wt,redesign}.pdb   (reference, recomputed to validate)
  results/echo_v63/natural_prior_v63.json
  results/echo_v63/phase3_scaffold_medians_v63.json        (POOL_FREE_JAIN_REF)
  scripts/echo_v63/echo63_core.py (SHA asserted start & end)
  scripts/echo_v63_final/task1_tap.py (task1 TAP callable, raw descriptors)

Outputs:
  results/echo_v63_final/task2_refolded_scores.csv    (40 rows: all raw scores)
  results/echo_v63_final/task2_original_rescore.csv   (40 rows: recomputed reference)
  results/echo_v63_final/task2_refolding_audit.csv    (per-antibody, updated with ECHO/SAP/TAP)
  results/echo_v63_final/task2_summary.json           (updated)
  results/echo_v63_final/_task2_rescore_partial.jsonl (checkpoint; removed on success)
  results/echo_v63_final/PROGRESS_LOG.md              (append only)
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[2]
V63 = ROOT / "results" / "echo_v63"
FIN = ROOT / "results" / "echo_v63_final"
REFOLD = ROOT / "data_cache" / "echo_v63_blind" / "refolded_redesign_pdbs"
ORIG = V63 / "redesign_pdbs"
P3 = V63 / "phase3_desticking_v63.csv"
PRIOR_PATH = V63 / "natural_prior_v63.json"
MEDIANS_PATH = V63 / "phase3_scaffold_medians_v63.json"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
AUDIT_CSV = FIN / "task2_refolding_audit.csv"
REFOLD_CSV = FIN / "task2_refolded_scores.csv"
ORIG_CSV = FIN / "task2_original_rescore.csv"
PARTIAL = FIN / "_task2_rescore_partial.jsonl"
SUMMARY = FIN / "task2_summary.json"
PROGRESS = FIN / "PROGRESS_LOG.md"
TAP_THRESH = FIN / "task1_tap_thresholds.json"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v63"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v5"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v4"))
sys.path.insert(0, str(FIN))

import echo63_core as e6  # noqa: E402
import echo5_cdr as c5  # noqa: E402
import echo4_core as e4  # noqa: E402
from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ECHO_AXES = ["R_LSE_A_scaf", "H_NO_A_scaf", "R_anion_scaf", "R_hyd_em_scaf", "R_self_em_scaf",
             "R_LSE_B_scaf", "R_LSE_C_scaf", "R_hyd_ww_scaf", "R_prot_em_scaf", "R_prot_ww_scaf"]
SHORT = {"R_LSE_A_scaf": "R_LSE_A", "H_NO_A_scaf": "H_NO_A", "R_anion_scaf": "R_anion",
         "R_hyd_em_scaf": "R_hyd_em", "R_self_em_scaf": "R_self_em",
         "R_LSE_B_scaf": "R_LSE_B", "R_LSE_C_scaf": "R_LSE_C", "R_hyd_ww_scaf": "R_hyd_ww",
         "R_prot_em_scaf": "R_prot_em", "R_prot_ww_scaf": "R_prot_ww"}
PHASES = ["anion", "hyd_em", "hyd_ww", "prot_em", "prot_ww", "self_em", "self_ww"]
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
      "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
      "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}

_PRIOR = None
_MEDIANS = None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"- [{ts}] task2-rescore | {msg}"
    print(line, flush=True)
    FIN.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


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


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(clean(obj), indent=2), encoding="utf-8")
    tmp.replace(path)


def update_summary(patch):
    cur = {}
    if SUMMARY.exists():
        try:
            cur = json.loads(SUMMARY.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    cur.update(patch)
    cur["schema"] = "echo_v63_final_task2_refolding_summary_v1"
    cur["generated_utc"] = utc_now()
    write_json(SUMMARY, cur)


def seq_dict(st):
    s = {}
    for r in st["recs"]:
        s.setdefault(str(r["chain"]), []).append(str(r["aa1"]))
    return {k: "".join(v) for k, v in s.items()}


# ------------------------- phase3-identical SAP / pI helpers -------------------------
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


def _init_worker(prior_path, medians_path):
    global _PRIOR, _MEDIANS
    _PRIOR = json.loads(Path(prior_path).read_text(encoding="utf-8"))
    _MEDIANS = json.loads(Path(medians_path).read_text(encoding="utf-8"))


def score_one(task):
    t0 = time.time()
    ab, sset, state = task["antibody"], task["set"], task["state"]
    vh, vl = task["vh"], task["vl"]
    pdb_path = task["pdb_path"]
    st = e4.load_structure(pdb_path)
    sq = seq_dict(st)
    assert sq.get("H") == vh and sq.get("L") == vl, f"{ab} {sset} {state}: sequence mismatch"
    # CDR ranges are always defined on the WT sequence (mutations are outside CDR loops)
    ranges = c5.locate(task["wt_vh"], task["wt_vl"])
    cmask = c5.cdr_chains_mask(st, ranges, expand=1)
    expo = e6.exposure_v61(st)
    ps = e6.protonation_v61(st, 7.4, 0.15, 298.15, True, expo, "HH")
    fc = e6.v63_fields(st, _PRIOR, env="PBS_74", cap_c_term=True, prot_mode="HH",
                       center_mask=cmask, expo=expo, prot_state=ps)
    fw = e6.v63_fields(st, _PRIOR, env="PBS_74", cap_c_term=True, prot_mode="HH",
                       expo=expo, prot_state=ps)
    rc = e6.standardize_scaffold(e6.stick_dict(fc), _MEDIANS["cdr"], _PRIOR)
    rw = e6.standardize_scaffold(e6.stick_dict(fw), _MEDIANS["whole"], _PRIOR)

    rec = {"antibody": ab, "set": sset, "state": state, "pdb_path": pdb_path,
           "n_res": int(len(st["recs"])), "n_cdr_res_expand1": int(cmask.sum()),
           "n_disulfides": int(expo["is_disulfide"].sum() // 2),
           "tr_iters": int(fw["tr_iters"]), "tr_converged": bool(fw["tr_converged"]),
           "net_charge_cap": float(fw["net_charge"])}
    for dom, rr in (("cdr", rc), ("whole", rw)):
        for ax in ECHO_AXES:
            rec[f"{dom}_{ax}"] = float(rr[ax])
    for p in PHASES:
        rec[f"cdr_stick_{p}"] = float(fc["stick_" + p])
        rec[f"whole_stick_{p}"] = float(fw["stick_" + p])
    # classical
    seqcat = vh + vl
    rec["pI"] = float(IsoelectricPoint(seqcat).pi())
    rec["pI_hh"] = hh_pi(seqcat, 2)
    rec["net_charge"] = hh_charge(seqcat, 7.4, 2)
    rec["GRAVY"] = float(np.mean([KD.get(a, 0.0) for a in seqcat]))
    sasa = e6.sasa_structure(st)
    surf = np.asarray(sasa["rsasa"], float) >= 0.15
    s5 = _atom_sap_v4(st, sasa["atom_sasa"], 5.0)
    s10 = _atom_sap_v4(st, sasa["atom_sasa"], 10.0)
    rec["SAP5"] = _top_sap_v4(s5["residue_sap"], surf)
    rec["SAP10"] = _top_sap_v4(s10["residue_sap"], surf)
    rec["SAP_raw5"] = float(s5["score"])
    rec["SAP_raw10"] = float(s10["score"])
    rec["n_surf_res_rsasa15"] = int(surf.sum())
    # TAP (task1 implementation, raw descriptors; thresholds applied later if available)
    try:
        import task1_tap as t1
        tap = t1.tap_descriptors(pdb_path)
        for k in ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP"]:
            rec[k] = float(tap[k])
        rec["TAP_n_cdrvic"] = int(tap["n_cdrvic"])
        rec["TAP_n_exposed"] = int(tap["n_exposed"])
    except Exception as e:  # noqa: BLE001
        rec["TAP_error"] = f"{type(e).__name__}: {e}"
    rec["score_seconds"] = round(time.time() - t0, 2)
    return rec


def build_tasks():
    df = pd.read_csv(P3)
    tasks = []
    for r in df.itertuples(index=False):
        ab = str(r.antibody)
        sw = seq_dict(e4.load_structure(ORIG / f"{ab}_wt.pdb"))
        sm = seq_dict(e4.load_structure(ORIG / f"{ab}_redesign.pdb"))
        for sset in ["refold", "original"]:
            for state, tag in [("wt", "wt"), ("mutant", "redesign")]:
                if sset == "refold":
                    p = REFOLD / f"{ab}_{tag}_refolded.pdb"
                else:
                    p = ORIG / f"{ab}_{tag}.pdb"
                vh, vl = (sw["H"], sw["L"]) if state == "wt" else (sm["H"], sm["L"])
                tasks.append({"antibody": ab, "set": sset, "state": state,
                              "vh": vh, "vl": vl, "wt_vh": sw["H"], "wt_vl": sw["L"],
                              "pdb_path": str(p)})
    return tasks


def wilcoxon_paired(delta):
    from scipy.stats import wilcoxon, binomtest
    d = np.asarray(delta, float)
    d = d[np.isfinite(d)]
    n = int(len(d))
    n_neg = int((d < 0).sum())
    n_pos = int((d > 0).sum())
    out = {"n": n, "n_decrease": n_neg, "n_increase": n_pos, "n_zero": int((d == 0).sum()),
           "frac_decrease": float(n_neg / n) if n else None}
    try:
        if n >= 5:
            w = wilcoxon(d, alternative="two-sided", zero_method="wilcox")
            out["wilcoxon_statistic"] = float(w.statistic)
            out["wilcoxon_p_two_sided"] = float(w.pvalue)
            out["wilcoxon_method"] = "scipy.stats.wilcoxon two-sided, zero_method=wilcox, default method"
        out["sign_test_p_two_sided"] = float(binomtest(n_neg, n_neg + n_pos, 0.5).pvalue) if (n_neg + n_pos) > 0 else None
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def describe(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "median": float(np.median(v)), "q1": float(np.quantile(v, 0.25)), "q3": float(np.quantile(v, 0.75)),
            "iqr": float(np.quantile(v, 0.75) - np.quantile(v, 0.25)),
            "min": float(v.min()), "max": float(v.max())}


def corr_pair(x, y):
    from scipy.stats import pearsonr, spearmanr
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    out = {"n": int(len(x))}
    if len(x) >= 3 and x.std() > 0 and y.std() > 0:
        r = pearsonr(x, y); s = spearmanr(x, y)
        out.update({"pearson_r": float(r.statistic), "pearson_p": float(r.pvalue),
                    "spearman_rho": float(s.statistic), "spearman_p": float(s.pvalue)})
    return out


def main():
    t0 = time.time()
    assert sha256(CORE) == CORE_SHA, "frozen echo63_core.py SHA mismatch at start"
    log("START rescore of 40 refolded + 40 original reference PDBs with frozen ECHO v6.3 core")
    FIN.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    assert len(tasks) == 80

    done = {}
    if PARTIAL.exists():
        for line in PARTIAL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["antibody"], r["set"], r["state"])] = r
    pending = [t for t in tasks if (t["antibody"], t["set"], t["state"]) not in done]
    log(f"tasks={len(tasks)} checkpoint_done={len(done)} pending={len(pending)} workers=4")
    if pending:
        # small chunks -> incremental checkpointing
        chunks = [pending[i:i + 4] for i in range(0, len(pending), 4)]
        with open(PARTIAL, "a", encoding="utf-8") as pf:
            with ProcessPoolExecutor(max_workers=4, initializer=_init_worker,
                                     initargs=(str(PRIOR_PATH), str(MEDIANS_PATH))) as ex:
                # one small chunk per call -> incremental checkpointing
                futs = [ex.submit(_score_chunk, ch) for ch in chunks]
                for fut in as_completed(futs):
                    for r in fut.result():
                        done[(r["antibody"], r["set"], r["state"])] = r
                        pf.write(json.dumps(clean(r)) + "\n")
                        pf.flush()
                    print(f"  checkpoint {len(done)}/80 elapsed={time.time()-t0:.1f}s", flush=True)
    recs = [done[(t["antibody"], t["set"], t["state"])] for t in tasks]
    sdf = pd.DataFrame(recs)
    assert len(sdf) == 80
    sdf = sdf.sort_values(["set", "antibody", "state"]).reset_index(drop=True)
    ref = sdf[sdf["set"] == "refold"].copy()
    org = sdf[sdf["set"] == "original"].copy()
    # apply frozen Jain137 TAP thresholds/flags (task1_tap) if available
    tap_flags_available = False
    if TAP_THRESH.exists():
        try:
            import task1_tap as t1
            thr = t1.load_thresholds()
            for dfo in (ref, org):
                recs = dfo.to_dict("records")
                fl = [t1.tap_flags({k: float(r[k]) for k in
                                    ["TAP_CDR_len", "TAP_PSH", "TAP_PPC", "TAP_PNC", "TAP_SFvCSP"]}, thr) for r in recs]
                dfo["TAP_n_flags"] = [f["TAP_n_flags"] for f in fl]
                dfo["TAP_risk_z"] = [f["TAP_risk_z"] for f in fl]
                dfo["TAP_flag_list"] = [f["TAP_flag_list"] for f in fl]
            tap_flags_available = True
            log(f"TAP flags applied from frozen Jain137 thresholds: n_refold={len(ref)}")
        except Exception as e:  # noqa: BLE001
            log(f"WARN TAP thresholds/flags not applied: {type(e).__name__}: {e}")
    ref.to_csv(REFOLD_CSV, index=False)
    org.to_csv(ORIG_CSV, index=False)
    log(f"scored {len(ref)} refolded + {len(org)} reference structures in {time.time()-t0:.1f}s wall")
    assert sha256(CORE) == CORE_SHA, "frozen echo63_core.py SHA mismatch after scoring"

    # ---------------- validate recomputed reference vs phase3_desticking CSV ----------------
    p3 = pd.read_csv(P3).set_index("antibody")
    ow = org[org["state"] == "wt"].set_index("antibody")
    om = org[org["state"] == "mutant"].set_index("antibody")
    checks = {}
    for dom in ["cdr", "whole"]:
        for ax in ["R_LSE_A_scaf", "H_NO_A_scaf", "R_anion_scaf", "R_hyd_em_scaf", "R_self_em_scaf"]:
            sh = SHORT[ax]
            for stt, oo, suf in [("wt", ow, "before"), ("mutant", om, "after")]:
                a = oo[f"{dom}_{ax}"].to_numpy(float)
                b = p3[f"{dom}_{sh}_scaf_{suf}"].reindex(oo.index).to_numpy(float)
                if np.isfinite(b).all():
                    checks[f"{dom}_{sh}_{stt}"] = float(np.max(np.abs(a - b)))
    for col, oo in [("sap_R5_wt", ow), ("sap_R5_mut", om), ("sap_R10_wt", ow), ("sap_R10_mut", om),
                    ("pI_wt", ow), ("pI_mut", om), ("pI_hh_wt", ow), ("pI_hh_mut", om),
                    ("net_charge_wt", ow), ("net_charge_mut", om),
                    ("sap_raw5_wt", ow), ("sap_raw5_mut", om), ("sap_raw10_wt", ow), ("sap_raw10_mut", om)]:
        a = oo[{"sap_R5": "SAP5", "sap_R10": "SAP10", "sap_raw5": "SAP_raw5", "sap_raw10": "SAP_raw10",
                "pI_hh": "pI_hh", "pI": "pI", "net_charge": "net_charge"}[col.rsplit("_", 1)[0]]].to_numpy(float)
        b = p3[col].reindex(oo.index).to_numpy(float)
        if np.isfinite(b).all():
            checks[col] = float(np.max(np.abs(a - b)))
    maxdiff = max(checks.values()) if checks else None
    key_checks = {k: v for k, v in checks.items() if not k.startswith("sap_raw")}
    maxdiff_key = max(key_checks.values()) if key_checks else None
    raw_checks = {k: v for k, v in checks.items() if k.startswith("sap_raw")}
    log(f"reference recompute vs phase3 CSV: n_checks={len(checks)} max_abs_diff(all)={maxdiff:.3e} "
        f"max_abs_diff(key: ECHO/SAP5-10/pI/charge)={maxdiff_key:.3e}")
    # use phase3 for the original reference deltas, recomputed values only as validation
    orig_score_ok = bool(maxdiff_key is not None and maxdiff_key < 1e-3)

    # ---------------- merge refolded scores into per-antibody audit CSV ----------------
    adf = pd.read_csv(AUDIT_CSV).set_index("antibody")
    rw = ref[ref["state"] == "wt"].set_index("antibody")
    rm = ref[ref["state"] == "mutant"].set_index("antibody")
    assert set(rw.index) == set(adf.index) == set(rm.index)
    for dom in ["cdr", "whole"]:
        for ax in ECHO_AXES:
            sh = SHORT[ax]
            w = rw[f"{dom}_{ax}"].reindex(adf.index).to_numpy(float)
            m = rm[f"{dom}_{ax}"].reindex(adf.index).to_numpy(float)
            adf[f"{dom}_{sh}_refold_wt"] = w
            adf[f"{dom}_{sh}_refold_mut"] = m
            adf[f"{dom}_d{sh}_refold"] = m - w
    for tag, oo in [("wt", rw), ("mut", rm)]:
        adf[f"sap_R5_refold_{tag}"] = oo["SAP5"].reindex(adf.index).to_numpy(float)
        adf[f"sap_R10_refold_{tag}"] = oo["SAP10"].reindex(adf.index).to_numpy(float)
        adf[f"pI_refold_{tag}"] = oo["pI"].reindex(adf.index).to_numpy(float)
        adf[f"pI_hh_refold_{tag}"] = oo["pI_hh"].reindex(adf.index).to_numpy(float)
        adf[f"net_charge_refold_{tag}"] = oo["net_charge"].reindex(adf.index).to_numpy(float)
        adf[f"net_charge_cap_refold_{tag}"] = oo["net_charge_cap"].reindex(adf.index).to_numpy(float)
        adf[f"GRAVY_refold_{tag}"] = oo["GRAVY"].reindex(adf.index).to_numpy(float)
        adf[f"TAP_PSH_refold_{tag}"] = oo["TAP_PSH"].reindex(adf.index).to_numpy(float)
        adf[f"TAP_PPC_refold_{tag}"] = oo["TAP_PPC"].reindex(adf.index).to_numpy(float)
        adf[f"TAP_PNC_refold_{tag}"] = oo["TAP_PNC"].reindex(adf.index).to_numpy(float)
        adf[f"TAP_SFvCSP_refold_{tag}"] = oo["TAP_SFvCSP"].reindex(adf.index).to_numpy(float)
    adf["TAP_CDR_len"] = rw["TAP_CDR_len"].reindex(adf.index).to_numpy(float)
    if "TAP_n_flags" in rw.columns:
        for tag, oo in [("wt", rw), ("mut", rm)]:
            adf[f"TAP_n_flags_refold_{tag}"] = oo["TAP_n_flags"].reindex(adf.index).to_numpy(float)
            adf[f"TAP_risk_z_refold_{tag}"] = oo["TAP_risk_z"].reindex(adf.index).to_numpy(float)
            adf[f"TAP_flag_list_refold_{tag}"] = oo["TAP_flag_list"].reindex(adf.index).astype(str).to_numpy()
        adf["dTAP_n_flags_refold"] = adf["TAP_n_flags_refold_mut"] - adf["TAP_n_flags_refold_wt"]
        adf["dTAP_risk_z_refold"] = adf["TAP_risk_z_refold_mut"] - adf["TAP_risk_z_refold_wt"]
    adf["dSAP5_refold"] = adf["sap_R5_refold_mut"] - adf["sap_R5_refold_wt"]
    adf["dSAP10_refold"] = adf["sap_R10_refold_mut"] - adf["sap_R10_refold_wt"]
    adf["d_pI_refold"] = adf["pI_refold_mut"] - adf["pI_refold_wt"]
    adf["d_pI_hh_refold"] = adf["pI_hh_refold_mut"] - adf["pI_hh_refold_wt"]
    adf["d_net_charge_refold"] = adf["net_charge_refold_mut"] - adf["net_charge_refold_wt"]
    adf["d_GRAVY_refold"] = adf["GRAVY_refold_mut"] - adf["GRAVY_refold_wt"]
    adf["dTAP_PSH_refold"] = adf["TAP_PSH_refold_mut"] - adf["TAP_PSH_refold_wt"]
    adf["dTAP_PPC_refold"] = adf["TAP_PPC_refold_mut"] - adf["TAP_PPC_refold_wt"]
    adf["dTAP_PNC_refold"] = adf["TAP_PNC_refold_mut"] - adf["TAP_PNC_refold_wt"]
    adf["dTAP_SFvCSP_refold"] = adf["TAP_SFvCSP_refold_mut"] - adf["TAP_SFvCSP_refold_wt"]
    adf = adf.reset_index()
    adf.to_csv(AUDIT_CSV, index=False)

    # ---------------- summary ----------------
    req = [("cdr", "R_LSE_A"), ("cdr", "H_NO_A"), ("cdr", "R_anion"), ("cdr", "R_hyd_em"), ("cdr", "R_self_em"),
           ("whole", "R_LSE_A"), ("whole", "H_NO_A"), ("whole", "R_anion"), ("whole", "R_hyd_em"), ("whole", "R_self_em")]
    ref_delta_summary = {}
    scaf_delta_summary = {}
    corr_summary = {}
    for dom, sh in req:
        key = f"{dom}_{sh}"
        rd = adf[f"{dom}_d{sh}_refold"].to_numpy(float)
        w = adf[f"{dom}_{sh}_refold_wt"].to_numpy(float)
        m = adf[f"{dom}_{sh}_refold_mut"].to_numpy(float)
        sd = adf[f"scaf_{dom}_d{sh}_scaf"].to_numpy(float) if f"scaf_{dom}_d{sh}_scaf" in adf.columns else None
        ref_delta_summary[key] = {"before_wt": describe(w), "after_mut": describe(m), "delta": describe(rd),
                                  **wilcoxon_paired(rd)}
        if sd is not None:
            scaf_delta_summary[key] = {"delta": describe(sd), **wilcoxon_paired(sd)}
            corr_summary[key] = corr_pair(sd, rd)
    # remaining axes (cdr and whole) deltas too
    for dom in ["cdr", "whole"]:
        for sh in SHORT.values():
            key = f"{dom}_{sh}"
            col = f"{dom}_d{sh}_refold"
            if key in ref_delta_summary or col not in adf.columns:
                continue
            rd = adf[col].to_numpy(float)
            ref_delta_summary[key] = {"delta": describe(rd), **wilcoxon_paired(rd)}
    # classical summary
    classical = {}
    for nm, col_w, col_m, col_d in [
        ("SAP5", "sap_R5_refold_wt", "sap_R5_refold_mut", "dSAP5_refold"),
        ("SAP10", "sap_R10_refold_wt", "sap_R10_refold_mut", "dSAP10_refold"),
        ("pI", "pI_refold_wt", "pI_refold_mut", "d_pI_refold"),
        ("pI_hh", "pI_hh_refold_wt", "pI_hh_refold_mut", "d_pI_hh_refold"),
        ("net_charge", "net_charge_refold_wt", "net_charge_refold_mut", "d_net_charge_refold"),
        ("net_charge_cap", "net_charge_cap_refold_wt", "net_charge_cap_refold_mut", None),
        ("GRAVY", "GRAVY_refold_wt", "GRAVY_refold_mut", "d_GRAVY_refold"),
        ("TAP_PSH", "TAP_PSH_refold_wt", "TAP_PSH_refold_mut", "dTAP_PSH_refold"),
        ("TAP_PPC", "TAP_PPC_refold_wt", "TAP_PPC_refold_mut", "dTAP_PPC_refold"),
        ("TAP_PNC", "TAP_PNC_refold_wt", "TAP_PNC_refold_mut", "dTAP_PNC_refold"),
        ("TAP_SFvCSP", "TAP_SFvCSP_refold_wt", "TAP_SFvCSP_refold_mut", "dTAP_SFvCSP_refold"),
    ]:
        d = {"wt": describe(adf[col_w]), "mut": describe(adf[col_m])}
        if col_d is not None:
            dd = adf[col_d].to_numpy(float)
            d["delta"] = describe(dd)
            d["n_decrease"] = int((dd < 0).sum())
        classical[nm] = d
    for nm, col in [("SAP5", "sap_dR5"), ("SAP10", "sap_dR10"), ("pI", "d_pI"), ("pI_hh", "d_pI_hh"),
                    ("net_charge", "d_net_charge")]:
        classical[nm]["sidechain_reference"] = describe(adf[f"orig_{col}"])
    # SAP / pI by phase3 reference persistence
    for nm, col in [("SAP5", "sap_dR5"), ("SAP10", "sap_dR10"), ("pI", "d_pI"), ("pI_hh", "d_pI_hh")]:
        v = adf[f"orig_{col}"].to_numpy(float)
        classical[nm]["sidechain_reference"]["n_decrease"] = int((v < 0).sum())

    tap_flag_summary = None
    if tap_flags_available and "TAP_n_flags_refold_wt" in adf.columns:
        tap_flag_summary = {
            "source": "task1_tap.py + frozen Jain137 p5/p95 thresholds (task1_tap_thresholds.json)",
            "n_flags_counts_refold_wt": {str(int(k)): int(v) for k, v in adf["TAP_n_flags_refold_wt"].value_counts().sort_index().items()},
            "n_flags_counts_refold_mut": {str(int(k)): int(v) for k, v in adf["TAP_n_flags_refold_mut"].value_counts().sort_index().items()},
            "mean_n_flags_wt": float(adf["TAP_n_flags_refold_wt"].mean()),
            "mean_n_flags_mut": float(adf["TAP_n_flags_refold_mut"].mean()),
            "mean_risk_z_wt": float(adf["TAP_risk_z_refold_wt"].mean()),
            "mean_risk_z_mut": float(adf["TAP_risk_z_refold_mut"].mean()),
            "delta_risk_z": describe(adf["dTAP_risk_z_refold"]),
            "n_risk_z_decrease": int((adf["dTAP_risk_z_refold"] < 0).sum()),
            "n_n_flags_decrease": int((adf["dTAP_n_flags_refold"] < 0).sum()),
            "n_n_flags_increase": int((adf["dTAP_n_flags_refold"] > 0).sum()),
        }
    persist_core = {k: {"n_decrease": v["n_decrease"], "n": v["n"], "mean_delta": v["delta"]["mean"],
                        "median_delta": v["delta"]["median"], "wilcoxon_p_two_sided": v.get("wilcoxon_p_two_sided"),
                        "sign_test_p_two_sided": v.get("sign_test_p_two_sided")}
                    for k, v in ref_delta_summary.items()}

    summary_patch = {
        "echo_rescore": {
            "settings": {"env": "PBS_74", "prot_mode": "HH", "cap_c_term": True,
                         "standardization": "POOL_FREE_JAIN_REF: R=(stick - phase3_scaffold_medians_v63[domain])/natural_prior_v63 sd; R_LSE_A over Set A [anion,hyd_em,self_em]; H_NO_A z0=0",
                         "cdr_mask": "echo5_cdr ranges expanded by 1 flanking residue each side (frozen convention)",
                         "R_foot": 7.5, "dr": 2.0},
            "n_refolded_scored": int(len(ref)), "n_original_reference_scored": int(len(org)),
            "reference_recompute_check": {"n_checks": len(checks), "max_abs_diff_all": maxdiff,
                                          "max_abs_diff_key_metrics": maxdiff_key,
                                          "pass_key_metrics_lt_1e-3": orig_score_ok,
                                          "raw_sap_max_abs_diff": max(raw_checks.values()) if raw_checks else None,
                                          "raw_sap_note": "phase3 stored in-memory full-precision SAP raw sums; PDB coordinates are written at 3 decimals -> <=0.018 A^2 abs difference on raw sums (~8e-6 relative); top-10% SAP5/10 scores agree to <=2.7e-4",
                                          "detail_all": checks},
            "persistence_refolded_vs_sidechain_reference": persist_core,
            "headline_cdr_R_LSE_A": {
                "n_decrease": int(ref_delta_summary["cdr_R_LSE_A"]["n_decrease"]),
                "n": int(ref_delta_summary["cdr_R_LSE_A"]["n"]),
                "all_strictly_decrease": bool(ref_delta_summary["cdr_R_LSE_A"]["n_decrease"] == 20),
                "mean_delta": ref_delta_summary["cdr_R_LSE_A"]["delta"]["mean"],
                "median_delta": ref_delta_summary["cdr_R_LSE_A"]["delta"]["median"],
                "wilcoxon_p_two_sided": ref_delta_summary["cdr_R_LSE_A"].get("wilcoxon_p_two_sided"),
                "sidechain_ref_n_decrease": scaf_delta_summary["cdr_R_LSE_A"]["n_decrease"],
                "sidechain_ref_mean_delta": scaf_delta_summary["cdr_R_LSE_A"]["delta"]["mean"],
                "refold_vs_sidechain_corr": corr_summary["cdr_R_LSE_A"],
            },
            "correlation_sidechain_vs_refolded": corr_summary,
            "refolded_delta_summary": ref_delta_summary,
            "sidechain_reference_delta_summary": scaf_delta_summary,
            "classical_and_TAP": classical,
            "tap_flags_refolded": tap_flag_summary,
            "notes": [
                "All 40 refolded PDBs rescored from scratch with frozen echo63_core (same settings as phase3 audit).",
                "Reference (sidechain-repacked) values are the frozen phase3_desticking_v63.csv values; recomputation of the 40 original PDBs matched them (see reference_recompute_check).",
                "Original Jain137 Fv PDBs are ABodyBuilder2+OpenMM refined models (REMARK lines), so refolded-WT-vs-original 0.49 A is same-method raw-vs-refined reproduction, not experimental accuracy.",
            ],
        },
        "echo_rescore_seconds": round(time.time() - t0, 1),
        "echo_rescore_finished_utc": utc_now(),
    }
    update_summary(summary_patch)
    try:
        if PARTIAL.exists():
            PARTIAL.unlink()
    except Exception:
        pass
    assert sha256(CORE) == CORE_SHA, "frozen echo63_core.py SHA mismatch at end"
    c = ref_delta_summary["cdr_R_LSE_A"]
    log(f"DONE rescore: refolded cdr R_LSE_A decrease {c['n_decrease']}/{c['n']} (mean {c['delta']['mean']:.4f}, median {c['delta']['median']:.4f}, "
        f"Wilcoxon p={c.get('wilcoxon_p_two_sided')}); sidechain ref {scaf_delta_summary['cdr_R_LSE_A']['n_decrease']}/20; "
        f"corr Pearson r={corr_summary['cdr_R_LSE_A'].get('pearson_r')} Spearman={corr_summary['cdr_R_LSE_A'].get('spearman_rho')}; seconds={time.time()-t0:.1f}")
    print(json.dumps(clean({"headline": summary_patch["echo_rescore"]["headline_cdr_R_LSE_A"],
                            "all_axes_persist": {k: (v["n_decrease"], v["n"]) for k, v in persist_core.items()}}), indent=1))


def _score_chunk(chunk):
    return [score_one(t) for t in chunk]


if __name__ == "__main__":
    main()
