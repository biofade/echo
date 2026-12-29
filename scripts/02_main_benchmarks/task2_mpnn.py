"""ECHO v6.3 FINAL Task 2, stage 3: independent ProteinMPNN (vanilla + SolubleMPNN)
audit of the 20 redesigns on the de novo ABodyBuilder2-refolded backbones.

Protocol (same as frozen phase3 independent audit, read-only helpers/weights):
  * template/backbone = refolded WT ABodyBuilder2 model_1 Fv (N,CA,C,O);
  * WT and mutant sequences are scored as a paired batch on this same backbone
    with identical decoder noise (seed 101; randn[1]=randn[0]);
  * per-residue LL = log p(native AA at that position | backbone, paired noise);
    dLL = LL(mutant) - LL(WT); dLL_per_res = mean over all residues;
  * models: vanilla_model_weights/v_48_020.pt and soluble_model_weights/v_48_020.pt
    (official ProteinMPNN v_48_020; SolubleMPNN = the Tier-1 model, never used as
    the redesign objective).
  * For each antibody, the refolded mutant backbone differs from the refolded WT
    backbone by <=0.26 A CDR-H3 backbone RMSD (see audit CSV), so the paired
    WT-backbone protocol is the primary independent dLL on refolded backbones.

Outputs:
  results/echo_v63_final/task2_refolded_mpnn.csv       (per antibody: dLL summary)
  results/echo_v63_final/task2_refolded_mpnn_per_residue.csv (all residues)
  results/echo_v63_final/task2_refolded_mpnn_audit.json (raw audit object)
  results/echo_v63_final/task2_refolding_audit.csv     (per-antibody, merged)
  results/echo_v63_final/task2_summary.json            (updated)
  results/echo_v63_final/PROGRESS_LOG.md               (append only)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V63 = ROOT / "results" / "echo_v63"
FIN = ROOT / "results" / "echo_v63_final"
REFOLD = ROOT / "data_cache" / "echo_v63_blind" / "refolded_redesign_pdbs"
P3 = V63 / "phase3_desticking_v63.csv"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
AUDIT_CSV = FIN / "task2_refolding_audit.csv"
MPNN_CSV = FIN / "task2_refolded_mpnn.csv"
MPNN_JSON = FIN / "task2_refolded_mpnn_audit.json"
SUMMARY = FIN / "task2_summary.json"
PROGRESS = FIN / "PROGRESS_LOG.md"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v63"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v5"))
sys.path.insert(0, str(ROOT / "scripts" / "echo_v4"))
sys.path.insert(0, str(FIN))
sys.path.insert(0, str(ROOT / "echo_v50_exp" / "external" / "ProteinMPNN"))

import echo4_core as e4  # noqa: E402
import phase3_mpnn_audit_v63 as pm  # noqa: E402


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
    line = f"- [{ts}] task2-mpnn | {msg}"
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


def seq_of(st):
    s = {}
    for r in st["recs"]:
        s.setdefault(str(r["chain"]), []).append(str(r["aa1"]))
    return {k: "".join(v) for k, v in s.items()}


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


def describe(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "median": float(np.median(v)), "q1": float(np.quantile(v, 0.25)), "q3": float(np.quantile(v, 0.75)),
            "min": float(v.min()), "max": float(v.max())}


def main():
    t0 = time.time()
    assert sha256(CORE) == CORE_SHA, "frozen echo63_core.py SHA mismatch at start"
    log("START refolded-backbone ProteinMPNN audit (vanilla + soluble, paired noise seed 101)")
    df = pd.read_csv(P3)
    assert len(df) == 20
    traj, templates = [], {}
    for r in df.itertuples(index=False):
        ab = str(r.antibody)
        st_wt = e4.load_structure(REFOLD / f"{ab}_wt_refolded.pdb")
        st_mut = e4.load_structure(REFOLD / f"{ab}_redesign_refolded.pdb")
        sw, sm = seq_of(st_wt), seq_of(st_mut)
        wt_seq = sw["H"] + sw["L"]
        mut_seq = sm["H"] + sm["L"]
        assert len(wt_seq) == len(mut_seq)
        assert sum(a != b for a, b in zip(wt_seq, mut_seq)) == 5, ab
        templates[ab] = pm.template_from_st(st_wt, name=f"{ab}_refold_wt")
        traj.append({"antibody": ab, "pdb_wt": str(REFOLD / f"{ab}_wt_refolded.pdb"),
                     "wt_seq": wt_seq, "mut_seq": mut_seq, "final_seq": mut_seq,
                     "n_mut": 5, "status": "ok"})

    audit = pm.run_mpnn_audit(traj, REFOLD, out_json=None, out_csv=None, workers=4,
                              seeds=(101,), templates=templates)
    write_json(MPNN_JSON, audit)
    # wide table: one row per antibody
    rows = {}
    for r in audit["per_antibody"]:
        ab = r["antibody"]
        rows.setdefault(ab, {"antibody": ab, "n_res": int(r["n_res"]), "n_seeds": int(r["n_seeds"])})
        pre = "mpnn" if r["model"] == "vanilla" else "soluble"
        rows[ab].update({
            f"{pre}_wt_mean_LL": r["wt_mean_LL"], f"{pre}_mut_mean_LL": r["mut_mean_LL"],
            f"{pre}_dLL_sum": r["dLL_sum"], f"{pre}_dLL_per_res": r["dLL_per_res"],
            f"{pre}_mut_site_mean_dLL": r["mut_site_mean_dLL"], f"{pre}_mut_site_dLL_sum": r["mut_site_dLL_sum"],
            f"{pre}_n_seeds": r["n_seeds"], f"{pre}_seconds": r["seconds"],
        })
    wide = pd.DataFrame([rows[str(a)] for a in df["antibody"]])

    # per-antibody audit CSV: add refolded dR_LSE_A + sidechain reference dLL columns if missing
    adf = pd.read_csv(AUDIT_CSV).set_index("antibody")
    wide = wide.set_index("antibody").reindex(adf.index).reset_index()
    # merge MPNN columns into audit CSV
    for c in ["mpnn_dLL_sum", "mpnn_dLL_per_res", "mpnn_mut_site_mean_dLL", "mpnn_mut_site_dLL_sum",
              "mpnn_wt_mean_LL", "mpnn_mut_mean_LL", "soluble_dLL_sum", "soluble_dLL_per_res",
              "soluble_mut_site_mean_dLL", "soluble_mut_site_dLL_sum", "soluble_wt_mean_LL",
              "soluble_mut_mean_LL"]:
        adf[c + "_refold"] = wide[c].to_numpy(float)
    adf["mpnn_n_seeds_refold"] = wide["mpnn_n_seeds"].to_numpy(int)
    adf = adf.reset_index()
    adf.to_csv(AUDIT_CSV, index=False)

    # sidechain-reference dLL columns (from phase3 CSV) already in audit as orig_mpnn_dLL_sum / orig_soluble_dLL_sum
    # build compact MPNN table
    out = wide.copy()
    out["cdr_dR_LSE_A_refold"] = adf.set_index("antibody").reindex(out["antibody"])["cdr_dR_LSE_A_refold"].to_numpy(float)
    out["sidechain_cdr_dR_LSE_A"] = adf.set_index("antibody").reindex(out["antibody"])["sidechain_cdr_dR_LSE_A"].to_numpy(float)
    out.to_csv(MPNN_CSV, index=False)

    # correlations: independent dLL vs refolded ECHO delta; and dLL refolded vs dLL sidechain reference
    corr = {}
    p3 = pd.read_csv(P3).set_index("antibody")
    for pre in ["mpnn", "soluble"]:
        for col in [f"{pre}_dLL_sum", f"{pre}_mut_site_mean_dLL", f"{pre}_dLL_per_res"]:
            corr[f"{col}_vs_cdr_dR_LSE_A_refold"] = corr_pair(out[col], out["cdr_dR_LSE_A_refold"])
            corr[f"{col}_vs_sidechain_cdr_dR_LSE_A"] = corr_pair(out[col], out["sidechain_cdr_dR_LSE_A"])
        # refolded vs sidechain-backbone dLL agreement
        ref_col = f"{pre}_mut_site_mean_dLL" if pre in p3.columns else None
        sc_col = "mpnn_mut_site_mean_dLL" if pre == "mpnn" else "soluble_mut_site_mean_dLL"
        sc = p3[sc_col].reindex(out["antibody"]).to_numpy(float)
        corr[f"{pre}_mut_site_mean_dLL_refold_vs_sidechain"] = corr_pair(out[f"{pre}_mut_site_mean_dLL"], sc)
        corr[f"{pre}_dLL_sum_refold_vs_sidechain"] = corr_pair(out[f"{pre}_dLL_sum"], p3[("mpnn_dLL_sum" if pre == "mpnn" else "soluble_dLL_sum")].reindex(out["antibody"]).to_numpy(float))
        # vs SAP delta
        corr[f"{pre}_mut_site_mean_dLL_vs_dSAP5_refold"] = corr_pair(out[f"{pre}_mut_site_mean_dLL"], adf.set_index("antibody").reindex(out["antibody"])["dSAP5_refold"].to_numpy(float))

    mpnn_summary = {
        "protocol": "paired WT/mutant forward on the refolded WT ABodyBuilder2 backbone, identical decoder noise (seed 101), official ProteinMPNN v_48_020 vanilla & soluble model weights",
        "noise_seeds": [101], "n_antibodies": 20, "n_res_range": [int(out["n_res"].min()), int(out["n_res"].max())],
        "vanilla": {k: describe(out[f"mpnn_{k}"]) for k in ["dLL_sum", "dLL_per_res", "mut_site_mean_dLL", "mut_site_dLL_sum"]},
        "soluble": {k: describe(out[f"soluble_{k}"]) for k in ["dLL_sum", "dLL_per_res", "mut_site_mean_dLL", "mut_site_dLL_sum"]},
        "n_mut_site_mean_positive": {"vanilla": int((out["mpnn_mut_site_mean_dLL"] > 0).sum()),
                                     "soluble": int((out["soluble_mut_site_mean_dLL"] > 0).sum())},
        "n_dLL_sum_positive": {"vanilla": int((out["mpnn_dLL_sum"] > 0).sum()),
                               "soluble": int((out["soluble_dLL_sum"] > 0).sum())},
        "sidechain_reference_mean": {
            "vanilla_dLL_sum": float(p3["mpnn_dLL_sum"].mean()),
            "vanilla_mut_site_mean_dLL": float(p3["mpnn_mut_site_mean_dLL"].mean()),
            "soluble_dLL_sum": float(p3["soluble_dLL_sum"].mean()),
            "soluble_mut_site_mean_dLL": float(p3["soluble_mut_site_mean_dLL"].mean()),
        },
        "correlations": corr,
        "seconds": round(time.time() - t0, 1),
        "finished_utc": utc_now(),
        "columns": list(out.columns),
        "notes": [
            "Independent audit only: both MPNN models were never used as the redesign objective (SolubleMPNN was only the Tier-1 guidance filter during redesign).",
            "Refolded backbones are ABodyBuilder2 single-model model_1 raw output; WT and mutant sequences were both scored on the refolded WT backbone because their refolded backbones differ by only 0.05-0.19 A framework CA RMSD.",
        ],
    }
    update_summary({"mpnn_refolded_backbone": mpnn_summary,
                    "mpnn_refold_csv": str(MPNN_CSV),
                    "mpnn_refold_audit_json": str(MPNN_JSON),
                    "mpnn_seconds": round(time.time() - t0, 1)})
    assert sha256(CORE) == CORE_SHA, "frozen echo63_core.py SHA mismatch at end"
    log(f"DONE refolded MPNN audit: vanilla mut-site mean dLL={mpnn_summary['vanilla']['mut_site_mean_dLL']['mean']:.4f} "
        f"(positive {mpnn_summary['n_mut_site_mean_positive']['vanilla']}/20); soluble={mpnn_summary['soluble']['mut_site_mean_dLL']['mean']:.4f} "
        f"(positive {mpnn_summary['n_mut_site_mean_positive']['soluble']}/20); "
        f"corr soluble mut-site dLL vs refolded dR_LSE_A r={corr['soluble_mut_site_mean_dLL_vs_cdr_dR_LSE_A_refold'].get('pearson_r')}; seconds={time.time()-t0:.1f}")
    print(json.dumps(clean({"vanilla": mpnn_summary["vanilla"], "soluble": mpnn_summary["soluble"],
                            "n_pos": mpnn_summary["n_mut_site_mean_positive"], "corr": corr}), indent=1))


if __name__ == "__main__":
    main()
