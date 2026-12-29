"""ECHO v6.3 FINAL GPU Task G1-C: fill missing VHH ProteinMPNN + SolubleMPNN zero-shot
per-residue log-likelihood on the 208 existing NanoBodyBuilder2 VHH PDBs
(data_cache/echo_v63_final/vhh/pdb; 48 index + 160 library; includes the 4 H3-regex
excluded VHH for completeness).

Protocol identical to scripts/echo_v63_final/task1_mpnn.py (frozen reference protocol):
  * official ProteinMPNN code + weights: vanilla_model_weights/v_48_020.pt and
    soluble_model_weights/v_48_020.pt; single forward per model per PDB, native PDB
    sequence, decoder noise seed 101 (deterministic);
  * template: parse_PDB -> drop '-' gap positions (all residues present in PDB);
  * mean_ll = mean over all residues of log p(native AA | backbone, native sequence);
  * cdr_mean_ll = mean over CDR+-0 and CDR+-1 residues from task4 cdr_ranges_json
    (per-VHH CDR ranges from frozen echo5_cdr, as in task4_vhh_scores.csv);
  * higher LL = more native-like; risk direction = -LL.

Writes results/echo_v63_gpu_final/:
  task_g1_vhh_mpnn.csv, task_g1_vhh_mpnn_cache.csv, task_g1_vhh_mpnn_summary.json,
  PROGRESS_LOG.md append.  Core SHA asserted start/end.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_g1_common as C

MPNN = C.ROOT / "echo_v50_exp" / "external" / "ProteinMPNN"
if str(MPNN) not in sys.path:
    sys.path.insert(0, str(MPNN))
import torch  # noqa: E402
import protein_mpnn_utils as pmu  # noqa: E402

VHH = C.ROOT / "data_cache" / "echo_v63_final" / "vhh"
PDB = VHH / "pdb"
CACHE = C.OUT / "task_g1_vhh_mpnn_cache.csv"
OUTCSV = C.OUT / "task_g1_vhh_mpnn.csv"
SUMM = C.OUT / "task_g1_vhh_mpnn_summary.json"


def template_from_pdb(pdb_path):
    raw = pmu.parse_PDB(str(pdb_path))[0]
    ch = "H" if "seq_chain_H" in raw else [k[9:] for k in raw if k.startswith("seq_chain_")][0]
    seq_raw = raw[f"seq_chain_{ch}"]
    keep = [i for i, a in enumerate(seq_raw) if a != "-"]
    seq = "".join(seq_raw[i] for i in keep)
    cc = {}
    for atom in ["N", "CA", "C", "O"]:
        arr = np.asarray(raw[f"coords_chain_{ch}"][f"{atom}_chain_{ch}"], float)
        cc[f"{atom}_chain_{ch}"] = arr[keep].tolist()
    d = {"name": "wt", "num_of_chains": 1, "seq_chain_H": seq, "coords_chain_H": cc, "seq": seq}
    return d, ch


def load_model(kind, threads=1):
    torch.set_num_threads(int(threads))
    weights = MPNN / ("soluble_model_weights" if kind == "soluble" else "vanilla_model_weights") / "v_48_020.pt"
    ckpt = torch.load(str(weights), map_location="cpu")
    model = pmu.ProteinMPNN(ca_only=False, num_letters=21, node_features=128, edge_features=128,
                            hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                            augment_eps=0.0, k_neighbors=ckpt["num_edges"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


_MODELS = None


def _init_worker(threads=1):
    global _MODELS
    _MODELS = {"vanilla": load_model("vanilla", threads), "soluble": load_model("soluble", threads)}


def score_one(task):
    t0 = time.time()
    d, ch = template_from_pdb(task["pdb_path"])
    seq = d["seq"]
    L = len(seq)
    # CDR masks from task4 ranges (1-based inclusive)
    cdr0 = np.zeros(L, bool)
    cdr1 = np.zeros(L, bool)
    if task.get("cdr_ranges_json") not in (None, "", "nan"):
        rng = json.loads(task["cdr_ranges_json"])
        for cdr, (s, e) in rng.items():
            for q in range(max(0, int(s) - 1), min(L, int(e))):
                cdr0[q] = True
            for q in range(max(0, int(s) - 2), min(L, int(e) + 1)):
                cdr1[q] = True
    out = pmu.tied_featurize([d], "cpu", {"wt": (["H"], [])})
    X, S, msk, lengths = out[0], out[1], out[2], out[3]
    chain_M, chain_encoding_all = out[4], out[5]
    chain_M_pos, residue_idx = out[10], out[12]
    assert int(lengths[0]) == L, (lengths[0], L)
    res = {"vhh_id": task["vhh_id"], "cohort": task["cohort"], "n_res": int(L),
           "seq_ok": bool(seq == task["sequence_vh"]), "cdr_n_res": int(cdr0.sum())}
    for kind, key in [("vanilla", "MPNN"), ("soluble", "SolMPNN")]:
        torch.manual_seed(101)
        randn = torch.randn(chain_M.shape)
        with torch.no_grad():
            lp = _MODELS[kind](X, S, msk, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn)
        ll = lp[0, torch.arange(L), S[0, :L]].detach().cpu().numpy().astype(float)
        res[f"{key}_LL_mean"] = float(ll.mean())
        res[f"{key}_LL_H_mean"] = float(ll.mean())
        res[f"{key}_LL_cdr_mean"] = float(ll[cdr0].mean()) if cdr0.any() else np.nan
        res[f"{key}_LL_cdr_pm1_mean"] = float(ll[cdr1].mean()) if cdr1.any() else np.nan
    res["seconds"] = round(float(time.time() - t0), 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    h0 = C.assert_core("start")
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.log(f"G1-C VHH MPNN START workers={args.workers} core_ok={h0[:12]}")

    coh = pd.read_csv(VHH / "cohort_vhh.csv", low_memory=False)
    coh["cohort_norm"] = np.where(coh["cohort"].astype(str) == "index48", "VHH_index48", "VHH_library160")
    t4 = pd.read_csv(C.DELIV5 / "task4_vhh_scores.csv", low_memory=False)
    cdr = t4.set_index("vhh_id")["cdr_ranges_json"].to_dict()
    tasks = []
    for _, r in coh.iterrows():
        vid = str(r["vhh_id"])
        p = PDB / f"{vid}.pdb"
        if not p.exists():
            print("MISSING PDB", p, flush=True)
            continue
        tasks.append({"vhh_id": vid, "cohort": str(r["cohort_norm"]), "sequence_vh": C.norm_seq(r["sequence_vh"]),
                      "pdb_path": str(p), "cdr_ranges_json": cdr.get(vid, "")})
    assert len(tasks) == 208, len(tasks)
    have = set()
    if CACHE.exists():
        cc = pd.read_csv(CACHE, low_memory=False)
        have = set(cc.vhh_id.astype(str))
    todo = [t for t in tasks if t["vhh_id"] not in have]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[vhh_mpnn] total={len(tasks)} cached={len(have)} todo={len(todo)} workers={args.workers}", flush=True)

    new_rows = []
    done = 0
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.threads,)) as ex:
            futs = [ex.submit(score_one, t) for t in todo]
            for fut in as_completed(futs):
                r = fut.result()
                new_rows.append(r)
                done += 1
                if done % 10 == 0 or done == len(todo):
                    el = time.time() - t0
                    print(f"[vhh_mpnn] {done}/{len(todo)} elapsed={el:.1f}s rate={done/el:.2f}/s", flush=True)
                if done % 8 == 0 or done == len(todo):
                    df = pd.DataFrame(new_rows)
                    if CACHE.exists():
                        df.to_csv(CACHE, mode="a", header=False, index=False)
                    else:
                        df.to_csv(CACHE, index=False)
                    new_rows = []
    c = pd.read_csv(CACHE, low_memory=False)
    # keep last occurrence per vhh_id, canonical order from cohort file
    c = c.drop_duplicates("vhh_id", keep="last")
    c["_ord"] = c["vhh_id"].map({t["vhh_id"]: i for i, t in enumerate(tasks)})
    c = c.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
    c.to_csv(OUTCSV, index=False)
    wv = C.sha256(MPNN / "vanilla_model_weights" / "v_48_020.pt")
    ws = C.sha256(MPNN / "soluble_model_weights" / "v_48_020.pt")
    info = {"schema": "echo_v63_gpu_final.task_g1_vhh_mpnn.v1", "generated_utc": C.utcnow(),
            "core_sha256_start": h0, "core_sha256_end": C.sha256(C.CORE),
            "n_pdb": len(tasks), "n_scored": int(len(c)),
            "cohorts": c["cohort"].value_counts().to_dict(),
            "seq_ok": int(c["seq_ok"].sum()),
            "cdr_n_res_nonzero": int((c["cdr_n_res"] > 0).sum()),
            "models": {"ProteinMPNN": "echo_v50_exp/external/ProteinMPNN/vanilla_model_weights/v_48_020.pt",
                       "SolubleMPNN": "echo_v50_exp/external/ProteinMPNN/soluble_model_weights/v_48_020.pt"},
            "weights_sha256": {"vanilla": wv, "soluble": ws},
            "protocol": "same as echo_v63_final/task1_mpnn.py: parse_PDB drop '-' gap positions; single forward per model per PDB; native PDB sequence; decoder noise seed 101; mean per-residue log p(native AA | backbone, sequence); CDR+-0 and +-1 means from task4 cdr_ranges_json (204 scored VHH; 4 H3-regex-failed VHH have NaN CDR mean).",
            "columns": ["vhh_id", "cohort", "n_res", "seq_ok", "cdr_n_res", "MPNN_LL_mean", "MPNN_LL_H_mean", "MPNN_LL_cdr_mean", "MPNN_LL_cdr_pm1_mean", "SolMPNN_LL_mean", "SolMPNN_LL_H_mean", "SolMPNN_LL_cdr_mean", "SolMPNN_LL_cdr_pm1_mean", "seconds"],
            "note": "fills the previously NOT_RUN VHH ProteinMPNN/SolubleMPNN LL (task4_summary). 208 PDBs include 4 H3-regex-excluded VHH (LIB_030/111/130/152) that have no task4 score row; 204 joined to the analysis table.",
            "seconds": round(time.time() - t0, 1)}
    SUMM.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    C.assert_core("end")
    C.log(f"G1-C VHH MPNN COMPLETE n={len(c)} seq_ok={int(c.seq_ok.sum())} seconds={time.time()-t0:.1f}")


if __name__ == "__main__":
    main()
