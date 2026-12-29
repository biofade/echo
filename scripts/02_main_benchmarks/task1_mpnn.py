"""Task1: ProteinMPNN (vanilla v_48_020) + SolubleMPNN (soluble v_48_020) mean and
CDR-mean log-likelihood for all 461 Fv PDBs (Jain137 + GDPa1 244 + GDPa3 80).

Read-only reuse: echo_v50_exp/external/ProteinMPNN/protein_mpnn_utils + weights,
same gap-free template construction / single forward protocol as
scripts/echo_v63/phase3_mpnn_audit_v63.py (frozen, never edited).

Protocol:
  * one forward per model per WT PDB, native PDB sequence, decoder noise seed 101
    (deterministic, same seed for every structure);
  * template: parse_PDB -> drop '-' gap positions and NaN backbone rows along each
    chain (exactly the residues present in the PDB that ECHO scores);
  * mean_ll = mean over all residues of log p(native AA | backbone, native sequence);
    cdr_mean_ll = mean over CDR+-1 residues (echo5_cdr.locate; documented L3 motif
    fallback for the 2 sequences where frozen locate raises);
  * higher LL = more native-like / better; risk direction = -LL for Tier-2 and
    +LL for Tier-1;
  * incremental per-PDB cache CSV (task1_mpnn_cache.csv) so an interrupt can resume.
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
MPNN = ROOT / "echo_v50_exp" / "external" / "ProteinMPNN"
if str(MPNN) not in sys.path:
    sys.path.insert(0, str(MPNN))
if str(ROOT / "scripts" / "echo_v5") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "echo_v5"))

import torch  # noqa: E402
import protein_mpnn_utils as pmu  # noqa: E402
import echo5_cdr as c5  # noqa: E402

OUTDIR = ROOT / "results" / "echo_v63_final"
CACHE = OUTDIR / "task1_mpnn_cache.csv"

G1 = ROOT / "results" / "echo_v63_blind" / "phase1_gdpa1_scores.csv"
G3 = ROOT / "results" / "echo_v63_blind" / "phase1_gdpa3_scores.csv"
J = ROOT / "results" / "echo_v63" / "phase2_jain137_v63.csv"
J_FASTA = ROOT / "data_cache" / "echo_ncs" / "jain" / "jain.fasta"


def locate_robust(vh, vl):
    """Frozen echo5_cdr.locate first, L3 motif fallback for the 2 known failures."""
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


def cdr_mask_vhvl(vh, vl):
    rng, src = locate_robust(vh, vl)
    L = len(vh) + len(vl)
    m = np.zeros(L, bool)
    for cdr, (s, e) in rng.items():
        off = 0 if "-H" in cdr else len(vh)
        for q in range(max(0, int(s) - 1), min(len(vh if off == 0 else vl), int(e) + 2)):
            m[off + q] = True
    return m, src, rng


def load_tasks():
    """Return list of task dicts (one per PDB) and seq verification audit."""
    g1 = pd.read_csv(G1, low_memory=False)
    g3 = pd.read_csv(G3, low_memory=False)
    j = pd.read_csv(J, low_memory=False)
    assert len(g1) == 244 and len(g3) == 80 and len(j) == 137
    tasks = []
    for _, r in g1.iterrows():
        tasks.append({"dataset": "GDPa1", "antibody_id": str(r["antibody_id"]),
                      "antibody_name": str(r["antibody_name"]), "pdb_name": str(r["pdb_name"]),
                      "pdb_path": str(r["pdb_path"]),
                      "vh": str(r["vh_protein_sequence"]).strip().upper(),
                      "vl": str(r["vl_protein_sequence"]).strip().upper()})
    for _, r in g3.iterrows():
        tasks.append({"dataset": "GDPa3", "antibody_id": str(r["antibody_id"]),
                      "antibody_name": str(r["antibody_name"]), "pdb_name": str(r["pdb_name"]),
                      "pdb_path": str(r["pdb_path"]),
                      "vh": str(r["vh_protein_sequence"]).strip().upper(),
                      "vl": str(r["vl_protein_sequence"]).strip().upper()})
    seqs = c5.read_fasta(J_FASTA)
    for _, r in j.iterrows():
        ab = str(r["antibody"])
        vh = seqs[(ab, "H")].strip().upper()
        vl = seqs[(ab, "L")].strip().upper()
        tasks.append({"dataset": "Jain137", "antibody_id": ab, "antibody_name": ab,
                      "pdb_name": str(r["model_file"]).replace(".pdb", ""),
                      "pdb_path": str(ROOT / "data_cache" / "echo_ncs" / "jain" / "fv_structures" / str(r["model_file"])),
                      "vh": vh, "vl": vl})
    assert len(tasks) == 461
    return tasks


def template_from_pdb(pdb_path):
    raw = pmu.parse_PDB(str(pdb_path))[0]
    d = {"name": raw["name"], "num_of_chains": raw.get("num_of_chains", 2)}
    seqs = []
    for ch in ["H", "L"]:
        seq = raw[f"seq_chain_{ch}"]
        keep = [i for i, a in enumerate(seq) if a != "-"]
        d[f"seq_chain_{ch}"] = "".join(seq[i] for i in keep)
        cc = {}
        for atom in ["N", "CA", "C", "O"]:
            arr = np.asarray(raw[f"coords_chain_{ch}"][f"{atom}_chain_{ch}"], float)
            cc[f"{atom}_chain_{ch}"] = arr[keep].tolist()
        d[f"coords_chain_{ch}"] = cc
        seqs.append(d[f"seq_chain_{ch}"])
    d["seq"] = "".join(seqs)
    return d


def _prep(template, seq):
    d = dict(template)
    wh = len(template["seq_chain_H"])
    d["seq_chain_H"] = seq[:wh]
    d["seq_chain_L"] = seq[wh:]
    d["seq"] = seq
    return d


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
    template = template_from_pdb(task["pdb_path"])
    vh, vl = task["vh"], task["vl"]
    # exact sequence verification: PDB present-residue sequence must equal label/Fasta sequence
    seq_ok = (template["seq_chain_H"] == vh and template["seq_chain_L"] == vl)
    seq = template["seq"]
    L = len(seq)
    mask, src, rng = cdr_mask_vhvl(vh, vl)
    assert len(mask) == L
    d = _prep(template, seq)
    d["name"] = "wt"
    out = pmu.tied_featurize([d], "cpu", {"wt": (["H", "L"], [])})
    X, S, msk, lengths = out[0], out[1], out[2], out[3]
    chain_M, chain_encoding_all = out[4], out[5]
    chain_M_pos, residue_idx = out[10], out[12]
    assert int(lengths[0]) == L
    res = {"dataset": task["dataset"], "antibody_id": task["antibody_id"],
           "antibody_name": task["antibody_name"], "pdb_name": task["pdb_name"],
           "n_res": int(L), "cdr_n_res": int(mask.sum()), "seq_ok": bool(seq_ok),
           "cdr_source": src}
    for kind, key in [("vanilla", "MPNN"), ("soluble", "SolMPNN")]:
        torch.manual_seed(101)
        randn = torch.randn(chain_M.shape)
        with torch.no_grad():
            lp = _MODELS[kind](X, S, msk, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn)
        ll = lp[0, torch.arange(L), S[0, :L]].detach().cpu().numpy().astype(float)
        res[f"{key}_LL_mean"] = float(ll.mean())
        res[f"{key}_LL_cdr_mean"] = float(ll[mask].mean())
        res[f"{key}_LL_H_mean"] = float(ll[:len(vh)].mean())
        res[f"{key}_LL_L_mean"] = float(ll[len(vh):].mean())
    res["seconds"] = float(time.time() - t0)
    return res


def load_cache():
    if CACHE.exists():
        return pd.read_csv(CACHE, low_memory=False)
    return pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks()
    have = set()
    if CACHE.exists():
        c = load_cache()
        if "dataset" in c.columns:
            have = set(zip(c["dataset"], c["antibody_id"]))
    todo = [t for t in tasks if (t["dataset"], t["antibody_id"]) not in have]
    if args.bench:
        todo = todo[:args.bench]
    elif args.limit:
        todo = todo[:args.limit]
    print(f"[mpnn] total={len(tasks)} cached={len(have)} todo={len(todo)} workers={args.workers} threads={args.threads}", flush=True)
    t0 = time.time()
    done = 0
    new_rows = []
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.threads,)) as ex:
            futs = [ex.submit(score_one, t) for t in todo]
            for fut in as_completed(futs):
                r = fut.result()
                new_rows.append(r)
                done += 1
                if done % 10 == 0 or done == len(todo):
                    el = time.time() - t0
                    print(f"[mpnn] {done}/{len(todo)} elapsed={el:.1f}s rate={done/el:.2f}/s eta={el/done*(len(todo)-done):.0f}s", flush=True)
                if done % 2 == 0 or done == len(todo):
                    df = pd.DataFrame(new_rows)
                    if CACHE.exists():
                        df.to_csv(CACHE, mode="a", header=False, index=False)
                    else:
                        df.to_csv(CACHE, index=False)
                    new_rows = []
    c = load_cache()
    print(f"[mpnn] cache rows={len(c)} cols={list(c.columns)}", flush=True)
    print(f"[mpnn] seq_ok={int(c['seq_ok'].sum())}/{len(c)} cdr_source={c['cdr_source'].value_counts().to_dict()}", flush=True)
    print(f"[mpnn] wall={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
