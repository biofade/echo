"""ECHO v6.3 FINAL GPU Task G1-A: ESM-2 650M (esm2_t33_650M_UR50D) strict masked PLL,
WT marginal LL, and 1280-d layer-33 mean-pooled embeddings for all 708 antibodies (6 cohorts)
+ 40 Fig6 refolds (20 WT + 20 5-mutant).

Strict masked PLL: for every residue position i in a chain, mask residue i, forward the
chain, take log P(observed aa_i | s_-i); per-residue mean over positions. VH and VL are
scored separately; Fv mean = mean of VH/VL chain means; residue-weighted = sum/sum lengths.
WT marginal LL = single unmasked pass (mean over residues). Embeddings = mean over residue
tokens of layer 33 (1280-d).

Writes (results/echo_v63_gpu_final/):
  task_g1_esm650_chain_cache.npz       per-chain cache (resumable): seq, per-residue mPLL, WT LL, emb
  task_g1_esm650_embeddings.npz        row-aligned VH/VL/Fv_mean/Fv_concat embeddings (748 rows)
  task_g1_esm650_per_antibody.csv      per-antibody scores (708 + 40 Fig6)
  task_g1_esm650_run.json              timing, model checkpoint SHA, provenance
  PROGRESS_LOG.md append
Core SHA-256 asserted at start and end.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_g1_common as C

CACHE = C.OUT / "task_g1_esm650_chain_cache.npz"
RUN_JSON = C.OUT / "task_g1_esm650_run.json"
EMB_NPZ = C.OUT / "task_g1_esm650_embeddings.npz"
PER_ANTIBODY = C.OUT / "task_g1_esm650_per_antibody.csv"
MODEL_NAME = "esm2_t33_650M_UR50D"
LAYER = 33
DIM = 1280


# ----------------------------------------------------------------------------- cache
def load_cache():
    if not CACHE.exists():
        return [], {}, {}, {}
    z = np.load(CACHE, allow_pickle=True)
    seqs = [str(s) for s in z["seq"]]
    lengths = z["lengths"].astype(int)
    mpll_flat = z["mpll_flat"].astype(np.float32)
    wt_flat = z["wt_flat"].astype(np.float32)
    emb = z["emb"].astype(np.float32)
    mpll, wt = {}, {}
    off = 0
    for i, s in enumerate(seqs):
        L = int(lengths[i])
        mpll[s] = mpll_flat[off:off + L].copy()
        wt[s] = wt_flat[off:off + L].copy()
        off += L
    return seqs, mpll, wt, {s: emb[i].copy() for i, s in enumerate(seqs)}


def save_cache(seqs, mpll, wt, emb):
    lengths = np.array([len(s) for s in seqs], dtype=np.int32)
    mpll_flat = np.concatenate([mpll[s] for s in seqs]) if seqs else np.zeros(0, np.float32)
    wt_flat = np.concatenate([wt[s] for s in seqs]) if seqs else np.zeros(0, np.float32)
    embs = np.stack([emb[s] for s in seqs]).astype(np.float32) if seqs else np.zeros((0, DIM), np.float32)
    np.savez(CACHE, seq=np.array(seqs), lengths=lengths, mpll_flat=mpll_flat.astype(np.float32),
             wt_flat=wt_flat.astype(np.float32), emb=embs)


# ----------------------------------------------------------------------------- model math
def load_model(dtype: str, device: str = "cuda"):
    import esm
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    if dtype == "fp16":
        model = model.half()
    elif dtype == "bf16":
        model = model.bfloat16()
    return model, alphabet


def masked_pll_one(model, seq, alphabet, device, bs, amp_dtype=None):
    """Strict masked PLL per residue for one chain (all positions, one mask at a time)."""
    L = len(seq)
    aas = [alphabet.get_idx(a) for a in seq]
    toks = torch.tensor([alphabet.cls_idx] + aas + [alphabet.eos_idx], dtype=torch.long)
    masked = toks.unsqueeze(0).repeat(L, 1)
    masked[torch.arange(L), torch.arange(1, L + 1)] = alphabet.mask_idx
    aa_idx = torch.tensor(aas, dtype=torch.long)
    out = np.empty(L, dtype=np.float32)
    for s in range(0, L, bs):
        e = min(s + bs, L)
        x = masked[s:e].to(device, non_blocking=True)
        with torch.inference_mode():
            logits = model(x, repr_layers=[], return_contacts=False)["logits"]
            lp = torch.log_softmax(logits.float(), dim=-1)
            idx = torch.arange(e - s, device=device)
            pos = torch.arange(s, e, device=device) + 1
            out[s:e] = lp[idx, pos, aa_idx[s:e].to(device)].cpu().numpy()
    return out


def wt_ll_emb_batch(model, seqs, alphabet, device, bs=32):
    """Single unmasked pass: per-residue WT marginal LL + layer-33 mean-pool embed."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out_ll = [None] * len(seqs)
    out_emb = [None] * len(seqs)
    for st in range(0, len(order), bs):
        idxs = order[st:st + bs]
        chunk = [seqs[i] for i in idxs]
        Lmax = max(len(s) for s in chunk)
        toks = torch.full((len(chunk), Lmax + 2), alphabet.padding_idx, dtype=torch.long)
        for j, s in enumerate(chunk):
            toks[j, 0] = alphabet.cls_idx
            toks[j, 1:len(s) + 1] = torch.tensor([alphabet.get_idx(a) for a in s])
            toks[j, len(s) + 1] = alphabet.eos_idx
        x = toks.to(device, non_blocking=True)
        with torch.inference_mode():
            out = model(x, repr_layers=[LAYER], return_contacts=False)
            lp = torch.log_softmax(out["logits"].float(), dim=-1)
            rep = out["representations"][LAYER].float()
        for j, s in enumerate(chunk):
            L = len(s)
            ll = lp[j, torch.arange(1, L + 1, device=device), x[j, 1:L + 1]].cpu().numpy().astype(np.float32)
            em = rep[j, 1:L + 1].mean(0).cpu().numpy().astype(np.float32)
            out_ll[idxs[j]] = ll
            out_emb[idxs[j]] = em
    return out_ll, out_emb


def bench(args):
    """2-sequence timing test: masked PLL throughput + fp16/bf16 vs fp32 agreement."""
    C.assert_core("bench start")
    rows = C.load_rows(include_fig6=True)
    chains = C.build_chains(rows)
    seqs = sorted([v["seq"] for v in chains.values()], key=len)
    test = [seqs[len(seqs) // 2], seqs[-1]]  # median-length and longest chain
    print(f"bench chains: lens={[len(s) for s in test]} device={torch.cuda.get_device_name(0)}", flush=True)
    model, alphabet = load_model("fp32")
    # fp32 reference on shorter test chain at bs=32
    t = time.time(); ref = masked_pll_one(model, test[0], alphabet, "cuda", 32); t_ref = time.time() - t
    print(f"fp32 ref len={len(test[0])} bs=32 time={t_ref:.2f}s", flush=True)
    for dtype in (["fp16", "bf16"] if args.bench_dtypes == "both" else [args.bench_dtypes]):
        m2, _ = load_model(dtype)
        for bs in [32, 64, 128]:
            t = time.time(); v = masked_pll_one(m2, test[0], alphabet, "cuda", bs); dt = time.time() - t
            diff = np.abs(v - ref)
            print(f"{dtype} len={len(test[0])} bs={bs}: {dt:.2f}s ({len(test[0])/dt:.1f} res/s) "
                  f"mean_diff={diff.mean():.3e} max_diff={diff.max():.3e} mean_pll={v.mean():.4f}", flush=True)
        # long chain at best-looking bs (64) twice for stability
        for bs in [64, 128]:
            t = time.time(); v = masked_pll_one(m2, test[1], alphabet, "cuda", bs); dt = time.time() - t
            print(f"{dtype} len={len(test[1])} bs={bs}: {dt:.2f}s ({len(test[1])/dt:.1f} res/s) mean_pll={v.mean():.4f}", flush=True)
        # WT + emb single pass timing
        t = time.time(); ll, em = wt_ll_emb_batch(m2, test, alphabet, "cuda", bs=16); dt = time.time() - t
        print(f"{dtype} WT+emb 2 chains: {dt:.2f}s emb_norm={float(np.linalg.norm(em[0])):.2f}", flush=True)
        del m2
        torch.cuda.empty_cache()
    print("BENCH_DONE", flush=True)


def run(args):
    t0 = time.time()
    h0 = C.assert_core("start")
    dtype = args.dtype
    bs = args.batch
    C.log(f"G1-A ESM-2 650M START dtype={dtype} bs={bs} core_ok={h0[:12]}")
    rows = C.load_rows(include_fig6=True)
    chains = C.build_chains(rows)
    seqs_all = [v["seq"] for v in chains.values()]
    # longest chains first? process natural order (cohort order) so partial results are useful
    done_seqs, mpll, wt, emb = load_cache()
    done = set(done_seqs)
    todo = [s for s in seqs_all if s not in done]
    print(f"chains total={len(seqs_all)} cached={len(done_seqs)} todo={len(todo)} residues_todo={sum(len(s) for s in todo)}", flush=True)

    model, alphabet = load_model(dtype)
    # forward check dtype
    test = masked_pll_one(model, todo[0] if todo else seqs_all[0], alphabet, "cuda", min(bs, 32))
    print(f"model {MODEL_NAME} dtype={dtype}; test chain mean_mPLL={test.mean():.4f}", flush=True)

    t_s = time.time(); res_done = 0; res_total = sum(len(s) for s in todo)
    new_seqs = list(done_seqs)
    for i, s in enumerate(todo):
        v = masked_pll_one(model, s, alphabet, "cuda", bs)
        mpll[s] = v
        new_seqs.append(s)
        res_done += len(s)
        if (i + 1) % 20 == 0 or i == len(todo) - 1:
            el = time.time() - t_s
            rate = res_done / el if el > 0 else 0
            eta = (res_total - res_done) / rate if rate > 0 else 0
            print(f"[masked] {i+1}/{len(todo)} chains {res_done}/{res_total} res elapsed={el:.0f}s "
                  f"rate={rate:.0f} res/s ETA={eta:.0f}s", flush=True)
            if (i + 1) % 100 == 0 or i == len(todo) - 1:
                C.log(f"G1-A ESM650 masked progress {i+1}/{len(todo)} chains rate={rate:.0f} res/s ETA={eta:.0f}s")
    C.log(f"G1-A ESM650 masked PLL done: {len(todo)} chains {res_total} residues in {time.time()-t_s:.1f}s")
    C.assert_core("after masked PLL")

    # ---- WT marginal LL + embeddings: all chains in one pass (batched, sorted by length) ----
    t_w = time.time()
    w_lls, w_embs = wt_ll_emb_batch(model, seqs_all, alphabet, "cuda", bs=args.wt_batch)
    for s, ll, em in zip(seqs_all, w_lls, w_embs):
        wt[s] = ll.astype(np.float32)
        emb[s] = em.astype(np.float32)
    C.log(f"G1-A ESM650 WT LL + emb done {len(seqs_all)} chains in {time.time()-t_w:.1f}s")
    save_cache(new_seqs, mpll, wt, emb)
    C.log(f"G1-A ESM650 cache saved: chains={len(new_seqs)}")

    # ---- assemble row-level table + embeddings npz ----
    assemble(rows, chains, mpll, wt, emb, dtype, bs, t0)
    C.assert_core("end")
    C.log(f"G1-A ESM650 COMPLETE total={time.time()-t0:.1f}s")


def assemble(rows, chains, mpll, wt, emb, dtype, bs, t0):
    N = len(rows)
    VH = np.zeros((N, DIM), np.float32)
    VL = np.zeros((N, DIM), np.float32)
    VL_mask = np.zeros(N, bool)
    cols = {}
    for k in ["mpll_h", "mpll_l", "mpll_mean", "mpll_rw", "wt_h", "wt_l", "wt_mean", "wt_rw",
              "emb_norm_h", "emb_norm_l"]:
        cols[k] = np.full(N, np.nan, np.float64)
    for i, r in rows.iterrows():
        vhh, vll = r["sequence_VH"], r["sequence_VL"]
        mH = mPL = wH = wL = np.nan
        if vhh:
            kh = C.chain_key(vhh)
            mH = float(mpll[vhh].mean()); wH = float(wt[vhh].mean()); VH[i] = emb[vhh]
            cols["emb_norm_h"][i] = float(np.linalg.norm(VH[i]))
        if vll:
            kl = C.chain_key(vll)
            mPL = float(mpll[vll].mean()); wL = float(wt[vll].mean()); VL[i] = emb[vll]; VL_mask[i] = True
            cols["emb_norm_l"][i] = float(np.linalg.norm(VL[i]))
        if vhh:
            cols["mpll_h"][i] = mH; cols["wt_h"][i] = wH
        if vll:
            cols["mpll_l"][i] = mPL; cols["wt_l"][i] = wL
        if vhh and vll:
            cols["mpll_mean"][i] = 0.5 * (mH + mPL)
            cols["wt_mean"][i] = 0.5 * (wH + wL)
            cols["mpll_rw"][i] = (mH * len(vhh) + mPL * len(vll)) / (len(vhh) + len(vll))
            cols["wt_rw"][i] = (wH * len(vhh) + wL * len(vll)) / (len(vhh) + len(vll))
        elif vhh:
            cols["mpll_mean"][i] = mH; cols["wt_mean"][i] = wH
            cols["mpll_rw"][i] = mH; cols["wt_rw"][i] = wH
    out = pd.DataFrame({"cohort": rows["cohort"].values, "row_id": rows["row_id"].values,
                        "antibody_id": rows["antibody_id"].values})
    if "state" in rows.columns:
        out["state"] = rows["state"].values
    out["ESM650_masked_PLL_H"] = cols["mpll_h"]
    out["ESM650_masked_PLL_L"] = cols["mpll_l"]
    out["ESM650_masked_PLL_mean"] = cols["mpll_mean"]
    out["ESM650_masked_PLL_residue_weighted"] = cols["mpll_rw"]
    out["ESM650_WT_LL_H"] = cols["wt_h"]
    out["ESM650_WT_LL_L"] = cols["wt_l"]
    out["ESM650_WT_LL_mean"] = cols["wt_mean"]
    out["ESM650_WT_LL_residue_weighted"] = cols["wt_rw"]
    out["ESM650_emb_norm_H"] = cols["emb_norm_h"]
    out["ESM650_emb_norm_L"] = cols["emb_norm_l"]
    out.to_csv(PER_ANTIBODY, index=False, float_format="%.8g")
    Fvmean = np.where(VL_mask[:, None], 0.5 * (VH + VL), VH).astype(np.float32)
    Fvconcat = np.concatenate([VH, VL], axis=1).astype(np.float32)
    np.savez_compressed(EMB_NPZ, row_id=rows["row_id"].values.astype(str),
                        cohort=rows["cohort"].values.astype(str),
                        VH=VH, VL=VL, VL_mask=VL_mask, Fv_mean=Fvmean, Fv_concat=Fvconcat,
                        EMB_DIM=np.array([DIM]), model=np.array([MODEL_NAME]))
    ckpt = os.path.expanduser("~/.cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt")
    ckpt_sha = C.sha256(ckpt) if os.path.exists(ckpt) else None
    info = {"schema": "echo_v63_gpu_final.task_g1_esm650.v1", "generated_utc": C.utcnow(),
            "core_sha256_start": C.EXPECT_SHA, "core_sha256_end": C.sha256(C.CORE),
            "model": MODEL_NAME, "layer": LAYER, "embedding_dim": DIM,
            "dtype": dtype, "masked_batch_size": int(bs),
            "checkpoint": ckpt, "checkpoint_sha256": ckpt_sha,
            "n_rows": int(N), "n_rows_708_cohorts": 708, "n_rows_fig6": int(N - 708),
            "n_unique_chains": len(chains), "total_residues_scored": int(sum(len(v["seq"]) for v in chains.values())),
            "masked_pll_definition": "strict masked PLL: one forward per residue position with only that residue masked; log P(obs aa_i | s_-i); arithmetic mean over positions (per chain); Fv mean = 0.5*(VH_mean+VL_mean) for IgG / VH_mean for VHH; residue_weighted = sum(residue LL)/sum(len).",
            "wt_ll_definition": "single unmasked pass, mean over residues of log P(obs aa_i | full sequence); identical definition to prior ESM2_35M zero-shot LL.",
            "embedding_definition": "mean-pool over residue tokens (exclude BOS/EOS) of layer 33, 1280-d; Fv_mean=0.5(VH+VL) (VHH=VH); Fv_concat=[VH;VL]; VHH VL=zeros, VL_mask=False.",
            "seconds": round(time.time() - t0, 1), "files": {"cache": CACHE.name, "embeddings": EMB_NPZ.name, "per_antibody": PER_ANTIBODY.name}}
    RUN_JSON.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench_dtypes", default="both")
    ap.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--wt_batch", type=int, default=32)
    args = ap.parse_args()
    C.OUT.mkdir(parents=True, exist_ok=True)
    if args.bench:
        bench(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
