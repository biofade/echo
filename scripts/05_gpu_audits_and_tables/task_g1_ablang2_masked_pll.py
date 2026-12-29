"""ECHO v6.3 FINAL GPU Task G1-B: AbLang2 paired VH|VL native strict masked PLL,
WT marginal LL, and paired 480-d embeddings for all 708 antibodies + 40 Fig6 refolds.

Input format mirrors ablang2 native paired encoding: "<VH>|<VL>" -> tokens
[start] VH [sep] VL [end] (VHH: [start] VH [sep] [end]). Model ablang2-paired
(12 blocks, hidden 480, 20 heads; weights 179,314,477 B from HF-mirror
Delower/ablang2-paired-weights; official Zenodo was 403-blocked; same model.pt size).

Strict masked PLL: for every residue position (VH and VL) mask that token, forward the
paired sequence, take log P(obs aa | masked context), mean over residues. Special-token
logits are set to -inf before log-softmax (same as ablang2 AbScores.pseudo_log_likelihood).
WT marginal LL: one unmasked pass. Embeddings: last_hidden_states (post final LayerNorm)
mean-pooled over residue tokens, VH and VL separately (480-d each).

Writes results/echo_v63_gpu_final/:
  task_g1_ablang2_chain_cache.npz, task_g1_ablang2_embeddings.npz,
  task_g1_ablang2_per_antibody.csv, task_g1_ablang2_run.json, PROGRESS_LOG.md append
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

CACHE = C.OUT / "task_g1_ablang2_chain_cache.npz"
RUN_JSON = C.OUT / "task_g1_ablang2_run.json"
EMB_NPZ = C.OUT / "task_g1_ablang2_embeddings.npz"
PER_ANTIBODY = C.OUT / "task_g1_ablang2_per_antibody.csv"
MODEL_NAME = "ablang2-paired"
DIM = 480
START, SEP, END, MASK, PAD = 0, 25, 22, 23, 21
SPECIAL = [0, 21, 22, 23, 24, 25]


def pair_key(vh: str, vl: str) -> str:
    import hashlib
    return hashlib.sha1((vh + "|" + vl).encode()).hexdigest()[:16]


def load_ablang(device="cuda"):
    from ablang2.load_model import load_model as _load_model
    AbLang, tokenizer, hparams = _load_model("ablang2-paired", device="cpu")
    AbLang = AbLang.to(device).eval()
    return AbLang, tokenizer, hparams


def encode_pair(vh, vl, tok):
    """Native ablang2 paired tokenization: '<VH>|<VL>' mapped char-wise with w_extra_tkns=False,
    i.e. [start] VH [end] [sep] [start] VL [end] (VHH: [start] VH [end] [sep])."""
    s = (f"<{vh}>|<{vl}>" if vl else f"<{vh}>|")
    ids = tok([s], pad=False, w_extra_tkns=False)[0].tolist()
    pos = [i for i, t in enumerate(ids) if 1 <= t <= 20]  # residue tokens only
    obs = [ids[p] for p in pos]
    assert len(pos) == len(vh) + len(vl), (len(pos), len(vh), len(vl))
    return ids, pos, obs


def masked_pll_one(AbLang, vh, vl, tok, device, bs=64):
    ids, pos, obs = encode_pair(vh, vl, tok)
    L = len(pos)
    base = torch.tensor(ids, dtype=torch.long)
    pos_t = torch.tensor(pos, dtype=torch.long)
    obs_t = torch.tensor(obs, dtype=torch.long)
    out = np.empty(L, dtype=np.float32)
    for s in range(0, L, bs):
        e = min(s + bs, L)
        p = pos_t[s:e]
        x = base.unsqueeze(0).repeat(e - s, 1)
        x[torch.arange(e - s), p] = MASK
        x = x.to(device, non_blocking=True)
        with torch.inference_mode():
            logits = AbLang(x).float()
            logits[:, :, SPECIAL] = -float("inf")
            lp = torch.log_softmax(logits, dim=-1)
            out[s:e] = lp[torch.arange(e - s, device=device), p.to(device), obs_t[s:e].to(device)].cpu().numpy()
    return out


def wt_ll_emb_batch(AbLang, pairs, tok, device, bs=16):
    """One unmasked pass per pair: per-residue WT LL + VH/VL mean-pooled embeddings."""
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    out_ll = [None] * len(pairs)
    out_eh = [None] * len(pairs)
    out_el = [None] * len(pairs)
    for st in range(0, len(order), bs):
        idxs = order[st:st + bs]
        chunk = [encode_pair(pairs[i][0], pairs[i][1], tok) for i in idxs]
        T = max(len(ids) for ids, _, _ in chunk)
        toks = torch.full((len(chunk), T), PAD, dtype=torch.long)
        for j, (ids, pos, obs) in enumerate(chunk):
            toks[j, :len(ids)] = torch.tensor(ids)
        x = toks.to(device, non_blocking=True)
        with torch.inference_mode():
            h = AbLang.AbRep(x).last_hidden_states  # (B,T,480) final LayerNorm
            logits = AbLang.AbHead(h).float()
            logits[:, :, SPECIAL] = -float("inf")
            lp = torch.log_softmax(logits, dim=-1)
        for j, (ids, pos, obs) in enumerate(chunk):
            vh, vl = pairs[idxs[j]]
            lh, ll = len(vh), len(vl)
            p = torch.tensor(pos, device=device)
            llv = lp[j, p, x[j, p]].cpu().numpy().astype(np.float32)
            eh = h[j, p[:lh]].float().mean(0).cpu().numpy().astype(np.float32)
            if ll:
                el = h[j, p[lh:]].float().mean(0).cpu().numpy().astype(np.float32)
            else:
                el = np.zeros(DIM, np.float32)
            out_ll[idxs[j]] = llv
            out_eh[idxs[j]] = eh
            out_el[idxs[j]] = el
    return out_ll, out_eh, out_el


def load_cache():
    if not CACHE.exists():
        return [], {}, {}, {}, {}
    z = np.load(CACHE, allow_pickle=True)
    vhs = [str(s) for s in z["vh"]]
    vls = [str(s) for s in z["vl"]]
    lengths = z["lengths"].astype(int)
    mpll_flat = z["mpll_flat"].astype(np.float32)
    wt_flat = z["wt_flat"].astype(np.float32)
    eh = z["emb_h"].astype(np.float32)
    el = z["emb_l"].astype(np.float32)
    mpll, wt, emb = {}, {}, {}
    off = 0
    for i in range(len(vhs)):
        k = pair_key(vhs[i], vls[i])
        L = int(lengths[i])
        mpll[k] = mpll_flat[off:off + L].copy()
        wt[k] = wt_flat[off:off + L].copy()
        emb[k] = (eh[i].copy(), el[i].copy())
        off += L
    return vhs, vls, mpll, wt, emb


def save_cache(vhs, vls, mpll, wt, emb):
    lengths = np.array([len(vh) + len(vl) for vh, vl in zip(vhs, vls)], dtype=np.int32)
    keys = [pair_key(vh, vl) for vh, vl in zip(vhs, vls)]
    mpll_flat = np.concatenate([mpll[k] for k in keys]) if keys else np.zeros(0, np.float32)
    wt_flat = np.concatenate([wt[k] for k in keys]) if keys else np.zeros(0, np.float32)
    eh = np.stack([emb[k][0] for k in keys]).astype(np.float32) if keys else np.zeros((0, DIM), np.float32)
    el = np.stack([emb[k][1] for k in keys]).astype(np.float32) if keys else np.zeros((0, DIM), np.float32)
    np.savez(CACHE, vh=np.array(vhs), vl=np.array(vls), lengths=lengths,
             mpll_flat=mpll_flat.astype(np.float32), wt_flat=wt_flat.astype(np.float32),
             emb_h=eh, emb_l=el)


def build_pairs(rows):
    seen = {}
    pairs = []
    for _, r in rows.iterrows():
        vh, vl = r["sequence_VH"], r["sequence_VL"]
        k = pair_key(vh, vl)
        if k not in seen:
            seen[k] = len(pairs)
            pairs.append((vh, vl))
    return pairs, seen


def bench(args):
    C.assert_core("bench start")
    rows = C.load_rows(include_fig6=True)
    pairs, _ = build_pairs(rows)
    ip = [i for i, (h, l) in enumerate(pairs) if l][0]
    iv = [i for i, (h, l) in enumerate(pairs) if not l][0]
    test = [pairs[ip], pairs[iv]]
    print(f"bench pairs: IgG lens=({len(test[0][0])},{len(test[0][1])}) VHH len={len(test[1][0])}", flush=True)
    AbLang, tok, hp = load_ablang("cuda")
    print("hparams", hp, flush=True)
    # verify tokenizer equivalence
    a = tok(["<%s>|<%s>" % test[0]], pad=False, w_extra_tkns=False)[0].tolist()
    b = encode_pair(test[0][0], test[0][1], tok)[0]
    print("tokenizer_match", a == b, "len", len(a), flush=True)
    for bs in [32, 64, 128]:
        t = time.time(); v = masked_pll_one(AbLang, test[0][0], test[0][1], tok, "cuda", bs); dt = time.time() - t
        print(f"pair len_res={len(v)} bs={bs}: {dt:.2f}s ({len(v)/dt:.0f} res/s) mean_mPLL={v.mean():.4f}", flush=True)
    t = time.time(); v = masked_pll_one(AbLang, test[1][0], test[1][1], tok, "cuda", 64); dt = time.time() - t
    print(f"VHH len_res={len(v)} bs=64: {dt:.2f}s ({len(v)/dt:.0f} res/s) mean_mPLL={v.mean():.4f}", flush=True)
    t = time.time(); ll, eh, el = wt_ll_emb_batch(AbLang, test, tok, "cuda", 8); dt = time.time() - t
    print(f"WT+emb 2 pairs: {dt:.2f}s norms={np.linalg.norm(eh[0]):.2f}/{np.linalg.norm(el[0]):.2f}", flush=True)
    print("BENCH_DONE", flush=True)


def run(args):
    t0 = time.time()
    h0 = C.assert_core("start")
    C.log(f"G1-B AbLang2 START dtype={args.dtype} bs={args.batch} core_ok={h0[:12]}")
    rows = C.load_rows(include_fig6=True)
    pairs, _ = build_pairs(rows)
    keys = [pair_key(vh, vl) for vh, vl in pairs]
    done_vhs, done_vls, mpll, wt, emb = load_cache()
    done = set(done_vhs[i] + "|" + done_vls[i] for i in range(len(done_vhs)))
    todo = [p for p in pairs if (p[0] + "|" + p[1]) not in done]
    print(f"pairs total={len(pairs)} cached={len(done_vhs)} todo={len(todo)} residues_todo={sum(len(h)+len(l) for h,l in todo)}", flush=True)

    AbLang, tok, hp = load_ablang("cuda")
    if args.dtype == "fp16":
        AbLang = AbLang.half()
    t_s = time.time()
    res_done = 0
    res_total = sum(len(h) + len(l) for h, l in todo)
    vhs = list(done_vhs); vls = list(done_vls)
    for i, (vh, vl) in enumerate(todo):
        v = masked_pll_one(AbLang, vh, vl, tok, "cuda", args.batch)
        k = pair_key(vh, vl)
        mpll[k] = v
        vhs.append(vh); vls.append(vl)
        res_done += len(v)
        if (i + 1) % 40 == 0 or i == len(todo) - 1:
            el = time.time() - t_s
            rate = res_done / el if el > 0 else 0
            eta = (res_total - res_done) / rate if rate > 0 else 0
            print(f"[masked] {i+1}/{len(todo)} pairs {res_done}/{res_total} res elapsed={el:.0f}s rate={rate:.0f} res/s ETA={eta:.0f}s", flush=True)
            if (i + 1) % 200 == 0 or i == len(todo) - 1:
                C.log(f"G1-B AbLang2 masked progress {i+1}/{len(todo)} pairs rate={rate:.0f} res/s ETA={eta:.0f}s")
    C.log(f"G1-B AbLang2 masked PLL done {len(todo)} pairs {res_total} residues in {time.time()-t_s:.1f}s")
    C.assert_core("after masked PLL")
    t_w = time.time()
    w_ll, w_eh, w_el = wt_ll_emb_batch(AbLang, pairs, tok, "cuda", bs=args.wt_batch)
    for (vh, vl), ll, eh, el in zip(pairs, w_ll, w_eh, w_el):
        k = pair_key(vh, vl)
        wt[k] = ll.astype(np.float32); emb[k] = (eh.astype(np.float32), el.astype(np.float32))
    C.log(f"G1-B AbLang2 WT LL + emb done {len(pairs)} pairs in {time.time()-t_w:.1f}s")
    save_cache(vhs, vls, mpll, wt, emb)
    assemble(rows, pairs, mpll, wt, emb, args.dtype, args.batch, t0)
    C.assert_core("end")
    C.log(f"G1-B AbLang2 COMPLETE total={time.time()-t0:.1f}s")


def assemble(rows, pairs, mpll, wt, emb, dtype, bs, t0):
    N = len(rows)
    VH = np.zeros((N, DIM), np.float32)
    VL = np.zeros((N, DIM), np.float32)
    VL_mask = np.zeros(N, bool)
    cols = {k: np.full(N, np.nan, np.float64) for k in
            ["mp_h", "mp_l", "mp_mean", "mp_rw", "wt_h", "wt_l", "wt_mean", "wt_rw", "en_h", "en_l"]}
    for i, r in rows.iterrows():
        vh, vl = r["sequence_VH"], r["sequence_VL"]
        k = pair_key(vh, vl)
        m = mpll[k]; w = wt[k]; eh, el = emb[k]
        lh, ll_ = len(vh), len(vl)
        mh = float(m[:lh].mean()); wh = float(w[:lh].mean())
        cols["mp_h"][i] = mh; cols["wt_h"][i] = wh
        cols["en_h"][i] = float(np.linalg.norm(eh)); VH[i] = eh
        if ll_:
            ml = float(m[lh:].mean()); wl = float(w[lh:].mean())
            cols["mp_l"][i] = ml; cols["wt_l"][i] = wl
            cols["mp_mean"][i] = 0.5 * (mh + ml); cols["wt_mean"][i] = 0.5 * (wh + wl)
            cols["mp_rw"][i] = float(m.mean()); cols["wt_rw"][i] = float(w.mean())
            cols["en_l"][i] = float(np.linalg.norm(el)); VL[i] = el; VL_mask[i] = True
        else:
            cols["mp_mean"][i] = mh; cols["wt_mean"][i] = wh
            cols["mp_rw"][i] = mh; cols["wt_rw"][i] = wh
    out = pd.DataFrame({"cohort": rows["cohort"].values, "row_id": rows["row_id"].values,
                        "antibody_id": rows["antibody_id"].values})
    if "state" in rows.columns:
        out["state"] = rows["state"].values
    out["AbLang2_masked_PLL_paired"] = cols["mp_rw"]
    out["AbLang2_masked_PLL_VH"] = cols["mp_h"]
    out["AbLang2_masked_PLL_VL"] = cols["mp_l"]
    out["AbLang2_masked_PLL_mean"] = cols["mp_mean"]
    out["AbLang2_masked_PLL_residue_weighted"] = cols["mp_rw"]
    out["AbLang2_WT_LL_paired"] = cols["wt_rw"]
    out["AbLang2_WT_LL_VH"] = cols["wt_h"]
    out["AbLang2_WT_LL_VL"] = cols["wt_l"]
    out["AbLang2_WT_LL_mean"] = cols["wt_mean"]
    out["AbLang2_WT_LL_residue_weighted"] = cols["wt_rw"]
    out["AbLang2_emb_norm_H"] = cols["en_h"]
    out["AbLang2_emb_norm_L"] = cols["en_l"]
    out.to_csv(PER_ANTIBODY, index=False, float_format="%.8g")
    Fvmean = np.where(VL_mask[:, None], 0.5 * (VH + VL), VH).astype(np.float32)
    Fvconcat = np.concatenate([VH, VL], axis=1).astype(np.float32)
    np.savez_compressed(EMB_NPZ, row_id=rows["row_id"].values.astype(str),
                        cohort=rows["cohort"].values.astype(str),
                        VH=VH, VL=VL, VL_mask=VL_mask, Fv_mean=Fvmean, Fv_concat=Fvconcat,
                        EMB_DIM=np.array([DIM]), model=np.array([MODEL_NAME]))
    import ablang2
    info = {"schema": "echo_v63_gpu_final.task_g1_ablang2.v1", "generated_utc": C.utcnow(),
            "core_sha256_start": C.EXPECT_SHA, "core_sha256_end": C.sha256(C.CORE),
            "model": MODEL_NAME, "ablang2_version": getattr(ablang2, "__version__", None),
            "weights": "Delower/ablang2-paired-weights (HF-mirror) model.pt 179,314,477 B; official Zenodo record 10185169 returned HTTP 403 from host; weights byte-size matches official ablang2-paired checkpoint",
            "architecture": "12 encoder blocks, hidden 480, 20 heads, vocab 26",
            "dtype": dtype, "masked_batch_size": int(bs),
            "n_rows": int(N), "n_rows_708_cohorts": 708, "n_rows_fig6": int(N - 708),
            "n_unique_pairs": len(pairs), "total_residues_scored": int(sum(len(h) + len(l) for h, l in pairs)),
            "masked_pll_definition": "strict masked PLL on native paired encoding <VH>|<VL> (VHH <VH>|): one forward per residue position with that token masked; log P(obs aa | paired context); special-token logits set -inf before log-softmax; mean over residues. AbLang2_masked_PLL_paired = mean over all VH+VL residues; _mean=0.5*(VHmean+VLmean) for IgG / VH for VHH; _residue_weighted = same as paired.",
            "wt_ll_definition": "single unmasked pass over paired encoding; mean log P(obs aa | full paired sequence); special-token logits -inf.",
            "embedding_definition": "AbRep final_hidden_states (post LayerNorm) mean-pooled over residue tokens, VH and VL separately (480-d each); Fv_mean=0.5(VH+VL) (VHH=VH); Fv_concat=[VH;VL] 960-d; VHH VL=zeros, VL_mask=False.",
            "seconds": round(time.time() - t0, 1)}
    RUN_JSON.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--dtype", default="fp32", choices=["fp16", "fp32"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--wt_batch", type=int, default=16)
    args = ap.parse_args()
    C.OUT.mkdir(parents=True, exist_ok=True)
    if args.bench:
        bench(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
