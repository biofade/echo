"""ECHO v6.3 Phase 3 MPNN helper: Tier-1 SolubleMPNN site log-probabilities and
independent WT-vs-redesign ProteinMPNN audit.

Tier-1 protocol (used only as a guidance filter, never as the objective):
  * one SolubleMPNN v_48_020 forward per optimization state on the current
    backbone (identical N,CA,C,O to WT; the v4 mutator only replaces side chains)
    with the current sequence and decoder noise seed 101;
  * the model returns a full [L, 21] log-softmax matrix; for candidate i->a,
    dLL_site = log p(a | backbone,current_seq)[i] - log p(wt_i | ...)[i];
  * top-5 = the five amino acids with the highest SolubleMPNN log-probability at
    that site (WT included if it is in the top five);
  * candidate passes iff dLL_site >= -0.05 OR (mutant is in top-5 AND
    dLL_site >= -0.20).

Independent audit protocol (same as v6):
  * WT and final redesign sequences are scored as a paired batch on the SAME
    WT backbone with identical paired decoder noise (seed 101; randn[1]=randn[0]);
  * per-residue LL = log p(native AA at that position | backbone, paired noise);
    dLL = LL(mut)-LL(WT); dLL_per_res = mean over all residues;
  * vanilla_model_weights/v_48_020.pt was never used during optimization;
    soluble_model_weights/v_48_020.pt is the Tier-1 model.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MPNN = ROOT / "echo_v50_exp" / "external" / "ProteinMPNN"
RES = ROOT / "results" / "echo_v63"
if str(MPNN) not in sys.path:
    sys.path.insert(0, str(MPNN))

import torch  # noqa: E402
import protein_mpnn_utils as pmu  # noqa: E402

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA_IDX = {a: i for i, a in enumerate(ALPHABET[:20])}
AA20 = list(ALPHABET[:20])


def load_model(kind: str, threads: int = 2):
    torch.set_num_threads(int(threads))
    weights = MPNN / ("soluble_model_weights" if kind == "soluble" else "vanilla_model_weights") / "v_48_020.pt"
    ckpt = torch.load(str(weights), map_location="cpu")
    model = pmu.ProteinMPNN(ca_only=False, num_letters=21, node_features=128, edge_features=128,
                            hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                            augment_eps=0.0, k_neighbors=ckpt["num_edges"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def template_from_pdb(pdb_path):
    """Build a gap-free ProteinMPNN template from a PDB.

    pmu.parse_PDB pads missing residue numbers with '-' (sequence gaps); the
    v6.3 mutator/structure loader stores only present residues.  We therefore
    compact each chain by dropping '-' positions and their NaN backbone coords,
    so template length and order equal the structure sequence exactly.
    """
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


def template_from_st(st, name="state"):
    """Build a gap-free template directly from a v6.3 structure record list.

    Uses the N,CA,C,O coordinates stored in the structure (identical to the PDB
    parser output) and chain order as present in st['recs'] (H then L).
    """
    order = []
    for r in st["recs"]:
        ch = str(r["chain"])
        if ch not in order:
            order.append(ch)
    assert order == ["H", "L"], f"unexpected chain order {order}"
    d = {"name": name, "num_of_chains": 2}
    seqs = []
    for ch in ["H", "L"]:
        recs = [r for r in st["recs"] if str(r["chain"]) == ch]
        seq = "".join(str(r["aa1"]) for r in recs)
        d[f"seq_chain_{ch}"] = seq
        cc = {}
        for atom in ["N", "CA", "C", "O"]:
            arr = []
            for r in recs:
                xyz = None
                for nm, xx in zip(r.get("atom_names", []), r.get("atom_coords", [])):
                    if nm == atom:
                        xyz = xx
                        break
                if xyz is None:
                    arr.append([np.nan, np.nan, np.nan])
                else:
                    arr.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
            cc[f"{atom}_chain_{ch}"] = arr
        d[f"coords_chain_{ch}"] = cc
        seqs.append(seq)
    d["seq"] = "".join(seqs)
    return d


def template_ok(template, seq):
    # current/mutant sequences may differ from the WT template at mutated sites; only length/order matters here
    h = template["seq_chain_H"]; l = template["seq_chain_L"]
    return (len(h) + len(l) == len(seq) and len(h) > 0 and len(l) > 0)


def template_matches_wt(template, seq):
    return template["seq_chain_H"] + template["seq_chain_L"] == seq


def _prep(template, seq):
    d = copy.copy(template)
    wh = len(template["seq_chain_H"])
    d["seq_chain_H"] = seq[:wh]
    d["seq_chain_L"] = seq[wh:]
    d["seq"] = seq
    return d


def seq_site_logprobs(model, template, seq, noise_seed: int = 101, threads: int = 2):
    """Single-state SolubleMPNN forward -> [L,20] amino-acid log-probs (seq order).

    The returned matrix is the log-softmax over the 20 standard amino acids at
    every position of the current sequence.  It is the exact object used by the
    Tier-1 gate at each state.
    """
    L = len(seq)
    # template holds the WT sequence; current states may differ at mutated sites.
    # Only the chain lengths/order matter: _prep writes the current sequence into
    # the same H-then-L backbone slot order.
    assert len(template["seq_chain_H"]) + len(template["seq_chain_L"]) == L, "template length mismatch"
    d = _prep(template, seq)
    d["name"] = "state"
    cid = {"state": (["H", "L"], [])}
    out = pmu.tied_featurize([d], "cpu", cid)
    X, S, mask, lengths = out[0], out[1], out[2], out[3]
    chain_M, chain_encoding_all = out[4], out[5]
    chain_M_pos, residue_idx = out[10], out[12]
    assert int(lengths[0]) == L, (int(lengths[0]), L)
    torch.manual_seed(int(noise_seed))
    randn = torch.randn(chain_M.shape)
    with torch.no_grad():
        lp = model(X, S, mask, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn)
    return lp[0, :L, :20].detach().cpu().numpy().astype(float)


def paired_loglik(model, template, wt_seq, mut_seq, noise_seed: int = 101):
    """Paired WT/mutant forward on same WT backbone + identical decoder noise.

    Returns per-residue LL arrays (WT, mutant) in wt_seq order.
    """
    L = len(wt_seq)
    assert len(mut_seq) == L
    assert template_matches_wt(template, wt_seq), "template sequence order does not match wt_seq"
    d_wt = _prep(template, wt_seq)
    d_mut = _prep(template, mut_seq)
    d_wt["name"] = "wt"
    d_mut["name"] = "mut"
    out = pmu.tied_featurize([d_wt, d_mut], "cpu", {"wt": (["H", "L"], []), "mut": (["H", "L"], [])})
    X, S, mask, lengths = out[0], out[1], out[2], out[3]
    chain_M, chain_encoding_all = out[4], out[5]
    chain_M_pos, residue_idx = out[10], out[12]
    assert int(lengths[0]) == L, (int(lengths[0]), L)
    torch.manual_seed(int(noise_seed))
    randn = torch.randn(chain_M.shape)
    randn[1] = randn[0]
    with torch.no_grad():
        lp = model(X, S, mask, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn)
    idx = torch.arange(L)
    ll_wt = lp[0, idx, S[0, :L]].detach().cpu().numpy().astype(float)
    ll_mut = lp[1, idx, S[1, :L]].detach().cpu().numpy().astype(float)
    return ll_wt, ll_mut


# ---------------------------------------------------------------------------
# Independent audit worker (vanilla + soluble, paired noise seed 101)
# ---------------------------------------------------------------------------

_AUDIT_MODELS = None


def _audit_init(threads: int = 2):
    global _AUDIT_MODELS
    _AUDIT_MODELS = {"vanilla": load_model("vanilla", threads), "soluble": load_model("soluble", threads)}


def _audit_chunk(tasks, seeds):
    """tasks: list of dicts {antibody, pdb_wt, wt_seq, mut_seq, n_mut}."""
    out_ab = []
    out_res = []
    for task in tasks:
        ab = task["antibody"]
        t0 = time.time()
        template = task.get("template") or template_from_pdb(task["pdb_wt"])
        wt_seq = task["wt_seq"]
        mut_seq = task["mut_seq"]
        assert template_matches_wt(template, wt_seq), f"{ab}: template mismatch"
        wh = len(template["seq_chain_H"])
        L = len(wt_seq)
        mut_pos = [i for i in range(L) if wt_seq[i] != mut_seq[i]]
        assert len(mut_pos) == int(task["n_mut"]), (ab, len(mut_pos), task["n_mut"])
        for mk in ["vanilla", "soluble"]:
            model = _AUDIT_MODELS[mk]
            seed_ll = []
            for seed in seeds:
                ll_wt, ll_mut = paired_loglik(model, template, wt_seq, mut_seq, int(seed))
                seed_ll.append((ll_wt, ll_mut))
            ll_wt = np.mean([x[0] for x in seed_ll], axis=0)
            ll_mut = np.mean([x[1] for x in seed_ll], axis=0)
            dll = ll_mut - ll_wt
            out_ab.append({
                "antibody": ab, "model": mk,
                "n_res": int(L), "n_seeds": len(seeds), "seeds": [int(s) for s in seeds],
                "wt_mean_LL": float(ll_wt.mean()), "mut_mean_LL": float(ll_mut.mean()),
                "dLL_sum": float(dll.sum()), "dLL_per_res": float(dll.mean()),
                "dLL_per_res_definition": "mean over all residues of [LL(mut)-LL(WT)]",
                "mut_site_mean_dLL": (float(dll[mut_pos].mean()) if mut_pos else None),
                "mut_site_dLL_sum": (float(dll[mut_pos].sum()) if mut_pos else None),
                "mut_positions_concat_idx": [int(x) for x in mut_pos],
                "seconds": float(time.time() - t0),
            })
            for i in range(L):
                out_res.append({
                    "antibody": ab, "model": mk, "position": int(i),
                    "chain": ("H" if i < wh else "L"),
                    "domain_pos": int((i + 1) if i < wh else (i - wh + 1)),
                    "wt": wt_seq[i], "mut": mut_seq[i],
                    "ll_wt": float(ll_wt[i]), "ll_mut": float(ll_mut[i]),
                    "dll": float(dll[i]), "mutated": bool(i in set(mut_pos)),
                })
    return out_ab, out_res


def run_mpnn_audit(traj, pdb_dir, out_json=None, out_csv=None, workers: int = 4, seeds=(101,),
                   templates=None):
    """Independent vanilla + soluble audit over 20 WT/redesign pairs."""
    t0 = time.time()
    traj = [r for r in traj if r.get("status") == "ok"]
    tasks = []
    for r in traj:
        t = {"antibody": r["antibody"], "pdb_wt": str(Path(pdb_dir) / f"{r['antibody']}_wt.pdb"),
             "wt_seq": r["wt_seq"], "mut_seq": r["final_seq"], "n_mut": r["n_mut"]}
        if templates is not None and r["antibody"] in templates:
            t["template"] = templates[r["antibody"]]
        tasks.append(t)
    chunks = [tasks[i::workers] for i in range(workers)]
    all_ab = []
    all_res = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_audit_init, initargs=(2,)) as ex:
        futs = [ex.submit(_audit_chunk, c, list(seeds)) for c in chunks if c]
        for fut in as_completed(futs):
            ab_rows, res_rows = fut.result()
            all_ab.extend(ab_rows)
            all_res.extend(res_rows)
    # stable ordering
    order = {r["antibody"]: i for i, r in enumerate(traj)}
    all_ab = sorted(all_ab, key=lambda x: (order.get(x["antibody"], 999), x["model"]))
    all_res = sorted(all_res, key=lambda x: (order.get(x["antibody"], 999), x["model"], x["position"]))
    audit = {
        "status": "ok",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software": "official ProteinMPNN v_48_020 (protein_mpnn_utils.ProteinMPNN forward; score_only path equivalent)",
        "models": {"vanilla": "vanilla_model_weights/v_48_020.pt",
                   "soluble": "soluble_model_weights/v_48_020.pt"},
        "noise_seeds": [int(s) for s in seeds],
        "paired_noise": "identical decoder noise tensor for WT and mutant rows within an antibody (randn[1]=randn[0])",
        "backbone": "same WT backbone for WT and mutant (N,CA,C,O preserved by mutator); mutant sequence supplied via seq_chain_H/L",
        "deltaLL_definition": "mean per-residue [log p(native AA|backbone) mut - wt]; higher = mutant more native-like; dLL_per_res = mean over all residues; dLL_sum = sum over residues",
        "per_antibody": all_ab,
        "n_antibodies": len(set(x["antibody"] for x in all_ab)),
        "seconds": float(time.time() - t0),
    }
    if out_json:
        Path(out_json).write_text(json.dumps(audit, indent=1), encoding="utf-8")
    if out_csv:
        pd.DataFrame(all_res).to_csv(out_csv, index=False)
    return audit


if __name__ == "__main__":
    print("helper module: import from phase3_desticking_v63.py")
