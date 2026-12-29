#!/usr/bin/env python3
"""ECHO v6.3 FINAL GPU Task G4 -- Part 5: unified same-machine CPU vs GPU
throughput benchmark on 30 deterministic GDPa3 Fvs.

Run on the RTX 4080 SUPER host (same machine for CPU and GPU arms):
  OMP_NUM_THREADS=1 taskset -c 0     python task_g4_throughput.py --stage single
  OMP_NUM_THREADS=1 taskset -c 0-15  python task_g4_throughput.py --stage pool
  python task_g4_throughput.py --stage gpu --gpu-models ...
  python task_g4_throughput.py --stage compile

CPU arm: 30 deterministic GDPa3 Fvs (same selection as nc_boost task5:
phase1_gdpa3_scores sorted by antibody_name, unique(round(linspace(0,79,30)))),
warmup 5, 3 repeats.  ECHO v6.3 core (scoring only), ECHO full (PDB parse +
core), SAP10+classical (parse + pI/pI_HH/net charge/GRAVY + SASA + atom-SAP
R=10 top-10% surface mean), combined; 1 thread sequential and 16-worker
process pool (each worker 1 BLAS thread; pinned to CPUs 0-15 = 16 distinct
physical cores on the Xeon 8352V host, siblings 64-79).

GPU arm (RTX 4080 SUPER 32GB, same host, same 30 Fvs): ESM-2 35M WT marginal,
ESM-2 650M WT marginal, ESM-2 650M strict masked PLL (if feasible),
AbLang2 paired WT marginal, ProteinMPNN (+SolubleMPNN) native-sequence
score-only on the PDBs, single forward per PDB, seed 101.

GPU runs are done when nvidia-smi shows the card relatively idle; shared-host
caveat is recorded (g1/g2/g3 may run concurrently on this host).

Extrapolations use 100,000 candidates; illustrative rental assumptions:
16-core CPU node USD 0.25/h, 1x RTX 4080 SUPER USD 0.40/h (clearly labelled;
GPU-hours are also reported undiscounted).

Writes (results/echo_v63_gpu_final/):
  _task_g4_throughput_cpu_single.json, _task_g4_throughput_cpu_pool.json,
  _task_g4_throughput_gpu.json, task_g4_unified_throughput.csv,
  task_g4_throughput_summary.json, PROGRESS_LOG.md append
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
# torch 2.8 defaults torch.load(weights_only=True); fair-esm checkpoints carry
# an argparse.Namespace (the same checkpoints g1 loaded). Allow legacy load.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g4_common as C

ROOT = C.ROOT
OUT = C.OUT
G3_CSV = ROOT / "results" / "echo_v63_blind" / "phase1_gdpa3_scores.csv"
PRIOR_PATH = ROOT / "results" / "echo_v63" / "natural_prior_v63.json"
MEDIANS_PATH = ROOT / "results" / "echo_v63" / "phase3_scaffold_medians_v63.json"
MPNN_DIR = ROOT / "echo_v50_exp" / "external" / "ProteinMPNN"
ESM35_LOCAL = Path("/path/to/remote_home/models/esm2_t12_35M_UR50D.pt")
ESM650_LOCAL = Path("/path/to/remote_home/models/esm2_t33_650M_UR50D.pt")

J_SINGLE = OUT / "_task_g4_throughput_cpu_single.json"
J_POOL = OUT / "_task_g4_throughput_cpu_pool.json"
J_GPU = OUT / "_task_g4_throughput_gpu.json"
CSV_OUT = OUT / "task_g4_unified_throughput.csv"
JSON_OUT = OUT / "task_g4_throughput_summary.json"

N_BENCH = 30
WARMUP_N = 5
N_REPEATS = 3
N_WORKERS = 16
CPU_PRICE_USD_H = 0.25      # illustrative 16-core node rental; NOT a quote
GPU_PRICE_USD_H = 0.40      # illustrative 1x RTX 4080 SUPER rental; NOT a quote
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


# --------------------------------------------------------------------------- #
# selection / path resolution
# --------------------------------------------------------------------------- #
def _resolve_pdb(p) -> str:
    s = str(p).replace("\\", "/")
    k = s.find("data_cache/")
    if k >= 0:
        return str(ROOT / s[k:])
    return s


def select_bench() -> pd.DataFrame:
    g3 = pd.read_csv(G3_CSV, low_memory=False).sort_values("antibody_name").reset_index(drop=True)
    assert len(g3) == 80
    idx = np.unique(np.round(np.linspace(0, len(g3) - 1, N_BENCH)).astype(int))
    assert len(idx) == N_BENCH
    sel = g3.iloc[idx].copy().reset_index(drop=True)
    sel["bench_index"] = idx
    sel["pdb_path"] = sel["pdb_path"].map(_resolve_pdb)
    missing = [p for p in sel["pdb_path"] if not Path(p).exists()]
    assert not missing, f"missing PDBs: {missing[:3]}"
    return sel


def _cpu_name() -> str:
    try:
        for ln in open("/proc/cpuinfo", errors="ignore"):
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown CPU"


def _affinity_str() -> str:
    try:
        return subprocess.run(["taskset", "-pc", str(os.getpid())], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _nvidia_smi() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=15).strip()
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        return {"raw": out, "name": parts[0] if len(parts) > 0 else "",
                "mem_used_mib": float(parts[1]) if len(parts) > 1 else None,
                "mem_total_mib": float(parts[2]) if len(parts) > 2 else None,
                "util_gpu_pct": float(parts[3]) if len(parts) > 3 else None}
    except Exception as e:
        return {"error": repr(e)}


# --------------------------------------------------------------------------- #
# CPU scoring primitives (copied from nc_boost task5, identical protocol)
# --------------------------------------------------------------------------- #
def _atom_sap(st, sasa_atom, R):
    from scipy.spatial import cKDTree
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


def _top_sap(res_sap, surf_mask):
    v = np.sort(res_sap[surf_mask])[::-1]
    k = max(3, int(math.ceil(0.10 * len(v)))) if len(v) else 0
    return float(v[:k].mean()) if k else 0.0


def _hh_charge(e6, seq, pH, n_chains=2):
    q = sum(e6.hh_charge_sidechain(a, pH) for a in str(seq))
    nt, ct = e6.hh_terminus(pH)
    return float(q + n_chains * (nt + ct))


def _hh_pi(e6, seq, n_chains=2):
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _hh_charge(e6, seq, mid, n_chains) > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _import_echo():
    for p in [ROOT / "scripts" / "echo_v63", ROOT / "scripts" / "echo_v5", ROOT / "scripts" / "echo_v4"]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import echo63_core as e6
    import echo5_cdr as c5
    import echo4_core as e4
    return e6, c5, e4


def _score_one_cpu(row, prior, medians, e6, c5, e4, do_echo=True, do_sap=True) -> dict:
    from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint
    if not isinstance(row, dict):
        row = row._asdict() if hasattr(row, "_asdict") else row.to_dict()
    pc0 = time.process_time()
    t0 = time.perf_counter()
    st = e4.load_structure(str(row["pdb_path"]))
    t_load = time.perf_counter()
    vh = str(row["vh_protein_sequence"]).strip().upper()
    vl = str(row["vl_protein_sequence"]).strip().upper()
    seqs = {}
    for rr in st["recs"]:
        seqs.setdefault(str(rr["chain"]), []).append(str(rr["aa1"]))
    sq = {k: "".join(v) for k, v in seqs.items()}
    assert sq.get("H") == vh and sq.get("L") == vl, f"sequence mismatch {row['antibody_name']}"
    out = {"antibody_name": str(row["antibody_name"]), "pdb_path": str(row["pdb_path"]),
           "n_res": int(len(st["recs"])), "parse_s": float(t_load - t0)}
    t_core_end = t_load
    if do_echo:
        ranges = c5.locate(vh, vl)
        cmask = c5.cdr_chains_mask(st, ranges, expand=1)
        expo = e6.exposure_v61(st)
        ps = e6.protonation_v61(st, 7.4, 0.15, 298.15, True, expo, "HH")
        fc = e6.v63_fields(st, prior, env="PBS_74", cap_c_term=True, prot_mode="HH",
                           center_mask=cmask, expo=expo, prot_state=ps)
        fw = e6.v63_fields(st, prior, env="PBS_74", cap_c_term=True, prot_mode="HH",
                           expo=expo, prot_state=ps)
        rc = e6.standardize_scaffold(e6.stick_dict(fc), medians["cdr"], prior)
        rw = e6.standardize_scaffold(e6.stick_dict(fw), medians["whole"], prior)
        t_core_end = time.perf_counter()
        out.update({
            "echo_core_s": float(t_core_end - t_load),
            "echo_total_s": float(t_core_end - t0),
            "R_LSE_A_whole_scaf": float(rw["R_LSE_A_scaf"]),
            "R_LSE_A_cdr_scaf": float(rc["R_LSE_A_scaf"]),
            "stick_anion_whole": float(fw["stick_anion"]),
            "stick_hyd_em_whole": float(fw["stick_hyd_em"]),
            "stick_self_em_whole": float(fw["stick_self_em"]),
        })
    t_cls_end = t_core_end
    t_sap_end = t_core_end
    if do_sap:
        seqcat = vh + vl
        pI = float(IsoelectricPoint(seqcat).pi())
        pI_hh = _hh_pi(e6, seqcat, 2)
        net_charge = _hh_charge(e6, seqcat, 7.4, 2)
        gravy = float(np.mean([KD.get(a, 0.0) for a in seqcat]))
        t_cls_end = time.perf_counter()
        sasa = e6.sasa_structure(st)
        surf = np.asarray(sasa["rsasa"], float) >= 0.15
        s10 = _atom_sap(st, sasa["atom_sasa"], 10.0)
        sap10 = _top_sap(s10["residue_sap"], surf)
        t_sap_end = time.perf_counter()
        out.update({"classical_s": float(t_cls_end - t_core_end),
                    "sap10_s": float(t_sap_end - t_cls_end),
                    # parse + classical + SAP10, EXCLUDING any ECHO time
                    "sap_classical_total_s": float((t_load - t0) + (t_cls_end - t_core_end) + (t_sap_end - t_cls_end)),
                    "pI": pI, "pI_hh": pI_hh, "net_charge": net_charge,
                    "GRAVY": gravy, "SAP10": sap10})
    out["combined_all_s"] = float(t_sap_end - t0)
    out["cpu_s"] = float(time.process_time() - pc0)
    return out


def _agg(vals):
    v = np.asarray(vals, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def _thread_env():
    return {v: os.environ.get(v) for v in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}


def cpu_single(args):
    C.assert_core("cpu single start")
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"
    sel = select_bench()
    e6, c5, e4 = _import_echo()
    prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    medians = json.loads(MEDIANS_PATH.read_text(encoding="utf-8"))
    rss = _affinity_str()
    C.log(f"CPU single START n={len(sel)} warmup={WARMUP_N} repeats={N_REPEATS} env={_thread_env()} affinity={rss}", "g4-thru")
    t0 = time.perf_counter()
    warm = [_score_one_cpu(sel.iloc[i], prior, medians, e6, c5, e4) for i in range(WARMUP_N)]
    warm_s = time.perf_counter() - t0
    C.log(f"single warm-up {WARMUP_N} in {warm_s:.1f}s", "g4-thru")
    reps = []
    for rep in range(1, N_REPEATS + 1):
        tr = time.perf_counter()
        rows = [_score_one_cpu(r, prior, medians, e6, c5, e4) for r in sel.itertuples(index=False)]
        wall = time.perf_counter() - tr
        # verify frozen-core path reproduces the published phase1 GDPa3 sticks
        md = 0.0
        for r, g in zip(sel.itertuples(index=False), rows):
            md = max(md, abs(g["stick_anion_whole"] - float(r.PBS_HH_whole_stick_anion)),
                     abs(g["stick_hyd_em_whole"] - float(r.PBS_HH_whole_stick_hyd_em)),
                     abs(g["stick_self_em_whole"] - float(r.PBS_HH_whole_stick_self_em)))
        assert md < 1e-9, md
        reps.append({"repeat": rep, "wall_s": float(wall), "rows": rows,
                     "max_abs_stick_diff": float(md),
                     "wall_per_ab_s": float(wall / len(rows))})
        C.log(f"single repeat {rep}/{N_REPEATS} wall={wall:.1f}s per_Ab={wall/len(rows):.3f}s maxdiff={md:.2e}", "g4-thru")
    # per-antibody means over repeats
    metric_keys = ["parse_s", "echo_core_s", "echo_total_s", "classical_s", "sap10_s",
                   "sap_classical_total_s", "combined_all_s", "cpu_s"]
    per_ab = {k: [] for k in metric_keys}
    for i in range(len(sel)):
        for k in metric_keys:
            per_ab[k].append(float(np.mean([rep["rows"][i][k] for rep in reps])))
    stats = {k: _agg(per_ab[k]) for k in metric_keys}
    doc = {
        "stage": "cpu_single", "n_structures": len(sel), "warmup_n": WARMUP_N,
        "n_repeats": N_REPEATS, "thread_env": _thread_env(),
        "affinity": rss, "cpu": _cpu_name(), "nproc": os.cpu_count(),
        "warmup_s": float(warm_s), "repeat_walls_s": [r["wall_s"] for r in reps],
        "max_abs_stick_diff": max(r["max_abs_stick_diff"] for r in reps),
        "stats": stats, "per_antibody_mean_s": per_ab,
        "antibodies": sel["antibody_name"].tolist(),
        "note": "1 sequential process; 1 BLAS thread; pinned to a single CPU (taskset); ECHO path identical to scripts/echo_v63_final/task2_rescore.py; SAP10+classical same definitions as nc_boost task5.",
    }
    _atomic_json(J_SINGLE, doc)
    C.log(f"CPU single DONE wall={time.perf_counter()-t0:.1f}s; echo_total mean={stats['echo_total_s']['mean']:.3f}s; combined={stats['combined_all_s']['mean']:.3f}s", "g4-thru")


_W = {}


def _pool_init():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    e6, c5, e4 = _import_echo()
    _W["e6"], _W["c5"], _W["e4"] = e6, c5, e4
    _W["prior"] = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    _W["medians"] = json.loads(MEDIANS_PATH.read_text(encoding="utf-8"))


def _pool_task(task):
    mode = task["mode"]
    r = _score_one_cpu(task["row"], _W["prior"], _W["medians"], _W["e6"], _W["c5"], _W["e4"],
                       do_echo=(mode != "sap"), do_sap=(mode != "echo"))
    return {"antibody_name": r["antibody_name"], "mode": mode,
            "key_s": float(r["echo_total_s"] if mode == "echo" else
                           r["sap_classical_total_s"] if mode == "sap" else r["combined_all_s"]),
            "echo_total_s": r.get("echo_total_s"), "sap_classical_total_s": r.get("sap_classical_total_s"),
            "combined_all_s": r.get("combined_all_s"), "cpu_s": r["cpu_s"]}


def cpu_pool(args):
    C.assert_core("cpu pool start")
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"
    sel = select_bench()
    rss = _affinity_str()
    modes = ["echo", "sap", "combined"]
    C.log(f"CPU pool START workers={N_WORKERS} modes={modes} n={len(sel)} warmup={WARMUP_N} repeats={N_REPEATS} env={_thread_env()} affinity={rss}", "g4-thru")
    t0 = time.perf_counter()
    out_modes = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_pool_init) as ex:
        for mode in modes:
            tasks = [{"mode": mode, "row": r} for r in sel.to_dict("records")]
            tw = time.perf_counter()
            wres = list(ex.map(_pool_task, tasks[:WARMUP_N]))
            warm_s = time.perf_counter() - tw
            reps = []
            for rep in range(1, N_REPEATS + 1):
                tr = time.perf_counter()
                res = list(ex.map(_pool_task, tasks))
                wall = time.perf_counter() - tr
                assert len(res) == len(sel)
                assert all(np.isfinite(r["key_s"]) for r in res)
                cpu_sum = float(sum(r["cpu_s"] for r in res))
                reps.append({"repeat": rep, "wall_s": float(wall), "per_unit_s": float(wall / len(res)),
                             "cpu_seconds_sum": cpu_sum,
                             "parallel_efficiency_cpu_over_wall_x_workers": float(cpu_sum / (wall * N_WORKERS)) if wall > 0 else None,
                             "per_antibody_s": [float(r["key_s"]) for r in res]})
                C.log(f"pool mode={mode} repeat {rep}/{N_REPEATS} wall={wall:.2f}s per_Ab={wall/len(res):.3f}s cpu_sum={cpu_sum:.1f}s eff={cpu_sum/(wall*N_WORKERS):.2f}", "g4-thru")
            walls = [r["wall_s"] for r in reps]
            per_unit = [r["per_unit_s"] for r in reps]
            out_modes[mode] = {
                "mode": mode, "warmup_s": float(warm_s), "repeat_walls_s": walls,
                "repeat_per_unit_s": per_unit, "repeats": reps,
                "stats_per_repeat_unit": _agg(per_unit),
                "mean_wall_30_s": float(np.mean(walls)),
                "mean_cpu_seconds_sum_per_repeat": float(np.mean([r["cpu_seconds_sum"] for r in reps])),
                "mean_parallel_efficiency": float(np.mean([r["parallel_efficiency_cpu_over_wall_x_workers"] for r in reps])),
            }
    doc = {"stage": "cpu_pool", "workers": N_WORKERS, "threads_per_worker": 1,
           "n_structures": len(sel), "warmup_n": WARMUP_N, "n_repeats": N_REPEATS,
           "thread_env": _thread_env(), "affinity": rss, "cpu": _cpu_name(),
           "cpu_count": os.cpu_count(), "modes": out_modes,
           "antibodies": sel["antibody_name"].tolist(),
           "note": "16 worker processes (ProcessPoolExecutor), each 1 BLAS thread, pinned to CPUs 0-15 = 16 distinct physical cores (thread_siblings 0<->64, 1<->65, ...); 128 logical CPUs on host, shared with other GPU-host jobs."}
    _atomic_json(J_POOL, doc)
    C.log(f"CPU pool DONE wall={time.perf_counter()-t0:.1f}s", "g4-thru")


# --------------------------------------------------------------------------- #
# GPU benchmarks
# --------------------------------------------------------------------------- #
def _gpu_load_json():
    if J_GPU.exists():
        return json.loads(J_GPU.read_text(encoding="utf-8"))
    return {"stage": "gpu", "models": {}, "created": C.now()}


def _atomic_json(path, doc):
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(C.clean(doc), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _gpu_reset():
    import torch
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _esm_tokenize(chains, alphabet):
    import torch
    Lmax = max(len(s) for s in chains)
    toks = torch.full((len(chains), Lmax + 2), alphabet.padding_idx, dtype=torch.long)
    for j, s in enumerate(chains):
        toks[j, 0] = alphabet.cls_idx
        toks[j, 1:len(s) + 1] = torch.tensor([alphabet.get_idx(a) for a in s])
        toks[j, len(s) + 1] = alphabet.eos_idx
    return toks


def _esm_forward_mean_ll(model, alphabet, chains, device, bs):
    """One unmasked pass per chain -> per-chain mean LL (native WT marginal)."""
    import torch
    order = sorted(range(len(chains)), key=lambda i: len(chains[i]))
    out = [None] * len(chains)
    for st in range(0, len(order), bs):
        idxs = order[st:st + bs]
        chunk = [chains[i] for i in idxs]
        toks = _esm_tokenize(chunk, alphabet).to(device, non_blocking=True)
        with torch.inference_mode():
            logits = model(toks, repr_layers=[], return_contacts=False)["logits"]
            lp = torch.log_softmax(logits.float(), dim=-1)
        for j, s in enumerate(chunk):
            L = len(s)
            ll = lp[j, torch.arange(1, L + 1, device=device), toks[j, 1:L + 1]]
            out[idxs[j]] = float(ll.mean().item())
    return out


def _esm_masked_pll_one(model, seq, alphabet, device, bs):
    import torch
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


def _gpu_esm(model_key, sel, device, bs):
    import esm
    import torch
    t0 = time.time()
    if model_key == "esm35":
        if ESM35_LOCAL.exists():
            model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(ESM35_LOCAL))
        else:
            model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        dtype = "fp32"
    else:
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(ESM650_LOCAL))
        dtype = "fp16"
        model = model.half()
    model = model.eval().to(device)
    load_s = time.time() - t0
    chains = []
    for r in sel.itertuples(index=False):
        chains.append(str(r.vh_protein_sequence).strip().upper())
        chains.append(str(r.vl_protein_sequence).strip().upper())
    n_res_total = int(sum(len(s) for s in chains))
    return model, alphabet, load_s, chains, n_res_total, dtype


def _ablang_encode_pair(vh, vl, aa):
    return [0] + [aa[a] for a in vh] + [25] + ([aa[a] for a in vl] if vl else []) + [22]


def _ablang_wt_batch(AbLang, pairs, tok, device, bs=16):
    """Copied from g1 task_g1_ablang2_masked_pll.wt_ll_emb_batch (LL part only)."""
    import torch
    aa = tok.aa_to_token
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    out = [None] * len(pairs)
    for st in range(0, len(order), bs):
        idxs = order[st:st + bs]
        chunk = [pairs[i] for i in idxs]
        lens = [len(vh) + len(vl) + (3 if vl else 2) for vh, vl in chunk]
        T = max(lens)
        toks = torch.full((len(chunk), T), 21, dtype=torch.long)
        for j, (vh, vl) in enumerate(chunk):
            ids = _ablang_encode_pair(vh, vl, aa)
            toks[j, :len(ids)] = torch.tensor(ids)
        x = toks.to(device, non_blocking=True)
        with torch.inference_mode():
            h = AbLang.AbRep(x).last_hidden_states
            logits = AbLang.AbHead(h).float()
            logits[:, :, [0, 21, 22, 23, 24, 25]] = -float("inf")
            lp = torch.log_softmax(logits, dim=-1)
        for j, (vh, vl) in enumerate(chunk):
            lh, ll = len(vh), len(vl)
            p = torch.arange(1, 1 + lh, device=device)
            v = lp[j, p, x[j, p]]
            if ll:
                p2 = torch.arange(2 + lh, 2 + lh + ll, device=device)
                v = torch.cat([v, lp[j, p2, x[j, p2]]])
            out[idxs[j]] = float(v.mean().item())
    return out


def _mpnn_gpu_load(device):
    if str(MPNN_DIR) not in sys.path:
        sys.path.insert(0, str(MPNN_DIR))
    import torch
    import protein_mpnn_utils as pmu
    ckpt = torch.load(str(MPNN_DIR / "vanilla_model_weights" / "v_48_020.pt"), map_location="cpu")
    mv = pmu.ProteinMPNN(ca_only=False, num_letters=21, node_features=128, edge_features=128,
                         hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                         augment_eps=0.0, k_neighbors=ckpt["num_edges"])
    mv.load_state_dict(ckpt["model_state_dict"])
    mv = mv.eval().to(device)
    ck = torch.load(str(MPNN_DIR / "soluble_model_weights" / "v_48_020.pt"), map_location="cpu")
    ms = pmu.ProteinMPNN(ca_only=False, num_letters=21, node_features=128, edge_features=128,
                         hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                         augment_eps=0.0, k_neighbors=ck["num_edges"])
    ms.load_state_dict(ck["model_state_dict"])
    ms = ms.eval().to(device)
    return pmu, mv, ms


def _mpnn_template(pmu, pdb_path):
    raw = pmu.parse_PDB(str(pdb_path))[0]
    d = {"name": "wt", "num_of_chains": raw.get("num_of_chains", 2)}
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


def _mpnn_score_gpu(pmu, models, pdb_path, device):
    """Native-sequence score-only, one forward per model, seed 101 (task1_mpnn protocol)."""
    import torch
    t0 = time.perf_counter()
    template = _mpnn_template(pmu, pdb_path)
    L = len(template["seq"])
    t_tpl = time.perf_counter()
    out = pmu.tied_featurize([template], device, {"wt": (["H", "L"], [])})
    X, S, msk, lengths = out[0], out[1], out[2], out[3]
    chain_M, chain_encoding_all = out[4], out[5]
    chain_M_pos, residue_idx = out[10], out[12]
    assert int(lengths[0]) == L
    t_feat = time.perf_counter()
    res = {"n_res": int(L), "tpl_s": float(t_tpl - t0), "featurize_s": float(t_feat - t_tpl),
           "featurize_total_s": float(t_feat - t0)}
    for key, model in zip(["vanilla", "soluble"], models):
        torch.manual_seed(101)
        randn = torch.randn(chain_M.shape, device=device)
        torch.cuda.synchronize()
        tg = time.perf_counter()
        with torch.no_grad():
            lp = model(X, S, msk, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn)
        torch.cuda.synchronize()
        dt = time.perf_counter() - tg
        ll = lp[0, torch.arange(L, device=device), S[0, :L]].detach().cpu().numpy().astype(float)
        res[f"{key}_forward_s"] = float(dt)
        res[f"{key}_total_s"] = float((t_feat - t0) + dt)
        res[f"{key}_LL_mean"] = float(ll.mean())
    return res


def gpu_run(args):
    import torch
    C.assert_core("gpu start")
    device = "cuda"
    sel = select_bench()
    smi0 = _nvidia_smi()
    C.log(f"GPU stage START models={args.gpu_models} device={torch.cuda.get_device_name(0)} nvidia_smi_before={smi0}", "g4-thru")
    doc = _gpu_load_json()
    doc["gpu"] = torch.cuda.get_device_name(0)
    doc["gpu_total_mem_mib"] = float(torch.cuda.get_device_properties(0).total_memory / 1024 / 1024)
    doc["torch"] = torch.__version__
    doc["cuda"] = torch.version.cuda
    doc["cpu"] = _cpu_name()
    doc["nvidia_smi_before"] = smi0
    doc["antibodies"] = sel["antibody_name"].tolist()
    requested = [x.strip() for x in args.gpu_models.split(",") if x.strip()]
    pairs = [(str(r.vh_protein_sequence).strip().upper(), str(r.vl_protein_sequence).strip().upper())
             for r in sel.itertuples(index=False)]

    def _record(key, d):
        doc["models"][key] = d
        _atomic_json(J_GPU, doc)
        C.log(f"GPU model {key} done: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k in ['per_unit_s_mean','mean_sd','load_s','dtype','note']})}", "g4-thru")

    # ---------------- ESM-2 35M / 650M WT marginal (+650M masked) ----------------
    for key in ["esm35", "esm650_wt", "esm650_mpll"]:
        if key not in requested:
            continue
        bs = args.esm_bs
        if key == "esm35":
            model, alphabet, load_s, chains, n_res_total, dtype = _gpu_esm("esm35", sel, device, bs)
            res_key = "esm2_35m_wt_gpu"
        elif key == "esm650_wt":
            model, alphabet, load_s, chains, n_res_total, dtype = _gpu_esm("esm650", sel, device, bs)
            res_key = "esm2_650m_wt_gpu"
        else:
            model, alphabet, load_s, chains, n_res_total, dtype = _gpu_esm("esm650", sel, device, bs)
            res_key = "esm2_650m_masked_pll_gpu"

        def one_repeat():
            tw = time.perf_counter()
            if key == "esm650_mpll":
                vals = []
                for i in range(len(sel)):
                    for s in chains[2 * i:2 * i + 2]:
                        v = _esm_masked_pll_one(model, s, alphabet, device, args.esm_mpll_bs)
                        assert np.isfinite(v).all()
                        vals.append(float(v.mean()))
                ret = vals
            else:
                ret = _esm_forward_mean_ll(model, alphabet, chains, device, bs)
            torch.cuda.synchronize()
            return time.perf_counter() - tw, ret

        t_all = time.perf_counter()
        # warm-up on the first 5 Fvs (10 chains) only
        if key == "esm650_mpll":
            for s in chains[:2 * WARMUP_N]:
                _esm_masked_pll_one(model, s, alphabet, device, args.esm_mpll_bs)
        else:
            _esm_forward_mean_ll(model, alphabet, chains[:2 * WARMUP_N], device, bs)
        torch.cuda.synchronize()
        warm_s = time.perf_counter() - t_all
        reps = []
        for rep in range(1, N_REPEATS + 1):
            w, vals = one_repeat()
            reps.append({"repeat": rep, "wall_s": float(w), "per_unit_s": float(w / len(sel)),
                         "mean_ll": float(np.mean(vals))})
            C.log(f"{res_key} rep {rep}/{N_REPEATS}: wall={w:.2f}s per_Fv={w/len(sel):.4f}s mean_ll={np.mean(vals):.4f}", "g4-thru")
        walls = [r["wall_s"] for r in reps]
        per = [r["per_unit_s"] for r in reps]
        _record(res_key, {
            "key": res_key, "model": "esm2_t12_35M_UR50D" if key == "esm35" else "esm2_t33_650M_UR50D",
            "mode": "WT marginal (single unmasked pass, mean per residue)" if key != "esm650_mpll" else "strict masked PLL (all positions masked one at a time; mean of VH/VL residue means)",
            "dtype": dtype, "batch_size": bs if key != "esm650_mpll" else args.esm_mpll_bs,
            "load_s": float(load_s), "warmup_s": float(warm_s),
            "n_fv": len(sel), "n_chains": len(chains), "n_residues": int(n_res_total),
            "repeat_walls_s": walls, "per_unit_s": per,
            "per_unit_s_mean": float(np.mean(per)), "per_unit_s_sd": float(np.std(per, ddof=1)) if len(per) > 1 else None,
            "mean_wall_30_s": float(np.mean(walls)),
            "residues_per_s": float(n_res_total / np.mean(walls)),
            "gpu_name": torch.cuda.get_device_name(0),
            "nvidia_smi_after": _nvidia_smi(),
        })
        del model
        _gpu_reset()

    # ---------------- AbLang2 WT marginal ----------------
    if "ablang2_wt" in requested or "ablang2_mpll" in requested:
        t0 = time.time()
        # ablang2.load_model is a submodule; g1 loads on CPU then moves to CUDA
        from ablang2.load_model import load_model as _load_ablang
        AbLang, tok, hp = _load_ablang("ablang2-paired", device="cpu")
        AbLang = AbLang.to(device).eval()
        load_s = time.time() - t0
        C.log(f"AbLang2 loaded in {load_s:.1f}s hparams={hp}", "g4-thru")
        if "ablang2_wt" in requested:
            t_all = time.perf_counter()
            _ablang_wt_batch(AbLang, pairs[:WARMUP_N], tok, device, bs=args.ablang_bs)
            torch.cuda.synchronize()
            warm_s = time.perf_counter() - t_all
            reps = []
            for rep in range(1, N_REPEATS + 1):
                t = time.perf_counter()
                vals = _ablang_wt_batch(AbLang, pairs, tok, device, bs=args.ablang_bs)
                torch.cuda.synchronize()
                w = time.perf_counter() - t
                reps.append({"repeat": rep, "wall_s": float(w), "per_unit_s": float(w / len(sel)),
                             "mean_ll": float(np.mean(vals))})
                C.log(f"ablang2_wt rep {rep}/{N_REPEATS}: wall={w:.2f}s per_Fv={w/len(sel):.4f}s mean_ll={np.mean(vals):.4f}", "g4-thru")
            walls = [r["wall_s"] for r in reps]
            per = [r["per_unit_s"] for r in reps]
            n_res_total = int(sum(len(a) + len(b) for a, b in pairs))
            _record("ablang2_wt_gpu", {
                "key": "ablang2_wt_gpu", "model": "ablang2-paired", "mode": "WT marginal (one unmasked paired pass, mean over VH+VL residues)",
                "dtype": "fp32", "batch_size": args.ablang_bs, "load_s": float(load_s),
                "warmup_s": float(warm_s), "n_fv": len(sel), "n_residues": n_res_total,
                "repeat_walls_s": walls, "per_unit_s": per,
                "per_unit_s_mean": float(np.mean(per)), "per_unit_s_sd": float(np.std(per, ddof=1)),
                "mean_wall_30_s": float(np.mean(walls)),
                "residues_per_s": float(n_res_total / np.mean(walls)),
                "gpu_name": torch.cuda.get_device_name(0), "nvidia_smi_after": _nvidia_smi(),
            })
        if "ablang2_mpll" in requested:
            # optional: strict masked PLL on the same paired sequences (g1 protocol)
            import importlib
            spec = importlib.util.spec_from_file_location(
                "g1ab", str(ROOT / "scripts" / "echo_v63_gpu_final" / "task_g1_ablang2_masked_pll.py"))
            g1ab = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(g1ab)
            t_all = time.perf_counter()
            for i in range(WARMUP_N):
                vh, vl = pairs[i]
                g1ab.masked_pll_one(AbLang, vh, vl, tok, device, bs=64)
            torch.cuda.synchronize()
            warm_s = time.perf_counter() - t_all
            reps = []
            for rep in range(1, N_REPEATS + 1):
                t = time.perf_counter()
                vals = []
                for vh, vl in pairs:
                    v = g1ab.masked_pll_one(AbLang, vh, vl, tok, device, bs=64)
                    assert np.isfinite(v).all()
                    vals.append(float(v.mean()))
                torch.cuda.synchronize()
                w = time.perf_counter() - t
                reps.append({"repeat": rep, "wall_s": float(w), "per_unit_s": float(w / len(sel)),
                             "mean_ll": float(np.mean(vals))})
                C.log(f"ablang2_mpll rep {rep}/{N_REPEATS}: wall={w:.2f}s per_Fv={w/len(sel):.4f}s mean_ll={np.mean(vals):.4f}", "g4-thru")
            walls = [r["wall_s"] for r in reps]
            per = [r["per_unit_s"] for r in reps]
            n_res_total = int(sum(len(a) + len(b) for a, b in pairs))
            _record("ablang2_masked_pll_gpu", {
                "key": "ablang2_masked_pll_gpu", "model": "ablang2-paired",
                "mode": "strict masked PLL (all VH+VL positions masked one at a time; paired sequence)",
                "dtype": "fp32", "batch_size": 64, "load_s": float(load_s),
                "warmup_s": float(warm_s), "n_fv": len(sel), "n_residues": n_res_total,
                "repeat_walls_s": walls, "per_unit_s": per,
                "per_unit_s_mean": float(np.mean(per)), "per_unit_s_sd": float(np.std(per, ddof=1)),
                "mean_wall_30_s": float(np.mean(walls)),
                "residues_per_s": float(n_res_total / np.mean(walls)),
                "gpu_name": torch.cuda.get_device_name(0), "nvidia_smi_after": _nvidia_smi(),
            })
        del AbLang
        _gpu_reset()

    # ---------------- ProteinMPNN (+SolubleMPNN) native-seq score-only ----------------
    if "mpnn" in requested:
        pmu, mv, ms = _mpnn_gpu_load(device)
        # warm-up: first 5 PDBs
        for i in range(WARMUP_N):
            _mpnn_score_gpu(pmu, [mv, ms], sel.iloc[i]["pdb_path"], device)
        torch.cuda.synchronize()
        reps = []
        for rep in range(1, N_REPEATS + 1):
            tr = time.perf_counter()
            rows = [_mpnn_score_gpu(pmu, [mv, ms], sel.iloc[i]["pdb_path"], device)
                    for i in range(len(sel))]
            wall = time.perf_counter() - tr
            reps.append({"repeat": rep, "wall_s": float(wall), "per_unit_s": float(wall / len(sel)),
                         "rows": rows})
            C.log(f"mpnn_gpu rep {rep}/{N_REPEATS}: wall={wall:.2f}s per_PDB={wall/len(sel):.3f}s "
                  f"vanilla_fwd={np.mean([x['vanilla_forward_s'] for x in rows]):.3f}s "
                  f"feat={np.mean([x['featurize_total_s'] for x in rows]):.3f}s", "g4-thru")
        walls = [r["wall_s"] for r in reps]
        per = [r["per_unit_s"] for r in reps]
        per_ab = {}
        for key in ["vanilla", "soluble"]:
            per_ab[key] = {
                "total_s": _agg([np.mean([rep["rows"][i][f"{key}_total_s"] for rep in reps]) for i in range(len(sel))]),
                "forward_s": _agg([np.mean([rep["rows"][i][f"{key}_forward_s"] for rep in reps]) for i in range(len(sel))]),
            }
        base_d = {
            "key": "mpnn_gpu", "model": "ProteinMPNN vanilla v_48_020 (+ soluble_model_weights v_48_020 in same pass)",
            "mode": "native-sequence score-only, one forward per PDB, decoder noise seed 101 (task1_mpnn protocol)",
            "dtype": "fp32", "batch_size": 1, "load_s": None,
            "warmup_n": WARMUP_N, "n_fv": len(sel),
            "repeat_walls_s": walls, "per_unit_s": per,
            "per_unit_s_mean": float(np.mean(per)), "per_unit_s_sd": float(np.std(per, ddof=1)),
            "mean_wall_30_s": float(np.mean(walls)),
            "per_antibody": per_ab,
            "mean_parse_template_s": float(np.mean([np.mean([rep["rows"][i]["tpl_s"] for rep in reps]) for i in range(len(sel))])),
            "mean_featurize_s": float(np.mean([np.mean([rep["rows"][i]["featurize_s"] for rep in reps]) for i in range(len(sel))])),
            "mean_vanilla_forward_s": float(np.mean([np.mean([rep["rows"][i]["vanilla_forward_s"] for rep in reps]) for i in range(len(sel))])),
            "mean_soluble_forward_s": float(np.mean([np.mean([rep["rows"][i]["soluble_forward_s"] for rep in reps]) for i in range(len(sel))])),
            "gpu_name": torch.cuda.get_device_name(0), "nvidia_smi_after": _nvidia_smi(),
            "note": "End-to-end includes parse_PDB + tied_featurize on CPU; GPU forward is a small fraction. Per-PDB distribution not broken out here (rows retained only as means); see raw per-antibody means.",
            "per_antibody_vanilla_total_s": [float(np.mean([rep["rows"][i]["vanilla_total_s"] for rep in reps])) for i in range(len(sel))],
            "per_antibody_soluble_total_s": [float(np.mean([rep["rows"][i]["soluble_total_s"] for rep in reps])) for i in range(len(sel))],
            "per_antibody_vanilla_forward_s": [float(np.mean([rep["rows"][i]["vanilla_forward_s"] for rep in reps])) for i in range(len(sel))],
            "per_antibody_featurize_total_s": [float(np.mean([rep["rows"][i]["featurize_total_s"] for rep in reps])) for i in range(len(sel))],
        }
        _record("mpnn_gpu", base_d)
        del mv, ms
        _gpu_reset()

    doc["nvidia_smi_after_all"] = _nvidia_smi()
    _atomic_json(J_GPU, doc)
    C.log("GPU stage DONE", "g4-thru")


# --------------------------------------------------------------------------- #
# compile unified CSV + summary
# --------------------------------------------------------------------------- #
def compile_all(args):
    C.assert_core("compile start")
    assert J_SINGLE.exists() or J_POOL.exists() or J_GPU.exists()
    single = json.loads(J_SINGLE.read_text()) if J_SINGLE.exists() else None
    pool = json.loads(J_POOL.read_text()) if J_POOL.exists() else None
    gpu = json.loads(J_GPU.read_text()) if J_GPU.exists() else None
    cpu_name = (single or pool or {}).get("cpu", _cpu_name())
    gpu_name = (gpu or {}).get("gpu", "NVIDIA GeForce RTX 4080 SUPER")
    rows = []

    def cpu_row(method, key, per_unit_mean, sd, median, minv, maxv, wall30, workers, threads, notes, core_hours=None):
        # measured-configuration wall hours for 100k; 16-core extrapolation
        measured_h = per_unit_mean * 100000.0 / 3600.0
        hours16 = measured_h * (workers / 16.0)  # assumes linear scaling from measured workers
        cpu_core_h = per_unit_mean * 100000.0 * workers / 3600.0
        rows.append({
            "method": method, "method_key": key, "device": "CPU", "hardware": cpu_name,
            "workers": workers, "threads_per_worker": threads, "n_structures": N_BENCH,
            "warmup_n": WARMUP_N, "n_repeats": N_REPEATS, "unit": "Ab",
            "mean_s_per_unit": per_unit_mean, "sd_s": sd, "median_s": median,
            "min_s": minv, "max_s": maxv,
            "mean_wall_30_s": wall30,
            "per_100k_hours_measured_config": measured_h,
            "extrapolated_100k_hours_16core": hours16,
            "gpu_hours_100k": None,
            "cpu_core_hours_100k": cpu_core_h,
            "est_cost_usd_100k": hours16 * CPU_PRICE_USD_H,
            "cost_assumption": f"CPU 16-core node USD {CPU_PRICE_USD_H:.2f}/h (illustrative)",
            "notes": notes,
            "source": "fresh 30 GDPa3 Fv benchmark (this script), same RTX 4080 SUPER host",
        })

    if single:
        st = single["stats"]
        a = st["echo_core_s"]; b = st["echo_total_s"]; c = st["sap_classical_total_s"]; d = st["combined_all_s"]
        cpu_row("ECHO v6.3 core (whole+CDR fields+standardisation; excludes PDB parse)", "echo_core_1core",
                a["mean"], a["sd"], a["median"], a["min"], a["max"], float(np.mean(single["repeat_walls_s"])), 1, 1,
                "1 sequential process pinned to 1 CPU; 1 BLAS thread; scoring-only (parse reported separately).")
        cpu_row("ECHO v6.3 full (PDB parse + core whole+CDR scoring)", "echo_full_1core",
                b["mean"], b["sd"], b["median"], b["min"], b["max"], float(np.mean(single["repeat_walls_s"])), 1, 1,
                "1 sequential process pinned to 1 CPU; 1 BLAS thread; includes PDB parse (echo4_core.load_structure); frozen core path identical to task2_rescore.")
        cpu_row("SAP10 + classical (parse + SASA/atom-SAP R=10 top10% + pI/pI_HH/net charge/GRAVY)", "sap10_classical_1core",
                c["mean"], c["sd"], c["median"], c["min"], c["max"], float(np.mean(single["repeat_walls_s"])), 1, 1,
                "1 sequential process pinned to 1 CPU; 1 BLAS thread; includes PDB parse; same SAP10/classical definitions as nc_boost task5.")
        cpu_row("ECHO v6.3 + SAP10 + classical (combined end-to-end)", "combined_1core",
                d["mean"], d["sd"], d["median"], d["min"], d["max"], float(np.mean(single["repeat_walls_s"])), 1, 1,
                "1 sequential process pinned to 1 CPU; single pass: parse once + ECHO + classical + SAP10.")
    if pool:
        m = pool["modes"]
        for mode, key, label, note in [
            ("echo", "echo_full_16core", "ECHO v6.3 full (PDB parse + core whole+CDR scoring)",
             "16 worker processes, 1 BLAS thread each, pinned to CPUs 0-15 (16 distinct physical cores); wall/30 per Ab."),
            ("sap", "sap10_classical_16core", "SAP10 + classical (parse + SASA/atom-SAP R=10 top10% + pI/pI_HH/net charge/GRAVY)",
             "16 worker processes, 1 BLAS thread each, pinned to CPUs 0-15; wall/30 per Ab."),
            ("combined", "combined_16core", "ECHO v6.3 + SAP10 + classical (combined end-to-end)",
             "16 worker processes, 1 BLAS thread each, pinned to CPUs 0-15; single pass per Ab; wall/30 per Ab."),
        ]:
            s = m[mode]["stats_per_repeat_unit"]
            cpu_row(label, key, s["mean"], s["sd"], s["median"], s["min"], s["max"],
                    float(m[mode]["mean_wall_30_s"]), N_WORKERS, 1, note)

    if gpu:
        md = gpu.get("models", {})

        def gpu_row(method, key, d, unit="Fv", notes=""):
            per_unit = d["per_unit_s_mean"]; sd = d.get("per_unit_s_sd")
            gpu_h = per_unit * 100000.0 / 3600.0
            rows.append({
                "method": method, "method_key": key, "device": "GPU", "hardware": gpu_name,
                "workers": 1, "threads_per_worker": None, "n_structures": N_BENCH,
                "warmup_n": WARMUP_N, "n_repeats": N_REPEATS, "unit": unit,
                "mean_s_per_unit": per_unit, "sd_s": sd, "median_s": per_unit,
                "min_s": min(d["per_unit_s"]) if d.get("per_unit_s") else None,
                "max_s": max(d["per_unit_s"]) if d.get("per_unit_s") else None,
                "mean_wall_30_s": d.get("mean_wall_30_s"),
                "per_100k_hours_measured_config": gpu_h,
                "extrapolated_100k_hours_16core": None,
                "gpu_hours_100k": gpu_h,
                "cpu_core_hours_100k": None,
                "est_cost_usd_100k": gpu_h * GPU_PRICE_USD_H,
                "cost_assumption": f"1x RTX 4080 SUPER USD {GPU_PRICE_USD_H:.2f}/h (illustrative)",
                "notes": notes, "source": "fresh 30 GDPa3 Fv GPU benchmark (this script), RTX 4080 SUPER host",
            })

        if "esm2_35m_wt_gpu" in md:
            d = md["esm2_35m_wt_gpu"]
            gpu_row("ESM-2 35M zero-shot, WT marginal LL (VH+VL, unmasked)", "esm2_35m_wt_gpu", d, "Fv",
                    f"fp32, batch={d['batch_size']}, 60 chains {d['n_residues']} residues; includes tokenisation + forward + sync; model load {d['load_s']:.1f}s excluded; {d['residues_per_s']:.0f} res/s; shared-host nvidia-smi after={d.get('nvidia_smi_after')}")
        if "esm2_650m_wt_gpu" in md:
            d = md["esm2_650m_wt_gpu"]
            gpu_row("ESM-2 650M zero-shot, WT marginal LL (VH+VL, unmasked)", "esm2_650m_wt_gpu", d, "Fv",
                    f"fp16, batch={d['batch_size']}, 60 chains {d['n_residues']} residues; includes tokenisation + forward + sync; model load {d['load_s']:.1f}s excluded; {d['residues_per_s']:.0f} res/s; shared-host nvidia-smi after={d.get('nvidia_smi_after')}")
        if "esm2_650m_masked_pll_gpu" in md:
            d = md["esm2_650m_masked_pll_gpu"]
            gpu_row("ESM-2 650M strict masked PLL (VH+VL; all positions)", "esm2_650m_masked_pll_gpu", d, "Fv",
                    f"fp16, masked bs={d['batch_size']}, per-residue masking one position at a time; 60 chains {d['n_residues']} residues; {d['residues_per_s']:.0f} res/s; load {d['load_s']:.1f}s excluded; shared-host nvidia-smi after={d.get('nvidia_smi_after')}")
        if "ablang2_wt_gpu" in md:
            d = md["ablang2_wt_gpu"]
            gpu_row("AbLang2 paired WT marginal LL (VH|VL, unmasked)", "ablang2_wt_gpu", d, "Fv",
                    f"fp32, batch={d['batch_size']}, paired VH|VL tokenisation; {d['n_residues']} residues; includes tokenisation + AbRep/AbHead + sync; model load {d['load_s']:.1f}s excluded; {d['residues_per_s']:.0f} res/s; shared-host nvidia-smi after={d.get('nvidia_smi_after')}")
        if "ablang2_masked_pll_gpu" in md:
            d = md["ablang2_masked_pll_gpu"]
            gpu_row("AbLang2 paired strict masked PLL (VH|VL; all positions)", "ablang2_masked_pll_gpu", d, "Fv",
                    f"fp32, masked bs={d['batch_size']}, per-residue masking; {d['n_residues']} residues; {d['residues_per_s']:.0f} res/s; load {d['load_s']:.1f}s excluded; shared-host nvidia-smi after={d.get('nvidia_smi_after')}")
        if "mpnn_gpu" in md:
            d = md["mpnn_gpu"]
            gpu_row("ProteinMPNN vanilla (native-seq score-only, GPU)", "proteinmpnn_gpu", d, "PDB",
                    f"batch=1, seed 101, parse_PDB+tied_featurize on CPU then 1 forward on GPU; mean parse {d['mean_parse_template_s']:.3f}s + featurize {d['mean_featurize_s']:.3f}s + vanilla fwd {d['mean_vanilla_forward_s']:.3f}s per PDB; end-to-end dominated by CPU featurisation; shared-host nvidia-smi after={d.get('nvidia_smi_after')}")
            d2 = dict(d)
            d2["per_unit_s_mean"] = float(np.mean(d["per_antibody_soluble_total_s"]))
            # keep sd on the same repeat-level unit as the other GPU rows
            d2["per_unit_s_sd"] = d.get("per_unit_s_sd")
            gpu_row("SolubleMPNN (native-seq score-only, GPU; same pass)", "solublempnn_gpu", d2, "PDB",
                f"same parse/featurize pass as vanilla; mean soluble fwd {d['mean_soluble_forward_s']:.3f}s per PDB; total ~= parse+featurize+soluble fwd.")

    df = pd.DataFrame(rows)
    C.write_csv(CSV_OUT, df)
    C.log(f"wrote {C.rel(CSV_OUT)} rows={len(df)}", "g4-thru")

    summary = {
        "task": "G4 Part 5 unified same-machine CPU vs GPU throughput (30 deterministic GDPa3 Fvs, warmup 5, 3 repeats)",
        "generated": C.now(),
        "status": "complete",
        "core_sha256_end": C.assert_core("compile summary"),
        "hardware": {
            "host": "single RTX 4080 SUPER GPU host (remote /path/to/echo_v63_remote_workspace)",
            "cpu": cpu_name, "cpu_logical": os.cpu_count(),
            "cpu_pinning": "single-core: 1 process on 1 CPU; 16-core: 16 worker processes pinned to CPUs 0-15 = 16 distinct physical cores (siblings 64-79)",
            "gpu": gpu_name, "gpu_mem_total_mib": (gpu or {}).get("gpu_total_mem_mib"),
            "torch": (gpu or {}).get("torch"), "cuda": (gpu or {}).get("cuda"),
        },
        "design": {
            "selection": "phase1_gdpa3_scores sorted by antibody_name; unique(round(linspace(0,79,30))); same 30 Fvs as nc_boost task5",
            "n": N_BENCH, "warmup": WARMUP_N, "repeats": N_REPEATS,
            "cpu_benchmarks": "same-process timing of frozen ECHO v6.3 path identical to task2_rescore; SAP10/classical identical to nc_boost task5; sticks verified against phase1 to <1e-9",
            "gpu_benchmarks": "ESM-2 35M/650M WT marginal (unmasked), ESM-2 650M strict masked PLL, AbLang2 paired WT marginal, ProteinMPNN+SolubleMPNN native-seq score-only seed 101 on same 30 PDBs",
            "shared_host_caveat": "GPU host is shared with G1/G2/G3 concurrently (128 logical CPUs, 1 RTX 4080 SUPER); GPU timings recorded when nvidia-smi showed moderate/idle load and include some contention; treat as throughput estimates. CPU arms share the 128-logical-CPU host but use dedicated pinned cores 0-15.",
        },
        "cost_assumptions": {
            "cpu_16core_usd_per_h": CPU_PRICE_USD_H,
            "gpu_rtx4080super_usd_per_h": GPU_PRICE_USD_H,
            "note": "Illustrative rental rates only, NOT vendor quotes; GPU-hours are reported separately and can be re-priced.",
        },
        "rows": C.clean(rows),
        "raw_files": [J_SINGLE.name, J_POOL.name, J_GPU.name],
        "gpu_smi": {
            "before": (gpu or {}).get("nvidia_smi_before"),
            "after_all": (gpu or {}).get("nvidia_smi_after_all"),
        },
        "outputs": {"csv": C.rel(CSV_OUT)},
    }
    _atomic_json(JSON_OUT, summary)
    C.log(f"DONE compile rows={len(df)} -> {C.rel(CSV_OUT)}", "g4-thru")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["single", "pool", "gpu", "compile", "all"])
    ap.add_argument("--gpu-models", default="esm35,esm650_wt,esm650_mpll,ablang2_wt,mpnn")
    ap.add_argument("--esm-bs", type=int, default=16)
    ap.add_argument("--esm-mpll-bs", type=int, default=64)
    ap.add_argument("--ablang-bs", type=int, default=16)
    args = ap.parse_args()
    if args.stage in ("single", "all"):
        cpu_single(args)
    if args.stage in ("pool", "all"):
        cpu_pool(args)
    if args.stage in ("gpu", "all"):
        gpu_run(args)
    if args.stage in ("compile", "all"):
        compile_all(args)


if __name__ == "__main__":
    main()
