"""ECHO v6.3 FINAL Task 2: independent de novo ABodyBuilder2 refolding of 20 WT + 20
5-mutant redesigned clinical Fvs.

Read-only inputs:
  results/echo_v63/phase3_desticking_v63.csv    (20 rows: antibody, mutations, ...)
  results/echo_v63/redesign_pdbs/{ab}_{wt,redesign}.pdb  (exact WT / mutant sequences)
  scripts/echo_v63/echo63_core.py               (SHA asserted at start & end)

Outputs (checkpointed, resumable):
  data_cache/echo_v63_blind/refolded_redesign_pdbs/{ab}_wt_refolded.pdb
  data_cache/echo_v63_blind/refolded_redesign_pdbs/{ab}_redesign_refolded.pdb
  data_cache/echo_v63_blind/refolded_redesign_pdbs/_predict_meta.json
  results/echo_v63_final/PROGRESS_LOG.md (append only)

Method: official ImmuneBuilder 1.2 ABodyBuilder2, single model model_1
(antibody_model_1, 61,050,011 B), raw unrefined coordinates (save_single_unrefined,
no OpenMM). ANARCI numbering is bypassed exactly as in the read-only prior route
scripts/echo_v63_package/task2_tg32_3d_pk_immunebuilder.py: the network consumes
raw sequence order only; number_sequences() is replaced by sequential 1..N labels.
Label: ABodyBuilder2_PREDICTED_3D_FV_single_model_model_1_unrefined_raw_bb2.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V63 = ROOT / "results" / "echo_v63"
FIN = ROOT / "results" / "echo_v63_final"
OUT = ROOT / "data_cache" / "echo_v63_blind" / "refolded_redesign_pdbs"
PROGRESS = FIN / "PROGRESS_LOG.md"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
PHASE3 = V63 / "phase3_desticking_v63.csv"
ORIG_PDB = V63 / "redesign_pdbs"
METHOD_LABEL = "ABodyBuilder2_PREDICTED_3D_FV_single_model_model_1_unrefined_raw_bb2"
N_WORKERS = 4
N_TOTAL = 20

sys.path.insert(0, str(ROOT / "scripts" / "echo_v4"))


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
    line = f"- [{ts}] task2-refold | {msg}"
    print(line, flush=True)
    FIN.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def seqs_from_pdb(path):
    import echo4_core as e4
    st = e4.load_structure(path)
    s = {}
    for r in st["recs"]:
        s.setdefault(str(r["chain"]), []).append(str(r["aa1"]))
    return {k: "".join(v) for k, v in s.items()}


def _sequential_numbering(seqs, scheme="imgt", allowed_species=None):
    """ANARCI bypass: sequential labels only; model consumes raw residue order."""
    return {ch: [((i + 1, " "), aa) for i, aa in enumerate(seqs[ch])] for ch in seqs}


def _predict_chunk(task_list):
    """Worker: load ABodyBuilder2 model_1 once, predict all assigned Fvs."""
    import torch
    torch.set_num_threads(1)
    from ImmuneBuilder import ABodyBuilder2
    mod = importlib.import_module("ImmuneBuilder.ABodyBuilder2")
    mod.number_sequences = _sequential_numbering  # bypass ANARCI numbering only
    t0 = time.time()
    predictor = ABodyBuilder2(model_ids=[1])
    init_s = time.time() - t0
    out = []
    for task in task_list:
        ab, state, vh, vl, path = task["antibody"], task["state"], task["vh"], task["vl"], task["pdb_path"]
        rec = {"antibody": ab, "state": state, "pdb_path": path, "init_seconds": round(init_s, 2),
               "status": "ok", "model_ids": [1], "method_label": METHOD_LABEL}
        try:
            if os.path.exists(path) and os.path.getsize(path) > 10000:
                rec["status"] = "skipped_existing"
                rec["seconds"] = 0.0
                rec["bytes"] = int(os.path.getsize(path))
                if os.path.exists(path + ".meta.json"):
                    try:
                        rec.update(json.loads(Path(path + ".meta.json").read_text(encoding="utf-8")))
                    except Exception:
                        pass
                out.append(rec)
                continue
            t1 = time.time()
            ab_obj = predictor.predict({"H": vh, "L": vl})
            pred_s = time.time() - t1
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            ab_obj.save_single_unrefined(tmp, index=0)  # raw model_1 coords, NO OpenMM refinement
            os.replace(tmp, path)
            rec["seconds"] = round(float(pred_s), 2)
            rec["n_res"] = int(ab_obj.atoms[0].shape[0])
            rec["n_atoms_per_res"] = int(ab_obj.atoms[0].shape[1])
            rec["ranking"] = [int(x) for x in ab_obj.ranking]
            rec["bytes"] = int(os.path.getsize(path))
            rec["vh_len"] = len(vh)
            rec["vl_len"] = len(vl)
            rec["finished_utc"] = utc_now()
            write_json(path + ".meta.json", rec)
        except Exception as e:  # noqa: BLE001
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()[-2000:]
        out.append(rec)
    return out


def main():
    t_start = time.time()
    assert sha256(CORE) == CORE_SHA, "frozen echo63_core.py SHA mismatch at start"
    log(f"START refold ABodyBuilder2 model_1 raw: 20 WT + 20 redesign; core SHA OK {CORE_SHA[:12]}...")
    assert PHASE3.exists()
    df = pd.read_csv(PHASE3)
    assert len(df) == N_TOTAL and int((df["n_mut"] == 5).sum()) == N_TOTAL, (len(df), df["n_mut"].value_counts().to_dict())
    OUT.mkdir(parents=True, exist_ok=True)

    tasks = []
    manifest = {}
    for r in df.itertuples(index=False):
        ab = str(r.antibody)
        sw = seqs_from_pdb(ORIG_PDB / f"{ab}_wt.pdb")
        sm = seqs_from_pdb(ORIG_PDB / f"{ab}_redesign.pdb")
        assert set(sw) == {"H", "L"} and set(sm) == {"H", "L"}, (ab, list(sw), list(sm))
        assert len(sw["H"]) == len(sm["H"]) and len(sw["L"]) == len(sm["L"])
        ndiff = sum(sw["H"][i] != sm["H"][i] for i in range(len(sw["H"]))) + \
                sum(sw["L"][i] != sm["L"][i] for i in range(len(sw["L"])))
        assert ndiff == 5, (ab, ndiff)
        manifest[ab] = {
            "antibody": ab, "mutations": str(r.mutations),
            "vh_wt": sw["H"], "vl_wt": sw["L"], "vh_re": sm["H"], "vl_re": sm["L"],
            "vh_len": len(sw["H"]), "vl_len": len(sw["L"]), "n_diff": int(ndiff),
            "orig_wt_pdb": str(ORIG_PDB / f"{ab}_wt.pdb"),
            "orig_redesign_pdb": str(ORIG_PDB / f"{ab}_redesign.pdb"),
        }
        tasks.append({"antibody": ab, "state": "wt", "vh": sw["H"], "vl": sw["L"],
                      "pdb_path": str(OUT / f"{ab}_wt_refolded.pdb")})
        tasks.append({"antibody": ab, "state": "redesign", "vh": sm["H"], "vl": sm["L"],
                      "pdb_path": str(OUT / f"{ab}_redesign_refolded.pdb")})

    pending = [t for t in tasks if not (os.path.exists(t["pdb_path"]) and os.path.getsize(t["pdb_path"]) > 10000)]
    log(f"tasks={len(tasks)} present={len(tasks)-len(pending)} pending={len(pending)} workers={N_WORKERS}")
    results = []
    if pending:
        from concurrent.futures import ProcessPoolExecutor
        nw = min(N_WORKERS, len(pending))
        # contiguous chunks so each worker loads model_1 once
        chunks = [pending[i::nw] for i in range(nw)]
        with ProcessPoolExecutor(max_workers=nw) as ex:
            futs = [ex.submit(_predict_chunk, ch) for ch in chunks]
            for fut in futs:
                results.extend(fut.result())
    else:
        log("all refolded PDBs already present; nothing to predict")

    errs = [r for r in results if r["status"] == "error"]
    for r in errs:
        log(f"ERROR {r['antibody']} {r['state']}: {r.get('error')}")
    n_ok = sum(1 for t in tasks if os.path.exists(t["pdb_path"]) and os.path.getsize(t["pdb_path"]) > 10000)
    meta = {
        "schema": "echo_v63_final_task2_refold_meta_v1",
        "generated_utc": utc_now(),
        "method_label": METHOD_LABEL,
        "method_class": "ABodyBuilder2_PREDICTED_3D_FV",
        "software": {"ImmuneBuilder": "1.2", "ABodyBuilder2": "single model model_1",
                     "weights": "antibody_model_1 61,050,011 B (Zenodo 7258553)"},
        "settings": {"model_ids": [1], "unrefined_raw": True,
                     "anarci_numbering": "bypassed: sequential 1..N per chain; model input raw sequence order only",
                     "n_workers": N_WORKERS, "n_total": len(tasks)},
        "n_pdb": n_ok, "n_error": len(errs),
        "manifest": manifest, "predict_results": results,
        "seconds": round(time.time() - t_start, 1),
    }
    write_json(OUT / "_predict_meta.json", meta)
    assert sha256(CORE) == CORE_SHA, "frozen echo63_core.py SHA mismatch at end"
    log(f"DONE refold: {n_ok}/{len(tasks)} PDBs in {time.time()-t_start:.1f}s; errors={len(errs)}; core SHA unchanged")
    print(json.dumps({"n_pdb": n_ok, "n_error": len(errs), "seconds": round(time.time() - t_start, 1)}))


if __name__ == "__main__":
    main()
