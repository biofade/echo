"""Task4 3D prediction: CPU NanoBodyBuilder2 (ImmuneBuilder 1.2), single model_1.

ANARCI numbering is bypassed with a label-only sequential-numbering shim (same
legitimate approach as task2): the network consumes raw sequence order; ANARCI
would only attach residue numbers to output.  We save raw model_1 coordinates
(save_single_unrefined, no OpenMM refinement) for speed/parity.

Usage: python task4_predict.py --cohort index48|library160 --workers 5 [--limit N]
"""
from __future__ import annotations
import argparse, importlib, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VHH = ROOT / "data_cache" / "echo_v63_final" / "vhh"
PDB = VHH / "pdb"
PRED_LOG = VHH / "prediction_manifest.jsonl"


def _seq_numbering(seqs, scheme="imgt", allowed_species=None):
    """ANARCI bypass: sequential labels only; model consumes raw residue order."""
    return {ch: [((i + 1, " "), aa) for i, aa in enumerate(seqs[ch])] for ch in seqs}


def _init():
    import torch
    torch.set_num_threads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    mod = importlib.import_module("ImmuneBuilder.NanoBodyBuilder2")
    mod.number_sequences = _seq_numbering  # bypass ANARCI numbering only
    predictor = mod.NanoBodyBuilder2(model_ids=[1])
    globals()["_PREDICTOR"] = predictor


def _predict_one(task):
    t0 = time.time()
    vid, seq, path = task
    rec = {"vhh_id": vid, "pdb_path": path, "status": "ok"}
    try:
        if os.path.exists(path) and os.path.getsize(path) > 5000:
            rec["status"] = "skipped_existing"
            rec["seconds"] = 0.0
            return rec
        ab = globals()["_PREDICTOR"].predict({"H": seq})
        tmp = path + ".tmp"
        ab.save_single_unrefined(tmp, index=0)
        os.replace(tmp, path)
        rec["seconds"] = round(time.time() - t0, 2)
        rec["bytes"] = int(os.path.getsize(path))
        rec["n_atoms"] = int(ab.atoms[0].shape[0])
        rec["model_ids"] = [1]
        rec["numbering"] = "sequential 1..N (ANARCI bypass, label-only shim)"
        rec["refinement"] = "none (raw model_1 coordinates; save_single_unrefined)"
    except Exception as e:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-1500:]
        rec["seconds"] = round(time.time() - t0, 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="index48", choices=["index48", "library160", "all"])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    PDB.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(VHH / "cohort_vhh.csv")
    if args.cohort == "index48":
        df = df[df["cohort"] == "index48"].reset_index(drop=True)
    elif args.cohort == "library160":
        df = df[df["cohort"] == "library160"].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    tasks = [(str(r.vhh_id), str(r.sequence_vh), str(PDB / f"{r.vhh_id}.pdb")) for r in df.itertuples(index=False)]
    pending = [t for t in tasks if not (os.path.exists(t[2]) and os.path.getsize(t[2]) > 5000)]
    print(f"[predict] cohort={args.cohort} total={len(tasks)} pending={len(pending)} workers={args.workers}", flush=True)
    if pending:
        with open(PRED_LOG, "a", encoding="utf-8") as logf:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as ex:
                futs = {ex.submit(_predict_one, t): t for t in pending}
                for i, f in enumerate(as_completed(futs), 1):
                    rec = f.result()
                    logf.write(json.dumps(rec) + "\n")
                    logf.flush()
                    if i <= 3 or i % 5 == 0 or i == len(pending) or rec["status"] != "ok":
                        print(f"[predict] {i}/{len(pending)} {rec['vhh_id']} {rec['status']} {rec.get('seconds')}s", flush=True)
    # write per-cohort attempt summary
    ok = sum(1 for t in tasks if os.path.exists(t[2]) and os.path.getsize(t[2]) > 5000)
    print(f"[predict] DONE ok={ok}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
