"""Task4 VHH acquisition: Marks lab Harvey 2022 public VHH polyreactivity data.

Builds two cohorts (saved to data_cache/echo_v63_final/vhh/):
  * panel_index48 : official low-throughput experimental VHH index panel (n=48),
                    continuous PSR polyspecificity "Biorep average".  NOTE:
                    exp_phenotype_binary == 1 for all 48 -> NOT a binary label.
  * library160    : deterministic label-blind sample (80 high / 80 low, seed 42)
                    from the 141,474-sequence FACS high/low polyreactivity library.
Also writes acquisition_manifest.json with commit, URLs, file SHA-256, sizes.
"""
from __future__ import annotations
import csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VHH = ROOT / "data_cache" / "echo_v63_final" / "vhh"
MARKS = VHH / "markslab"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
CORE_SHA_EXPECT = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
COMMIT = "1e8c720cff7c393b5976bbd6a678a691e8b04c16"
RAW = f"https://raw.githubusercontent.com/debbiemarkslab/nanobody-polyreactivity/{COMMIT}/backend/app/experiments"
REPO_URL = "https://github.com/debbiemarkslab/nanobody-polyreactivity"
PAPER = "https://doi.org/10.1038/s41467-022-35276-4"
FILES = {
    "index": "low_throughput_polyspecificity_scores_w_exp.csv",
    "high": "high_polyreactivity_high_throughput.csv",
    "low": "low_polyreactivity_high_throughput.csv",
}
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
SEED = 42
N_PER_CLASS = 80


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def qc(seq: str, cdr3: str = "") -> tuple[bool, str]:
    if not seq or len(seq) < 100 or len(seq) > 140:
        return False, f"length={len(seq)}"
    bad = sorted(set(seq) - AA20)
    if bad:
        return False, f"non_standard={bad}"
    if seq.count("C") != 2:
        return False, f"nCys={seq.count('C')}"
    if cdr3 and cdr3 not in seq:
        return False, "cdr3_not_in_seq"
    return True, "ok"


def load_table(p: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(p, low_memory=False)
    cols = list(df.columns)
    ij = cols.index("j_identity")
    ic = cols.index("CDR1_withgaps")
    pos = cols[ij + 1: ic]
    return df, pos


def reconstruct(df: pd.DataFrame, pos: list[str]) -> pd.Series:
    """Join IMGT gapped position columns and drop gaps -> raw VH sequence."""
    arr = df[pos].fillna("-").astype(str).to_numpy()
    out = []
    for row in arr:
        out.append("".join(x for x in row if x not in ("-", "nan", "")))
    return pd.Series(out, index=df.index)


def main():
    t0 = time.time()
    VHH.mkdir(parents=True, exist_ok=True)
    core_sha = sha256(CORE)
    assert core_sha == CORE_SHA_EXPECT, f"core SHA mismatch {core_sha}"

    manifest = {
        "task": "task4_vhh_zero_shot_blind",
        "generated_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "core": {"path": str(CORE.relative_to(ROOT)), "sha256": core_sha,
                 "asserted_expected": CORE_SHA_EXPECT, "assert_ok": True},
        "paper": PAPER,
        "repo": REPO_URL,
        "commit": COMMIT,
        "files": {},
        "cohorts": {},
        "notes": [
            "ZERO HuggingFace / gated access: only public GitHub raw files were used.",
            "Official low-throughput experimental VHH index panel n=48 has exp_phenotype_binary==1 for ALL rows, so no binary AUROC is estimable on it; its continuous PSR polyspecificity readout is Biorep average (3 biological replicates).",
            "The 141,474-sequence FACS high/low library has binary polyreactivity labels (high=1, low=0). A deterministic label-blind N=160 sample (80/80, seed 42) was drawn by row-index permutation before any sequence/label values were inspected.",
            "Sampling is label-blind w.r.t. features: RandomState(42).permutation over each class file's row index; QC failures are skipped by advancing the same permutation. No label/feature information was used for selection.",
        ],
    }

    # ---- file provenance -------------------------------------------------
    for k, fn in FILES.items():
        p = MARKS / fn
        if not p.exists():
            raise FileNotFoundError(p)
        h = sha256(p)
        manifest["files"][k] = {"path": str(p.relative_to(ROOT)), "url": f"{RAW}/{fn}",
                                "bytes": p.stat().st_size, "sha256": h, "md5": md5(p)}

    # ---- official index panel (n=48) ------------------------------------
    p_idx = MARKS / FILES["index"]
    dfi, pos_i = load_table(p_idx)
    # keep only VH chain rows
    if "chain_type" in dfi.columns:
        mask_h = dfi["chain_type"].astype(str).str.upper().eq("H")
        dfi = dfi[mask_h].reset_index(drop=True)
    seq_i = reconstruct(dfi, pos_i)
    cdr3_i = dfi["CDR3_nogaps"].fillna("").astype(str) if "CDR3_nogaps" in dfi else pd.Series([""] * len(dfi))
    idx_rows = []
    for i in range(len(dfi)):
        seq = str(seq_i.iloc[i])
        c3 = str(cdr3_i.iloc[i])
        ok, why = qc(seq, c3)
        sid = str(dfi["Id"].iloc[i])
        idx_rows.append({
            "vhh_id": f"IDX_{i:02d}", "cohort": "index48",
            "split": "official_low_throughput_index_panel",
            "source_file": FILES["index"], "source_row": int(i), "source_id": sid,
            "sequence_vh": seq, "label_binary": np.nan,
            "label_polyreactivity": float(dfi["Biorep average"].iloc[i]),
            "biorep_average": float(dfi["Biorep average"].iloc[i]),
            "exp_phenotype_binary_source": int(dfi["exp_phenotype_binary"].iloc[i]),
            "cdr1_nogaps": str(dfi["CDR1_nogaps"].iloc[i]),
            "cdr2_nogaps": str(dfi["CDR2_nogaps"].iloc[i]),
            "cdr3_nogaps": c3,
            "qc_ok": bool(ok), "qc_note": why,
            "vhh_len": int(len(seq)),
        })
    d_idx = pd.DataFrame(idx_rows)

    # ---- label-blind sample N=160 from high/low library ------------------
    def sample_class(fn: str, label: int, prefix: str, seed: int):
        path = MARKS / fn
        with open(path, "r", newline="", encoding="utf-8") as fh:
            rdr = csv.reader(fh)
            header = next(rdr)
            cols = list(header)
            ij = cols.index("j_identity")
            ic = cols.index("CDR1_withgaps")
            pos_idx = list(range(ij + 1, ic))
            c1i, c2i, c3i = cols.index("CDR1_nogaps"), cols.index("CDR2_nogaps"), cols.index("CDR3_nogaps")
            idi = cols.index("Id")
            rows = []  # hold selected rows only
            n_total = 0
            # first pass: count rows quickly (need n for permutation)
            for _ in rdr:
                n_total += 1
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n_total)
        # second pass: stream, keep rows for first K permuted indices (as needed)
        # We read enough indices: all permutation positions until 80 QC-valid unique seqs.
        want = {int(x): None for x in perm}
        rows_by_idx = {}
        with open(path, "r", newline="", encoding="utf-8") as fh:
            rdr = csv.reader(fh)
            next(rdr)
            for i, row in enumerate(rdr):
                if i in want:
                    rows_by_idx[i] = row
        selected = []
        seen_seq = set()
        for i in perm:
            i = int(i)
            row = rows_by_idx.get(i)
            if row is None:
                continue
            seq = "".join(x for x in (row[j] for j in pos_idx) if x not in ("-", "nan", ""))
            c3 = row[c3i] if c3i < len(row) else ""
            ok, why = qc(seq, c3)
            if not ok or seq in seen_seq:
                continue
            seen_seq.add(seq)
            selected.append({
                "vhh_id": f"{prefix}_{len(selected):03d}", "cohort": "library160",
                "split": "label_blind_library_sample",
                "source_file": fn, "source_row": i, "source_id": row[idi],
                "sequence_vh": seq, "label_binary": float(label),
                "label_polyreactivity": np.nan, "biorep_average": np.nan,
                "exp_phenotype_binary_source": np.nan,
                "cdr1_nogaps": row[c1i] if c1i < len(row) else "",
                "cdr2_nogaps": row[c2i] if c2i < len(row) else "",
                "cdr3_nogaps": c3,
                "qc_ok": True, "qc_note": why, "vhh_len": int(len(seq)),
            })
            if len(selected) >= N_PER_CLASS:
                break
        return selected, n_total

    hi_rows, n_high = sample_class(FILES["high"], 1, "LIBH", SEED)
    lo_rows, n_low = sample_class(FILES["low"], 0, "LIBL", SEED)
    assert len(hi_rows) == N_PER_CLASS and len(lo_rows) == N_PER_CLASS, (len(hi_rows), len(lo_rows))
    # randomize mixed ids/order label-blindly (seed 42) so IDs do not encode label
    mix = hi_rows + lo_rows
    perm = np.random.RandomState(SEED + 1).permutation(len(mix))
    d_lib = pd.DataFrame([mix[i] for i in perm])
    d_lib["vhh_id"] = [f"LIB_{i:03d}" for i in range(len(d_lib))]

    d_all = pd.concat([d_idx, d_lib], ignore_index=True)
    d_idx.to_csv(VHH / "panel_index48.csv", index=False)
    d_lib.to_csv(VHH / "library160.csv", index=False)
    d_all.to_csv(VHH / "cohort_vhh.csv", index=False)

    manifest["cohorts"] = {
        "panel_index48": {
            "n": int(len(d_idx)), "n_unique_seq": int(d_idx["sequence_vh"].nunique()),
            "endpoint": "Biorep average (PSR polyspecificity; continuous)",
            "binary_label": "NOT_ESTIMABLE (exp_phenotype_binary == 1 for all 48 rows)",
            "label_min": float(d_idx["biorep_average"].min()), "label_max": float(d_idx["biorep_average"].max()),
            "qc_ok": int(d_idx["qc_ok"].sum()),
            "qc_failures": d_idx.loc[~d_idx["qc_ok"], ["vhh_id", "source_id", "qc_note"]].to_dict("records"),
            "length_min": int(d_idx["vhh_len"].min()), "length_max": int(d_idx["vhh_len"].max()),
        },
        "library160": {
            "n": int(len(d_lib)), "n_high": int(d_lib["label_binary"].sum()),
            "n_low": int((1 - d_lib["label_binary"]).sum()),
            "seed": SEED, "sampling": "per-class RandomState(42).permutation(row indices); 80 per class; QC-skip; mixed order permuted seed 43",
            "source_library_rows": {"high": int(n_high), "low": int(n_low)},
            "endpoint": "FACS high (1) vs low (0) polyreactivity, binary",
            "binary_label": "ESTIMABLE (balanced 80/80)",
            "length_min": int(d_lib["vhh_len"].min()), "length_max": int(d_lib["vhh_len"].max()),
            "qc_ok": int(d_lib["qc_ok"].sum()),
        },
        "total_rows": int(len(d_all)),
        "total_unique_seq": int(d_all["sequence_vh"].nunique()),
    }
    manifest["runtime_seconds"] = round(time.time() - t0, 1)
    (VHH / "acquisition_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest["cohorts"], indent=2))
    print("WROTE", VHH / "cohort_vhh.csv", len(d_all))


if __name__ == "__main__":
    main()
