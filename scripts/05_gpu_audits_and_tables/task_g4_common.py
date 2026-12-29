"""ECHO v6.3 FINAL GPU Task G4: shared helpers.

Read-only inputs; writes only under results/echo_v63_gpu_final/task_g4_* and
this script directory.  The frozen ECHO v6.3 core SHA-256 is asserted at the
start and the end of every G4 run.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "echo_v63_gpu_final"
PROGRESS = OUT / "PROGRESS_LOG.md"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
EXPECT_CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
SEED = 20261229
B = 5000


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_core(where: str = "check") -> str:
    h = sha256(CORE)
    if h != EXPECT_CORE_SHA:
        raise SystemExit(f"CORE SHA MISMATCH at {where}: {h} != {EXPECT_CORE_SHA}")
    return h


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str, tag: str = "g4") -> None:
    line = f"- {now()} | {tag} | {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, bool) or o is None or isinstance(o, str):
        return o
    if hasattr(o, "item") and not isinstance(o, (int, float)):
        try:
            o = o.item()
        except Exception:
            pass
    if isinstance(o, int):
        return int(o)
    if isinstance(o, float):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(clean(obj), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, df: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=False, float_format="%.10g")
    tmp.replace(path)


def rel(path) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(p)


# --------------------------------------------------------------------------- #
# rank / AUROC primitives (Mann-Whitney with average ranks => 0.5 per tie)
# --------------------------------------------------------------------------- #
def rank_rows(A: np.ndarray) -> np.ndarray:
    """Average ranks along axis=1 (1-based)."""
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        return rankdata(A)
    return rankdata(A, axis=1)


def auroc_from_ranks(ranks: np.ndarray, y: np.ndarray) -> np.ndarray:
    """rank rows (n,) or (B,n); binary y (n,) or (B,n); returns AUROC or (B,)."""
    ranks = np.asarray(ranks, dtype=float)
    y = np.asarray(y, dtype=float)
    if ranks.ndim == 1:
        n1 = float(y.sum())
        n0 = float(len(y) - n1)
        if n1 <= 0 or n0 <= 0:
            return np.nan
        return float(((ranks * y).sum() - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))
    n1 = y.sum(axis=1).astype(float)
    n0 = y.shape[1] - n1
    good = (n1 > 0) & (n0 > 0)
    out = np.full(ranks.shape[0], np.nan)
    if good.any():
        out[good] = ((ranks[good] * y[good]).sum(axis=1) - n1[good] * (n1[good] + 1.0) / 2.0) / (
            n1[good] * n0[good]
        )
    return out


def auroc_obs(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(auroc_from_ranks(rank_rows(x[None, :])[0], y))


def auroc_boot(x: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """idx (B,n) resample indices; ranks recomputed within every draw."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xb = x[idx]
    yb = y[idx]
    return auroc_from_ranks(rank_rows(xb), yb)


def pct_ci(v: np.ndarray, lo: float = 2.5, hi: float = 97.5):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi)))


def boot_two_sided_p(v: np.ndarray) -> float:
    """Two-sided paired-bootstrap sign p, floor 1/(B+1) (same convention as
    ECHO v6.3 nc_boost / final task5).  v = bootstrap draws of the contrast."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    b = len(v)
    if b == 0:
        return float("nan")
    lo = (1.0 + float((v <= 0).sum())) / (b + 1.0)
    hi = (1.0 + float((v >= 0).sum())) / (b + 1.0)
    return float(min(1.0, 2.0 * min(lo, hi)))


def parse_float(s):
    return pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(dtype=float)


def load_g1_plm_scores():
    """Load g1 ESM-2 650M / AbLang2 masked-PLL scores (per-residue mean; higher=better).

    Prefers the tidy g1 table when it has landed; falls back to the g1
    per-antibody CSVs.  Returns (found, meta) where found[key] =
    {"df": DataFrame[cohort, antibody_id, score], "file", "column"}.
    """
    prefs = {
        "ESM2_650M": ["ESM650_masked_PLL_mean", "ESM650_masked_PLL_residue_weighted", "ESM650_WT_LL_mean"],
        "AbLang2": ["AbLang2_masked_PLL_paired", "AbLang2_masked_PLL_mean",
                    "AbLang2_masked_PLL_residue_weighted", "AbLang2_WT_LL_mean"],
    }
    pats = {"ESM2_650M": r"650|esm650", "AbLang2": r"ablang"}
    candidates = [
        OUT / "task_g1_plm_zeroshot_scores.csv",
        OUT / "task_g1_esm650_per_antibody.csv",
        OUT / "task_g1_ablang2_per_antibody.csv",
    ]
    found, meta = {}, {}
    for f in candidates:
        if not f.exists():
            continue
        try:
            d = pd.read_csv(f, low_memory=False)
        except Exception:
            continue
        if "cohort" not in d.columns or "antibody_id" not in d.columns:
            continue
        for key, cand in prefs.items():
            col = next((c for c in cand if c in d.columns and pd.api.types.is_numeric_dtype(d[c])), None)
            if col is None:
                nums = [c for c in d.columns
                        if re.search(pats[key], str(c), flags=re.I)
                        and pd.api.types.is_numeric_dtype(d[c])
                        and not re.search(r"emb|_H$|_L$|WT_LL", str(c))]
                nums.sort(key=lambda c: (
                    0 if re.search(r"masked|pll", str(c), flags=re.I) else 1,
                    0 if re.search(r"paired|mean|avg", str(c), flags=re.I) else 1,
                    len(str(c)),
                ))
                col = nums[0] if nums else None
            if col is None:
                continue
            sub = d[["cohort", "antibody_id", col]].copy()
            sub = sub.rename(columns={col: "score"})
            sub["cohort"] = sub["cohort"].astype(str)
            sub["antibody_id"] = sub["antibody_id"].astype(str)
            sub["score"] = pd.to_numeric(sub["score"], errors="coerce")
            sub = sub.dropna(subset=["score"]).drop_duplicates(["cohort", "antibody_id"])
            if len(sub) < 40:
                continue
            if key not in found or len(sub) > len(found[key]["df"]):
                found[key] = {"df": sub, "file": f.name, "column": str(col)}
    for k, v in found.items():
        meta[k] = {"file": v["file"], "column": v["column"], "n": int(len(v["df"])),
                   "cohorts": sorted(v["df"]["cohort"].unique().tolist())}
    return found, meta
