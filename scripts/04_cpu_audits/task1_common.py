"""ECHO v6.3 NC-boost Task 1 (Fig. 6 independent audit + co-crystal audit): shared helpers.

Read-only inputs; writes only under results/echo_v63_nc_boost/ and
scripts/echo_v63_nc_boost/.  The ECHO v6.3 frozen core SHA-256 is asserted at
the start and the end of every run.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "echo_v63_nc_boost"
PROGRESS = OUT / "PROGRESS_LOG.md"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
EXPECT_CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
TAG = "task1-fig6"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_core(where: str = "check") -> str:
    """Assert the frozen ECHO v6.3 core hash; returns the verified digest."""
    h = sha256(CORE)
    if h != EXPECT_CORE_SHA:
        raise SystemExit(f"CORE SHA MISMATCH at {where}: {h} != {EXPECT_CORE_SHA}")
    return h


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str, tag: str = TAG) -> None:
    line = f"- {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {tag} | {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def clean(o):
    """Make arbitrary nested objects JSON-safe (numpy scalars, NaN -> None)."""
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


def rel(path) -> str:
    """Path relative to the workspace root (POSIX slashes) when possible."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(p)
