"""ECHO v6.3 FINAL GPU Task G2: shared helpers (paths, core SHA, logging, PDB IO).

Read-only inputs; writes only under results/echo_v63_gpu_final/task_g2_* and
scripts/echo_v63_gpu_final/task_g2_*.py. The frozen ECHO v6.3 core SHA-256 is
asserted at start and end of every run.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/path/to/echo_v63_remote_workspace")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "echo_v63_gpu_final"
STRUCT = OUT / "task_g2_structures"
PROGRESS = OUT / "PROGRESS_LOG.md"
CORE = ROOT / "scripts" / "echo_v63" / "echo63_core.py"
EXPECT_CORE_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
TAG = "G2-complex"

MABS = [
    "bimagrumab", "gantenerumab", "ipilimumab", "ixekizumab", "lirilumab",
    "ponezumab", "ranibizumab", "tanezumab", "tremelimumab",
]
# selected asymmetric-unit copy: heavy, light, antigen (see task_g2_prep.py docstring)
SEL = {
    "bimagrumab": ("H", "L", "A"),
    "gantenerumab": ("H", "L", "D"),
    "ipilimumab": ("h", "l", "c"),
    "ixekizumab": ("H", "L", "A"),
    "lirilumab": ("H", "L", "A"),
    "ponezumab": ("D", "C", "E"),
    "ranibizumab": ("Y", "X", "V"),
    "tanezumab": ("H", "L", "V"),
    "tremelimumab": ("H", "L", "Y"),
}
# strata: mAbs whose mapped mutations include >=1 direct antigen contact (crystal min dist <4.5 A)
DIRECT_MABS = {"bimagrumab", "ipilimumab", "tanezumab", "tremelimumab"}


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


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str, tag: str = TAG) -> None:
    line = f"- {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {tag} | {msg}"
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
            return clean(o.item())
        except Exception:
            pass
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return None
        return o
    if isinstance(o, (int, float)):
        return o
    return str(o)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, indent=2, ensure_ascii=False)


# ---- minimal PDB text writer -------------------------------------------------
def _pdb_atom_line(serial, name, resname, chain, resseq, x, y, z, elem):
    nm = name
    if len(nm) < 4:
        nm = " " + nm.ljust(3)
    return (
        f"ATOM  {serial:5d} {nm} {resname:>3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {elem:>2s}  \n"
    )


def write_pdb_text(path, chains, seqres=True):
    """chains: list of dict(id, residues=[dict(resname, atoms=[(name,elem,x,y,z)], resseq?)]).

    Optional ch['seqres'] = list of 3-letter residue names for the SEQRES records
    (defaults to the modelled residues). Optional r['resseq'] for the ATOM records
    (defaults to sequential 1..N within the chain).
    """
    lines = []
    if seqres:
        for ch in chains:
            names = list(ch.get("seqres") or [r["resname"] for r in ch["residues"]])
            for i in range(0, len(names), 13):
                chunk = names[i:i + 13]
                lines.append(f"SEQRES {i // 13 + 1:3d} {ch['id']:1s} {len(names):4d}  " + " ".join(chunk) + "\n")
    serial = 1
    for ch in chains:
        for ri, r in enumerate(ch["residues"], start=1):
            rn = int(r.get("resseq", ri))
            for (an, el, x, y, z) in r["atoms"]:
                lines.append(_pdb_atom_line(serial, an, r["resname"], ch["id"], rn, x, y, z, el))
                serial += 1
        lines.append("TER\n")
    lines.append("END\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def bio_residue_to_dict(res):
    """Extract selected altloc heavy atoms (no H/D) from a Bio.PDB residue."""
    atoms = []
    for a in res:
        el = (a.element or "").strip().upper()
        if el in ("H", "D"):
            continue
        if not el:
            el = a.name[0]
        atoms.append((a.name.strip(), el, float(a.coord[0]), float(a.coord[1]), float(a.coord[2])))
    return {"resname": res.resname.strip(), "atoms": atoms}


AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU",
    "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE",
    "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
AA1 = {v: k for k, v in AA3.items()}
