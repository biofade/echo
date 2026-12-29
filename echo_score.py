#!/usr/bin/env python3
"""ECHO v6.3 single-structure scorer (frozen-core release).

Scores ONE Fv / VHH PDB with the SHA-256-locked frozen core
(echo63_core.py, SHA-256 fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6)
and prints whole-Fv and CDR (+/-1 flank) natural-prior-standardised scores:

    R_ECHO  (= R_LSE_A, the primary multi-phase aggregator, Set A)
    R_anion, R_hyd (= R_hyd_em, atomic EM-ASP primary), R_self (= R_self_em)
    plus H_NO_A / P_fail_A, Set B / Set C aggregates, all 7 phases,
    net charge, sigma_prot_hot and runtime in milliseconds.

Usage
-----
    python echo_score.py --pdb input.pdb --buffer PBS_74
    python echo_score.py --pdb input.pdb --buffer HIC_AS15 --json out.json
    python echo_score.py --pdb input.pdb --buffer ACSINS_LOW

Buffers (frozen definitions, pH / ionic strength / temperature):
    PBS_74       pH 7.4, I 0.15 M, 298.15 K  (default; FcRn-like PBS)
    HIC_AS15     pH 7.0, I 4.50 M, 298.15 K  (hydrophobic interaction chromatography)
    ACSINS_LOW   pH 6.0, I 0.02 M, 298.15 K  (AC-SINS low-salt)

Conventions
-----------
* Higher R_* = more developability-risk-like (worse). Negative = safer.
* Whole-Fv uses all exposed patch centres; CDR uses the conserved-motif VH/VL
  CDR locator (echo5_cdr.locate) expanded by one flanking residue on each side,
  exactly as in the v6.3 benchmarks.
* Scores are natural-prior standardised (SCOPe 710 phase mean/SD; `_nat`).
  Cohort/scaffold-standardised scores in the paper (`_jain`, `_scaf`,
  `_cohort`) divide by a label-free cohort median instead; they are NOT
  available for an arbitrary single PDB, so this CLI reports the natural-prior
  standardisation. The ranking is monotone in the raw stick within an
  environment; do not mix standardisations.
* Primary frozen specification: HH protonation, cap_c_term=True, R_foot=7.5 A,
  dr=2.0 A, A_bur_patch=640 A^2, tau=1.0, self=patch-to-patch homotypic.
* CAVEAT: single static frame; predicted structures (e.g. ABodyBuilder2/3,
  NanoBodyBuilder2) carry model error. ECHO is a dilute-solution, single-frame
  proxy and cannot observe kinetics or transient conformational states.
* The CDR locator is a pure-Python conserved-motif heuristic (no ANARCI).
  For VHH (VH only) only H CDRs are defined; if both chains are missing the
  chain named by --vh-chain is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPECT_SHA = "fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
CORE_NAME = "echo63_core.py"
PRIOR_NAME = "natural_prior_v63.json"
BUFFERS = ["PBS_74", "HIC_AS15", "ACSINS_LOW"]
ABOUT = "ECHO v6.3 single-structure scorer (frozen core release; GPU Task G5)"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# locate frozen core + prior (package path first, bundled copy fallback)
# --------------------------------------------------------------------------- #
def core_candidates(override=None):
    out = []
    if override:
        out.append(Path(override).expanduser())
    if os.environ.get("ECHO63_CORE"):
        out.append(Path(os.environ["ECHO63_CORE"]).expanduser())
    anc = [HERE] + list(HERE.parents)
    for a in anc[:6]:
        out.append(a / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63" / "01_CORE_CODE_FROZEN" / CORE_NAME)
        out.append(a / "ECHO_MANUSCRIPT_PACKAGE_V63" / "01_CORE_CODE_FROZEN" / CORE_NAME)
        out.append(a / "scripts" / "echo_v63" / CORE_NAME)
    out.append(HERE / "echo" / CORE_NAME)
    out.append(HERE / CORE_NAME)
    seen, res = set(), []
    for p in out:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        k = str(rp)
        if k not in seen and rp.is_file():
            seen.add(k)
            res.append(rp)
    return res


def prior_candidates(override=None):
    out = []
    if override:
        out.append(Path(override).expanduser())
    if os.environ.get("ECHO63_PRIOR"):
        out.append(Path(os.environ["ECHO63_PRIOR"]).expanduser())
    for a in [HERE] + list(HERE.parents)[:6]:
        out.append(a / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63" / "01_CORE_CODE_FROZEN" / PRIOR_NAME)
        out.append(a / "ECHO_MANUSCRIPT_PACKAGE_V63" / "01_CORE_CODE_FROZEN" / PRIOR_NAME)
    out.append(HERE / "echo" / PRIOR_NAME)
    out.append(HERE / PRIOR_NAME)
    seen, res = set(), []
    for p in out:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        k = str(rp)
        if k not in seen and rp.is_file():
            seen.add(k)
            res.append(rp)
    return res


def select_core(override=None):
    cands = core_candidates(override)
    if not cands:
        raise SystemExit("[echo_score] ERROR: no echo63_core.py found (package path or bundled copy). "
                         "Pass --core /path/to/echo63_core.py")
    for p in cands:
        h = sha256_file(p)
        if h == EXPECT_SHA:
            return p, h
    raise SystemExit("[echo_score] ERROR: frozen core SHA-256 mismatch. Expected " + EXPECT_SHA +
                     "; candidates: " + "; ".join(f"{p} -> {sha256_file(p)}" for p in cands))


def select_prior(override=None):
    cands = prior_candidates(override)
    if not cands:
        raise SystemExit("[echo_score] ERROR: natural_prior_v63.json not found; pass --prior")
    return cands[0]


def load_core(core_path: Path):
    """Import echo63_core from core_path; bundled deps supply echo4_core/echo_core."""
    # script dirs of the source tree (if present) for echo4_core/echo_core imports
    root = None
    for a in [HERE] + list(HERE.parents):
        if (a / "scripts" / "echo_v4").is_dir() and (a / "scripts" / "echo_ncs").is_dir():
            root = a
            break
    if root is not None:
        for sub in ("scripts/echo_v4", "scripts/echo_v5", "scripts/echo_ncs"):
            sp = str(root / sub)
            if sp not in sys.path:
                sys.path.insert(0, sp)
    # bundled copies also provide the dependency chain (echo4_core -> echo_core)
    if str(HERE) not in sys.path:
        sys.path.append(str(HERE))
    if str(core_path.parent) not in sys.path:
        sys.path.insert(0, str(core_path.parent))
    import echo63_core  # noqa: E402
    modfile = Path(echo63_core.__file__).resolve()
    modsha = sha256_file(modfile)
    if modsha != EXPECT_SHA:
        raise SystemExit(f"[echo_score] ERROR: imported echo63_core ({modfile}) has SHA {modsha} != {EXPECT_SHA}")
    return echo63_core, modfile, modsha


# --------------------------------------------------------------------------- #
# CDR ranges (H-only fallback for VHH) and generic chain-aware mask
# --------------------------------------------------------------------------- #
def _locate_vh_only(vh: str):
    """H-chain CDR ranges only (VHH); mirrors echo5_cdr.locate H1/H2/H3 logic."""
    out = {}
    m = list(re.finditer(r"WG[A-Z]G", vh))
    if not m:
        m = list(re.finditer(r"W[A-Z]{2}G", vh))
    if not m:
        raise ValueError("no conserved WGxG motif in VH")
    w = m[-1]
    cc = list(re.finditer(r"[YF][YF]C", vh[: w.start()]))
    c = cc[-1].start() + 2 if cc else vh.rfind("C", 0, w.start())
    if c < 0:
        raise ValueError("no conserved Cys before WGxG in VH")
    out["CDR-H3"] = (c + 1, w.start() - 1)
    ww = re.search(r"W[VILM]R", vh[28:])
    out["CDR-H1"] = (25, 28 + ww.start() - 3) if ww else (25, 32)
    le = vh.find("LE", 40)
    s = le + 6 if le >= 0 else 50
    j = s + 8
    while j < len(vh) - 2:
        if vh[j] == "Y":
            if vh[j + 1] == "Y":
                j += 1
            break
        j += 1
    e = j - 2
    if not (s + 6 <= e <= s + 11):
        e = s + 7
    out["CDR-H2"] = (s, e)
    return out


def chain_sequences(st):
    seqs = {}
    for rec in st["recs"]:
        ch = str(rec["chain"])
        seqs.setdefault(ch, []).append(str(rec["aa1"]).upper())
    return {k: "".join(v) for k, v in seqs.items()}


def cdr_mask_from_ranges(st, ranges, vh_chain, vl_chain, expand=1):
    """Map sequence-index CDR ranges to PDB residue order for the chosen chains."""
    n = len(st["recs"])
    m = np.zeros(n, bool)
    # local residue index per actual chain
    pos, run = {}, {}
    for ch in (vh_chain, vl_chain):
        pos[ch] = 0
    for i, rec in enumerate(st["recs"]):
        ch = str(rec["chain"])
        if ch in pos:
            run[(ch, pos[ch])] = i
            pos[ch] += 1
    for cdr, (s, e) in ranges.items():
        ch = vh_chain if cdr.endswith(("-H1", "-H2", "-H3")) else vl_chain
        for q in range(max(0, int(s) - expand), int(e) + expand + 1):
            if (ch, q) in run:
                m[run[(ch, q)]] = True
    return m


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def _f(v):
    try:
        return float(v)
    except Exception:
        return float("nan")


def score_one(core, prior, pdb_path, buffer_name, vh_chain="H", vl_chain="L",
              no_cdr=False, cap_c_term=True):
    t0 = time.perf_counter()
    st = core.load_structure(pdb_path)
    t_load = time.perf_counter() - t0
    n_res = int(len(st["recs"]))
    if n_res == 0:
        raise SystemExit("[echo_score] ERROR: structure has no residues: " + str(pdb_path))
    ex = core.exposure_v61(st)
    t_expo = time.perf_counter() - t0

    seqs = chain_sequences(st)
    chains = list(seqs.keys())
    notes = []
    # resolve VH / VL chain names (defaults H/L; fall back to longest chain)
    vh = seqs.get(vh_chain, "")
    vl = seqs.get(vl_chain, "")
    if not vh:
        if not chains:
            raise SystemExit("[echo_score] ERROR: no protein chains in structure")
        alt = max(chains, key=lambda c: len(seqs[c]))
        notes.append(f"chain {vh_chain} not found; using longest chain {alt} as VH")
        vh_chain = alt
        vh = seqs[alt]
    if not vl:
        others = [c for c in chains if c != vh_chain]
        if others:
            alt = max(others, key=lambda c: len(seqs[c]))
            vl_chain = alt
            vl = seqs[alt]
            notes.append(f"chain {vl_chain} not found; using second-longest chain {alt} as VL")

    # ---------------- CDR ranges ----------------
    cdr_ranges, cdr_status = None, "NOT_REQUESTED"
    mask = None
    if not no_cdr:
        try:
            if vl:
                import echo5_cdr as c5
                cdr_ranges = c5.locate(vh, vl)
                cdr_status = "H+VH/VL motif locator"
            else:
                cdr_ranges = _locate_vh_only(vh)
                cdr_status = "VH-only motif locator (VHH; H CDRs only)"
            mask = cdr_mask_from_ranges(st, cdr_ranges, vh_chain, vl_chain, expand=1)
            if not mask.any():
                cdr_status += " | mask empty"
                mask = None
        except Exception as exc:
            notes.append(f"CDR locator failed: {type(exc).__name__}: {exc}")
            cdr_status = "NOT_AVAILABLE (motif locator failed)"
            mask = None

    env = core.ENVIRONMENTS[buffer_name]
    pH, I, TK = float(env["pH"]), float(env["I"]), float(env["T_K"])
    cap = bool(cap_c_term)
    ps = core.protonation_v61(st, pH, I, TK, cap, ex, "HH")
    fw = core.v63_fields(st, prior, env=buffer_name, cap_c_term=cap, prot_mode="HH",
                         expo=ex, prot_state=ps)
    nw = core.standardize_natural(fw, prior)
    t_whole = time.perf_counter() - t0

    nc = None
    fc = None
    if mask is not None:
        fc = core.v63_fields(st, prior, env=buffer_name, cap_c_term=cap, prot_mode="HH",
                             center_mask=mask, expo=ex, prot_state=ps)
        nc = core.standardize_natural(fc, prior)
        t_cdr = time.perf_counter() - t0
    else:
        t_cdr = None

    def summarize(nat, f):
        return {
            "R_ECHO": _f(nat["R_LSE_A"]), "R_anion": _f(nat["R_anion"]),
            "R_hyd": _f(nat["R_hyd_em"]), "R_self": _f(nat["R_self_em"]),
            "H_NO_A": _f(nat["H_NO_A"]), "P_fail_A": _f(nat["P_fail_A"]),
            "R_LSE_A": _f(nat["R_LSE_A"]), "R_LSE_B": _f(nat["R_LSE_B"]), "R_LSE_C": _f(nat["R_LSE_C"]),
            "H_NO_B": _f(nat["H_NO_B"]), "H_NO_C": _f(nat["H_NO_C"]),
            "R_hyd_ww": _f(nat["R_hyd_ww"]), "R_prot_em": _f(nat["R_prot_em"]),
            "R_prot_ww": _f(nat["R_prot_ww"]), "R_self_ww": _f(nat["R_self_ww"]),
            "stick_anion": _f(f["stick_anion"]), "stick_hyd_em": _f(f["stick_hyd_em"]),
            "stick_self_em": _f(f["stick_self_em"]),
            "net_charge": _f(f["net_charge"]), "sigma_prot_hot": _f(f["sigma_prot_hot"]),
            "n_centers": int(f["n_centers"]),
        }

    whole = summarize(nw, fw)
    cdr = summarize(nc, fc) if nc is not None else None
    t_end = time.perf_counter() - t0

    try:
        import psutil
        rss_mb = float(psutil.Process().memory_info().rss) / 1e6
    except Exception:
        rss_mb = None

    result = {
        "about": ABOUT,
        "pdb": str(pdb_path),
        "pdb_sha256": sha256_file(pdb_path),
        "buffer": buffer_name,
        "environment": {"pH": pH, "I": I, "T_K": TK},
        "prot_mode": "HH", "cap_c_term": cap,
        "core_sha256": EXPECT_SHA,
        "n_res": n_res,
        "n_disulfides": int(fw["n_disulfides"]),
        "vh_chain": vh_chain, "vl_chain": vl_chain if vl else None,
        "vh_len": len(vh), "vl_len": len(vl),
        "cdr_status": cdr_status, "cdr_ranges": cdr_ranges,
        "n_cdr_res": int(mask.sum()) if mask is not None else 0,
        "whole": whole, "cdr": cdr,
        "runtime_ms": {"total": round(t_end * 1000.0, 1),
                       "load": round(t_load * 1000.0, 1),
                       "exposure": round(t_expo * 1000.0, 1),
                       "whole_score": round(t_whole * 1000.0, 1),
                       "cdr_extra": None if t_cdr is None else round((t_cdr - t_whole) * 1000.0, 1)},
        "rss_mb": rss_mb,
        "notes": notes,
        "caveats": [
            "Single static frame; ECHO is a dilute-solution proxy and cannot observe kinetics or transient states.",
            "All Fv/VHH structures scored here are predicted models (ABodyBuilder2/3, NanoBodyBuilder2); model error applies.",
            "Scores are natural-prior standardised (_nat). Cohort/scaffold-standardised scores (_jain/_scaf/_cohort) require the label-free cohort median and are not defined for an arbitrary single PDB.",
            "CDR locator is a conserved-motif heuristic (no ANARCI); +/-1 flanking residue expansion as in the v6.3 benchmarks.",
            "Higher R_* = more risk-like (worse); negative = safer. Compare only within the same buffer and standardisation.",
        ],
    }
    return result


def print_report(res, quiet=False):
    w = res["whole"]
    c = res["cdr"]
    print("=" * 78)
    print(f"{res['about']}")
    print("=" * 78)
    print(f"PDB           : {res['pdb']}")
    print(f"  sha256      : {res['pdb_sha256']}")
    print(f"buffer        : {res['buffer']}  (pH {res['environment']['pH']}, I {res['environment']['I']} M, T {res['environment']['T_K']} K)")
    print(f"core SHA-256  : {res['core_sha256']}  [LOCKED OK]")
    print(f"n_res         : {res['n_res']}   n_disulfides: {res['n_disulfides']}   chains: VH={res['vh_chain']}({res['vh_len']}) "
          f"VL={res['vl_chain']}({res['vl_len']})")
    print(f"CDR           : {res['cdr_status']}   n_cdr_res(+/-1)={res['n_cdr_res']}")
    if res["notes"]:
        for n in res["notes"]:
            print("  NOTE:", n)
    print("-" * 78)
    print("Whole-Fv (natural-prior standardised; higher = more risk-like):")
    print(f"  R_ECHO (=R_LSE_A) = {w['R_ECHO']:+.4f}    H_NO_A = {w['H_NO_A']:.4f}   P_fail_A = {w['P_fail_A']:.4f}")
    print(f"  R_anion           = {w['R_anion']:+.4f}    R_hyd (=R_hyd_em) = {w['R_hyd']:+.4f}    R_self (=R_self_em) = {w['R_self']:+.4f}")
    print(f"  R_LSE_B = {w['R_LSE_B']:+.4f}  R_LSE_C = {w['R_LSE_C']:+.4f}  R_hyd_ww = {w['R_hyd_ww']:+.4f}  "
          f"R_prot_em = {w['R_prot_em']:+.4f}  R_prot_ww = {w['R_prot_ww']:+.4f}  R_self_ww = {w['R_self_ww']:+.4f}")
    print(f"  net_charge = {w['net_charge']:+.3f}   sigma_prot_hot = {w['sigma_prot_hot']:.3f}   n_centers = {w['n_centers']}")
    print("-" * 78)
    if c is not None:
        print(f"CDR (+/-1 flank; {res['n_cdr_res']} residues):")
        print(f"  R_ECHO (=R_LSE_A) = {c['R_ECHO']:+.4f}    H_NO_A = {c['H_NO_A']:.4f}   P_fail_A = {c['P_fail_A']:.4f}")
        print(f"  R_anion           = {c['R_anion']:+.4f}    R_hyd (=R_hyd_em) = {c['R_hyd']:+.4f}    R_self (=R_self_em) = {c['R_self']:+.4f}")
        print(f"  R_LSE_B = {c['R_LSE_B']:+.4f}  R_LSE_C = {c['R_LSE_C']:+.4f}  R_hyd_ww = {c['R_hyd_ww']:+.4f}  "
              f"R_prot_em = {c['R_prot_em']:+.4f}  R_prot_ww = {c['R_prot_ww']:+.4f}  R_self_ww = {c['R_self_ww']:+.4f}")
    else:
        print("CDR: NOT_AVAILABLE (no CDR mask; see notes)")
    print("-" * 78)
    rt = res["runtime_ms"]
    print(f"runtime_ms    : total={rt['total']:.1f}  (load={rt['load']:.1f}, exposure={rt['exposure']:.1f}, "
          f"whole_score={rt['whole_score']:.1f}, cdr_extra={rt['cdr_extra']})")
    if res.get("rss_mb") is not None:
        print(f"RSS           : {res['rss_mb']:.0f} MB")
    print("Interpretation: higher R_* = more risk-like (worse), negative = safer; compare only within the same buffer/standardisation.")
    print("Caveats       : single static frame; predicted structures carry model error; natural-prior standardisation (_nat),")
    print("                not cohort/scaffold-standardised (_jain/_scaf/_cohort). See README.md.")
    print("=" * 78)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="ECHO v6.3 single-structure Fv/VHH scorer (frozen core, SHA-256 locked).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example: python echo_score.py --pdb input.pdb --buffer PBS_74")
    ap.add_argument("--pdb", required=True, help="input PDB (or mmCIF) structure file")
    ap.add_argument("--buffer", default="PBS_74", choices=BUFFERS,
                    help="frozen environment: PBS_74 (default), HIC_AS15, ACSINS_LOW")
    ap.add_argument("--vh-chain", default="H", help="VH chain id in the PDB (default H)")
    ap.add_argument("--vl-chain", default="L", help="VL chain id in the PDB (default L)")
    ap.add_argument("--no-cdr", dest="no_cdr", action="store_true", help="skip CDR scoring")
    ap.add_argument("--cdr", dest="no_cdr", action="store_false", help="score CDR (default; explicit override of --no-cdr)")
    ap.add_argument("--core", default=None, help="explicit path to frozen echo63_core.py")
    ap.add_argument("--prior", default=None, help="explicit path to natural_prior_v63.json")
    ap.add_argument("--json", "--out", dest="json", default=None, help="write full result as JSON to this path (alias: --out)")
    ap.add_argument("--quiet", action="store_true", help="suppress the text report")
    ap.add_argument("--version", action="version", version=ABOUT)
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    pdb = Path(args.pdb)
    if not pdb.is_file():
        raise SystemExit(f"[echo_score] ERROR: PDB not found: {pdb}")
    core_path, core_sha = select_core(args.core)
    prior_path = select_prior(args.prior)
    core, modfile, modsha = load_core(core_path)
    try:
        prior = json.loads(Path(prior_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"[echo_score] ERROR: cannot read prior {prior_path}: {exc}")
    if "phase_reference" not in prior:
        raise SystemExit("[echo_score] ERROR: prior JSON lacks phase_reference")

    res = score_one(core, prior, pdb, args.buffer, vh_chain=args.vh_chain,
                    vl_chain=args.vl_chain, no_cdr=args.no_cdr)
    res["core_path"] = str(modfile)
    res["prior_path"] = str(prior_path)
    res["prior_sha256"] = sha256_file(prior_path)
    res["cli_runtime_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    if args.json:
        outp = Path(args.json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if not args.quiet:
        print_report(res)
        if args.json:
            print(f"JSON written: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
