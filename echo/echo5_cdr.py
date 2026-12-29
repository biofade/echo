"""Pure-Python conserved-motif VH/VL CDR locator (ECHO v5.0 Test 7).

No ANARCI/abnumber dependency.  Anchors (all on the ungapped VH/VL sequence):
  H1: start 25; end = conserved W[VILM]R index - 3.
  H2: start = LE index + 6 (fallback 50); end = framework Y index - 2.
  H3: after [YF][YF]C that precedes the last WG[A-Z]G; ends before W.
  L1: start = C before L2 + 4; end = conserved W[YF][QL] index - 3.
  L2: first 3 residues after LL+2 (or after [LIFV]Y; fallback 49).
  L3: after [YF][YF]C preceding last FG[A-Z]G; ends before F.
Ranges are 0-based inclusive on the domain sequence.  CDR masks for scoring
are expanded by one flanking residue on each side, as specified.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
from typing import Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
JAIN = ROOT / "data_cache" / "echo_ncs" / "jain"
CDRS = ["CDR-H1", "CDR-H2", "CDR-H3", "CDR-L1", "CDR-L2", "CDR-L3"]


def read_fasta(path=JAIN / "jain.fasta"):
    seqs = {}; name = None
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            tok = line[1:].split()
            if len(tok) > 1:
                name, chain = tok[0], tok[1]
            else:
                chain = tok[0]
        else:
            seqs.setdefault((name, chain), "")
            seqs[(name, chain)] += line.strip()
    return seqs


def locate(vh: str, vl: str) -> Dict[str, tuple]:
    out = {}
    # H3
    m = list(re.finditer(r"WG[A-Z]G", vh))
    if not m:
        m = list(re.finditer(r"W[A-Z]{2}G", vh))
    w = m[-1]
    cc = list(re.finditer(r"[YF][YF]C", vh[:w.start()]))
    if cc:
        c = cc[-1].start() + 2
    else:
        c = vh.rfind("C", 0, w.start())
    out["CDR-H3"] = (c + 1, w.start() - 1)
    # H1
    ww = re.search(r"W[VILM]R", vh[28:])
    out["CDR-H1"] = (25, 28 + ww.start() - 3) if ww else (25, 32)
    # H2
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
    # L3
    m = list(re.finditer(r"FG[A-Z]G", vl)); f = m[-1]
    cc = list(re.finditer(r"[YF][YF]C", vl[:f.start()]))
    if cc:
        cL = cc[-1].start() + 2
        out["CDR-L3"] = (cL + 1, f.start() - 1)
    else:
        cL = vl.rfind("C", 0, f.start()); out["CDR-L3"] = (cL + 1, f.start() - 1)
    # L2
    mm = re.search(r"LL", vl[35:])
    if mm:
        l2s = 35 + mm.start() + 4
    else:
        mmy = re.search(r"[LIFV]Y", vl[35:])
        l2s = 35 + mmy.end() if mmy else 49
    out["CDR-L2"] = (l2s, l2s + 2)
    # L1
    cL1 = vl.rfind("C", 0, l2s)
    wl = re.search(r"W[YF][QL]", vl[cL1:l2s + 5])
    if wl is None:
        wl = re.search(r"W[YF]", vl[cL1:l2s + 5])
    if wl is None:
        wl = re.search(r"W", vl[cL1:l2s + 5])
    if wl is None:
        out["CDR-L1"] = (cL1 + 4, l2s - 7)
    else:
        out["CDR-L1"] = (cL1 + 4, cL1 + wl.start() - 3)
    return out


def ranges_to_mask(ranges: Dict[str, tuple], mask_len: int, expand: int = 0) -> np.ndarray:
    m = np.zeros(mask_len, bool)
    for cdr, (s, e) in ranges.items():
        for q in range(max(0, int(s) - expand), min(mask_len - 1, int(e) + expand) + 1):
            m[q] = True
    return m


def cdr_chains_mask(st: Dict, ranges: Dict[str, tuple], expand: int = 1) -> np.ndarray:
    """Map sequence-index CDR ranges onto PDB residue order for chains H/L."""
    n = len(st["recs"])
    m = np.zeros(n, bool)
    chain_pos = {}
    for ch in ["H", "L"]:
        pos = 0
        for i, rec in enumerate(st["recs"]):
            if rec["chain"] == ch:
                chain_pos[(ch, pos)] = i; pos += 1
    for cdr, (s, e) in ranges.items():
        ch = "H" if cdr.endswith("-H1") or cdr.endswith("-H2") or cdr.endswith("-H3") else "L"
        for q in range(int(s) - expand, int(e) + expand + 1):
            if (ch, q) in chain_pos:
                m[chain_pos[(ch, q)]] = True
    return m


def evaluate_against_ground_truth(ab_list=None):
    ann = json.loads((JAIN / "jain_cdr_annotations.json").read_text(encoding="utf-8"))["cdr_full"]
    seqs = read_fasta()
    if ab_list is None:
        ab_list = sorted(ann)
    f1s = {}; details = {}
    for ab in ab_list:
        g = ann[ab]; pred = locate(seqs[(ab, "H")], seqs[(ab, "L")])
        tp = fp = fn = 0; bad = []
        for cdr in CDRS:
            if cdr not in g["ranges"]:
                continue
            gs, ge = int(g["ranges"][cdr][1]), int(g["ranges"][cdr][2])
            ps, pe = pred[cdr]
            if (ps, pe) != (gs, ge):
                bad.append({"cdr": cdr, "gt": [gs, ge], "pred": [ps, pe]})
            p = set(range(ps, pe + 1)); q = set(range(gs, ge + 1))
            tp += len(p & q); fp += len(p - q); fn += len(q - p)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        f1s[ab] = float(f1); details[ab] = {"f1": float(f1), "mismatches": bad, "tp": tp, "fp": fp, "fn": fn}
    return f1s, details


def annotate_all_jain():
    seqs = read_fasta()
    abs_list = sorted({k[0] for k in seqs if k[0] in [x[0] for x in seqs if x[1] == "H"]})
    out = {}
    for ab in abs_list:
        if (ab, "H") not in seqs or (ab, "L") not in seqs:
            continue
        out[ab] = locate(seqs[(ab, "H")], seqs[(ab, "L")])
    return out


if __name__ == "__main__":
    f1s, det = evaluate_against_ground_truth()
    first10 = sorted(f1s)[:10]
    print("all62 mean F1", float(np.mean(list(f1s.values()))), "min", min(f1s.values()), "n", len(f1s))
    print("first10 mean F1", float(np.mean([f1s[a] for a in first10])), first10)
    for a in first10:
        if f1s[a] < 1: print(" ", a, f1s[a], det[a]["mismatches"])
    allr = annotate_all_jain(); print("annotate all", len(allr))
    cov = 0; missing = []
    for ab in [x[0] for x in read_fasta() if x[1] == "H"]:
        if ab in allr and all(CDRS):
            cov += 1
        else: missing.append(ab)
    print("coverage", cov, "missing", missing)
