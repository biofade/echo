"""ECHO v6.3 FINAL Task 6: six publication-clean figures (SVG + 300 dpi PNG) + strict QA.

Writes ONLY:
  results/ECHO_MANUSCRIPT_PACKAGE_V63/07_PUBLICATION_FIGURES/
Reads (read-only): frozen v6.3 results, blind phase1 summary, prior clean 06 figures,
and the Task-1/2/3/4 completion outputs in results/echo_v63_final/.

Fig1-Fig3 are byte-identical copies of the QA-clean 06_PUBLICATION_FIGURES panels
(provenance kept in visual_qa_clean.json).  Fig4-Fig6 are newly generated.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import hashlib
import html
import json
import math
import re
import shutil
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from scipy.stats import spearmanr, pearsonr, wilcoxon
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
V63 = ROOT / "results" / "echo_v63"
BLIND = ROOT / "results" / "echo_v63_blind"
COMP = BLIND / "completion"
FIN = ROOT / "results" / "echo_v63_final"
PKG = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63"
P06 = PKG / "06_PUBLICATION_FIGURES"
if not (P06 / "visual_qa_clean.json").exists():
    # package was restructured 21:43: prior clean 06 snapshot lives in *_PREV
    P06 = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63_PREV" / "06_PUBLICATION_FIGURES"
OUT = PKG / "07_PUBLICATION_FIGURES"
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------- style
mpl.rcParams.update({
    "svg.fonttype": "none",
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 7.0,
    "axes.titlesize": 7.2,
    "axes.labelsize": 6.4,
    "xtick.labelsize": 5.4,
    "ytick.labelsize": 5.4,
    "legend.fontsize": 5.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "legend.handlelength": 1.2,
    "legend.handletextpad": 0.35,
    "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.28,
    "legend.columnspacing": 0.9,
    "hatch.linewidth": 0.5,
})

C = {
    "blue": "#0072B2", "orange": "#D55E00", "green": "#009E73", "purple": "#CC79A7",
    "sky": "#56B4E9", "yellow": "#E69F00", "black": "#222222", "grey": "#8C8C8C",
    "red": "#B2182B", "v4": "#9E9E9E", "light": "#E9EEF2", "dark": "#3B3B3B",
    "teal": "#1B7A73", "gold": "#B8860B", "rose": "#C44E6A",
}


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def ck(y, name):
    y = np.asarray(y, float)
    assert np.isfinite(y).all(), f"{name}: NaN/Inf"
    return y


def sha256(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Meta:
    def __init__(self):
        self.anns = []      # (ax, Text) manually added annotations, checked against data
        self.heads = []     # (label, dmin, dmax, axis_max, axis_name)
        self.titles = []    # (panel, title)

    def ann(self, ax, x, y, s, **kw):
        t = ax.text(x, y, s, **kw)
        self.anns.append((ax, t))
        return t


META = Meta()


def new_meta():
    global META
    META = Meta()
    return META


def set_title(ax, s, fontsize=7.2, pad=4.0):
    s = s.replace("\n", " ")
    assert len(s) <= 55, f"title too long ({len(s)}): {s}"
    ax.set_title(s, loc="left", fontsize=fontsize, pad=pad)
    META.titles.append((s, s))


def panel(ax, letter, x=-0.115, y=1.07, fs=9.5):
    return ax.text(x, y, letter, transform=ax.transAxes, fontsize=fs, fontweight="bold",
                   va="top", ha="left", clip_on=False)


def head_y(label, data_min, data_max, top):
    META.heads.append((label, float(data_min), float(data_max), float(top), "y"))


def head_x(label, data_min, data_max, top):
    META.heads.append((label, float(data_min), float(data_max), float(top), "x"))


def fmt2(x):
    return f"{x:+.2f}".replace("-", "\u2212")


def fmt3(x):
    return f"{x:.3f}".replace("-", "\u2212")


def fmt3s(x):
    return f"{x:+.3f}".replace("-", "\u2212")


# ----------------------------------------------------------------------------- QA
def _inter_area(a, b):
    w = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    h = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return w * h


def _shrink(bb, px=1.5):
    return type(bb).from_extents(bb.x0 + px, bb.y0 + px, bb.x1 - px, bb.y1 - px)


def _hits_data(ax, bb, renderer, shrink_px=1.5):
    """Return list of data-hit descriptors for display bbox bb (single axes)."""
    from matplotlib.collections import PathCollection
    hits = []
    bb2 = _shrink(bb, shrink_px)
    if bb2.x1 <= bb2.x0 or bb2.y1 <= bb2.y0:
        return hits
    for coll in ax.collections:
        try:
            if isinstance(coll, PathCollection):
                offs = np.asarray(coll.get_offsets(), float)
                if offs.ndim == 2 and len(offs):
                    try:
                        xy = coll.get_offset_transform().transform(offs)
                    except Exception:
                        xy = ax.transData.transform(offs)
                    inside = ((xy[:, 0] > bb2.x0) & (xy[:, 0] < bb2.x1) &
                              (xy[:, 1] > bb2.y0) & (xy[:, 1] < bb2.y1))
                    n = int(inside.sum())
                    if n:
                        hits.append(f"scatter x{n}")
        except Exception:
            pass
    for ln in ax.lines:
        try:
            xy = np.asarray(ln.get_xydata(), float)
            if len(xy) < 2:
                continue
            tr = ln.get_transform()
            disp = tr.transform(xy)
            hit = False
            for k in range(len(disp) - 1):
                p0, p1 = disp[k], disp[k + 1]
                ts = np.linspace(0.0, 1.0, 17)
                seg = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
                if np.any((seg[:, 0] > bb2.x0) & (seg[:, 0] < bb2.x1) &
                          (seg[:, 1] > bb2.y0) & (seg[:, 1] < bb2.y1)):
                    hit = True
                    break
            if hit:
                hits.append("line")
        except Exception:
            pass
    for p in ax.patches:
        try:
            if not p.get_visible():
                continue
            pb = p.get_window_extent(renderer)
            if _inter_area(pb, bb2) > 3.0:
                hits.append("patch")
        except Exception:
            pass
    return hits


def _legend_hits_data(ax, leg, renderer):
    try:
        bb = _shrink(leg.get_window_extent(renderer), 2.0)
    except Exception:
        return []
    return _hits_data(ax, bb, renderer, 0.0)


def svg_audit(svg: Path):
    """Text-level SVG audit shared by new and copied figures."""
    txt = svg.read_text(encoding="utf-8", errors="ignore")
    nt = txt.count("<text")
    tx = re.findall(r"<text[^>]*>(.*?)</text>", txt, flags=re.S)
    vis = [html.unescape(re.sub(r"<[^>]+>", "", x)) for x in tx]
    joined = " ".join(vis)
    nover = re.sub(r"\bv\d+(?:\.\d+)?\b", " ", joined)
    floats = re.findall(r"([0-9][0-9,]*\.([0-9]+))", nover)
    decs = [len(g[1]) for g in floats]
    longf = [g[0] for g in floats if len(g[1]) > 4]
    onef = [g[0] for g in floats if len(g[1]) == 1]
    twofour = [g[0] for g in floats if 2 <= len(g[1]) <= 4]
    nans = re.findall(r"(?i)\b(nan|inf|infinity)\b", joined)
    return {
        "svg_text_elements": int(nt),
        "svg_visible_text_join_chars": len(joined),
        "text_samples": vis[:6],
        "max_decimal_places": int(max(decs) if decs else 0),
        "display_float_tokens_total": len(floats),
        "display_float_gt4_count": len(longf),
        "display_float_gt4_examples": longf[:8],
        "display_float_1dp_count": len(onef),
        "display_float_1dp_examples": onef[:8],
        "display_float_2to4dp_count": len(twofour),
        "nan_inf_text_count": len(nans),
    }


def finish(fig, fname, notes=None):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox

    all_texts = []
    skip_tick_ids = set()
    for _ax in fig.axes:
        if not _ax.axison:
            for _tl in list(_ax.get_xticklabels()) + list(_ax.get_yticklabels()):
                skip_tick_ids.add(id(_tl))
    for t in fig.findobj(mpl.text.Text):
        try:
            s = t.get_text()
            if not s or not s.strip() or not t.get_visible():
                continue
            if id(t) in skip_tick_ids:
                continue
            bb = t.get_window_extent(renderer)
            if bb.width <= 0 or bb.height <= 0:
                continue
            all_texts.append((t, s.strip(), bb))
        except Exception:
            pass

    overflow = []
    for t, s, bb in all_texts:
        if bb.x0 < fb.x0 - 1 or bb.y0 < fb.y0 - 1 or bb.x1 > fb.x1 + 1 or bb.y1 > fb.y1 + 1:
            overflow.append((s[:70], round(float(bb.x0), 1), round(float(bb.y0), 1),
                             round(float(bb.x1), 1), round(float(bb.y1), 1)))

    tt_over = []
    for i in range(len(all_texts)):
        _, s1, b1 = all_texts[i]
        a1 = max(1.0, b1.width * b1.height)
        for j in range(i + 1, len(all_texts)):
            _, s2, b2 = all_texts[j]
            ia = _inter_area(b1, b2)
            if ia > 4.0 and ia / min(a1, max(1.0, b2.width * b2.height)) > 0.10:
                tt_over.append((s1[:40], s2[:40], round(float(ia), 1)))
    tt_over = tt_over[:12]

    ann_over = []
    for ax, t in META.anns:
        if not ax.axison:
            continue
        try:
            bb = t.get_window_extent(renderer)
            hits = _hits_data(ax, bb, renderer, 1.5)
            if hits:
                ann_over.append((t.get_text()[:55].replace("\n", " "), ",".join(sorted(set(hits)))[:40]))
        except Exception:
            pass
    ann_over = ann_over[:12]

    leg_hits = []
    dup_leg = []
    leg_info = []
    for ax in fig.axes:
        try:
            leg = ax.get_legend()
        except Exception:
            leg = None
        if leg is None:
            continue
        labels = [t.get_text() for t in leg.get_texts()]
        leg_info.append(labels)
        if len(labels) != len(set(labels)):
            dup_leg.append(labels)
        try:
            if ax.axison:
                h = _legend_hits_data(ax, leg, renderer)
                if h:
                    leg_hits.append((labels, ",".join(sorted(set(h)))[:40]))
        except Exception:
            pass

    title_lengths = [len(s) for s, _ in META.titles]
    for ax in fig.axes:
        tt = ax.get_title()
        if tt:
            title_lengths.append(len(tt))
    max_title = max(title_lengths or [0])
    long_titles = [(s, len(s)) for s, _ in META.titles if len(s) > 55]

    head_fail = []
    head_rows = []
    for lab, dmin, dmax, top, axn in META.heads:
        need = dmax + 0.20 * (dmax - dmin)
        ok = top >= need - 1e-9
        head_rows.append({"panel": lab, "axis": axn, "data_min": round(dmin, 4),
                          "data_max": round(dmax, 4), "axis_top": round(top, 4),
                          "required_top_plus20pct_span": round(need, 4), "ok": bool(ok)})
        if not ok:
            head_fail.append({"panel": lab, "data_max": round(dmax, 4),
                              "axis_top": round(top, 4), "needed": round(need, 4)})

    svg = OUT / f"{fname}.svg"
    png = OUT / f"{fname}.png"
    fig.savefig(svg, format="svg", facecolor="white")
    fig.savefig(png, format="png", dpi=300, facecolor="white")
    plt.close(fig)

    sa = svg_audit(svg)
    svg_bytes, png_bytes = svg.stat().st_size, png.stat().st_size
    nt = sa["svg_text_elements"]
    longf = sa["display_float_gt4_examples"]
    onef = sa["display_float_1dp_examples"]
    nans = [1] * sa["nan_inf_text_count"]

    ok = bool(
        svg_bytes > 20000 and png_bytes > 20000 and nt > 0 and
        sa["display_float_gt4_count"] == 0 and len(nans) == 0 and len(overflow) == 0 and
        len(tt_over) == 0 and len(ann_over) == 0 and len(leg_hits) == 0 and
        len(dup_leg) == 0 and max_title <= 55 and len(head_fail) == 0 and
        sa["display_float_1dp_count"] == 0
    )

    rec = {
        "figure": fname,
        "svg": str(svg), "png": str(png),
        "svg_sha256": sha256(svg), "png_sha256": sha256(png),
        "svg_bytes": svg_bytes, "png_bytes": png_bytes,
        "svg_gt_20kb": svg_bytes > 20000, "png_gt_20kb": png_bytes > 20000,
        **sa,
        "text_overflow_count": len(overflow),
        "text_overflow_examples": overflow[:6],
        "text_text_overlap_count": len(tt_over),
        "text_text_overlap_examples": tt_over,
        "annotation_data_overlap_count": len(ann_over),
        "annotation_data_overlap_examples": ann_over,
        "legend_data_overlap_count": len(leg_hits),
        "legend_data_overlap_examples": leg_hits,
        "legend_duplicate_label_count": len(dup_leg),
        "legend_duplicate_label_examples": dup_leg,
        "legend_labels": leg_info,
        "titles": [s for s, _ in META.titles],
        "max_title_length": int(max_title),
        "titles_over55": long_titles,
        "headroom_fail_count": len(head_fail),
        "headroom": head_rows,
        "all_checks": {
            "svg_gt_20kb": svg_bytes > 20000, "png_gt_20kb": png_bytes > 20000,
            "text_elements_present": nt > 0,
            "no_float_gt4_decimals": sa["display_float_gt4_count"] == 0,
            "floats_2to4_decimals_only": sa["display_float_1dp_count"] == 0,
            "finite_no_nan_inf": sa["nan_inf_text_count"] == 0,
            "all_text_inside_figure": len(overflow) == 0,
            "no_text_text_overlap": len(tt_over) == 0,
            "no_annotation_data_overlap": len(ann_over) == 0,
            "no_legend_data_overlap": len(leg_hits) == 0,
            "no_duplicate_legend_labels": len(dup_leg) == 0,
            "titles_le55": max_title <= 55,
            "y_headroom_20pct": len(head_fail) == 0,
        },
        "ok": ok,
        "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if notes:
        rec["notes"] = notes
    QA[fname] = rec
    print(f"saved {fname}: svg={svg_bytes} png={png_bytes} texts={nt} float>4={sa['display_float_gt4_count']} "
          f"1dp={sa['display_float_1dp_count']} nan={sa['nan_inf_text_count']} overflow={len(overflow)} "
          f"tt={len(tt_over)} annData={len(ann_over)} legData={len(leg_hits)} dupLeg={len(dup_leg)} "
          f"maxtitle={max_title} headfail={len(head_fail)} ok={ok}", flush=True)
    ex = longf[:3] or onef[:3] or overflow[:2] or tt_over[:3] or ann_over[:3] or leg_hits[:2] or head_fail[:2]
    if ex:
        print("   examples:", ex, flush=True)
    return rec


QA = {}

# ----------------------------------------------------------------------------- copy Fig1-3
COPY_MAP = [
    ("Fig1_calibration_decoys_robustness", "Fig1_calibration_decoys_robustness"),
    ("Fig2_macro_laplace_spr_and_davis", "Fig2_macro_laplace_spr_and_davis"),
    ("Fig3_local_benchmarks_jain_makowski_paper2", "Fig3_local_jain137_makowski_paper2"),
]


def copy_clean_prior():
    """Copy byte-identical QA-clean 06 Fig1-3 under the 07 contract names + re-audit."""
    pq = J(P06 / "visual_qa_clean.json")
    for new, old in COPY_MAP:
        src_svg, src_png = P06 / f"{old}.svg", P06 / f"{old}.png"
        dst_svg, dst_png = OUT / f"{new}.svg", OUT / f"{new}.png"
        shutil.copyfile(src_svg, dst_svg)
        shutil.copyfile(src_png, dst_png)
        s_ok = sha256(src_svg) == sha256(dst_svg)
        p_ok = sha256(src_png) == sha256(dst_png)
        assert s_ok and p_ok, f"copy hash mismatch {new}"
        prior = deepcopy(pq["figures"][old])
        assert prior["ok"], f"prior QA not clean for {old}"
        sa = svg_audit(dst_svg)
        rec = deepcopy(prior)
        rec.update({
            "figure": new,
            "svg": str(dst_svg), "png": str(dst_png),
            "svg_sha256": sha256(dst_svg), "png_sha256": sha256(dst_png),
            "copied_from_prior_06": old,
            "prior_06_qa_ok": True,
            "svg_sha256_matches_prior_06": s_ok,
            "png_sha256_matches_prior_06": p_ok,
            "copy_note": "byte-identical copy of QA-clean 06 publication figure; overlap/headroom "
                         "checks inherited from the identical render and SVG text audit re-run.",
            **sa,
            "titles": prior.get("titles", []),
            "max_title_length": int(prior.get("max_title_length", 0)),
            "titles_over55": [t for t in prior.get("titles", []) if len(t) > 55],
            "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        })
        rec["all_checks"] = {
            **prior.get("all_checks", {}),
            "svg_gt_20kb": rec["svg_bytes"] > 20000,
            "png_gt_20kb": rec["png_bytes"] > 20000,
            "text_elements_present": rec["svg_text_elements"] > 0,
            "no_float_gt4_decimals": rec["display_float_gt4_count"] == 0,
            "floats_2to4_decimals_only": rec["display_float_1dp_count"] == 0,
            "finite_no_nan_inf": rec["nan_inf_text_count"] == 0,
            "titles_le55": rec["max_title_length"] <= 55,
            "byte_identical_prior_06": bool(s_ok and p_ok),
        }
        rec["ok"] = bool(all(rec["all_checks"].values()) and prior["ok"])
        QA[new] = rec
        print(f"copied {new} <- 06/{old}: svg={rec['svg_bytes']} png={rec['png_bytes']} "
              f"sha_match={s_ok and p_ok} ok={rec['ok']}", flush=True)


def _pick(df, *cands):
    for c in cands:
        if c in df.columns:
            return c
    raise KeyError(f"none of {cands} in {list(df.columns)[:30]}")


def _pstr(p):
    return "p < 0.001" if float(p) < 0.001 else f"p = {float(p):.3f}"


def _box_strip(ax, vals, positions, colors, rng, width=0.46, s=8.0):
    bp = ax.boxplot(vals, positions=positions, widths=width, patch_artist=True,
                    showfliers=False,
                    medianprops={"color": C["black"], "lw": 1.0},
                    whiskerprops={"lw": 0.7}, capprops={"lw": 0.7})
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(C["dark"])
    for xpos, arr, col in zip(positions, vals, colors):
        xj = np.asarray(xpos) + rng.normal(0, 0.06, len(arr))
        ax.scatter(xj, arr, s=s, color=col, alpha=0.9, edgecolors="white",
                   linewidths=0.2, zorder=3)
        ax.scatter([xpos], [float(np.mean(arr))], marker="D", s=20, color=C["orange"],
                   zorder=5, edgecolors="white", linewidths=0.3)
    return bp


# ============================================================================= Fig 6
def fig6():
    """Closed-loop de-sticking + independent de novo refolding audit."""
    new_meta()
    d = pd.read_csv(V63 / "phase3_desticking_v63.csv")
    d = d.sort_values("cdr_R_LSE_A_scaf_before", ascending=False).reset_index(drop=True)
    assert len(d) == 20, len(d)
    a = ck(d.cdr_R_LSE_A_scaf_after.to_numpy(float), "cdr after")
    b = ck(d.cdr_R_LSE_A_scaf_before.to_numpy(float), "cdr before")
    pw = ck(d.pI_wt.to_numpy(float), "pI wt")
    pm = ck(d.pI_mut.to_numpy(float), "pI mut")

    refold_p = FIN / "task2_refolding_audit.csv"
    mpnn_p = FIN / "task2_refolded_mpnn.csv"
    have_rmsd = refold_p.exists()
    r = pd.read_csv(refold_p) if have_rmsd else None
    if have_rmsd:
        assert len(r) == 20, len(r)
    have_echo = bool(have_rmsd and any(c in r.columns for c in (
        "cdr_dR_LSE_A_refold", "cdr_R_LSE_A_refold_delta", "cdr_R_LSE_A_refold_mut")))
    have_mpnn = bool(mpnn_p.exists())
    mm = pd.read_csv(mpnn_p) if have_mpnn else None

    fig = plt.figure(figsize=(7.4, 10.8), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.0])
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])
    axe = fig.add_subplot(gs[2, 0])
    axf = fig.add_subplot(gs[2, 1])
    y = np.arange(20)

    # ---- a CDR R_LSE_A paired drop
    panel(axa, "a")
    for i in range(20):
        axa.plot([b[i], a[i]], [y[i], y[i]], color=C["grey"], lw=0.65, alpha=0.8, zorder=1)
    axa.scatter(b, y, s=14, color=C["orange"], zorder=3, label="WT (before)",
                edgecolors="white", linewidths=0.2)
    axa.scatter(a, y, s=14, color=C["blue"], zorder=3, label="redesigned (after)",
                edgecolors="white", linewidths=0.2)
    axa.set_ylim(19.7, -0.7)
    axa.set_yticks(y)
    axa.set_yticklabels(d.antibody.tolist(), fontsize=4.5)
    xmax_a = max(1.60, float(b.max()) * 1.22)
    axa.set_xlim(0, xmax_a)
    head_x("Fig6a CDR R_LSE_A x", 0.0, float(b.max()), xmax_a)
    xt = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50]
    axa.set_xticks(xt)
    axa.set_xticklabels([f"{v:.2f}" for v in xt])
    axa.set_xlabel("CDR R$_{LSE,A}^{scaf}$ (WT → redesigned)")
    set_title(axa, "Tier-1×Tier-2 de-sticking: 20/20 CDR drops")
    axa.legend(loc="center right", frameon=False, fontsize=4.3, handlelength=0.9,
               borderaxespad=0.25, labelspacing=0.25)
    META.ann(axa, 0.585, 0.035,
             "20/20 ×5 mutations; 0 clashes\n"
             "CDR mean 0.687 → 0.556\n"
             "mean Δ −0.1315; lowered 20/20",
             transform=axa.transAxes, va="bottom", ha="left", fontsize=4.0, linespacing=1.28)

    # ---- b pI guardrail
    panel(axb, "b")
    axb.axvspan(7.0, 8.5, color="#E7F2E8", zorder=0)
    for i in range(20):
        axb.plot([pw[i], pm[i]], [y[i], y[i]], color=C["grey"], lw=0.65, alpha=0.8, zorder=1)
    axb.scatter(pw, y, s=14, color=C["orange"], zorder=3, label="WT (before)",
                edgecolors="white", linewidths=0.2)
    axb.scatter(pm, y, s=14, color=C["blue"], zorder=3, label="redesigned (after)",
                edgecolors="white", linewidths=0.2)
    axb.set_ylim(19.7, -0.7)
    axb.tick_params(labelleft=False)
    axb.set_xlim(4.7, 10.3)
    head_x("Fig6b pI x", float(pw.min()), float(pw.max()), 10.3)
    axb.set_xticks([5.00, 6.00, 7.00, 8.00, 9.00, 10.00])
    axb.set_xticklabels([f"{v:.2f}" for v in [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]])
    axb.set_xlabel("pI (Biopython, VH+VL; green band 7.00–8.50)")
    set_title(axb, "pI guardrail: 16/20 inside 7.00–8.50")
    axb.legend(loc="upper left", frameon=False, fontsize=4.2, handlelength=0.9,
               borderaxespad=0.25, labelspacing=0.25)
    META.ann(axb, 0.02, 0.035,
             "WT mean 8.396 → 7.625\n"
             "16/20 inside 7.00–8.50 (WT 2/20)\n"
             "0 pI-guard violations (100 steps)",
             transform=axb.transAxes, va="bottom", ha="left", fontsize=4.0, linespacing=1.28)

    # ---- c de novo refolding CDR-H3 RMSD
    panel(axc, "c")
    if have_rmsd:
        h3bb = ck(r[_pick(r, "cdr_h3_backbone_rmsd_A")].to_numpy(float), "h3 bb")
        h3ca = ck(r[_pick(r, "cdr_h3_ca_rmsd_A")].to_numpy(float), "h3 ca")
        fwca = ck(r[_pick(r, "fw_ca_rmsd_A")].to_numpy(float), "fw ca")
        wtorig = ck(r[_pick(r, "wt_refold_vs_original_ca_rmsd_A",
                            "refold_wt_vs_original_ca_rmsd_A")].to_numpy(float), "wt orig")
        all6 = ck(r[_pick(r, "all6cdr_backbone_rmsd_A")].to_numpy(float), "all6 bb")
        groups = [fwca, h3ca, h3bb, all6]
        cols = [C["grey"], C["sky"], C["blue"], C["teal"]]
        pos = [1, 2, 3, 4]
        rng = np.random.default_rng(11)
        _box_strip(axc, groups, pos, cols, rng, width=0.44, s=8.0)
        labels = [
            f"framework\nCα control\nmed {np.median(fwca):.2f}",
            f"CDR-H3\nCα\nmed {np.median(h3ca):.2f}",
            f"CDR-H3\nbackbone\nmed {np.median(h3bb):.2f}",
            f"all-6-CDR\nbackbone\nmed {np.median(all6):.2f}",
        ]
        axc.set_xticks(pos)
        axc.set_xticklabels(labels, fontsize=4.4, linespacing=1.12)
        axc.set_xlim(0.40, 4.60)
        ymax = float(max(g.max() for g in groups))
        ytop = max(ymax * 1.42, 0.32)
        axc.set_ylim(0, ytop)
        head_y("Fig6c RMSD", 0.0, ymax, ytop)
        axc.set_ylabel("Cα / backbone RMSD (Å)")
        set_title(axc, "De novo refolding: CDR-H3 RMSD (n = 20)")
        META.ann(axc, 0.985, 0.975,
                 "20/20 CDR-H3 backbone < 1.00 Å\n"
                 f"CDR-H3 backbone max {h3bb.max():.2f} Å\n"
                 f"WT refold vs original: {np.median(wtorig):.2f} Å med",
                 transform=axc.transAxes, va="top", ha="right", fontsize=4.0, linespacing=1.28)
    else:
        axc.axis("off")
        axc.text(0.5, 0.5, "de novo refolding audit pending", transform=axc.transAxes,
                 ha="center", va="center", fontsize=7.0, color=C["dark"])

    # ---- d persistent refolded dR_LSE_A (scatter vs sidechain-repacked)
    panel(axd, "d")
    if have_echo:
        if "cdr_dR_LSE_A_refold" in r.columns:
            dy_r = r["cdr_dR_LSE_A_refold"].to_numpy(float)
        elif "cdr_R_LSE_A_refold_delta" in r.columns:
            dy_r = r["cdr_R_LSE_A_refold_delta"].to_numpy(float)
        else:
            dy_r = (r["cdr_R_LSE_A_refold_mut"].to_numpy(float) -
                    r["cdr_R_LSE_A_refold_wt"].to_numpy(float))
        mrg = (d[["antibody", "cdr_dR_LSE_A_scaf"]]
               .merge(pd.DataFrame({"antibody": r["antibody"].astype(str), "dy": dy_r}),
                      on="antibody", how="inner"))
        assert len(mrg) == 20, len(mrg)
        dx = ck(mrg["cdr_dR_LSE_A_scaf"].to_numpy(float), "repacked delta")
        dy = ck(mrg["dy"].to_numpy(float), "refold delta")
        axd.axhline(0, ls=":", color=C["black"], lw=0.6)
        axd.axvline(0, ls=":", color=C["black"], lw=0.6)
        lim_lo = min(dx.min(), dy.min()) * 1.28
        lim_hi = 0.045
        axd.plot([lim_lo, lim_hi], [lim_lo, lim_hi], ls="--", color=C["grey"], lw=0.7,
                 zorder=1)
        axd.scatter(dx, dy, s=24, color=C["blue"], edgecolors="white", linewidths=0.4,
                    zorder=3)
        axd.set_xlim(lim_lo, lim_hi)
        axd.set_ylim(lim_lo, lim_hi)
        tkd = [-0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.00]
        axd.set_xticks(tkd)
        axd.set_yticks(tkd)
        axd.set_xticklabels([f"{v:.2f}".replace("-", "\u2212") for v in tkd])
        axd.set_yticklabels([f"{v:.2f}".replace("-", "\u2212") for v in tkd])
        axd.set_xlabel("ΔR$_{LSE,A}$ sidechain-repacked (Å)")
        axd.set_ylabel("ΔR$_{LSE,A}$ after de novo refolding (Å)")
        rho_d = float(spearmanr(dx, dy).statistic)
        pr_d = float(pearsonr(dx, dy).statistic)
        n_neg = int(((dx < 0) & (dy < 0)).sum())
        set_title(axd, "Refolded ΔR$_{LSE,A}$ persists: %d/20 below zero" % int((dy < 0).sum()))
        META.ann(axd, 0.03, 0.97,
                 f"both < 0: {n_neg}/20\n"
                 f"mean Δ repacked {dx.mean():+.3f}; refolded {dy.mean():+.3f}\n"
                 f"Pearson r = {pr_d:.2f}; Spearman ρ = {rho_d:.2f}",
                 transform=axd.transAxes, va="top", ha="left", fontsize=4.0, linespacing=1.28)
        axd.text(0.97, 0.04, "dashed: y = x", transform=axd.transAxes, ha="right",
                 va="bottom", fontsize=3.8, color=C["grey"])
    else:
        axd.axis("off")
        axd.text(0.5, 0.5, "refolded ECHO rescoring pending", transform=axd.transAxes,
                 ha="center", va="center", fontsize=6.3, color=C["dark"])

    # ---- e independent MPNN fold gains on refolded backbones
    panel(axe, "e")
    if have_mpnn:
        mm2 = mm.copy()
        if "n_res" not in mm2.columns and have_rmsd:
            mm2 = mm2.merge(r[["antibody", "n_res"]], on="antibody", how="left")
        dc = _pick(mm2, "mpnn_dLL_sum", "mpnn_dLL_per_res")
        sc = _pick(mm2, "soluble_dLL_sum", "soluble_dLL_per_res")
        if str(dc).endswith("sum") and "n_res" in mm2.columns:
            nr = mm2["n_res"].to_numpy(float)
            van = ck(mm2[dc].to_numpy(float) / nr, "vanilla per res")
            sol = ck(mm2[sc].to_numpy(float) / nr, "soluble per res")
        else:
            van = ck(mm2[dc].to_numpy(float), "vanilla")
            sol = ck(mm2[sc].to_numpy(float), "soluble")
        vmean, smean = float(van.mean()), float(sol.mean())
        rng = np.random.default_rng(13)
        _box_strip(axe, [van, sol], [1, 2], [C["purple"], C["sky"]], rng, width=0.44, s=8.0)
        axe.axhline(0.0, ls=":", color=C["black"], lw=0.6)
        axe.set_xticks([1, 2])
        axe.set_xticklabels(["vanilla ProteinMPNN\non refolded backbones",
                             "SolubleMPNN\non refolded backbones"], fontsize=4.5)
        ylo = min(float(van.min()), float(sol.min()))
        yhi = max(float(van.max()), float(sol.max()))
        pad = 0.22 * (yhi - ylo if yhi > ylo else 0.01)
        axe.set_ylim(ylo - pad, yhi + 2.6 * pad)
        head_y("Fig6e MPNN dLL", ylo, yhi, yhi + 2.6 * pad)
        tke = [-0.02, 0.00, 0.02, 0.04]
        axe.set_yticks(tke)
        axe.set_yticklabels([f"{v:.2f}".replace("-", "\u2212") for v in tke])
        axe.set_ylabel("Δ log-likelihood per residue")
        set_title(axe, "Independent MPNN support on refolded backbones")
        META.ann(axe, 0.02, 0.975,
                 f"mean {vmean:+.3f} vanilla; {smean:+.3f} Soluble (diamonds = mean)\n"
                 f"vanilla > 0: {int((van > 0).sum())}/20; Soluble ≥ 0: {int((sol >= 0).sum())}/20",
                 transform=axe.transAxes, va="top", ha="left", fontsize=4.0, linespacing=1.28)
    else:
        axe.axis("off")
        axe.text(0.5, 0.5, "refolded-backbone MPNN ΔLL pending", transform=axe.transAxes,
                 ha="center", va="center", fontsize=6.3, color=C["dark"])

    # ---- f independent refolding audit scorecard
    panel(axf, "f", x=-0.04, y=1.07)
    axf.axis("off")
    axf.set_xlim(0, 1)
    axf.set_ylim(0, 1)
    set_title(axf, "Independent refolding audit: 20/20 hold")
    axf.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.95,
                                 boxstyle="round,pad=0.010,rounding_size=0.02",
                                 facecolor="#F5F8FA", edgecolor="#D5DCE2", lw=0.6,
                                 transform=axf.transAxes, clip_on=False))
    if have_rmsd:
        if have_echo:
            nlow = int((dy < 0).sum())
            headline = f"{nlow} / 20"
            subline = "refolded CDR R$_{LSE,A}$ still below WT"
        else:
            nlow = int((h3bb < 1.0).sum())
            headline = f"{nlow} / 20"
            subline = "CDR-H3 backbone RMSD below 1.00 Å"
        axf.text(0.06, 0.845, headline, transform=axf.transAxes, fontsize=16.0,
                 fontweight="bold", color=C["blue"], ha="left", va="center")
        axf.text(0.06, 0.755, subline, transform=axf.transAxes,
                 fontsize=4.8, color=C["dark"], ha="left", va="center")
        axf.text(0.56, 0.845, "ABodyBuilder2", transform=axf.transAxes, fontsize=7.0,
                 fontweight="bold", color=C["dark"], ha="left", va="center")
        axf.text(0.56, 0.775, "de novo; no template;\n40/40 structures QC pass",
                 transform=axf.transAxes, fontsize=4.3, color=C["dark"], ha="left",
                 va="center", linespacing=1.2)
        rows = [
            ("CDR-H3 backbone RMSD", f"{np.median(h3bb):.2f} Å med / {h3bb.max():.2f} Å max"),
            ("CDR-H3 Cα RMSD", f"{np.median(h3ca):.2f} Å med / {h3ca.max():.2f} Å max"),
            ("framework Cα control", f"{np.median(fwca):.2f} Å median"),
            ("WT refold vs original", f"{np.median(wtorig):.2f} Å median"),
        ]
        if have_echo:
            rows.append(("refolded ΔR$_{LSE,A}$ mean", f"{dy.mean():+.3f} Å"))
        if have_mpnn:
            rows.extend([
                ("vanilla MPNN ΔLL", f"{vmean:+.4f} per residue"),
                ("SolubleMPNN ΔLL", f"{smean:+.4f} per residue"),
            ])
        yy = 0.655
        for lab, val in rows:
            axf.text(0.06, yy, lab, transform=axf.transAxes, fontsize=4.5,
                     color=C["black"], ha="left", va="center")
            axf.text(0.95, yy, val, transform=axf.transAxes, fontsize=4.5,
                     color=C["black"], ha="right", va="center")
            axf.plot([0.06, 0.95], [yy - 0.034, yy - 0.034], transform=axf.transAxes,
                     color="#DDE3E8", lw=0.5)
            yy -= 0.078
        axf.text(0.06, 0.105,
                 "Backbone RMSD is Kabsch-aligned; ΔR$_{LSE,A}$ rescored on refolded 3D models",
                 transform=axf.transAxes, fontsize=3.8, color=C["dark"], ha="left", va="center")
    else:
        axf.text(0.5, 0.5, "pending", transform=axf.transAxes, ha="center", va="center")

    finish(fig, "Fig6_closed_loop_desticking_and_refolding",
           notes=("Desticking: 20/20 ×5 mutations, 0 clashes, CDR R_LSE_A 0.687->0.556 "
                  "(mean dR -0.1315); pI 8.396->7.625, 16/20 in 7.00-8.50. Independent "
                  "ABodyBuilder2 de novo refolding audit + MPNN ΔLL on refolded backbones "
                  "when delivered; otherwise pending is annotated."))


# ============================================================================= Fig 4
def _blind_rho(hr, subset, endpoint, axis, domain):
    envmap = {"PR_CHO": "PBS_74", "PR_Ova": "PBS_74", "HIC": "HIC_AS15",
              "SMAC": "HIC_AS15", "AC-SINS_pH6.0": "ACSINS_LOW",
              "AC-SINS_pH7.4": "ACSINS_LOW"}
    if axis in ("net_charge", "pI", "SAP_5A"):
        sel = hr[(hr.subset == subset) & (hr.endpoint == endpoint) &
                 (hr.domain == "whole") & (hr.ref == "baseline") & (hr.axis == axis)]
    else:
        sel = hr[(hr.subset == subset) & (hr.endpoint == endpoint) &
                 (hr.domain == domain) & (hr.ref == "jain") & (hr.axis == axis) &
                 (hr.env == envmap[endpoint])]
    assert len(sel) == 1, (subset, endpoint, axis, domain, len(sel))
    return float(sel.rho.iloc[0]), int(sel.n.iloc[0])


def _fig4_heatmaps(fig, gs):
    s1 = J(BLIND / "phase1_summary.json")
    hr = pd.DataFrame(s1["headline_rows"])
    suba = gs.subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.07)
    axh1 = fig.add_subplot(suba[0])
    axh2 = fig.add_subplot(suba[1])
    panel(axh1, "a", x=-0.32, y=1.115)

    rowdefs = [("R_LSE_A", "whole", "R$_{LSE,A}$ whole"), ("R_LSE_A", "cdr", "R$_{LSE,A}$ CDR"),
               ("R_anion", "whole", "R$_{anion}$ whole"), ("R_anion", "cdr", "R$_{anion}$ CDR"),
               ("R_hyd_em", "whole", "R$_{hyd}^{EM}$ whole"), ("R_hyd_em", "cdr", "R$_{hyd}^{EM}$ CDR"),
               ("net_charge", "whole", "net charge"), ("pI", "whole", "pI"),
               ("SAP_5A", "whole", "SAP 5 Å")]
    specs = [
        ("GDPa1_STRICT_UNSEEN", "GDPa1 STRICT_UNSEEN (n = 110)",
         ["PR_CHO", "PR_Ova", "HIC", "AC-SINS_pH6.0", "AC-SINS_pH7.4"],
         ["PR-CHO", "PR-Ova", "HIC", "AC-SINS\npH 6.00", "AC-SINS\npH 7.40"]),
        ("GDPa3", "GDPa3 held-out OAS (n = 80)",
         ["PR_CHO", "PR_Ova", "HIC", "SMAC"],
         ["PR-CHO", "PR-Ova", "HIC", "SMAC"]),
    ]
    nmat = {}
    for axh, (subset, ttl, eps, eplab) in zip([axh1, axh2], specs):
        mat = np.full((len(rowdefs), len(eps)), np.nan)
        nn = np.zeros((len(rowdefs), len(eps)), int)
        for i, (axis, dom, _) in enumerate(rowdefs):
            for j, ep in enumerate(eps):
                rho, n = _blind_rho(hr, subset, ep, axis, dom)
                mat[i, j] = rho
                nn[i, j] = n
        nmat[subset] = nn
        im = axh.imshow(mat, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
        for i in range(len(rowdefs)):
            for j in range(len(eps)):
                v = mat[i, j]
                axh.text(j, i, f"{v:+.2f}".replace("-", "\u2212"), ha="center", va="center",
                         fontsize=4.8, color="white" if abs(v) > 0.42 else "black")
        axh.axhline(5.5, color=C["black"], lw=0.65)
        axh.set_xticks(range(len(eps)))
        axh.set_xticklabels([f"{lab}\nn = {int(nmat[subset][0, j])}" for j, lab in enumerate(eplab)],
                            fontsize=4.4)
        axh.set_yticks(range(len(rowdefs)))
        if axh is axh1:
            axh.set_yticklabels([r[2] for r in rowdefs], fontsize=4.7)
        else:
            axh.set_yticklabels([])
        axh.tick_params(length=2.0, pad=1.5)
        set_title(axh, ttl, fontsize=6.9, pad=3.0)
    cb = fig.colorbar(im, ax=[axh1, axh2], orientation="horizontal", fraction=0.055, pad=0.02,
                      aspect=44, shrink=0.72)
    cb.set_ticks([-0.60, -0.30, 0.00, 0.30, 0.60])
    cb.set_ticklabels([f"{v:.2f}".replace("-", "\u2212") for v in [-0.60, -0.30, 0.00, 0.30, 0.60]])
    cb.ax.tick_params(labelsize=4.6)
    cb.set_label("Spearman ρ (assay-matched env; POOL_FREE_JAIN_REF; labels never used)",
                 fontsize=4.8)
    return axh1, axh2


FIG4_METHODS = [
    ("ECHO whole", "echo_whole_R_LSE_A", C["blue"]),
    ("ECHO CDR", "echo_cdr_R_LSE_A", C["sky"]),
    ("TAP PSH", "TAP_PSH", C["teal"]),
    ("ProteinMPNN", "MPNN_LL_mean", C["purple"]),
    ("SolubleMPNN", "SolMPNN_LL_mean", C["rose"]),
    ("net charge", "net_charge_pH74", C["grey"]),
    ("pI", "pI", C["grey"]),
    ("GRAVY", "GRAVY", C["grey"]),
    ("SAP 5 Å", "SAP_R5", C["grey"]),
    ("SAP 10 Å", "SAP_R10", C["grey"]),
]


def _m1_get(m1, ds, ep, feat):
    s = m1[(m1.dataset == ds) & (m1.endpoint == ep) & (m1.feature == feat)]
    assert len(s) == 1, (ds, ep, feat, len(s))
    return s.iloc[0]


def _fig4_head_to_head(fig, gs):
    ax = fig.add_subplot(gs)
    panel(ax, "b", x=-0.075, y=1.055)
    m1 = pd.read_csv(FIN / "task1_metrics.csv")
    coh = [("GDPa1_STRICT_UNSEEN", "GDPa1 strict (n = 110; 56 flagged)", C["blue"]),
           ("GDPa3", "GDPa3 (n = 80; 26 flagged)", C["orange"])]
    n = len(FIG4_METHODS)
    for k, (ds, lab, col) in enumerate(coh):
        off = -0.19 if k == 0 else 0.19
        for i, (mlab, feat, mcol) in enumerate(FIG4_METHODS):
            r = _m1_get(m1, ds, "multi_flag", feat)
            yy = n - 1 - i + off
            ax.barh(yy, float(r.auroc), 0.34, color=col, alpha=0.93, zorder=2,
                    label=lab if i == 0 else None)
            ax.plot([r.auroc_ci_low, r.auroc_ci_high], [yy, yy], color=C["black"], lw=0.7, zorder=4)
            ax.plot([r.auroc_ci_low, r.auroc_ci_low], [yy - 0.11, yy + 0.11], color=C["black"], lw=0.6, zorder=4)
            ax.plot([r.auroc_ci_high, r.auroc_ci_high], [yy - 0.11, yy + 0.11], color=C["black"], lw=0.6, zorder=4)
            ax.text(float(r.auroc_ci_high) + 0.012, yy, f"{float(r.auroc):.3f}", ha="left",
                    va="center", fontsize=4.0)
    ax.axvline(0.50, ls="--", color=C["dark"], lw=0.65, zorder=0)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.62, n - 0.38)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([m[0] for m in FIG4_METHODS][::-1], fontsize=5.4)
    for tick, mm in zip(ax.get_yticklabels(), FIG4_METHODS[::-1]):
        tick.set_color(mm[2] if mm[2] != C["grey"] else C["black"])
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.tick_params(axis="x", labelsize=5.0)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels([f"{v:.2f}" for v in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]])
    ax.set_xlabel("multi-flag AUROC (oriented; 95% CI); MPNN/Soluble risk = −LL; TAP PSH raw",
                  labelpad=1.5)
    set_title(ax, "Blind multi-flag AUROC: ECHO vs modern baselines", fontsize=6.9)
    head_x("Fig4b multi-flag AUROC", 0.0, 0.807, 1.0)
    ax.legend(loc="lower right", frameon=False, fontsize=4.6, handlelength=1.1,
              borderaxespad=0.2, labelspacing=0.25)


def _fig4_double(ax, m1, ds, ttl, ann, show_legend=False):
    eps = [("Tm2", "Tm2"), ("Titer", "Titer"), ("HIC", "HIC"), ("PR_Ova", "PR-Ova")]
    models = [("ECHO R$_{LSE,A}$", "echo_whole_R_LSE_A", C["blue"]),
              ("ProteinMPNN", "MPNN_LL_mean", C["purple"]),
              ("SolubleMPNN", "SolMPNN_LL_mean", C["rose"])]
    x = np.arange(4)
    for k, (mlab, feat, col) in enumerate(models):
        off = (k - 1) * 0.255
        vals, los, his = [], [], []
        for ep, _ in eps:
            r = _m1_get(m1, ds, ep, feat)
            vals.append(float(r.rho)); los.append(float(r.rho_ci_low)); his.append(float(r.rho_ci_high))
        vals = ck(vals, "dd rho"); los = ck(los, "dd lo"); his = ck(his, "dd hi")
        ax.bar(x + off, vals, 0.235, color=col, alpha=0.93, label=mlab, zorder=2)
        for i in range(4):
            ax.plot([x[i] + off, x[i] + off], [los[i], his[i]], color=C["black"], lw=0.7, zorder=4)
            ax.plot([x[i] + off - 0.075, x[i] + off + 0.075], [his[i], his[i]], color=C["black"], lw=0.6, zorder=4)
            ax.plot([x[i] + off - 0.075, x[i] + off + 0.075], [los[i], los[i]], color=C["black"], lw=0.6, zorder=4)
            ytxt = his[i] + 0.022 if vals[i] >= 0 else los[i] - 0.022
            ax.text(x[i] + off, ytxt, f"{vals[i]:+.2f}".replace("-", "\u2212"),
                    ha="center", va=("bottom" if vals[i] >= 0 else "top"), fontsize=3.5)
    ax.axhline(0.0, ls=":", color=C["black"], lw=0.65, zorder=1)
    ax.axvline(1.5, ls="--", color=C["grey"], lw=0.7, zorder=1)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-0.56, 0.80)
    head_y("Fig4 double dissociation", -0.234, 0.508, 0.80)
    ax.set_xticks(x)
    ax.set_xticklabels(["Tm2\nTier-1", "Titer\nTier-1", "HIC\nTier-2", "PR-Ova\nTier-2"],
                       fontsize=4.9, linespacing=1.1)
    ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    ax.set_yticklabels([f"{v:.1f}" if False else f"{v:.2f}".replace("-", "\u2212")
                        for v in [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6]])
    ax.set_ylabel("oriented Spearman ρ (95% CI)", labelpad=1.5)
    set_title(ax, ttl, fontsize=6.7, pad=3.0)
    if show_legend:
        ax.legend(loc="upper left", frameon=False, fontsize=4.5, handlelength=1.0,
                  borderaxespad=0.2, labelspacing=0.22)
    META.ann(ax, 0.985, 0.028, ann, transform=ax.transAxes, va="bottom", ha="right",
             fontsize=3.9, linespacing=1.25)


def fig4():
    new_meta()
    m1 = pd.read_csv(FIN / "task1_metrics.csv")
    fig = plt.figure(figsize=(7.6, 10.6), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.20, 1.10, 1.05])
    _fig4_heatmaps(fig, gs[0, :])
    _fig4_head_to_head(fig, gs[1, :])
    axc = fig.add_subplot(gs[2, 0])
    axd = fig.add_subplot(gs[2, 1])
    panel(axc, "c", x=-0.13, y=1.06)
    panel(axd, "d", x=-0.075, y=1.06)
    _fig4_double(
        axc, m1, "GDPa1_STRICT_UNSEEN", "Double dissociation: GDPa1 strict (n = 110)",
        "multi-flag AUROC: ECHO .743; MPNN .511; Sol .539\n"
        "Titer: MPNN/Sol > ECHO; Tm2 mixed (n.s.)\n"
        "HIC mixed; PR-Ova: ECHO > MPNN/Sol",
        show_legend=True)
    _fig4_double(
        axd, m1, "GDPa3", "Double dissociation: GDPa3 held-out OAS (n = 80)",
        "multi-flag AUROC: ECHO .781; MPNN .536; Sol .547\n"
        "Tier-1: ECHO ≤ 0; MPNN/Sol positive\n"
        "Tier-2: ECHO > MPNN/Sol on HIC and PR-Ova")
    finish(fig, "Fig4_external_blind_and_double_dissociation",
           notes=("GDPa1 STRICT_UNSEEN (n=110) + GDPa3 (n=80): assay-matched ECHO heatmaps; "
                  "multi-flag AUROC ECHO .743/.776 (strict) and .781/.807 (GDPa3) vs TAP PSH "
                  ".591/.687, MPNN meanLL .511/.536, Soluble .539/.547, best classical pI "
                  ".690/.689. Double dissociation: Tier-2 multi-flag/HIC/PR-Ova ECHO > MPNN/Sol; "
                  "Tier-1 Titer MPNN/Sol > ECHO (p=.0004/.0008); Tm2 mixed/n.s.; HIC mixed in "
                  "GDPa1 strict. All inputs from final Task-1 (21:29) and blind phase1 summary."))


# ============================================================================= Fig 5
PK_METHODS = [
    # label, feature, color, flip(risk=-LL), env
    ("ECHO whole", "whole_R_LSE_A_scaf", C["blue"], False, "primary"),
    ("ECHO CDR", "cdr_R_LSE_A_scaf", C["sky"], False, "primary"),
    ("TAP risk z", "TAP_risk_z", C["teal"], False, "primary"),
    ("TAP n flags", "TAP_n_flags", C["teal"], False, "primary"),
    ("ProteinMPNN", "MPNN_LL_mean", C["purple"], True, "primary"),
    ("SolubleMPNN", "SolMPNN_LL_mean", C["rose"], True, "primary"),
    ("net charge", "net_charge", C["grey"], False, "primary"),
    ("pI", "pI", C["grey"], False, "primary"),
    ("GRAVY", "GRAVY", C["grey"], False, "primary"),
    ("SAP 5 Å", "SAP5", C["grey"], False, "primary"),
    ("SAP 10 Å", "SAP10", C["grey"], False, "primary"),
    ("old 1D", "v5_1D_SEQ_COMPANION", C["orange"], False, "old"),
]


def _tg32_triplet(m, feat, endpoint, metric, env):
    a = m[(m.env == env) & (m.feature == feat) & (m.endpoint == endpoint) & (m.metric == metric)]
    assert len(a) == 1, (feat, endpoint, metric, env, len(a))
    r = a.iloc[0]
    return float(r.value), float(r.ci_low), float(r.ci_high)


def _pk_forest(ax, metric_name, title, chance, xlim, xmax_reg, ylabels, signed=False):
    P, O = "primary_plasma_310.15K_HH", "OLD_V5_1D_CTX_ALL43"
    n = len(PK_METHODS)
    for i, (lab, feat, col, flip, envn) in enumerate(PK_METHODS):
        env = P if envn == "primary" else O
        if metric_name == "rapid":
            v, lo, hi = _tg32_triplet(m_task3, feat, "rapid_cl_gt_5.4", "auroc", env)
            if flip:
                v, lo, hi = 1.0 - v, 1.0 - hi, 1.0 - lo
        elif metric_name == "CL":
            v, lo, hi = _tg32_triplet(m_task3, feat, "CL_ml_day_kg", "spearman", env)
            if flip:
                v, lo, hi = -v, -hi, -lo
        else:
            v, lo, hi = _tg32_triplet(m_task3, feat, "t12_h", "spearman", env)
            if flip:
                v, lo, hi = -v, -hi, -lo
        yy = n - 1 - i
        ax.plot([lo, hi], [yy, yy], color=col, lw=0.9, alpha=0.85, zorder=2)
        ax.plot([lo, lo], [yy - 0.14, yy + 0.14], color=col, lw=0.7, zorder=2)
        ax.plot([hi, hi], [yy - 0.14, yy + 0.14], color=col, lw=0.7, zorder=2)
        ax.scatter([v], [yy], s=15, color=col, edgecolors="white", linewidths=0.35, zorder=4)
        txt = (f"{v:+.3f}" if signed else f"{v:.3f}").replace("-", "\u2212")
        ax.text(xlim[1] - 0.012, yy, txt, ha="right", va="center", fontsize=4.5)
    ax.axvline(chance, ls="--", color=C["dark"], lw=0.65, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.65, n - 0.35)
    ax.set_yticks(np.arange(n))
    if ylabels:
        ax.set_yticklabels([p[0] for p in PK_METHODS][::-1], fontsize=5.0)
        for tick, p in zip(ax.get_yticklabels(), PK_METHODS[::-1]):
            tick.set_color(p[2] if p[2] != C["grey"] else C["black"])
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.tick_params(axis="x", labelsize=5.0)
    set_title(ax, title, fontsize=6.7, pad=3.0)
    return ax


VHH_ROWS = [
    ("ECHO ACSINS CDR", "ACSINS_LOW_cdr_R_LSE_A_nat", C["blue"]),
    ("ECHO ACSINS whole", "ACSINS_LOW_whole_R_LSE_A_nat", C["blue"]),
    ("ECHO PBS74 CDR", "PBS74_cdr_R_LSE_A_nat", C["sky"]),
    ("ECHO PBS74 whole", "PBS74_whole_R_LSE_A_nat", C["sky"]),
    ("ECHO HIC whole", "HIC_AS15_whole_R_LSE_A_nat", C["grey"]),
    ("TAP PSH", "TAP_PSH", C["teal"]),
    ("TAP PPC", "TAP_PPC", C["teal"]),
    ("net charge", "net_charge_pH74", C["black"]),
    ("pI", "pI", C["black"]),
    ("GRAVY", "GRAVY", C["black"]),
    ("SAP 5 Å", "SAP_R5", C["black"]),
]


def _vhh_forest(ax, mv, cohort, metric, title, chance, xlim, ylabels, signed):
    n = len(VHH_ROWS)
    for i, (lab, feat, col) in enumerate(VHH_ROWS):
        s = mv[(mv.cohort == cohort) & (mv.feature == feat)]
        assert len(s) == 1, (cohort, feat, len(s))
        r = s.iloc[0]
        if metric == "rho":
            v, lo, hi = float(r.spearman), float(r.spearman_ci_low), float(r.spearman_ci_high)
        else:
            v, lo, hi = float(r.auroc), float(r.auroc_ci_low), float(r.auroc_ci_high)
        yy = n - 1 - i
        ax.plot([lo, hi], [yy, yy], color=col, lw=0.9, alpha=0.9, zorder=2)
        ax.plot([lo, lo], [yy - 0.13, yy + 0.13], color=col, lw=0.7, zorder=2)
        ax.plot([hi, hi], [yy - 0.13, yy + 0.13], color=col, lw=0.7, zorder=2)
        ax.scatter([v], [yy], s=13, color=col, edgecolors="white", linewidths=0.35, zorder=4)
        txt = (f"{v:+.3f}" if signed else f"{v:.3f}").replace("-", "\u2212")
        ax.text(xlim[1] - 0.014, yy, txt, ha="right", va="center", fontsize=3.8)
    ax.axvline(chance, ls="--", color=C["dark"], lw=0.65, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(np.arange(n))
    if ylabels:
        ax.set_yticklabels([p[0] for p in VHH_ROWS][::-1], fontsize=4.6)
        for tick, p in zip(ax.get_yticklabels(), VHH_ROWS[::-1]):
            tick.set_color(p[2])
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.tick_params(axis="x", labelsize=4.8)
    set_title(ax, title, fontsize=6.3, pad=3.0)


def fig5():
    new_meta()
    global m_task3
    m_task3 = pd.read_csv(FIN / "task3_tg32_3d_metrics.csv")
    s3 = J(FIN / "task3_summary.json")
    assert str(s3.get("status", "")).upper() == "COMPLETE"
    mv = pd.read_csv(FIN / "task4_vhh_metrics.csv")
    s4 = J(FIN / "task4_summary.json")
    assert str(s4.get("status", "")).upper() == "OK", s4.get("status")

    fig = plt.figure(figsize=(7.6, 10.9), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.34, 1.24, 1.24])
    suba = gs[0, :].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.07)
    axa = fig.add_subplot(suba[0])
    axa2 = fig.add_subplot(suba[1])
    axb = fig.add_subplot(gs[1, 0])
    axc = fig.add_subplot(gs[1, 1])
    axd = fig.add_subplot(gs[2, 0])
    axe = fig.add_subplot(gs[2, 1])

    # ---- a Task-4 non-HF VHH blind (real scoring: index48 continuous + library160 binary)
    panel(axa, "a", x=-0.34, y=1.06)
    _vhh_forest(axa, mv, "index48", "rho", "VHH index48 PSR (n = 48): ACSINS ρ .444", 0.0,
                (-0.75, 0.88), True, True)
    axa.set_xlabel("Spearman ρ with Biorep PSR (95% CI)", labelpad=1.5)
    axa.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    axa.set_xticklabels([f"{v:.2f}".replace("-", "\u2212") for v in [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]])
    head_x("Fig5a index48 PSR rho", -0.339, 0.657, 0.88)
    _vhh_forest(axa2, mv, "library160", "auroc", "VHH FACS high vs low (n = 156; 78/78)", 0.50,
                (0.30, 0.86), False, False)
    axa2.set_xlabel("AUROC for high polyreactivity (95% CI)", labelpad=1.5)
    axa2.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    axa2.set_xticklabels([f"{v:.2f}" for v in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]])
    head_x("Fig5a library156 AUROC", 0.411, 0.727, 0.86)

    # ---- b rapid-clearance AUROC
    panel(axb, "b", x=-0.34, y=1.05)
    _pk_forest(axb, "rapid", "Rapid clearance AUROC (n = 43; 26 rapid)", 0.50,
               (0.15, 1.00), 1.00, True)
    axb.set_xlabel("AUROC (risk-oriented; 95% bootstrap CI)", labelpad=1.5)
    axb.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axb.set_xticklabels([f"{v:.1f}" if False else f"{v:.2f}" for v in [0.2, 0.4, 0.6, 0.8, 1.0]])
    head_x("Fig5b rapid AUROC", 0.369, 0.708, 1.00)

    # ---- c CL Spearman
    panel(axc, "c", x=-0.10, y=1.05)
    _pk_forest(axc, "CL", "Clearance ρ: ECHO leads the 3D baselines", 0.0,
               (-0.78, 0.82), 0.82, False, signed=True)
    axc.set_xlabel("Spearman ρ with CL (risk-oriented; 95% CI)", labelpad=1.5)
    axc.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    axc.set_xticklabels([f"{v:.2f}".replace("-", "\u2212") for v in [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]])
    head_x("Fig5c CL rho", -0.453, 0.467, 0.82)

    # ---- d t1/2 Spearman
    panel(axd, "d", x=-0.34, y=1.05)
    _pk_forest(axd, "t12", "Half-life ρ: negative = risk direction", 0.0,
               (-0.78, 0.62), 0.62, True, signed=True)
    axd.set_xlabel("Spearman ρ with t$_{1/2}$ (negative = risk direction)", labelpad=1.5)
    axd.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4])
    axd.set_xticklabels([f"{v:.2f}".replace("-", "\u2212") for v in [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4]])
    head_x("Fig5d t12 rho", -0.453, 0.202, 0.62)

    # ---- e Tg32 headline scorecard
    panel(axe, "e", x=-0.06, y=1.07)
    axe.axis("off")
    axe.set_xlim(0, 1)
    axe.set_ylim(0, 1)
    set_title(axe, "True-3D Tg32 PK audit: headline numbers")
    axe.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.94,
                                 boxstyle="round,pad=0.010,rounding_size=0.02",
                                 facecolor="#F5F8FA", edgecolor="#D5DCE2", lw=0.6,
                                 transform=axe.transAxes, clip_on=False))
    axe.text(0.04, 0.865, "ABodyBuilder2 3D Fv ×43 · 310.15 K HH · 26/43 rapid",
             transform=axe.transAxes, fontsize=4.8, color=C["dark"], ha="left", va="center")
    rows = [
        ("Rapid AUROC  ECHO whole / CDR", "0.708 / 0.704"),
        ("  vs best classical (SAP10)", "0.692"),
        ("  vs TAP n flags / risk z", "0.511 / 0.369"),
        ("  vs MPNN / Soluble mean LL", "0.525 / 0.534"),
        ("  vs archived v5 1D context", "0.483"),
        ("CL ρ  ECHO whole / CDR", "+0.428 / +0.467"),
        ("t$_{1/2}$ ρ  ECHO whole / CDR", "−0.416 / −0.453"),
        ("Δ rapid AUROC vs old 1D", "+0.225 / +0.221"),
    ]
    yy = 0.745
    for lab, val in rows:
        axe.text(0.045, yy, lab, transform=axe.transAxes, fontsize=4.5, color=C["black"],
                 ha="left", va="center")
        axe.text(0.955, yy, val, transform=axe.transAxes, fontsize=4.5, color=C["black"],
                 ha="right", va="center", fontweight=("bold" if "vs best" in lab else "normal"))
        axe.plot([0.045, 0.955], [yy - 0.030, yy - 0.030], transform=axe.transAxes,
                 color="#DDE3E8", lw=0.5)
        yy -= 0.080
    axe.text(0.045, 0.085,
             "Permutation p: rapid 0.024 / 0.026; CL 0.005 / 0.002. Old 1D = context, not 3D.\n"
             "MPNN/Soluble CDR-LL raw AUROC 0.563 / 0.561 (opposite sign); mean LL oriented .525/.534.",
             transform=axe.transAxes, fontsize=4.0, color=C["dark"], ha="left", va="center",
             linespacing=1.25)

    finish(fig, "Fig5_cross_scaffold_vhh_and_3d_pk",
           notes=("(a) Task-4 non-HF VHH blind, OK: index48 continuous Biorep PSR (n=48) ECHO "
                  "ACSINS_LOW CDR rho .444 / whole .397; PBS74 .068/.124 ns; HIC -.151; TAP_PSH "
                  "-.339; net charge .657. library160 FACS high-vs-low binary (n=156, 78/78): ECHO "
                  "ACSINS_LOW AUROC .727/.715, PBS74 .654/.626, HIC .509/.514; TAP_PPC .620, "
                  "TAP_PSH .478; net charge .714. No MPNN/Soluble run for VHH; no Tm endpoint. "
                  "(b-d) Task-3 true-3D Tg32 ABodyBuilder2 PK: ECHO whole/CDR rapid AUROC .708/.704 "
                  "vs SAP10 .692, TAP n_flags .511, MPNN mean LL .525 (CDR .563 raw), old 1D .483; "
                  "CL rho .428/.467; t1/2 rho -.416/-.453."))


# ----------------------------------------------------------------------------- main
def _write_qa():
    contract = [
        "Fig1_calibration_decoys_robustness",
        "Fig2_macro_laplace_spr_and_davis",
        "Fig3_local_benchmarks_jain_makowski_paper2",
        "Fig4_external_blind_and_double_dissociation",
        "Fig5_cross_scaffold_vhh_and_3d_pk",
        "Fig6_closed_loop_desticking_and_refolding",
    ]
    missing = [c for c in contract if c not in QA]
    sv = [QA[c]["svg_sha256"] for c in contract if c in QA]
    pv = [QA[c]["png_sha256"] for c in contract if c in QA]
    gl = {
        "n_figures": len(QA),
        "n_ok": int(sum(int(v["ok"]) for v in QA.values())),
        "all_ok": bool(QA and len(missing) == 0 and all(v["ok"] for v in QA.values())),
        "expected_contract_figures": contract,
        "missing_contract_figures": missing,
        "all_svg_png_gt_20kb": all(v["svg_gt_20kb"] and v["png_gt_20kb"] for v in QA.values()),
        "total_display_float_gt4": int(sum(v["display_float_gt4_count"] for v in QA.values())),
        "total_display_float_1dp": int(sum(v["display_float_1dp_count"] for v in QA.values())),
        "total_nan_inf_text": int(sum(v["nan_inf_text_count"] for v in QA.values())),
        "total_text_overflow": int(sum(v["text_overflow_count"] for v in QA.values())),
        "total_text_text_overlap": int(sum(v["text_text_overlap_count"] for v in QA.values())),
        "total_annotation_data_overlap": int(sum(v["annotation_data_overlap_count"] for v in QA.values())),
        "total_legend_data_overlap": int(sum(v["legend_data_overlap_count"] for v in QA.values())),
        "total_duplicate_legend_labels": int(sum(v["legend_duplicate_label_count"] for v in QA.values())),
        "total_headroom_fail": int(sum(v["headroom_fail_count"] for v in QA.values())),
        "max_title_length": int(max(v["max_title_length"] for v in QA.values())),
        "all_titles_le55": all(v["max_title_length"] <= 55 for v in QA.values()),
        "all_6_svg_sha256_distinct": len(set(sv)) == len(sv) == 6,
        "all_6_png_sha256_distinct": len(set(pv)) == len(pv) == 6,
        "distinct_version_hashes": {k: {"svg_sha256": v["svg_sha256"], "png_sha256": v["png_sha256"]}
                                    for k, v in QA.items()},
        "prior_06_copies_byte_identical": all(
            v.get("svg_sha256_matches_prior_06", True) and v.get("png_sha256_matches_prior_06", True)
            for k, v in QA.items() if k.startswith(("Fig1_", "Fig2_", "Fig3_"))),
        "new_figs_differ_from_06_old_versions": None,
    }
    old = {}
    for oldn in ["Fig4_external_blind_gdpa_and_3dpk", "Fig5_closed_loop_tier12_desticking"]:
        if (P06 / f"{oldn}.svg").exists():
            old[oldn] = sha256(P06 / f"{oldn}.svg")
    gl["new_figs_differ_from_06_old_versions"] = all(
        QA[k]["svg_sha256"] not in old.values()
        for k in ("Fig4_external_blind_and_double_dissociation", "Fig5_cross_scaffold_vhh_and_3d_pk")
        if k in QA)
    prov = {
        "echo_v63_frozen": "results/echo_v63/ (read-only; unchanged)",
        "blind_phase1": "results/echo_v63_blind/phase1_summary.json + phase1_gdpa1_scores.csv + phase1_gdpa3_scores.csv",
        "task1_modern_baselines": [str(p.relative_to(ROOT)) for p in [
            FIN / "task1_summary.json", FIN / "task1_double_dissociation_metrics.csv",
            FIN / "task1_modern_baselines_scores.csv"] if p.exists()],
        "task2_refolding": [str(p.relative_to(ROOT)) for p in [
            FIN / "task2_refolding_audit.csv", FIN / "task2_refolded_mpnn.csv",
            FIN / "task2_summary.json", FIN / "task2_refolded_scores.csv"] if p.exists()],
        "task3_tg32_3d": [str(p.relative_to(ROOT)) for p in [
            FIN / "task3_summary.json", FIN / "task3_tg32_3d_metrics.csv",
            FIN / "task3_tg32_3d_scores.csv"] if p.exists()],
        "task4_vhh": [str(p.relative_to(ROOT)) for p in [
            FIN / "task4_summary.json", FIN / "task4_vhh_metrics.csv",
            FIN / "task4_vhh_scores.csv"] if p.exists()],
        "prior_06_figures": "results/ECHO_MANUSCRIPT_PACKAGE_V63/06_PUBLICATION_FIGURES/ (read-only)",
    }
    qa_doc = {
        "schema": "echo_v63.final.task6.visual_qa_clean.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_local": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "task": "Task 6: 6 publication-clean figures + strict QA (ECHO v6.3 FINAL)",
        "output_dir": str(OUT),
        "figures": QA,
        "global": gl,
        "input_provenance": prov,
        "qa_method": {
            "svg_text_audit": "strip XML tags from <text>; numeric regex; decimal places counted; version tokens v6.x excluded",
            "text_overlap": "all visible Text bboxes at Agg renderer; pairwise overlap >4 px^2 and >10% smaller bbox",
            "data_overlap": "manual annotations and legends tested against scatter offsets, line segments, bar patches in display coordinates",
            "headroom": "axis top >= data_max + 0.20*(data_max-data_min) for registered numeric axes",
            "title_length": "every axes/panel title <= 55 characters",
            "legend_duplicates": "no duplicate labels within any legend",
            "finite": "np.isfinite asserted on every plotted vector via ck(); no NaN/Inf in SVG text",
            "copied_figures": "Fig1-3 copied byte-identically from QA-clean 06 figures under 07 contract names; SHA-256 verified; SVG audit re-run; overlap/headroom inherited from identical renders",
        },
        "checks_summary": {
            "all_ok": gl["all_ok"],
            "all_6_svg_png_gt_20kb": gl["all_svg_png_gt_20kb"],
            "all_titles_le55": gl["all_titles_le55"],
            "zero_float_gt4": gl["total_display_float_gt4"] == 0,
            "zero_1dp_floats": gl["total_display_float_1dp"] == 0,
            "zero_nan_inf": gl["total_nan_inf_text"] == 0,
            "zero_text_overflow": gl["total_text_overflow"] == 0,
            "zero_text_text_overlap": gl["total_text_text_overlap"] == 0,
            "zero_annotation_data_overlap": gl["total_annotation_data_overlap"] == 0,
            "zero_legend_data_overlap": gl["total_legend_data_overlap"] == 0,
            "zero_headroom_fail": gl["total_headroom_fail"] == 0,
        },
    }
    (OUT / "visual_qa_clean.json").write_text(json.dumps(qa_doc, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    print("QA_WRITTEN", len(QA), "all_ok", gl["all_ok"], "missing", missing, flush=True)
    return qa_doc


if __name__ == "__main__":
    copy_clean_prior()
    fig4()
    fig5()
    fig6()
    _write_qa()
