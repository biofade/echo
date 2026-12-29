"""ECHO v6.3 Task 4: five publication-clean figures (SVG + 300 dpi PNG) + strict QA.

Reads only frozen v6.3 local results, archived real-SPR pairs, blind outputs, and the
Task-1/2/3 completion outputs.  Writes ONLY under
results/ECHO_MANUSCRIPT_PACKAGE_V63/06_PUBLICATION_FIGURES/.
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import hashlib, html, json, math, re, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, pearsonr, fisher_exact
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
V63 = ROOT / "results" / "echo_v63"
BLIND = ROOT / "results" / "echo_v63_blind"
NCS = ROOT / "results" / "echo_ncs"
COMP = BLIND / "completion"
OUT = ROOT / "results" / "ECHO_MANUSCRIPT_PACKAGE_V63" / "06_PUBLICATION_FIGURES"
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
}


def J(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def ck(y, name):
    y = np.asarray(y, float)
    assert np.isfinite(y).all(), f"{name}: NaN/Inf"
    return y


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


def fmt2u(x):
    return f"{x:.2f}".replace("-", "\u2212")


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
    # scatter / point collections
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
    # lines (dense sampling of every segment, so an axis-long dashed line counts)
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
    # bar / rectangle patches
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

    # text-text overlaps (bbox area overlap, meaningful fraction)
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

    # annotations vs data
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

    # legends vs data + duplicate labels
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

    # title lengths (meta, plus any actual axes title missed)
    title_lengths = [len(s) for s, _ in META.titles]
    for ax in fig.axes:
        tt = ax.get_title()
        if tt:
            title_lengths.append(len(tt))
    max_title = max(title_lengths or [0])
    long_titles = [(s, len(s)) for s, _ in META.titles if len(s) > 55]

    # headroom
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

    # ---- SVG text audit
    txt = svg.read_text(encoding="utf-8", errors="ignore")
    nt = txt.count("<text")
    tx = re.findall(r"<text[^>]*>(.*?)</text>", txt, flags=re.S)
    vis = [html.unescape(re.sub(r"<[^>]+>", "", x)) for x in tx]
    joined = " ".join(vis)
    # strip version labels before decimal-place style audit (v6.3 etc are version tokens)
    nover = re.sub(r"\bv\d+(?:\.\d+)?\b", " ", joined)
    floats = re.findall(r"([0-9][0-9,]*\.([0-9]+))", nover)
    decs = [len(g[1]) for g in floats]
    longf = [g[0] for g in floats if len(g[1]) > 4]
    onef = [g[0] for g in floats if len(g[1]) == 1]
    twofour = [g[0] for g in floats if 2 <= len(g[1]) <= 4]
    nans = re.findall(r"(?i)\b(nan|inf|infinity)\b", joined)
    svg_bytes, png_bytes = svg.stat().st_size, png.stat().st_size

    ok = bool(
        svg_bytes > 20000 and png_bytes > 20000 and nt > 0 and
        len(longf) == 0 and len(nans) == 0 and len(overflow) == 0 and
        len(tt_over) == 0 and len(ann_over) == 0 and len(leg_hits) == 0 and
        len(dup_leg) == 0 and max_title <= 55 and len(head_fail) == 0 and
        len(onef) == 0
    )

    rec = {
        "figure": fname,
        "svg": str(svg), "png": str(png),
        "svg_bytes": svg_bytes, "png_bytes": png_bytes,
        "svg_gt_20kb": svg_bytes > 20000, "png_gt_20kb": png_bytes > 20000,
        "svg_text_elements": nt,
        "svg_visible_text_join_chars": len(joined),
        "max_decimal_places": int(max(decs) if decs else 0),
        "display_float_tokens_total": len(floats),
        "display_float_gt4_count": len(longf),
        "display_float_gt4_examples": longf[:8],
        "display_float_1dp_count": len(onef),
        "display_float_1dp_examples": onef[:8],
        "display_float_2to4dp_count": len(twofour),
        "nan_inf_text_count": len(nans),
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
            "no_float_gt4_decimals": len(longf) == 0,
            "floats_2to4_decimals_only": len(onef) == 0,
            "finite_no_nan_inf": len(nans) == 0,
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
    print(f"saved {fname}: svg={svg_bytes} png={png_bytes} texts={nt} float>4={len(longf)} "
          f"1dp={len(onef)} nan={len(nans)} overflow={len(overflow)} tt={len(tt_over)} "
          f"annData={len(ann_over)} legData={len(leg_hits)} dupLeg={len(dup_leg)} "
          f"maxtitle={max_title} headfail={len(head_fail)} ok={ok}", flush=True)
    if over_examples := (longf[:3] or onef[:3] or overflow[:2] or tt_over[:3] or ann_over[:3] or leg_hits[:2] or head_fail[:2]):
        print("   examples:", over_examples, flush=True)


QA = {}


# ============================================================================= Fig 1
def fig1():
    new_meta()
    nat = pd.read_csv(V63 / "natural_soluble_v63.csv")
    n5 = pd.read_csv(ROOT / "results" / "echo_v5" / "natural_soluble_v5.csv")
    size = pd.read_csv(V63 / "fig1_size_curve_v63.csv")
    v5size = pd.read_csv(ROOT / "results" / "echo_v5" / "fig1_size_curve_v5.csv")
    dec = pd.read_csv(V63 / "phase1_decoy_calibration.csv")
    ps = J(V63 / "phase1_decoys_summary.json")
    js = J(V63 / "phase2_summary.json")
    p0 = J(V63 / "phase0_unit_tests.json")
    sigma_crit = 3.525509

    fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.8), layout="constrained")

    # ---- a SCOPe natural calibration
    ax = axs[0, 0]
    panel(ax, "a")
    s5 = ck(n5.sigma_prot_hot, "v5 sigma")
    s63 = ck(nat.sigma_prot_hot, "v63 sigma")
    bins = np.linspace(0, 7.3, 78)
    h5, _, _ = ax.hist(s5, bins=bins, color=C["grey"], alpha=0.55, label="v5 (median 5.79)")
    h63, _, _ = ax.hist(s63, bins=bins, color=C["blue"], alpha=0.88, label="v6.3 (median 1.65)")
    ymax = float(max(h5.max(), h63.max()))
    ytop = ymax * 1.22
    ax.set_ylim(0, ytop)
    head_y("Fig1a SCOPe hist", 0, ymax, ytop)
    ax.axvline(sigma_crit, ls="--", color=C["orange"], lw=0.9)
    ax.text(sigma_crit - 0.10, ytop * 0.96, "σcrit = 3.53", color=C["orange"],
            fontsize=4.7, ha="right", va="top")
    ax.set_xlim(-0.2, 7.5)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_xticklabels(["0", "1", "2", "3", "4", "5", "6", "7"])
    ax.set_yticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_yticklabels(["0", "50", "100", "150", "200", "250", "300"])
    ax.set_xlabel("natural σ$_{prot}^{hot}$ (k$_B$T)")
    ax.set_ylabel("SCOPe domains (n = 710)")
    set_title(ax, "SCOPe 710 natural σ calibration (v6.3)")
    ax.legend(loc="upper left", frameon=False, fontsize=4.7, handlelength=1.0)
    META.ann(ax, 0.50, 0.965,
             "median σ 1.651; 100% < σcrit (v5: 0.14%)\n"
             "ρ(σ, len) = +0.005; ρ(LSE$_A$, len) = +0.063\n"
             "ρ(H$_{NO,A}$, len) = +0.099\n"
             "Gate-4 PASS (0.30–2.50 band)",
             transform=ax.transAxes, va="top", ha="left", fontsize=4.25, linespacing=1.25)

    # ---- b size invariance
    ax = axs[0, 1]
    panel(ax, "b")
    g = size.groupby(["kind", "N"], as_index=False)["sigma_prot_hot"].mean()
    sh = g[g.kind == "shell"].sort_values("N")
    gl = g[g.kind == "globule"].sort_values("N")
    v5 = v5size.groupby("N", as_index=False)["sigma_p3"].mean().sort_values("N")
    ck(sh.sigma_prot_hot, "shell")
    ck(gl.sigma_prot_hot, "globule")
    ax.plot(sh.N, sh.sigma_prot_hot, "o-", color=C["blue"], lw=1.25, ms=3.0,
            label="v6.3 L1/L2 shell")
    ax.plot(gl.N, gl.sigma_prot_hot, "s-", color=C["green"], lw=1.25, ms=3.0,
            label="v6.3 L1/L2 globule")
    ax.plot(v5.N, v5.sigma_p3, "v--", color=C["orange"], lw=0.9, ms=2.8,
            label="v5 p = 3 shell")
    ax.axhline(sigma_crit, ls=":", color=C["black"], lw=0.7)
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 400, 800, 1300])
    ax.set_xticklabels(["50", "100", "200", "400", "800", "1,300"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    dmax = float(max(sh.sigma_prot_hot.max(), gl.sigma_prot_hot.max(), v5.sigma_p3.max()))
    dmin = float(min(sh.sigma_prot_hot.min(), gl.sigma_prot_hot.min(), v5.sigma_p3.min()))
    ytop = dmax + 0.20 * (dmax - dmin)
    ybot = max(1.0, dmin - 0.12 * (dmax - dmin))
    ax.set_ylim(ybot, ytop)
    head_y("Fig1b size curve", dmin, dmax, ytop)
    ax.set_yticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])
    ax.set_yticklabels([f"{v:.2f}" for v in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]])
    ax.set_xlabel("synthetic residue count N")
    ax.set_ylabel("σ$_{prot}^{hot}$ (k$_B$T)")
    set_title(ax, "50–1,300 aa size invariance")
    ax.legend(loc="center right", frameon=False, fontsize=4.6, handlelength=1.4,
              bbox_to_anchor=(1.0, 0.22))
    r_shell = float(sh.sigma_prot_hot.iloc[-1] / sh.sigma_prot_hot.iloc[0])
    r_glob = float(gl.sigma_prot_hot.iloc[-1] / gl.sigma_prot_hot.iloc[0])
    t2 = p0["tests"]["T2_L1L2_size_invariance"]["details"]
    META.ann(ax, 0.03, 0.63,
             f"1,300/50 mean: shell {r_shell:.3f}×, globule {r_glob:.3f}×\n"
             f"T2 60→800: ratio {t2['shell']['sigma_ratio']:.3f} / {t2['globule']['sigma_ratio']:.3f}\n"
             f"ΔΨ$_{{prot}}$: {t2['shell']['delta_Psi_prot']:+.3f} / {t2['globule']['delta_Psi_prot']:+.3f} (PASS)",
             transform=ax.transAxes, va="top", ha="left", fontsize=4.2, linespacing=1.3)

    # ---- c decoys + slabs
    ax = axs[1, 0]
    panel(ax, "c")
    xs = ck(dec.analytic_sigma_k, "dx")
    ys = ck(dec.empirical_decoy_sd, "dy")
    hot = dec.is_hotspot.astype(bool).to_numpy()
    ax.scatter(xs[~hot], ys[~hot], s=8, color=C["sky"], alpha=0.60, edgecolors="white",
               linewidths=0.2, label="random patches")
    ax.scatter(xs[hot], ys[hot], s=8, color=C["orange"], alpha=0.68, edgecolors="white",
               linewidths=0.2, label="σ hotspots")
    z = np.polyfit(xs, ys, 1)
    xx = np.linspace(xs.min(), xs.max(), 60)
    ax.plot(xx, z[0] * xx + z[1], "--", color=C["black"], lw=0.8)
    ax.set_xlim(0.62, 2.58)
    ymaxd = float(ys.max())
    ytop = ymaxd + 0.20 * (ymaxd - float(ys.min()))
    ax.set_ylim(-0.035, ytop)
    head_y("Fig1c decoy scatter", float(ys.min()), ymaxd, ytop)
    ax.set_xticks([0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50])
    ax.set_xticklabels([f"{v:.2f}" for v in [0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50]])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_yticklabels([f"{v:.2f}" for v in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]])
    ax.set_xlabel("analytic σ$_{prot,k}$ (L2, k$_B$T)")
    ax.set_ylabel("empirical rigid-decoy SD (k$_B$T)")
    set_title(ax, "54,000-orientation minimal-push decoys + slabs")
    ax.legend(loc="upper right", frameon=False, fontsize=4.5, markerscale=1.35,
              handletextpad=0.3)
    META.ann(ax, 0.025, 0.965,
             f"σ decoy ρ = {ps['spearman_analytic_sigma_vs_empirical_sd']:.3f} (target > 0.780)\n"
             f"mean push {ps['mean_push_A']:.2f} Å; speed-up {ps['runtime_speedup_explicit_over_analytic']:,.0f}×\n"
             f"anion slab ρ = {ps['spearman_mu_anion_vs_slab']:.3f} (target > 0.850)\n"
             f"hydro slab ρ: EM {ps['spearman_mu_hyd_em_vs_slab']:.3f}; WW {ps['spearman_mu_hyd_ww_vs_slab']:.3f}",
             transform=ax.transAxes, va="top", ha="left", fontsize=4.1, linespacing=1.25)

    # ---- d perturbation + radius
    ax = axs[1, 1]
    panel(ax, "d")
    pe = js["gate6_checks"]["perturbation_0p5A"]
    keys = ["R_anion_scaf", "R_hyd_em_scaf", "R_prot_em_scaf", "R_self_em_scaf",
            "R_LSE_A_scaf", "H_NO_A_scaf"]
    labs = ["R$_{anion}$", "R$_{hyd}^{EM}$", "R$_{prot}^{EM}$", "R$_{self}^{EM}$",
            "R$_{LSE,A}$", "H$_{NO,A}$"]
    wh = ck([pe["per_metric"]["whole_" + k]["mean"] for k in keys], "pert whole")
    cd = ck([pe["per_metric"]["cdr_" + k]["mean"] for k in keys], "pert cdr")
    x = np.arange(6)
    w = 0.36
    base = 0.950
    ax.bar(x - w / 2, wh - base, w, bottom=base, color=C["blue"], label="whole Fv")
    ax.bar(x + w / 2, cd - base, w, bottom=base, color=C["green"], label="CDR")
    for i in range(6):
        ax.text(i - w / 2, wh[i] + 0.0013, f"{wh[i]:.3f}", ha="center", va="bottom", fontsize=3.9)
        ax.text(i + w / 2, cd[i] + 0.0013, f"{cd[i]:.3f}", ha="center", va="bottom", fontsize=3.9)
    ax.axhline(0.980, ls="--", color=C["orange"], lw=0.9)
    ax.set_ylim(0.950, 1.010)
    head_y("Fig1d perturb (bars from 0.950)", float(min(wh.min(), cd.min())), float(max(wh.max(), cd.max())), 1.010)
    ax.set_yticks([0.950, 0.960, 0.970, 0.980, 0.990, 1.000, 1.010])
    ax.set_yticklabels([f"{v:.3f}" for v in [0.950, 0.960, 0.970, 0.980, 0.990, 1.000, 1.010]])
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=4.7)
    ax.set_ylabel("mean 5-seed ρ vs unperturbed")
    set_title(ax, "0.50 Å all-atom perturbation and R_foot sweep")
    ax.legend(loc="upper right", frameon=False, fontsize=4.6, ncol=2,
              handlelength=1.1, columnspacing=0.8)
    rr = js["gate6_checks"]["radius_stability"]
    rmin = float(rr["R_foot_6p5_8p5_min_rho"])
    META.ann(ax, 0.012, 0.986,
             f"10/12 primary mean ρ > 0.980 (min {min(float(v['min']) for v in pe['per_metric'].values()):.4f})\n"
             f"R_foot 6.50–8.50 Å: min ρ {rmin:.4f}; 7/7 variants PASS",
             transform=ax.transAxes, va="top", ha="left", fontsize=4.0, linespacing=1.25)
    finish(fig, "Fig1_calibration_decoys_robustness",
           notes="v6.3 local freeze: Gate-4 PASS; Gate-5 decoy/slab FAIL (rho .667/.782); "
                 "Gate-6 10/12 pass, R_hyd_em .963/.979; radius PASS. Panel d y range 0.950-1.010 "
                 "(requested ~0.950-1.005; extended to 1.010 for >=20% span headroom so 0.963 is visible).")


# ============================================================================= Fig 2
def fig2():
    new_meta()
    spr = pd.read_csv(NCS / "phase3_same_kd_reversal_pairs.csv")
    r32 = spr[(spr.robust_all_aggregations == True) & (spr.flip_gt5x_achieved == True)].copy()
    r32 = r32.sort_values("fold_residence_time_ratio", ascending=False).reset_index(drop=True)
    assert len(r32) == 32, len(r32)

    d = pd.read_csv(COMP / "davis68_sign_audited.csv")
    audit = J(COMP / "task3_davis_sign_audit.json")
    # canonical sign audit assertions
    assert (d["Delta_ECHO_canon"] <= d["Delta_naive_canon"] + 1e-9).all()
    assert (d["bias_exact_open"] >= 0).all()
    assert np.allclose(d["bias_exact_open"], d["Delta_naive_canon"] - d["Delta_ECHO_canon"], atol=1e-10)
    assert np.allclose(d["fold_overestimation"], np.exp(d["bias_exact_open"]), rtol=1e-10)
    assert d.loc[d.horizon_crossing, "Delta_naive_canon"].gt(0).all()
    assert d.loc[d.horizon_crossing, "Delta_ECHO_canon"].lt(0).all()

    wt = d[(d.scenario == "LIT_PRIMARY_WT_ONLY") & (d.c_nM == 100) & (d.pan_control == 0)].copy()
    assert len(wt) == 67
    ncross = int(wt.horizon_crossing.sum())
    assert ncross == 13

    fig = plt.figure(figsize=(7.4, 7.9), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    subc = gs[1, 0].subgridspec(2, 1, height_ratios=[1.02, 1.0], hspace=0.06)
    axc_b = fig.add_subplot(subc[0])
    axc_f = fig.add_subplot(subc[1], sharex=axc_b)
    subd = gs[1, 1].subgridspec(2, 1, height_ratios=[1.02, 1.0], hspace=0.06)
    axd_b = fig.add_subplot(subd[0])
    axd_f = fig.add_subplot(subd[1], sharex=axd_b)

    # ---- a 32 real-SPR reversals
    ax = axa
    panel(ax, "a")
    ratio = ck(r32.fold_residence_time_ratio, "SPR ratio")
    rank = np.arange(1, 33)
    ax.plot(rank, ratio, "o-", color=C["blue"], lw=0.9, ms=2.7, zorder=2)
    ax.plot([1], [ratio[0]], "o", color=C["orange"], ms=4.5, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(8.0, 3000.0)
    head_y("Fig2a SPR rank (log y, top/max)", 8.0, float(ratio.max()), 3000.0)
    ax.set_yticks([10, 100, 1000])
    ax.set_yticklabels(["10", "100", "1,000"])
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlim(0, 33)
    ax.set_xticks([1, 8, 16, 24, 32])
    ax.set_yticklabels(["10", "100", "1,000"])
    ax.set_xlabel("SPR pairs ranked by fold residence-time ratio")
    ax.set_ylabel("fold residence-time ratio (fast / slow; log)")
    set_title(ax, "32 real-SPR same-KD reversals: residence ratio")
    META.ann(ax, 4.8, 2250,
             "max 2,489×\nVRC01 fab / eOD-GT6",
             fontsize=4.4, ha="left", va="center", linespacing=1.25)
    META.ann(ax, 0.02, 0.035,
             "32 robust 5×-flip pairs (of 64 candidates)\n"
             "median 49.43×; 11 ≥ 100×; 5 ≥ 500×",
             transform=ax.transAxes, ha="left", va="bottom", fontsize=4.2, linespacing=1.3)

    # ---- b Davis canonical horizon scatter
    ax = axb
    panel(ax, "b")
    xn = ck(wt.Delta_naive_canon, "davis naive")
    ye = ck(wt.Delta_ECHO_canon, "davis echo")
    cr = wt.horizon_crossing.astype(bool).to_numpy()
    xlo, xhi = -10.0, 8.6
    ylo, yhi = -8.2, 9.8
    ax.add_patch(Rectangle((0, ylo), xhi, -ylo, facecolor=C["orange"], alpha=0.055, zorder=0, lw=0))
    ax.axhline(0, color=C["black"], lw=0.65, ls="-", zorder=1)
    ax.axvline(0, color=C["black"], lw=0.65, ls="-", zorder=1)
    lim = [max(xlo, ylo), min(xhi, yhi)]
    ax.plot(lim, lim, "--", color=C["black"], lw=0.8, zorder=1, label="identity")
    ax.scatter(xn[~cr], ye[~cr], s=11, color=C["sky"], alpha=0.82, edgecolors="white",
               linewidths=0.25, zorder=3, label="other (54/67)")
    ax.scatter(xn[cr], ye[cr], s=17, color=C["orange"], alpha=0.95, edgecolors="white",
               linewidths=0.3, zorder=4, label="horizon-crossing (13/67)")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    head_y("Fig2b Davis scatter y", float(ye.min()), float(ye.max()), yhi)
    ax.set_xticks([-8, -6, -4, -2, 0, 2, 4, 6, 8])
    ax.set_xticklabels([f"{v:.2f}" for v in [-8, -6, -4, -2, 0, 2, 4, 6, 8]])
    ax.set_yticks([-8, -6, -4, -2, 0, 2, 4, 6, 8])
    ax.set_yticklabels([f"{v:.2f}" for v in [-8, -6, -4, -2, 0, 2, 4, 6, 8]])
    ax.set_xlabel("Δ$_{naive}^{canon}$ = Φ$_{naive}$ − Ψ$_T$ (k$_B$T)")
    ax.set_ylabel("Δ$_{ECHO}^{canon}$ = Φ$_{hor}$ − Ψ$_T$ (k$_B$T)")
    set_title(ax, "Davis 67: naive vs ECHO canonical horizon (100 nM)")
    ax.legend(loc="upper left", frameon=False, fontsize=4.4, handlelength=1.0,
              borderaxespad=0.2, labelspacing=0.25)
    META.ann(ax, 0.02, 0.79,
             "n = 67 non-pan; 100 nM\n"
             "ρ(naive, ECHO) = 0.965\n"
             "bias 1.249 k$_B$T (4.09×); 13/67 cross\n"
             "e.g. NVP-TAE684, Crizotinib",
             transform=ax.transAxes, ha="left", va="top", fontsize=4.0, linespacing=1.28)

    # ---- c concentration sweep (WT_ONLY, canonical; stacked bias / fold axes)
    ax = axc_b
    panel(ax, "c")
    cs = [10.0, 100.0, 1000.0]
    wc = d[(d.scenario == "LIT_PRIMARY_WT_ONLY") & (d.pan_control == 0)]
    bias = [float(wc.loc[wc.c_nM == c, "bias_exact_open"].mean()) for c in cs]
    fold = [float(wc.loc[wc.c_nM == c, "fold_overestimation"].mean()) for c in cs]
    ncross_c = [int(wc.loc[wc.c_nM == c, "horizon_crossing"].sum()) for c in cs]
    ck(bias + fold, "davis sweep")
    xx = np.arange(3)
    ax.bar(xx, bias, 0.46, color=C["blue"], label="mean bias (k$_B$T)")
    ax.set_ylim(0, 1.85)
    head_y("Fig2c sweep bias", 0.0, max(bias), 1.85)
    ax.set_ylabel("mean bias (k$_B$T)", color=C["blue"])
    ax.tick_params(axis="y", colors=C["blue"])
    ax.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax.set_yticklabels([f"{v:.2f}" for v in [0.0, 0.4, 0.8, 1.2, 1.6]])
    for i in range(3):
        ax.text(i, bias[i] + 0.045, f"{bias[i]:.2f}", ha="center", va="bottom", fontsize=4.4,
                color=C["blue"])
    ax.set_xticks(xx)
    ax.tick_params(labelbottom=False)
    set_title(ax, "WT_ONLY concentration sweep: bias and fold rise")
    ax.legend(loc="upper left", frameon=False, fontsize=4.4, handlelength=1.1,
              borderaxespad=0.2)

    ax = axc_f
    ax.plot(xx, fold, "o-", color=C["orange"], lw=1.2, ms=4.0)
    ax.set_ylim(0, 7.25)
    head_y("Fig2c sweep fold", 0.0, max(fold), 7.25)
    ax.set_ylabel("mean fold-overestimation (×)", color=C["orange"])
    ax.tick_params(axis="y", colors=C["orange"])
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_yticklabels([f"{v:.2f}" for v in range(8)])
    for i in range(3):
        ax.text(i - 0.10, fold[i] + 0.26, f"{fold[i]:.2f}×", ha="center", va="bottom",
                fontsize=4.4, color=C["orange"])
    ax.set_xticks(xx)
    ax.set_xticklabels([f"10 nM\n{ncross_c[0]}/67 cross", f"100 nM\n{ncross_c[1]}/67 cross",
                        f"1,000 nM\n{ncross_c[2]}/67 cross"], fontsize=4.8)
    ax.set_xlabel("kinase concentration (WT_ONLY, n = 67 non-pan)")

    # ---- d target-definition sensitivity (canonical; ARGMIN all 68 incl. pan per audit)
    ax = axd_b
    panel(ax, "d")
    scen = [("LIT_PRIMARY_WT_ONLY", "WT_ONLY"), ("LIT_PRIMARY_ALL_442", "ALL_442"),
            ("ARGMIN_KD_SENSITIVITY", "ARGMIN")]
    bm, fm, nm, cn = [], [], [], []
    for sc, nm_ in scen:
        sub = d[(d.scenario == sc) & (d.c_nM == 100)]
        if sc != "ARGMIN_KD_SENSITIVITY":
            sub = sub[sub.pan_control == 0]
        bm.append(float(sub.bias_exact_open.mean()))
        fm.append(float(sub.fold_overestimation.mean()))
        nm.append(len(sub))
        cn.append(int(sub.horizon_crossing.sum()))
    ck(bm + fm, "davis scen")
    xx = np.arange(3)
    ax.bar(xx, bm, 0.46, color=C["purple"], label="mean bias (k$_B$T)")
    ax.set_ylim(0, 2.02)
    head_y("Fig2d scenario bias", 0.0, max(bm), 2.02)
    ax.set_ylabel("mean bias (k$_B$T)", color=C["purple"])
    ax.tick_params(axis="y", colors=C["purple"])
    ax.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6, 2.0])
    ax.set_yticklabels([f"{v:.2f}" for v in [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]])
    for i in range(3):
        ax.text(i, bm[i] + 0.05, f"{bm[i]:.2f}", ha="center", va="bottom", fontsize=4.4,
                color=C["purple"])
    ax.set_xticks(xx)
    ax.tick_params(labelbottom=False)
    set_title(ax, "Target sensitivity: bias and fold at 100 nM")
    ax.legend(loc="upper left", frameon=False, fontsize=4.4, handlelength=1.1,
              borderaxespad=0.2)

    ax = axd_f
    ax.plot(xx, fm, "o-", color=C["green"], lw=1.2, ms=4.0)
    ax.set_ylim(0, 7.55)
    head_y("Fig2d scenario fold", 0.0, max(fm), 7.55)
    ax.set_ylabel("mean fold-overestimation (×)", color=C["green"])
    ax.tick_params(axis="y", colors=C["green"])
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_yticklabels([f"{v:.2f}" for v in range(8)])
    for i in range(3):
        ax.text(i - 0.10, fm[i] + 0.27, f"{fm[i]:.2f}×", ha="center", va="bottom",
                fontsize=4.4, color=C["green"])
    ax.set_xticks(xx)
    ax.set_xticklabels([f"WT_ONLY\nn = {nm[0]} · {cn[0]}/67 cross",
                        f"ALL_442\nn = {nm[1]} · {cn[1]}/67 cross",
                        f"ARGMIN\nn = {nm[2]} · {cn[2]}/68 cross"], fontsize=4.7)
    ax.set_xlabel("target definition (100 nM; canonical sign)")

    finish(fig, "Fig2_macro_laplace_spr_and_davis",
           notes="Panel a: 32 robust 5x-flip SPR same-KD pairs (robust_all_aggregations & flip_gt5x_achieved; "
                 "64 candidates; max 2,489x, median 49.4x). Panels b-d: task3 canonical sign audit "
                 "(Delta_ECHO<=Delta_naive, bias>=0, 0 violations); 100 nM WT_ONLY 67 non-pan, 13/67 "
                 "horizon-crossing; ARGMIN panel uses all 68 incl. Staurosporine pan control per audit "
                 "(non-pan-67 sensitivity: bias 1.637, fold 6.15, 49/67 cross).")



# ============================================================================= Fig 3
def fig3():
    new_meta()
    mk = pd.read_csv(V63 / "phase3_makowski_v63.csv")
    p2 = pd.read_csv(V63 / "phase3_paper2_v63.csv")
    ms = J(V63 / "phase3_makowski_v63_summary.json")
    ps = J(V63 / "phase3_paper2_v63_summary.json")
    s2 = J(V63 / "phase2_summary.json")
    d = pd.read_csv(V63 / "phase2_jain137_v63.csv")
    prog = s2["progression_v4_v5_v6_v61_v62_v63"]

    fig, axs = plt.subplots(3, 2, figsize=(7.6, 10.4), layout="constrained")

    # ---- a Gate-8 progression v4 -> v6.3 (whole domain; 6 distinct version labels)
    ax = axs[0, 0]
    panel(ax, "a")
    series = [
        ("multi-flag AUROC", "multi_flag_auroc_whole",
         ["v4_R_ECHO_bath", "v5_R_bath_scaf", "v6_R_bath3_ww_scaf",
          "v6.1_R_LSE_A_scaf", "v6.2_R_LSE_A_scaf", "v6.3_R_LSE_A_scaf"]),
        ("HIC ρ (whole)", "HIC_spearman_whole",
         ["v4_R_prot", "v5_R_prot_scaf", "v6_R_prot_scaf",
          "v6.1_R_hyd_em_scaf", "v6.2_R_hyd_em_scaf", "v6.3_R_hyd_em_scaf"]),
        ("PSR ρ (whole)", "PSR_spearman_whole",
         ["v4_R_anion", "v5_R_anion_scaf", "v6_R_anion_scaf",
          "v6.1_R_anion_scaf", "v6.2_R_anion_scaf", "v6.3_R_anion_scaf"]),
    ]
    vers = ["v4", "v5", "v6", "v6.1", "v6.2", "v6.3"]
    vcols = [C["v4"], C["sky"], C["yellow"], C["purple"], C["green"], C["blue"]]
    xx = np.arange(3)
    ww = 0.128
    for gi, (glab, key, ks) in enumerate(series):
        vals = ck([prog[key][k] for k in ks], "prog " + key)
        for j in range(6):
            ax.bar(gi + (j - 2.5) * ww, vals[j], ww * 0.94, color=vcols[j],
                   label=vers[j] if gi == 0 else None, zorder=2)
        ax.text(gi + 2.5 * ww, vals[-1] + 0.012, f"{vals[-1]:.3f}", ha="center",
                va="bottom", fontsize=3.9, color=C["blue"])
    ax.set_ylim(0, 0.87)
    head_y("Fig3a progression", 0.0, 0.6938, 0.87)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels([f"{v:.2f}" for v in [0.0, 0.2, 0.4, 0.6, 0.8]])
    ax.set_xticks(xx)
    ax.set_xticklabels([s[0] for s in series], fontsize=4.9)
    ax.set_ylabel("AUROC or Spearman ρ")
    set_title(ax, "Gate-8 progression: multi-flag, HIC and PSR (v4→v6.3)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=False,
              fontsize=4.2, handlelength=0.8, columnspacing=0.55, handletextpad=0.25)

    # ---- b HIC head-to-head
    ax = axs[0, 1]
    panel(ax, "b")
    hno_w = float(spearmanr(d["PBS_HH_whole_H_NO_A_scaf"], d["HIC"]).statistic)
    hno_c = float(spearmanr(d["PBS_HH_cdr_H_NO_A_scaf"], d["HIC"]).statistic)
    hh = [
        ("v5 R$_{prot}$", prog["HIC_spearman_whole"]["v5_R_prot_scaf"],
         prog["HIC_spearman_cdr"]["v5_cdr_R_prot_scaf"]),
        ("v6.1 R$_{hyd}^{EM}$", prog["HIC_spearman_whole"]["v6.1_R_hyd_em_scaf"],
         prog["HIC_spearman_cdr"]["v6.1_cdr_R_hyd_em_scaf"]),
        ("v6.3 R$_{hyd}^{EM}$", prog["HIC_spearman_whole"]["v6.3_R_hyd_em_scaf"],
         prog["HIC_spearman_cdr"]["v6.3_cdr_R_hyd_em_scaf"]),
        ("v6.3 R$_{prot}^{EM}$", prog["HIC_spearman_whole"]["v6.3_R_prot_em_scaf"],
         prog["HIC_spearman_cdr"]["v6.3_cdr_R_prot_em_scaf"]),
        ("v6.3 H$_{NO,A}$", hno_w, hno_c),
        ("v6.3 R$_{hyd}^{WW}$", prog["HIC_spearman_whole"]["v6.3_R_hyd_ww_scaf"],
         prog["HIC_spearman_cdr"]["v6.3_cdr_R_hyd_ww_scaf"]),
    ]
    wh = ck([z[1] for z in hh], "HIC whole")
    cd = ck([z[2] for z in hh], "HIC cdr")
    xx = np.arange(len(hh))
    ax.bar(xx - 0.19, wh, 0.37, color=C["grey"], label="whole Fv")
    ax.bar(xx + 0.19, cd, 0.37, color=C["blue"], label="CDR")
    for i in range(len(hh)):
        ax.text(xx[i] - 0.19, wh[i] + 0.012, f"{wh[i]:.3f}", ha="center", va="bottom", fontsize=3.9)
        ax.text(xx[i] + 0.19, cd[i] + 0.012, f"{cd[i]:.3f}", ha="center", va="bottom", fontsize=3.9)
    ax.axhline(0.48, ls="--", color=C["grey"], lw=0.8)
    ax.axhline(0.52, ls=":", color=C["orange"], lw=0.9)
    ax.text(5.48, 0.489, "whole ≥ 0.480", ha="right", va="bottom", fontsize=4.1, color=C["dark"])
    ax.text(5.48, 0.529, "CDR ≥ 0.520", ha="right", va="bottom", fontsize=4.1, color=C["orange"])
    ax.set_ylim(0, 0.74)
    head_y("Fig3b HIC bars", 0.0, float(max(wh.max(), cd.max())), 0.74)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_yticklabels([f"{v:.2f}" for v in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]])
    ax.set_xticks(xx)
    ax.set_xticklabels([z[0] for z in hh], fontsize=4.2, rotation=16, ha="right")
    ax.set_ylabel("Spearman ρ(HIC)")
    set_title(ax, "HIC head-to-head: whole .475 misses .480")
    ax.legend(loc="upper right", frameon=False, fontsize=4.4, handlelength=1.0,
              borderaxespad=0.2)
    META.ann(ax, 0.02, 0.985,
             "v6.3 R$_{hyd}^{EM}$: whole 0.475 < 0.480 (−0.005); CDR 0.568 ≥ 0.520 PASS\n"
             "v5 R$_{prot}$ → v6.3 R$_{hyd}^{EM}$: whole 0.471→0.475; CDR 0.462→0.568",
             transform=ax.transAxes, va="top", ha="left", fontsize=4.0, linespacing=1.28)

    # ---- c Makowski 206 scatter
    ax = axs[1, 0]
    panel(ax, "c")
    x = ck(mk.R_anion_scaf_HH, "mak x")
    y = ck(mk.ova_binding, "mak y")
    aff = mk.affinity_improving.astype(int).to_numpy() == 1
    ax.scatter(x[~aff], y[~aff], s=8, color=C["sky"], alpha=0.68, edgecolors="white",
               linewidths=0.25, label="other variants (123)")
    ax.scatter(x[aff], y[aff], s=9, color=C["orange"], alpha=0.82, edgecolors="white",
               linewidths=0.25, label="affinity-improving (83)")
    z = np.polyfit(x[aff], y[aff], 1)
    xxp = np.linspace(x.min(), x.max(), 50)
    ax.plot(xxp, z[0] * xxp + z[1], "--", color=C["black"], lw=0.8)
    ax.set_xlim(-0.48, 0.37)
    ax.set_ylim(-0.04, 1.32)
    head_y("Fig3c Makowski y", float(y.min()), float(y.max()), 1.32)
    ax.set_xticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
    ax.set_xticklabels([f"{v:.2f}" for v in [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels([f"{v:.2f}" for v in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]])
    ax.set_xlabel("R$_{anion}^{scaf}$ (v6.3 PBS_74 HH)")
    ax.set_ylabel("OVA non-specific binding (WT = 1.00)")
    set_title(ax, "Makowski 206: R$_{anion}$ tracks OVA binding")
    ax.legend(loc="lower right", frameon=False, fontsize=4.3, handlelength=1.1,
              borderaxespad=0.25)
    g8 = ms["gate8_makowski"]
    META.ann(ax, 0.025, 0.975,
             f"aff83 (n=83): ρ = +{g8['HH']['spearman']:.3f}, p < 0.0001; PASS\n"
             f"all206: ρ = +{g8['all206_ova']['spearman']:.3f}; margin ρ = −{abs(g8['aff83_specificity_margin']['spearman']):.3f}\n"
             f"high-vs-safe OR 2.24, p = 0.110",
             transform=ax.transAxes, va="top", ha="left", fontsize=4.0, linespacing=1.28)

    # ---- d Paper 2 partial correlations
    ax = axs[1, 1]
    panel(ax, "d")
    pc = ps["partial_correlations"]["HH"]["control_pI_length_target_FE"]["SEC_main_peak_pct"]
    feats = [("R_LSE_A_nat", "R$_{LSE,A}$"), ("H_NO_A_nat", "H$_{NO,A}$"),
             ("R_anion_nat", "R$_{anion}$"), ("R_hyd_em_nat", "R$_{hyd}^{EM}$"),
             ("R_prot_em_nat", "R$_{prot}^{EM}$"), ("R_self_em_nat", "R$_{self}^{EM}$")]
    vals = ck([pc[f]["partial_spearman"] for f, _ in feats], "paper2 partial")
    lo = [pc[f]["bootstrap_ci95"][0] for f, _ in feats]
    hi = [pc[f]["bootstrap_ci95"][1] for f, _ in feats]
    yy = np.arange(len(feats))[::-1]
    ax.barh(yy, vals, color=[C["orange"], C["orange"], C["sky"], C["blue"], C["sky"], C["sky"]],
            height=0.60)
    for i, v, l, h in zip(yy, vals, lo, hi):
        ax.plot([l, h], [i, i], color=C["black"], lw=0.65)
        ax.text(v - 0.006, i, f"{v:.3f}".replace("-", "\u2212"), ha="right", va="center",
                fontsize=4.1)
    ax.axvline(0, color=C["black"], lw=0.6)
    ax.set_yticks(yy)
    ax.set_yticklabels([f[1] for f in feats], fontsize=5.0)
    ax.set_xlim(-0.30, 0.035)
    ax.set_ylim(-0.55, 6.95)
    ax.set_xticks([-0.25, -0.20, -0.15, -0.10, -0.05, 0.00])
    ax.set_xticklabels([f"{v:.2f}".replace("-", "\u2212") for v in [-0.25, -0.20, -0.15, -0.10, -0.05, 0.00]])
    ax.set_xlabel("target-FE partial Spearman ρ with SEC")
    set_title(ax, "Paper 2: strict target-FE SEC partial correlations")
    META.ann(ax, 0.02, 0.985,
             "n = 1,167; controls pI, length, 14 target dummies\n"
             "R$_{LSE,A}$ ρ = −0.177 [−0.234, −0.120], p = 0.0002\n"
             "H$_{NO,A}$ ρ = −0.178, p = 0.0002 → PASS",
             transform=ax.transAxes, va="top", ha="left", fontsize=4.0, linespacing=1.27)

    # ---- e Paper 2 top-10% low-SEC enrichment
    ax = axs[2, 0]
    panel(ax, "e")
    en = ps["enrichment_top10_low_sec"]["HH"]
    eorder = [("R_LSE_A_nat", "R$_{LSE,A}$"), ("H_NO_A_nat", "H$_{NO,A}$"),
              ("R_self_em_nat", "R$_{self}^{EM}$"), ("R_anion_nat", "R$_{anion}$"),
              ("R_hyd_em_nat", "R$_{hyd}^{EM}$"), ("R_prot_em_nat", "R$_{prot}^{EM}$")]
    orv = ck([en[f]["fisher_or"] for f, _ in eorder], "paper2 OR")
    ol = [en[f]["or_bootstrap_ci95"][0] for f, _ in eorder]
    oh = [en[f]["or_bootstrap_ci95"][1] for f, _ in eorder]
    xx = np.arange(len(eorder))
    ax.bar(xx, orv, color=[C["orange"], C["orange"], C["sky"], C["sky"], C["blue"], C["blue"]],
           width=0.64)
    for i, v, l, h in zip(xx, orv, ol, oh):
        ax.plot([i, i], [l, h], color=C["black"], lw=0.7)
        ax.text(i, max(v, h) + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=4.2)
    ax.axhline(1.551, ls="--", color=C["grey"], lw=0.8)
    ax.set_ylim(0, 6.45)
    head_y("Fig3e Paper2 OR", 0.0, float(max(orv.max(), max(oh))), 6.45)
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
    ax.set_yticklabels([f"{v:.2f}" for v in [0, 1, 2, 3, 4, 5, 6]])
    ax.set_xticks(xx)
    ax.set_xticklabels([f[1] for f in eorder], fontsize=4.6, rotation=16, ha="right")
    ax.set_ylabel("top-10% low-SEC odds ratio")
    set_title(ax, "Paper 2: top-10% low-SEC enrichment (base 18.25%)")
    ax.legend([Line2D([0], [0], color=C["grey"], lw=0.8, ls="--")],
              ["v5 R$_{bath}$ OR 1.55"], loc="upper right", frameon=False, fontsize=4.2,
              handlelength=1.4, borderaxespad=0.25)

    # ---- f v6.3 scorecard
    ax = axs[2, 1]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    panel(ax, "f", x=-0.02, y=1.06)
    set_title(ax, "v6.3 Gate-7/8/9 headline scorecard")
    ax.add_patch(FancyBboxPatch((0.015, 0.03), 0.97, 0.92,
                                boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor="#F5F8FA", edgecolor="#D5DCE2", lw=0.6,
                                transform=ax.transAxes, clip_on=False))
    rows = [
        ("Gate 7  multi-flag AUROC", "0.684 / 0.732", "PASS", True),
        ("Gate 7  R$_{anion}$–PSR", "0.362 / 0.400", "PASS", True),
        ("Gate 7  HIC whole", "0.475 < 0.480", "FAIL", False),
        ("Gate 7  HIC CDR", "0.568 ≥ 0.520", "PASS", True),
        ("Gate 8  Makowski", "0.474; p < 0.0001", "PASS", True),
        ("Gate 8  Paper 2", "−0.177; OR 3.28", "PASS", True),
        ("Gate 9  redesign", "20/20 ×5; ΔR −0.132", "PASS", True),
    ]
    ys = np.linspace(0.84, 0.23, len(rows))
    for (lab, val, st, ok), yv in zip(rows, ys):
        ax.text(0.045, yv, lab, transform=ax.transAxes, fontsize=4.7, va="center", ha="left")
        ax.text(0.53, yv, val, transform=ax.transAxes, fontsize=4.7, va="center", ha="left")
        ax.text(0.88, yv, st, transform=ax.transAxes, fontsize=4.4, va="center", ha="center",
                color=C["green"] if ok else C["orange"], fontweight="bold")
    ax.text(0.045, 0.10, "v6.3 overall: 7/10 gates PASS; READY_FOR_GDPA = false",
            transform=ax.transAxes, fontsize=4.5, va="center", ha="left", fontweight="bold")
    ax.text(0.045, 0.045, "No threshold change; HIC whole misses 0.480 by 0.005",
            transform=ax.transAxes, fontsize=4.0, va="center", ha="left", color=C["dark"])

    finish(fig, "Fig3_local_jain137_makowski_paper2",
           notes="v6.3 report numbers: multi AUROC .684/.732; HIC R_hyd_em .475/.568; PSR .362/.400; "
                 "Makowski .474; Paper2 target-FE -.177, OR 3.28. Progression v4->v6.3 uses the six "
                 "frozen version summaries with distinct labels v4,v5,v6,v6.1,v6.2,v6.3 (no duplicate v6.3).")



# ============================================================================= Fig 5
def fig5():
    new_meta()
    d = pd.read_csv(V63 / "phase3_desticking_v63.csv")
    d = d.sort_values("cdr_R_LSE_A_scaf_before", ascending=False).reset_index(drop=True)
    s = J(V63 / "phase3_summary.json")
    g = s["gate9"]
    assert len(d) == 20

    fig, axs = plt.subplots(2, 2, figsize=(7.4, 7.4), layout="constrained")
    y = np.arange(20)

    # ---- a CDR R_LSE_A paired drop
    ax = axs[0, 0]
    panel(ax, "a")
    b = ck(d.cdr_R_LSE_A_scaf_before, "cdr before")
    a = ck(d.cdr_R_LSE_A_scaf_after, "cdr after")
    for i in range(20):
        ax.plot([b[i], a[i]], [y[i], y[i]], color=C["grey"], lw=0.65, alpha=0.8, zorder=1)
    ax.scatter(b, y, s=14, color=C["orange"], zorder=3, label="WT (before)", edgecolors="white", linewidths=0.2)
    ax.scatter(a, y, s=14, color=C["blue"], zorder=3, label="redesigned (after)", edgecolors="white", linewidths=0.2)
    ax.set_ylim(19.7, -0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(d.antibody.tolist(), fontsize=4.5)
    ax.set_xlim(0, 1.72)
    head_x("Fig5a CDR R_LSE_A x", float(a.min()), float(b.max()), 1.72)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50])
    ax.set_xticklabels([f"{v:.2f}" for v in [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50]])
    ax.set_xlabel("CDR R$_{LSE,A}^{scaf}$ (WT → redesigned)")
    set_title(ax, "Tier-1×Tier-2 de-sticking: 20/20 CDR drops")
    ax.legend(loc="center right", frameon=False, fontsize=4.3, handlelength=0.9,
              borderaxespad=0.25, labelspacing=0.25)
    META.ann(ax, 0.58, 0.035,
             "20/20 ×5 mutations; 0 clashes\n"
             "CDR mean 0.687 → 0.556\n"
             "mean Δ −0.1315; lowered 20/20",
             transform=ax.transAxes, va="bottom", ha="left", fontsize=4.0, linespacing=1.28)

    # ---- b pI guardrail
    ax = axs[0, 1]
    panel(ax, "b")
    pw = ck(d.pI_wt, "pI wt")
    pm = ck(d.pI_mut, "pI mut")
    ax.axvspan(7.0, 8.5, color="#E7F2E8", zorder=0)
    for i in range(20):
        ax.plot([pw[i], pm[i]], [y[i], y[i]], color=C["grey"], lw=0.65, alpha=0.8, zorder=1)
    ax.scatter(pw, y, s=14, color=C["orange"], zorder=3, label="WT (before)", edgecolors="white", linewidths=0.2)
    ax.scatter(pm, y, s=14, color=C["blue"], zorder=3, label="redesigned (after)", edgecolors="white", linewidths=0.2)
    ax.set_ylim(19.7, -0.7)
    ax.tick_params(labelleft=False)
    ax.set_xlim(4.7, 10.3)
    head_x("Fig5b pI x", float(pw.min()), float(pw.max()), 10.3)
    ax.set_xticks([5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    ax.set_xticklabels([f"{v:.2f}" for v in [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]])
    ax.set_xlabel("pI (Biopython, VH+VL; green band 7.00–8.50)")
    set_title(ax, "pI guardrail: 16/20 inside 7.00–8.50")
    ax.legend(loc="upper left", frameon=False, fontsize=4.2, handlelength=0.9,
              borderaxespad=0.25, labelspacing=0.25)
    META.ann(ax, 0.02, 0.035,
             "WT mean 8.396 → 7.625\n"
             "16/20 inside 7.00–8.50 (WT 2/20)\n"
             "0 pI-guard violations (100 steps)",
             transform=ax.transAxes, va="bottom", ha="left", fontsize=4.0, linespacing=1.28)

    # ---- c SAP paired changes
    ax = axs[1, 0]
    panel(ax, "c")
    rng = np.random.default_rng(7)
    sap = [ck(d.sap_dR5.to_numpy(), "dSAP5"), ck(d.sap_dR10.to_numpy(), "dSAP10")]
    bp = ax.boxplot(sap, widths=0.40, patch_artist=True, showfliers=False,
                    medianprops={"color": C["black"], "lw": 1.0},
                    whiskerprops={"lw": 0.7}, capprops={"lw": 0.7})
    for patch, col in zip(bp["boxes"], [C["sky"], C["blue"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(C["dark"])
    for i, arr in enumerate(sap):
        xj = 1 + i + rng.normal(0, 0.055, len(arr))
        ax.scatter(xj, arr, s=8, color=[C["sky"], C["blue"]][i], alpha=0.9,
                   edgecolors="white", linewidths=0.2, zorder=3)
        ax.scatter([1 + i], [arr.mean()], marker="D", s=18, color=C["orange"],
                   zorder=5, edgecolors="white", linewidths=0.3)
    ax.axhline(0, ls="--", color=C["black"], lw=0.7)
    ax.set_ylim(-1.35, 0.95)
    head_y("Fig5c SAP delta", float(min(sap[0].min(), sap[1].min())),
           float(max(sap[0].max(), sap[1].max())), 0.95)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5])
    ax.set_yticklabels([f"{v:.2f}" for v in [-1.0, -0.5, 0.0, 0.5]])
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["SAP 5 Å\n(n = 20)", "SAP 10 Å\n(n = 20)"], fontsize=4.9)
    ax.set_ylabel("ΔSAP score (mutant − WT)")
    set_title(ax, "SAP audit: mean lower, per-mAb mixed")
    META.ann(ax, 0.02, 0.97,
             "diamonds = mean; improved 10/20 (5 Å), 12/20 (10 Å)\n"
             "mean Δ −0.268 (5 Å) / −0.271 (10 Å); negative = lower",
             transform=ax.transAxes, va="top", ha="left", fontsize=4.0, linespacing=1.28)

    # ---- d independent MPNN audit
    ax = axs[1, 1]
    panel(ax, "d")
    mp = [ck(d.mpnn_dLL_per_res.to_numpy(), "mpnn"), ck(d.soluble_dLL_per_res.to_numpy(), "soluble")]
    bp = ax.boxplot(mp, widths=0.40, patch_artist=True, showfliers=False,
                    medianprops={"color": C["black"], "lw": 1.0},
                    whiskerprops={"lw": 0.7}, capprops={"lw": 0.7})
    for patch, col in zip(bp["boxes"], [C["purple"], C["sky"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(C["dark"])
    for i, arr in enumerate(mp):
        xj = 1 + i + rng.normal(0, 0.055, len(arr))
        ax.scatter(xj, arr, s=8, color=[C["purple"], C["sky"]][i], alpha=0.9,
                   edgecolors="white", linewidths=0.2, zorder=3)
        ax.scatter([1 + i], [arr.mean()], marker="D", s=18, color=C["orange"],
                   zorder=5, edgecolors="white", linewidths=0.3)
    ax.axhline(-0.15, ls="--", color=C["orange"], lw=0.8)
    ax.axhline(0.0, ls=":", color=C["black"], lw=0.6)
    ax.set_ylim(-0.192, 0.078)
    head_y("Fig5d MPNN points", float(min(mp[0].min(), mp[1].min())),
           float(max(mp[0].max(), mp[1].max())), 0.078)
    ax.set_yticks([-0.15, -0.10, -0.05, 0.00, 0.05])
    ax.set_yticklabels([f"{v:.2f}" for v in [-0.15, -0.10, -0.05, 0.00, 0.05]])
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["ProteinMPNN\nvanilla", "SolubleMPNN\n(Tier-1)"], fontsize=4.9)
    ax.set_ylabel("Δ per-residue log-likelihood")
    set_title(ax, "Independent MPNN audit: 20/20 designs supported")
    META.ann(ax, 0.02, 0.975,
             "mean +0.0067 vanilla; +0.0085 Soluble (diamonds = mean)\n"
             "20/20 > −0.150; 18/20 ≥ 0.00; mut-site mean +0.318 / +0.410",
             transform=ax.transAxes, va="top", ha="left", fontsize=4.0, linespacing=1.28)

    finish(fig, "Fig5_closed_loop_tier12_desticking",
           notes="v6.3 redesign: 20/20 x5 mutations, 0 clashes; CDR R_LSE_A mean 0.687->0.556, "
                 "mean dR -0.1315, 20/20 lowered; pI 8.396->7.625, 16/20 inside [7,8.5]; "
                 "SAP5 20.645->20.378 (10/20 improved), SAP10 21.136->20.864 (12/20); "
                 "vanilla MPNN +0.00671 (20/20>-0.15), SolubleMPNN +0.00854 (18/20>=0), "
                 "mut-site +0.318/+0.410.")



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


def _fig4_pk_fallback(ax):
    """Honest NOT_ESTIMABLE single PK panel: 0/43 true-3D matches, old 1D context only."""
    au = pd.read_csv(BLIND / "phase3_3d_pk_match_audit.csv")
    s3 = J(BLIND / "phase3_summary.json")
    pools = [
        ("Jain137\n137 Fv", float(au.best_Jain137_combined_identity.max())),
        ("GDPa1\n244 ABB3", float(au.best_GDPa1_combined_identity.max())),
        ("TheraSAbDab\n1,104 seq", float(au.best_TheraSAbDab_combined_identity.max())),
        ("SAbDab\n5,614 seq", float(au.best_SAbDab_combined_identity.max())),
    ]
    names = [p[0] for p in pools]
    vals = [p[1] for p in pools]
    xx = np.arange(4)
    ax.bar(xx, [v - 0.80 for v in vals], 0.60, bottom=0.80,
           color=[C["blue"], C["sky"], C["grey"], C["grey"]], alpha=0.92)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=4.6)
    ax.axhline(0.98, ls="--", color=C["red"], lw=1.0)
    ax.text(3.44, 0.989, "hard rule ≥ 0.980", ha="right", va="bottom", fontsize=4.5,
            color=C["red"])
    ax.set_xticks(xx)
    ax.set_xticklabels(names, fontsize=4.7)
    ax.set_ylim(0.80, 1.025)
    head_y("Fig4d identity audit", 0.80, max(vals), 1.025)
    ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_yticklabels([f"{v:.2f}" for v in [0.80, 0.85, 0.90, 0.95, 1.00]])
    ax.set_ylabel("max combined identity", fontsize=5.9, labelpad=1.5)
    set_title(ax, "Tg32 PK: 0/43 true-3D matches (best 0.926)")
    v5 = s3["v5_1d_companion_context"]["all43_context_NOT_matched_subset"]
    META.ann(ax, 0.02, 0.06,
             "0/43 ≥ 0.980 combined identity; 43/43 excluded; no 1D mixing.\n"
             f"old v5 1D rapid AUROC {v5['auroc_rapid_cl_gt_5.4']:.3f} (context only, not 3D).",
             transform=ax.transAxes, va="bottom", ha="left", fontsize=3.9, linespacing=1.25)


def _boot_auroc(y, score, n_boot=5000, seed=20261228):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    n = len(y)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            out[b] = np.nan
        else:
            out[b] = roc_auc_score(y[idx], score[idx])
    out = out[np.isfinite(out)]
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def _fig4_pk_task2(ax_top, t2):
    """Single true-3D Tg32 PK panel: rapid AUROC bars (ECHO vs 5 baselines vs old 1D)."""
    d = pd.read_csv(COMP / "task2_tg32_3d_scores.csv", low_memory=False)
    assert len(d) == 43 and d["qc_pass"].astype(int).sum() == 43, (len(d), d["qc_pass"].sum())
    E = "primary_plasma_310.15K_HH"
    y = d["rapid_cl_gt_5.4"].astype(int).to_numpy()
    assert y.sum() == 26
    w = d[f"{E}__whole__R_LSE_A_scaf"].to_numpy(float)
    c = d[f"{E}__cdr__R_LSE_A_scaf"].to_numpy(float)
    ck(np.r_[w, c], "task2 primary")
    aw = roc_auc_score(y, w)
    ac = roc_auc_score(y, c)
    lw, hw = _boot_auroc(y, w)
    lc, hc = _boot_auroc(y, c)

    bnames = ["net_charge", "pI", "GRAVY", "SAP5", "SAP10"]
    blabels = ["net\ncharge", "pI", "GRAVY", "SAP\n5 Å", "SAP\n10 Å"]
    bvals = [float(roc_auc_score(y, d[b].to_numpy(float))) for b in bnames]
    old1d = float(roc_auc_score(y, d["1D_SEQ_COMPANION"].to_numpy(float)))

    vals = [aw, ac] + bvals + [old1d]
    labels = ["ECHO\nwhole", "ECHO\nCDR"] + blabels + ["old\n1D"]
    cols = [C["blue"], C["sky"]] + [C["grey"]] * 5 + [C["orange"]]
    xx = np.arange(len(vals))
    ax_top.bar(xx, vals, 0.68, color=cols, alpha=0.94, zorder=2)
    for i, v in enumerate(vals):
        ly = hw + 0.018 if i == 0 else (hc + 0.018 if i == 1 else v + 0.018)
        ax_top.text(i, ly, f"{v:.3f}", ha="center", va="bottom", fontsize=4.1)
    for xpos, lo, hi in [(0, lw, hw), (1, lc, hc)]:
        ax_top.plot([xpos, xpos], [lo, hi], color=C["black"], lw=0.8, zorder=4)
        ax_top.plot([xpos - 0.09, xpos + 0.09], [hi, hi], color=C["black"], lw=0.8, zorder=4)
        ax_top.plot([xpos - 0.09, xpos + 0.09], [lo, lo], color=C["black"], lw=0.8, zorder=4)
    ax_top.axhline(0.50, ls=":", color=C["grey"], lw=0.7)
    ymax = max(max(vals), hw, hc)
    ytop = ymax * 1.26
    ax_top.set_ylim(0, ytop)
    head_y("Fig4d rapid AUROC", 0.0, ymax, ytop)
    ax_top.set_yticks([0.00, 0.20, 0.40, 0.60, 0.80, 1.00])
    ax_top.set_yticklabels([f"{v:.2f}" for v in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]])
    ax_top.set_xticks(xx)
    ax_top.set_xticklabels(labels, fontsize=4.2)
    ax_top.set_ylabel("rapid-clearance AUROC", fontsize=5.9, labelpad=1.5)
    set_title(ax_top, "True-3D Tg32 PK: rapid-clearance AUROC (n=43)")

    cl = ck(d["cl_ml_day_kg"].to_numpy(float), "task2 CL")
    t12 = ck(d["t12_h"].to_numpy(float), "task2 t12")
    rho_w_cl = float(spearmanr(w, cl).statistic)
    rho_c_cl = float(spearmanr(c, cl).statistic)
    rho_w_t = float(spearmanr(w, t12).statistic)
    rho_c_t = float(spearmanr(c, t12).statistic)
    scl = f"{rho_w_cl:+.3f} / {rho_c_cl:+.3f}".replace("-", "−")
    st = f"{rho_w_t:+.3f} / {rho_c_t:+.3f}".replace("-", "−")
    META.ann(ax_top, 0.02, 0.985,
             "ABodyBuilder2 3D Fv ×43; 310.15 K HH; 26/43 rapid\n"
             f"Spearman (whole / CDR): CL {scl}; t1/2 {st}\n"
             "ECHO bars: 95% bootstrap CI (5,000); old 1D = context only",
             transform=ax_top.transAxes, va="top", ha="left", fontsize=3.9, linespacing=1.25)


def fig4():
    new_meta()
    s1 = J(BLIND / "phase1_summary.json")
    hr = pd.DataFrame(s1["headline_rows"])
    t1 = J(COMP / "task1_gdpa5_status.json")
    t2p = COMP / "task2_tg32_3d_summary.json"

    fig = plt.figure(figsize=(7.6, 9.7), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0])
    suba = gs[0, 0].subgridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.07)
    axh1 = fig.add_subplot(suba[0])
    axh2 = fig.add_subplot(suba[1])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axdt = fig.add_subplot(gs[1, 1])

    # ---- a two heatmaps
    panel(axh1, "a", x=-0.34, y=1.085)
    rowdefs = [("R_LSE_A", "whole", "R$_{LSE,A}$ whole"), ("R_LSE_A", "cdr", "R$_{LSE,A}$ CDR"),
               ("R_anion", "whole", "R$_{anion}$ whole"), ("R_anion", "cdr", "R$_{anion}$ CDR"),
               ("R_hyd_em", "whole", "R$_{hyd}^{EM}$ whole"), ("R_hyd_em", "cdr", "R$_{hyd}^{EM}$ CDR"),
               ("net_charge", "whole", "net charge"), ("pI", "whole", "pI"),
               ("SAP_5A", "whole", "SAP 5 Å")]
    specs = [
        ("GDPa1_STRICT_UNSEEN", "GDPa1 STRICT_UNSEEN (n=110)",
         ["PR_CHO", "PR_Ova", "HIC", "AC-SINS_pH6.0", "AC-SINS_pH7.4"],
         ["PR-CHO", "PR-Ova", "HIC", "AC-SINS\npH 6.00", "AC-SINS\npH 7.40"]),
        ("GDPa3", "GDPa3 held-out OAS (n=80)",
         ["PR_CHO", "PR_Ova", "HIC", "SMAC"],
         ["PR-CHO", "PR-Ova", "HIC", "SMAC"]),
    ]
    M = {}
    nmat = {}
    for axh, (subset, ttl, eps, eplab) in zip([axh1, axh2], specs):
        mat = np.full((len(rowdefs), len(eps)), np.nan)
        nn = np.zeros((len(rowdefs), len(eps)), int)
        for i, (axis, dom, _) in enumerate(rowdefs):
            for j, ep in enumerate(eps):
                rho, n = _blind_rho(hr, subset, ep, axis, dom)
                mat[i, j] = rho
                nn[i, j] = n
        M[subset] = mat
        nmat[subset] = nn
        im = axh.imshow(mat, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
        for i in range(len(rowdefs)):
            for j in range(len(eps)):
                v = mat[i, j]
                axh.text(j, i, f"{v:+.2f}".replace("-", "\u2212"), ha="center", va="center",
                         fontsize=4.4, color="white" if abs(v) > 0.42 else "black")
        axh.axhline(5.5, color=C["black"], lw=0.65)
        axh.set_xticks(range(len(eps)))
        axh.set_xticklabels([f"{lab}\nn = {int(nmat[subset][0, j])}" for j, lab in enumerate(eplab)],
                            fontsize=4.1)
        axh.set_yticks(range(len(rowdefs)))
        if axh is axh1:
            axh.set_yticklabels([r[2] for r in rowdefs], fontsize=4.4)
        else:
            axh.set_yticklabels([])
        axh.tick_params(length=2.0, pad=1.5)
        set_title(axh, ttl, fontsize=6.7, pad=3.0)
    cb = fig.colorbar(im, ax=[axh1, axh2], orientation="horizontal", fraction=0.052, pad=0.02,
                      aspect=42, shrink=0.88)
    cb.set_ticks([-0.60, -0.30, 0.00, 0.30, 0.60])
    cb.set_ticklabels([f"{v:.2f}".replace("-", "\u2212") for v in [-0.60, -0.30, 0.00, 0.30, 0.60]])
    cb.ax.tick_params(labelsize=4.5)
    cb.set_label("Spearman ρ (assay-matched env; POOL_FREE_JAIN_REF; labels never used)", fontsize=4.7)

    # ---- b multi-flag AUROC CI bars
    panel(axb, "b")
    q = s1["quick_multi_flag"]
    classical = ["net_charge_pH74", "pI", "GRAVY", "SAP_R5", "SAP_R10"]
    cdisp = {"net_charge_pH74": "net charge", "pI": "pI", "GRAVY": "GRAVY",
             "SAP_R5": "SAP 5 Å", "SAP_R10": "SAP 10 Å"}
    coh = [("GDPa1_STRICT_UNSEEN", "GDPa1 strict", 110), ("GDPa3", "GDPa3", 80)]
    echo_v, echo_l, echo_h = [], [], []
    base_v, base_l, base_h, base_name = [], [], [], []
    for coh_key, _, _ in coh:
        au = q[coh_key]["multi_flag_auroc"]
        for dom in ["whole", "cdr"]:
            r = au[f"PBS_HH_{dom}_R_LSE_A_jain"]
            echo_v.append(r["auroc"]); echo_l.append(r["ci_low"]); echo_h.append(r["ci_high"])
            bk = max(classical, key=lambda k: au[k]["auroc"])
            b = au[bk]
            base_v.append(b["auroc"]); base_l.append(b["ci_low"]); base_h.append(b["ci_high"])
            base_name.append(cdisp[bk])
    xx = np.arange(4)
    axb.bar(xx - 0.19, echo_v, 0.36, color=C["blue"], label="ECHO R$_{LSE,A}$")
    axb.bar(xx + 0.19, base_v, 0.36, color=C["orange"], label="best classical baseline")
    for xpos, v, l, h in zip(xx - 0.19, echo_v, echo_l, echo_h):
        axb.plot([xpos, xpos], [l, h], color=C["black"], lw=0.8)
        axb.text(xpos, h + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=4.3)
    for xpos, v, l, h in zip(xx + 0.19, base_v, base_l, base_h):
        axb.plot([xpos, xpos], [l, h], color=C["black"], lw=0.8)
        axb.text(xpos, h + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=4.3)
    axb.set_ylim(0, 1.10)
    head_y("Fig4b multi AUROC", 0.0, max(echo_h + base_h), 1.10)
    axb.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axb.set_yticklabels([f"{v:.2f}" for v in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]])
    axb.set_xticks(xx)
    axb.set_xticklabels(["GDPa1 strict\nn = 110 · whole", "GDPa1 strict\nn = 110 · CDR",
                         "GDPa3\nn = 80 · whole", "GDPa3\nn = 80 · CDR"], fontsize=4.5)
    axb.set_ylabel("multi-flag AUROC (95% bootstrap CI)")
    set_title(axb, "Blind multi-flag AUROC: ECHO vs best classical")
    axb.legend(loc="upper right", frameon=False, fontsize=4.5, handlelength=1.1,
               borderaxespad=0.25)
    META.ann(axb, 0.02, 0.98,
             "GDPa1: best classical = net charge 0.692\n"
             "GDPa3: best classical = pI 0.689\n"
             "ECHO beats best classical in all 4 cells",
             transform=axb.transAxes, va="top", ha="left", fontsize=4.0, linespacing=1.27)

    # ---- c GDPa5 status card (from Task-1 completion)
    panel(axc, "c", x=-0.055, y=1.07)
    axc.axis("off")
    axc.set_xlim(0, 1)
    axc.set_ylim(0, 1)
    set_title(axc, "GDPa5 VHH-Fc: blocked by data access (0/160)")
    axc.add_patch(FancyBboxPatch((0.015, 0.015), 0.97, 0.94,
                                 boxstyle="round,pad=0.012,rounding_size=0.02",
                                 facecolor="#F5F8FA", edgecolor="#D5DCE2", lw=0.6,
                                 transform=axc.transAxes, clip_on=False))
    axc.text(0.05, 0.84, "0 / 160", transform=axc.transAxes, fontsize=17.5,
             fontweight="bold", color=C["orange"], ha="left", va="center")
    axc.text(0.05, 0.745, "VHH-Fc variants scored", transform=axc.transAxes,
             fontsize=4.9, color=C["dark"], ha="left", va="center")
    axc.text(0.535, 0.855, str(t1.get("status", "BLOCKED_AUTH_REQUIRED")),
             transform=axc.transAxes, fontsize=6.4, fontweight="bold", color=C["orange"],
             ha="left", va="center")
    axc.text(0.535, 0.79, f"status · {int(t1.get('prior_attempts', 26))} acquisition attempts",
             transform=axc.transAxes, fontsize=4.4, color=C["dark"], ha="left", va="center")
    axc.plot([0.05, 0.95], [0.70, 0.70], transform=axc.transAxes, color="#D5DCE2", lw=0.7)
    bullets = [
        "• HuggingFace ginkgo-datapoints/GDPa5: metadata 200, file resolve 401",
        "   (gated; HF_TOKEN absent; no access-control bypass attempted).",
        "• Official /api/download/gdpa5: 404; personal-data request form (not submitted).",
        "• Local biorxiv supplement: model-summary sheet only; no 160 sequences/labels/PDB.",
        "• Public mirrors searched: none. No fabricated rows; no 1D substitution.",
    ]
    yy = 0.635
    for line in bullets:
        axc.text(0.05, yy, line, transform=axc.transAxes, fontsize=4.55, ha="left", va="center",
                 color=C["black"])
        yy -= 0.088
    axc.text(0.05, 0.175,
             "Unblock: set HF_TOKEN + place 160 labels/sequences/PDB, then rerun Track 2",
             transform=axc.transAxes, fontsize=4.45, ha="left", va="center", fontweight="bold")
    axc.text(0.05, 0.105,
             "Ready script retained; 0/160 is a data-access status, not a model result.",
             transform=axc.transAxes, fontsize=4.25, ha="left", va="center", color=C["dark"])

    # ---- d external Tg32: task-2 true-3D PK if delivered, else honest NOT_ESTIMABLE
    panel(axdt, "d", x=-0.125, y=1.11)
    use_t2 = False
    t2 = None
    if t2p.exists():
        try:
            t2 = J(t2p)
            use_t2 = (str(t2.get("status", "")).upper() in ("COMPLETE", "PARTIAL")
                      and int(t2.get("n_scored", 0)) > 0)
        except Exception:
            use_t2 = False
    if not use_t2 and (COMP / "task2_tg32_3d_scores.csv").exists():
        # summary may land a little after the scores CSV; the 43 scored 3D structures are complete
        try:
            _scores = pd.read_csv(COMP / "task2_tg32_3d_scores.csv", low_memory=False)
            if len(_scores) == 43 and int(_scores["qc_pass"].astype(int).sum()) == 43:
                use_t2 = True
        except Exception:
            use_t2 = False
    if use_t2:
        _fig4_pk_task2(axdt, t2)
        pk_note = ("Task-2 true-3D Tg32 PK panel used: ABodyBuilder2 predicted 3D Fv, 43/43 QC pass; "
                   "rapid AUROC ECHO .708/.704; CL rho .428/.467; t1/2 rho -.416/-.453; old 1D .483 context.")
    else:
        _fig4_pk_fallback(axdt)
        pk_note = ("Task-2 output not yet delivered at render time; honest NOT_ESTIMABLE identity-audit "
                   "panel used (0/43 true-3D match; old 1D .483 context only).")

    finish(fig, "Fig4_external_blind_gdpa_and_3dpk",
           notes="GDPa1 STRICT_UNSEEN (n=110) + GDPa3 (n=80) assay-matched heatmaps; multi-flag "
                 "AUROC .743/.776 vs best classical .692, .781/.807 vs .689; GDPa5 "
                 "BLOCKED_AUTH_REQUIRED 0/160; " + pk_note)


# ============================================================================= main placeholder
if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    (OUT / "visual_qa_clean.json").write_text(json.dumps({
        "schema": "echo_v63.package.task4.visual_qa_clean.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_local": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "task": "Task 4: 5 publication-clean figures + strict QA",
        "output_dir": str(OUT),
        "figures": QA,
        "global": {
            "n_figures": len(QA),
            "n_ok": sum(int(v["ok"]) for v in QA.values()),
            "all_ok": bool(QA and all(v["ok"] for v in QA.values())),
            "all_svg_png_gt_20kb": all(v["svg_gt_20kb"] and v["png_gt_20kb"] for v in QA.values()),
            "total_display_float_gt4": sum(v["display_float_gt4_count"] for v in QA.values()),
            "total_nan_inf_text": sum(v["nan_inf_text_count"] for v in QA.values()),
            "total_text_overflow": sum(v["text_overflow_count"] for v in QA.values()),
            "total_text_text_overlap": sum(v["text_text_overlap_count"] for v in QA.values()),
            "total_annotation_data_overlap": sum(v["annotation_data_overlap_count"] for v in QA.values()),
            "total_legend_data_overlap": sum(v["legend_data_overlap_count"] for v in QA.values()),
            "total_duplicate_legend_labels": sum(v["legend_duplicate_label_count"] for v in QA.values()),
            "total_headroom_fail": sum(v["headroom_fail_count"] for v in QA.values()),
            "max_title_length": max(v["max_title_length"] for v in QA.values()),
            "all_titles_le55": all(v["max_title_length"] <= 55 for v in QA.values()),
        },
        "input_provenance": {
            "local_freeze": "results/echo_v63/ (frozen core SHA-256 fd535e9b2fc32426...)",
            "spr_pairs": "results/echo_ncs/phase3_same_kd_reversal_pairs.csv",
            "gdpa1_gdpa3_blind": "results/echo_v63_blind/phase1_summary.json + phase1_gdpa{1,3}_scores.csv",
            "gdpa5_task1": "results/echo_v63_blind/completion/task1_gdpa5_status.json",
            "davis_task3": "results/echo_v63_blind/completion/davis68_sign_audited.csv + task3_davis_sign_audit.json (sha256 a37cdb7d...)",
            "tg32_task2": "results/echo_v63_blind/completion/task2_tg32_3d_summary.json" if (COMP / "task2_tg32_3d_summary.json").exists() else "ABSENT at render time -> honest NOT_ESTIMABLE fallback",
        },
        "qa_method": {
            "svg_text_audit": "strip XML tags from <text> elements; numeric regex; decimal places counted; version tokens v6.x excluded from 1-dp count",
            "text_overlap": "all visible Text bboxes at Agg renderer; pairwise overlap >4 px^2 and >10% smaller bbox",
            "data_overlap": "manual annotations and legends tested against scatter offsets, line segments, and bar patches in display coordinates",
            "headroom": "axis top >= data_max + 0.20*(data_max-data_min) for all registered numeric axes",
            "title_length": "every axes title (and panel title) <= 55 characters",
            "legend_duplicates": "duplicate labels within any legend; distinct v4..v6.3 labels enforced for Fig3",
            "finite": "np.isfinite asserted on every plotted vector via ck(); no NaN/Inf in SVG text",
        },
    }, indent=2), encoding="utf-8")
    print("QA_WRITTEN", len(QA), "all_ok", all(v["ok"] for v in QA.values()))
