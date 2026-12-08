"""Common figure style and figure audit for Figs. 2-4.

Paper items: Figs. 2-4 (format of the figures).

Figures are drawn directly at final size (single column 84 mm, full width 174 mm), black and white
(line styles and sparse markers; grey only for reference lines), without a title inside the figure.
save_figure() audits the figure (point size of every text element, thinnest line, text overflow and
overlap, evaluated with the matplotlib renderer), writes the vector PDF and a 600 dpi PNG to figures/.
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.text import Text

from repo_paths import FIGURE_DIR

MM = 1 / 25.4
W1, W2 = 84 * MM, 174 * MM
FS_LAB, FS_TICK, FS_LEG, FS_PANEL = 9.0, 8.5, 8.0, 9.0
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": FS_LAB,
    "axes.labelsize": FS_LAB, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_LEG, "legend.frameon": False, "legend.handlelength": 3.0,
    "axes.linewidth": 0.7, "lines.linewidth": 1.0, "lines.markersize": 3.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "pdf.fonttype": 42, "savefig.dpi": 600,
})
INF = 1e8   # "infinite" slip length
# Six distinguishable black-and-white styles
STY = [dict(ls="-", marker=None, mfc="white"),
       dict(ls="--", marker="o", mfc="white"),
       dict(ls="-.", marker="s", mfc="white"),
       dict(ls=":", marker="^", mfc="white", lw=1.2),
       dict(ls=(0, (7, 2)), marker="D", mfc="white"),
       dict(ls=(0, (4, 1.5, 1, 1.5, 1, 1.5)), marker="v", mfc="k")]


def plot_family(ax, x, ys, labels, every=0.2):
    for i, (y, lab) in enumerate(zip(ys, labels)):
        st = STY[i % len(STY)]
        ax.plot(x, y, color="k", ls=st["ls"], lw=st.get("lw", 1.0), marker=st["marker"],
                markevery=(0.03 + 0.035 * i, every), mfc=st["mfc"], mew=0.7, label=lab)


def panel_letter(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=FS_PANEL, pad=3)


def slip_label(sym, v):
    return rf"${sym}=\infty$" if v >= INF else rf"${sym}={v:g}$"


def audit(fig, name):
    """Text point sizes, line widths, overflow and overlap at final size; prints one summary line."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    drawn_ticks, all_ticks = set(), set()
    for a_ in fig.axes:
        for axis in (a_.xaxis, a_.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                all_ticks.update({id(tk.label1), id(tk.label2)})
            if not a_.axison:
                continue
            for tk in axis._update_ticks():
                for lb in (tk.label1, tk.label2):
                    if lb.get_visible():
                        drawn_ticks.add(id(lb))
    texts = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if id(t) in all_ticks and id(t) not in drawn_ticks:
            continue
        try:
            bb = t.get_window_extent(rend)
        except Exception:
            continue
        if bb.width <= 0:
            continue
        texts.append((t, bb))
    fsz = [t.get_fontsize() for t, _ in texts]
    overflow = [t.get_text() for t, bb in texts
                if bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5]
    overlap = []
    for (t1, b1), (t2, b2) in itertools.combinations(texts, 2):
        if b1.overlaps(b2):
            ov_w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            ov_h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ov_w > 1.0 and ov_h > 1.0:
                overlap.append((t1.get_text()[:25], t2.get_text()[:25]))
    lws = [l.get_linewidth() for l in fig.findobj(Line2D)
           if l.get_visible() and l.get_linestyle() not in ("None", "", " ") and l.get_linewidth() > 0
           and len(l.get_xdata()) > 1]
    w, h = fig.get_size_inches() / MM
    print(f"  audit {name}: {w:.1f} x {h:.1f} mm | {len(texts)} text items, base size {min(fsz):.1f}-{max(fsz):.1f} pt "
          f"| thinnest line {min(lws):.2f} pt | overflowing {len(overflow)} | overlapping pairs {len(overlap)}")
    for c in overlap:
        print(f"      overlap: {c}")
    for c in overflow:
        print(f"      overflow: {c!r}")


def save_figure(fig, name):
    audit(fig, name)
    fig.savefig(FIGURE_DIR / f"{name}.pdf")
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=600)
    plt.close(fig)
    print(f"written: figures/{name}.pdf + .png")


def pdf_check(name):
    """Page size and text span sizes of the written PDF (PyMuPDF)."""
    import pymupdf
    doc = pymupdf.open(str(FIGURE_DIR / f"{name}.pdf"))
    pg = doc[0]
    sz = [round(sp["size"], 2) for b in pg.get_text("dict")["blocks"] for ln in b.get("lines", [])
          for sp in ln["spans"] if sp["text"].strip()]
    sz = np.array(sz) if sz else np.array([np.nan])
    w, h = pg.rect.width / 72 * 25.4, pg.rect.height / 72 * 25.4
    print(f"  pdf check {name}.pdf: {w:.1f} x {h:.1f} mm | {len(sz)} spans, smallest {np.nanmin(sz):.2f} pt, "
          f"spans below 7.9 pt (sub/superscripts included): {int(np.sum(sz < 7.9))}")
    doc.close()
