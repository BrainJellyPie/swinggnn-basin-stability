"""Common style of the figures: font, colours, colour maps and drawing helpers."""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import matplotlib.patheffects as pe

import os
FIG_SCALE = float(os.environ.get("FIG_SCALE", "0.84"))   # canvas scale; printed width is fixed
TEXTWIDTH_IN = 7.16
INK = "#0B1020"; INK2 = "#334155"; MUTED = "#64748B"; GRID = "#E2E8F0"; CANVAS = "#FFFFFF"

# colours
OURS = "#6D28D9"          # SwingGNN
OURS2 = "#C026D3"         # SwingGNN-T
TEAL = "#0D9488"; CYAN = "#06B6D4"; SKY = "#0EA5E9"; BLUE = "#2563EB"; INDIGO = "#4338CA"
AMBER = "#F59E0B"; ORANGE = "#F97316"; CORAL = "#F43F5E"; ROSE = "#E11D48"; LIME = "#65A30D"; SLATE = "#475569"

# family colours for baselines
FAM = {"ours": OURS, "enc-gnn": "#2563EB", "p-gnn": "#0D9488", "classic": "#F59E0B", "official": "#94A3B8",
       "published": "#E11D48"}

CM_STAB = LinearSegmentedColormap.from_list("stab", ["#F43F5E", "#FB923C", "#FDE68A", "#5EEAD4", "#0D9488", "#134E4A"])
CM_ERR = LinearSegmentedColormap.from_list("err", ["#F8FAFC", "#C4B5FD", "#7C3AED", "#3B0764"])
CM_DIV = LinearSegmentedColormap.from_list("div", ["#0E7490", "#22D3EE", "#F8FAFC", "#E879F9", "#86198F"])
CM_PHASE = LinearSegmentedColormap.from_list("phase", ["#1D4ED8", "#38BDF8", "#F1F5F9", "#FB923C", "#C2410C"])
CM_HEAT = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", "#EDE9FE", "#C4B5FD", "#8B5CF6", "#5B21B6", "#2E1065"])


def setup(base=17):
    mpl.rcParams.update({
        "font.family": "Inter", "font.size": base, "font.weight": "regular",
        "mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:bold", "mathtext.sf": "Inter", "mathtext.fallback": "stixsans",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 1.4, "axes.titleweight": "bold",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 1.3, "ytick.major.width": 1.3,
        "xtick.major.size": 5, "ytick.major.size": 5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 100, "axes.unicode_minus": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.axisbelow": True,
    })


def grad_img(c1, c2, n=256, direction="h"):
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    t = np.linspace(0, 1, n)
    g = a[None, :] * (1 - t[:, None]) + b[None, :] * t[:, None]
    return g[None, :, :] if direction == "h" else g[:, None, :][::-1]


def shadow(ax, x, y, w, h, r=0.18, dx=0.05, dy=-0.07, layers=7, alpha=0.035, z=1):
    for k in range(layers):
        p = 0.012 * k
        ax.add_patch(FancyBboxPatch((x + dx - p, y + dy - p), w + 2 * p, h + 2 * p,
                                    boxstyle=f"round,pad=0,rounding_size={r + p}", fc="#0F172A", ec="none",
                                    alpha=alpha, zorder=z))


def card(ax, x, y, w, h, c1="#FFFFFF", c2="#F5F3FF", r=0.18, ec="#E2E8F0", lw=1.2, z=2, shade=True, direction="v"):
    if shade: shadow(ax, x, y, w, h, r, z=z - 0.5)
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec=ec, lw=lw, zorder=z + 0.2)
    ax.add_patch(patch)
    im = ax.imshow(grad_img(c1, c2, direction=direction), extent=(x, x + w, y, y + h), aspect="auto", zorder=z,
                   interpolation="bicubic")
    im.set_clip_path(patch)
    return patch


def pill(ax, x, y, w, h, c1, c2, text="", fs=18, color="white", weight="bold", z=4, r=None, ha="center", tx=None, **kw):
    r = h / 2 if r is None else r
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec="none", zorder=z + 0.1)
    ax.add_patch(patch)
    im = ax.imshow(grad_img(c1, c2), extent=(x, x + w, y, y + h), aspect="auto", zorder=z, interpolation="bicubic")
    im.set_clip_path(patch)
    if text:
        ax.text(x + w / 2 if tx is None else tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color,
                fontweight=weight, zorder=z + 0.3, **kw)
    return patch


def panel_label(fig, ax, s, dx=-0.0, dy=0.0, fs=24, x=None, y=None):
    """subfigure label placed in figure coordinates OUTSIDE the plotting area (top-left of the axes bounding box)."""
    bb = ax.get_position()
    fig.text((bb.x0 if x is None else x) + dx, (bb.y1 if y is None else y) + dy, s, fontsize=fs, fontweight="bold",
             color=INK, ha="left", va="bottom")


def soft_grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=1.1, zorder=0)


def glow_text(ax, x, y, s, **kw):
    t = ax.text(x, y, s, **kw)
    t.set_path_effects([pe.withStroke(linewidth=4, foreground="white")])
    return t


def gradient_bar(ax, x0, x1, y, h, c1, c2, z=3, horizontal=True, alpha=1.0):
    """bar with a left->right gradient, rounded ends via clip."""
    if horizontal:
        x, w = min(x0, x1), abs(x1 - x0)
        patch = FancyBboxPatch((x, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={min(h / 2, w / 2 + 1e-9)}",
                               fc="none", ec="none", transform=ax.transData, zorder=z + 0.1)
        ax.add_patch(patch)
        im = ax.imshow(grad_img(c1, c2), extent=(x, x + w, y - h / 2, y + h / 2), aspect="auto", zorder=z,
                       interpolation="bicubic", alpha=alpha)
        im.set_clip_path(patch)
    return patch


def ptitle(fig, ax, letter, title, pad=0.012, fs=19, x_override=None, color=INK, y_override=None):
    """'(a) Title' left-aligned with the axes' outer extent (tick labels included), above the plotting area."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb = ax.get_tightbbox(r).transformed(fig.transFigure.inverted())
    pos = ax.get_position()
    x = bb.x0 if x_override is None else x_override
    y = pos.y1 + pad if y_override is None else y_override
    t = fig.text(x, y, f"({letter})", fontsize=fs + 1, fontweight="black", color=color, ha="left", va="bottom")
    w = t.get_window_extent(r).transformed(fig.transFigure.inverted()).width
    fig.text(x + w + 0.006 * 16 / fig.get_figwidth(), y, title, fontsize=fs, fontweight="bold", color=INK, ha="left", va="bottom")


def style_axes(ax, grid="y"):
    ax.tick_params(labelsize=15.5, length=5, width=1.2)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_linewidth(1.3); ax.spines[sp].set_color("#94A3B8")
    if grid: soft_grid(ax, grid)


def ours_glow(line, color=OURS):
    line.set_path_effects([pe.Stroke(linewidth=line.get_linewidth() + 7, foreground=color, alpha=0.18), pe.Normal()])


def rbar(ax, x0, x1, y, h, c1, c2, z=3, ec="none", lw=0, ls="-", fc=None, radius_in=0.06):
    """horizontal bar with true circular rounded ends (radius in inches) and a left->right gradient fill.
    Axis limits must already be set."""
    fig = ax.figure
    bb = ax.get_position(); W_in, H_in = bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ux = (xl[1] - xl[0]) / W_in; uy = abs(yl[1] - yl[0]) / H_in          # data units per inch
    x, w = min(x0, x1), abs(x1 - x0)
    r = min(radius_in, h / uy / 2, w / ux / 2 + 1e-9) * ux
    patch = FancyBboxPatch((x, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=uy / ux,
                           fc="none" if fc is None else fc, ec=ec, lw=lw, ls=ls, zorder=z + 0.1)
    ax.add_patch(patch)
    if fc is None:
        im = ax.imshow(grad_img(c1, c2), extent=(x, x + w, y - h / 2, y + h / 2), aspect="auto", zorder=z,
                       interpolation="bicubic")
        im.set_clip_path(patch)
        ax.set_xlim(xl); ax.set_ylim(yl)
    return patch


def place_labels(ax, pts, labels, colors, fs=13.5, avoid=None, radii=(0.16, 0.30, 0.46), weight=None, z=8):
    """greedy non-overlapping label placement around points (display-space boxes)."""
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer()
    P = ax.transData.transform(np.asarray(pts, float))
    occupied = [(*(p - 9), *(p + 9)) for p in P]
    if avoid is not None:
        for p in ax.transData.transform(np.asarray(avoid, float)): occupied.append((*(p - 6), *(p + 6)))
    axbb = ax.get_window_extent(r)
    dpi = fig.dpi
    out = []
    dirs = [(1, 0), (1, 0.6), (1, -0.6), (-1, 0), (-1, 0.6), (-1, -0.6), (0, 1), (0, -1)]
    for k, (p, lab, c) in enumerate(zip(P, labels, colors)):
        t = ax.text(0, 0, lab, fontsize=fs, color=c, fontweight=(weight[k] if weight else "regular"), zorder=z)
        bb = t.get_window_extent(r); w, h = bb.width, bb.height
        best, bscore = None, 1e18
        for rad in radii:
            for dx, dy in dirs:
                cx, cy = p[0] + dx * rad * dpi, p[1] + dy * rad * dpi
                x0 = cx if dx > 0 else (cx - w if dx < 0 else cx - w / 2)
                y0 = cy - h / 2 if dy == 0 else (cy if dy > 0 else cy - h)
                box = (x0, y0, x0 + w, y0 + h)
                ov = sum(max(0, min(box[2], o[2]) - max(box[0], o[0])) * max(0, min(box[3], o[3]) - max(box[1], o[1])) for o in occupied)
                out_pen = 0 if (box[0] >= axbb.x0 + 2 and box[2] <= axbb.x1 - 2 and box[1] >= axbb.y0 + 2 and box[3] <= axbb.y1 - 2) else 1e7
                score = ov + out_pen + rad * 30
                if score < bscore: best, bscore = (box, cx, cy, dx, dy), score
        box, cx, cy, dx, dy = best
        xy = ax.transData.inverted().transform((box[0], box[1]))
        t.set_position(xy); t.set_ha("left"); t.set_va("bottom")
        occupied.append(box); out.append(t)
    return out


# fixed colour per method, shared by every figure
MCOL = {"Final": OURS, "Final-noOP": OURS2, "GraphConv+int-pd": "#2563EB", "GraphConv+int": "#38BDF8", "TAG+int": "#1E3A8A",
        "DBGNN+onecycle": "#0D9488", "ResGatedGCN": "#65A30D", "PNA": "#475569", "TAG": "#A1A1AA", "GraphConv": "#94A3B8",
        "XGB-int": "#F59E0B", "LGBM-int": "#EA580C", "LGBM-official": "#B45309", "GIN": "#A3A3A3", "GCN": "#A8A29E",
        "Cheb": "#78716C", "TAGNet-official": "#57534E", "Ridge-phys": "#CA8A04", "MLP1-official": "#D6D3D1",
        "LinReg-official": "#E7E5E4"}


def clean_arrow(ax, p0, p1, lw=3.0, color="#000", head_len=0.14, head_w=0.12, z=8, alpha=1.0, gap0=0.0, gap1=0.0):
    """straight arrow in data units (1 unit = 1 inch on the method canvas): round-capped shaft + filled triangular head,
    so the head size does not depend on the shaft width and the tip lands exactly on p1 (minus gap1)."""
    from matplotlib.patches import Polygon
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0); nrm = np.array([-u[1], u[0]])
    a, tip = p0 + gap0 * u, p1 - gap1 * u
    base = tip - head_len * u
    ax.plot([a[0], base[0] + 0.02 * u[0]], [a[1], base[1] + 0.02 * u[1]], color=color, lw=lw, solid_capstyle="round",
            zorder=z, alpha=alpha)
    ax.add_patch(Polygon([tip, base + nrm * head_w / 2, base - nrm * head_w / 2], closed=True, fc=color, ec=color,
                         lw=0.8, joinstyle="miter", zorder=z + 0.05, alpha=alpha))


# plain tick numbers on linear axes
from matplotlib.ticker import Formatter as _Formatter


class PlainTicks(_Formatter):
    """Same number of decimals for every tick of an axis (the fewest that show all ticks exactly); zero as 0."""
    def set_locs(self, locs):
        self.locs = list(locs); vis = [v for v in self.locs if abs(v) > 1e-12]
        self.dec = 0
        for d in range(7):
            if all(abs(round(v, d) - v) < 1e-9 for v in vis):
                self.dec = d; break
        else:
            self.dec = 6

    def __call__(self, v, pos=None):
        if abs(v) < 1e-12:
            return "0"
        return f"{v:.{getattr(self, 'dec', 2)}f}".replace("-", "\u2212")


def tidy_numbers(fig):
    """Replace default linear-axis tick labels by plain numbers with a common number of decimals per axis."""
    from matplotlib.ticker import ScalarFormatter
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "linear" and type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(PlainTicks())


import matplotlib.figure as _mfig
if not getattr(_mfig.Figure.savefig, "_tidy", False):
    _orig_savefig = _mfig.Figure.savefig

    def _savefig_tidy(self, *a, **k):
        tidy_numbers(self)
        return _orig_savefig(self, *a, **k)
    _savefig_tidy._tidy = True
    _mfig.Figure.savefig = _savefig_tidy
