"""Fig. 5: errors on the Texas grid (maps, node classes, predicted against true values). Input: analysis/figdata.json."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import Normalize, LogNorm
from matplotlib.cm import ScalarMappable
from figstyle import *

setup(17)
HERE = os.path.dirname(os.path.abspath(__file__))
FD = json.load(open(os.environ["FIGDATA"]))
OUT = os.environ.get("FIGOUT", os.path.join(HERE, "out"))
META, MAIN = FD["meta"], FD["main"]
TX = FD["texas"]; XY = np.array(TX["xy"]); EDG = np.array(TX["edges"]); Y = np.array(TX["y"])
S_MAP = "tr100evTexas"
PR = {m: np.array(v) for m, v in TX["pred"][S_MAP].items()}
r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
BEST = "DBGNN+onecycle"

W, H = 16.0 * FIG_SCALE, 9.5 * FIG_SCALE
fig = plt.figure(figsize=(W, H))

# (a)-(d) Texas maps
xmin, ymin = XY.min(0); xmax, ymax = XY.max(0)
asp = (ymax - ymin) / (xmax - xmin)
mw = 0.236; mh = mw * W / H * asp
maps = []
err_o = np.abs(PR["Final"] - Y); err_b = np.abs(PR[BEST] - Y) if BEST else err_o
emax = np.quantile(np.r_[err_o, err_b], 0.995)
SLO = np.floor(np.quantile(Y, 0.01) * 10) / 10
panels = [("Monte Carlo SNBS", Y, CM_STAB, Normalize(SLO, 1)),
          ("SwingGNN, 100→TX", PR["Final"], CM_STAB, Normalize(SLO, 1)),
          ("|error|, SwingGNN", err_o, CM_ERR, Normalize(0, emax)),
          (f"|error|, {META[BEST][0]}" if BEST else "", err_b, CM_ERR, Normalize(0, emax))]
for k, (t, v, cm, nrm) in enumerate(panels):
    ax = fig.add_axes([0.010 + k * 0.2475, 0.942 - mh, mw, mh])
    ax.add_collection(LineCollection(XY[EDG], colors="#CBD5E1", lw=0.9, zorder=1))
    order = np.argsort(v) if cm is CM_ERR else np.argsort(-v)
    sz = 14 + (44 * np.clip(v[order] / emax, 0, 1) if cm is CM_ERR else 0)
    ax.scatter(XY[order, 0], XY[order, 1], c=v[order], cmap=cm, norm=nrm, s=sz, lw=0, zorder=3)
    ax.set_xlim(xmin - 0.01, xmax + 0.01); ax.set_ylim(ymin - 0.01, ymax + 0.01); ax.set_aspect("equal"); ax.axis("off")
    if cm is CM_ERR:
        ax.text(0.0, 0.0, f"MAE {v.mean():.3f}", transform=ax.transAxes, ha="left", va="bottom", fontsize=16,
                fontweight="bold", color=OURS if k == 2 else INK2)
    if k == 1:
        ax.text(0.0, 0.0, rf"$R^2$ = {r2(Y, v):.3f}", transform=ax.transAxes, ha="left", va="bottom", fontsize=16,
                fontweight="bold", color=OURS)
    ax._t = t; maps.append(ax)
# shared colourbars under map pairs
for k, (cm, nrm, lab) in enumerate([(CM_STAB, Normalize(SLO, 1), "SNBS"), (CM_ERR, Normalize(0, emax), "|error|")]):
    cax = fig.add_axes([0.082 + k * 0.495, maps[0].get_position().y0 - 0.046, 0.395, 0.022])
    cb = fig.colorbar(ScalarMappable(nrm, cm), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=15, length=0, pad=4)
    cb.ax.xaxis.set_major_locator(MaxNLocator(5))
    cax.text(-0.015, 0.5, lab, transform=cax.transAxes, ha="right", va="center", fontsize=16, color=INK)

# (e)(f) node-class errors
CL = ["bulk", "root", "inner tree", "proper leaf", "sprout"]
CLL = ["bulk", "root", "inner", "leaf", "sprout"]
axes_cls = []
for k, (s, t) in enumerate([("tr100ev100", "Classes, 100→100"), ("tr100evTexas", "Classes, 100→TX")]):
    C = FD["classes"][s]
    ms = ["Final", "Final-noOP", "DBGNN+onecycle"]
    ms = [m for m in ms if m in C["mae"]]
    CLk = [c for c in CL if C["counts"][c] >= 20]; CLLk = [n for n, c in zip(CLL, CL) if C["counts"][c] >= 20]
    ax = fig.add_axes([0.072, 0.100, 0.222, 0.335] if k == 0 else [0.352, 0.100, 0.150, 0.335])
    bw = 0.8 / len(ms)
    for i, m in enumerate(ms):
        vals = [C["mae"][m].get(c, np.nan) for c in CLk]
        xs = np.arange(len(CLk)) + (i - (len(ms) - 1) / 2) * bw
        ax.bar(xs, vals, width=bw * 0.9, color=MCOL.get(m, SLATE), zorder=3, ec="white", lw=0,
               label=META[m][0])
    tot = sum(C["counts"].values())
    ax.set_xticks(range(len(CLk)))
    ax.set_xticklabels([f"{n}\n{100 * C['counts'][c] / tot:.0f}%" for n, c in zip(CLLk, CLk)], fontsize=15.5, linespacing=1.05)
    for tl in ax.get_xticklabels(): tl.set_color(INK)
    if k == 0: ax.set_ylabel("MAE", fontsize=16)
    style_axes(ax, "y"); ax.yaxis.set_major_locator(MaxNLocator(4)); ax.tick_params(axis="x", length=0)
    ax._t = t; ax._ms = ms; axes_cls.append(ax)
allm = []
for ax in axes_cls:
    for m in ax._ms:
        if m not in allm: allm.append(m)
fig.legend(handles=[Line2D([0], [0], color=MCOL.get(m, SLATE), lw=9, label=META[m][0]) for m in allm],
           loc="center", bbox_to_anchor=(0.287, 0.472), ncol=len(allm), fontsize=15, handlelength=1.0, columnspacing=0.9,
           borderaxespad=0)

# (g)(h) predicted vs true density (20 -> 100)
SC = FD["scatter"]["tr20ev100"]; ys = np.array(SC["y"])
sc_m = ["Final-noOP", "DBGNN+onecycle"]
axes_sc = []
for k, m in enumerate(sc_m):
    ax = fig.add_axes([0.594 + k * 0.196, 0.100, 0.186, 0.335])
    p = np.array(SC["pred"][m])
    ax.hexbin(ys, p, gridsize=34, extent=(0, 1, 0, 1), cmap=CM_HEAT if m.startswith("Final") else
              plt.matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#FFFFFF", "#CCFBF1", "#5EEAD4", "#0F766E", "#042F2E"]),
              bins="log", mincnt=1, linewidths=0)
    ax.plot([0, 1], [0, 1], color=INK, lw=2.0, ls=(0, (4, 3)))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_anchor("S")
    ax.set_xticks([0.25, 0.5, 0.75, 1]); ax.set_yticks([0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0.25", "0.50", "0.75", "1.00"]); ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel("true SNBS", fontsize=16)
    if k == 0: ax.set_ylabel("predicted", fontsize=16)
    else: ax.set_yticklabels([])
    ax.text(0.97, 0.03, rf"$R^2$ = {MAIN[m]['tr20ev100']['r2']:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=15, linespacing=1.1,
            fontweight="bold", color=MCOL.get(m, INK))
    style_axes(ax, None); ax._t = META[m][0].split(" (")[0] + ", 20→100"; axes_sc.append(ax)

for ax, l in zip(maps, "abcd"): ptitle(fig, ax, l, ax._t, pad=0.006, fs=18)
YB = 0.508
ptitle(fig, axes_cls[0], "e", axes_cls[0]._t, y_override=YB, x_override=0.012)
ptitle(fig, axes_cls[1], "f", axes_cls[1]._t, y_override=YB)
ptitle(fig, axes_sc[0], "g", axes_sc[0]._t, y_override=YB)
ptitle(fig, axes_sc[1], "h", axes_sc[1]._t, y_override=YB)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig5_texas.png"), dpi=300)
fig.savefig(os.path.join(OUT, "fig5_texas.pdf"))
print("saved")
