"""Fig. 3: transfer against the share of nodes outside the training range, data efficiency and computing time.
Input: results/figdata_bridge.json."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, MaxNLocator
from figstyle import *

setup(17)
HERE = os.path.dirname(os.path.abspath(__file__))
FD = json.load(open(os.environ["FIGDATA"]))
OUT = os.environ.get("FIGOUT", os.path.join(HERE, "out"))
META = FD["meta"]
W, H = 16.0 * FIG_SCALE, 9.4 * FIG_SCALE
fig = plt.figure(figsize=(W, H))
TRC = {"ds20": "#C2410C", "ds100": "#1D4ED8"}
FAMM = {"syn": "o", "texas": "s", "real": "^"}
LAB = {"ds20": "20", "ds100": "100", "texas": "TX", "spain": "ES", "gb": "GB", "france": "FR", "germany": "DE"}
fam = lambda t: "syn" if t in ("ds20", "ds100") else ("texas" if t == "texas" else "real")

# (a) advantage of SwingGNN-T against the share outside the training range
axa = fig.add_axes([0.100, 0.100, 0.300, 0.830])
axa.axhline(0, color=MUTED, lw=1.6, ls=(0, (4, 3)), zorder=1)
OFF = {("ds20", "gb"): (8, -14, "left"), ("ds100", "gb"): (-8, -16, "right"), ("ds100", "ds100"): (-9, 6, "right"),
       ("ds20", "ds20"): (9, -16, "left"), ("ds100", "spain"): (8, -14, "left"), ("ds100", "germany"): (-9, 2, "right"),
       ("ds100", "texas"): (0, 10, "center"), ("ds20", "ds100"): (-10, 5, "right"), ("ds100", "france"): (8, 4, "left")}
for p in FD["share_pairs"]:
    x, y = 100 * p["share"], p["d"]
    axa.scatter([x], [y], s=190, marker=FAMM[fam(p["tgt"])], color=TRC[p["tr"]], ec="white", lw=1.6, zorder=4)
    dx, dy, ha = OFF.get((p["tr"], p["tgt"]), (9, 4, "left"))
    axa.annotate(LAB[p["tgt"]], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=15, color=TRC[p["tr"]], ha=ha,
                 fontweight="bold")
axa.set_xlabel("target nodes outside the training range (%)", fontsize=16)
axa.set_ylabel(r"$R^2$(SwingGNN-T) $-$ $R^2$(SwingGNN)", fontsize=16)
axa.set_xlim(-4, 48); axa.margins(y=0.08)
style_axes(axa, "y")
axa.legend(handles=[Line2D([0], [0], ls="", marker="o", color=TRC["ds20"], ms=12, label="20-node training"),
                    Line2D([0], [0], ls="", marker="o", color=TRC["ds100"], ms=12, label="100-node training"),
                    Line2D([0], [0], ls="", marker="o", mfc="white", mec=INK2, mew=2, ms=11, label="synthetic test grids"),
                    Line2D([0], [0], ls="", marker="s", mfc="white", mec=INK2, mew=2, ms=11, label="Texas grid"),
                    Line2D([0], [0], ls="", marker="^", mfc="white", mec=INK2, mew=2, ms=11, label="European grids")],
           loc="upper left", fontsize=15, handletextpad=0.3, labelspacing=0.3, borderaxespad=0.2)

# (b)(c)(d) data efficiency (fixed-length protocol, 20-node training)
LC = FD["lc"]; NS = sorted(int(n) for n in LC)
LCM = ["Final", "DBGNN+onecycle", "PNA", "GraphConv+int-pd", "XGB-int", "ResGatedGCN", "TAG"]
LCC = {m: MCOL[m] for m in LCM}
axes_lc = []
for k, (s, t) in enumerate([("tr20ev20", "20→20"), ("tr20ev100", "20→100"), ("tr20evTexas", "20→TX")]):
    ax = fig.add_axes([0.530 + k * 0.163, 0.655, 0.110, 0.275])
    for m in LCM:
        xs, ys, ss = [], [], []
        for n in NS:
            r = LC[str(n)].get(m, {}).get(s)
            if r: xs.append(n); ys.append(r["r2"]); ss.append(r["r2_std"])
        if not xs: continue
        xs, ys, ss = map(np.array, (xs, ys, ss))
        lw = 4.0 if m == "Final" else 2.8
        ax.fill_between(xs, ys - ss, ys + ss, color=LCC[m], alpha=0.18 if m == "Final" else 0.06, lw=0, zorder=2)
        ln, = ax.plot(xs, ys, color=LCC[m], lw=lw, marker="o", ms=8.5 if m == "Final" else 6.5, mec="white", mew=1.3,
                      zorder=5 if m == "Final" else 3)
        if m == "Final": ours_glow(ln)
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator([250, 1000, 7000])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["250", "1,000", "7,000"]); ax.set_xlim(220, 8000)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    if k == 0: ax.set_ylabel(r"test $R^2$", fontsize=16)
    ax.set_xlabel("training grids", fontsize=16)
    style_axes(ax, "y"); ax._t = t; axes_lc.append(ax)
fig.legend(handles=[Line2D([0], [0], color=LCC[m], lw=4.5 if m == "Final" else 3.2, marker="o", ms=8, mec="white",
                           label=META[m][0]) for m in ["Final", "DBGNN+onecycle", "GraphConv+int-pd", "XGB-int", "ResGatedGCN", "PNA", "TAG"]],
           loc="center", bbox_to_anchor=(0.735, 0.493), ncol=3, fontsize=15, handlelength=1.2, columnspacing=1.4, handletextpad=0.5,
           labelspacing=0.3, borderaxespad=0)

# (e) computing time against grid size
SC = FD["scaling_curve"]
axe = fig.add_axes([0.582, 0.090, 0.403, 0.285])
dn = sorted(int(k.split("_")[1]) for k in SC if k.startswith("dense"))
sn = sorted(int(k.split("_")[1]) for k in SC if k.startswith("sparse"))
topo = lambda v: sum(t for a, t in v["stages_s"].items() if a in ("resistances (L)", "tree structure", "local, flow and resistance aggregates"))
series = [("dense, all encodings", dn, [SC[f"dense_{n}"]["total_s"] for n in dn], SLATE, "s", (0, (4, 2))),
          ("sparse, all encodings", sn, [SC[f"sparse_{n}"]["total_s"] for n in sn], TEAL, "o", "-"),
          ("sparse, topological encodings", sn, [topo(SC[f"sparse_{n}"]) for n in sn], OURS2, "^", "-"),
          ("network", sn, [SC[f"sparse_{n}"]["network_s"] for n in sn], OURS, "D", (0, (1.5, 1.5)))]
for lab, x, y, c, m, ls in series:
    axe.plot(x, y, ls=ls, marker=m, ms=8, color=c, lw=3.0, mec="white", mew=1.2, label=lab, zorder=3)
LBL = {"dense, all encodings": ("dense", 2000, -8, 12, "right"), "sparse, all encodings": ("sparse", 20000, 0, 12, "center"),
       "sparse, topological encodings": ("sparse, topological", 50000, 0, 12, "center"), "network": ("network", 50000, 0, -28, "center")}
for lab, x, y, c, m, ls in series:
    txt, xx, dx, dy, ha = LBL[lab]
    axe.annotate(txt, (xx, y[x.index(xx)]), xytext=(dx, dy), textcoords="offset points", fontsize=15, color=c, ha=ha, fontweight="bold")
axe.scatter([1910], [FD["profile_texas"]["total_s"]], marker="*", s=420, color=SLATE, ec="white", lw=1.2, zorder=5)
axe.scatter([1910], [FD["scaling_texas"]["k1024_h6"]["total_s"]], marker="*", s=420, color=TEAL, ec="white", lw=1.2, zorder=5)
axe.annotate("Texas", (1910, FD["scaling_texas"]["k1024_h6"]["total_s"]), xytext=(12, -14), textcoords="offset points", fontsize=15,
             ha="left", color=INK2)
axe.set_xscale("log"); axe.set_yscale("log")
axe.xaxis.set_major_locator(FixedLocator([1e3, 1e4, 1e5])); axe.xaxis.set_minor_locator(NullLocator())
axe.set_xticklabels(["1,000", "10,000", "100,000"]); axe.set_xlim(800, 1.3e5)
tk = [(0.01, "10 ms"), (1.0, "1 s"), (60.0, "1 min"), (900.0, "15 min")]
axe.yaxis.set_major_locator(FixedLocator([v for v, _ in tk])); axe.yaxis.set_minor_locator(NullLocator())
axe.set_yticklabels([l for _, l in tk]); axe.set_ylim(0.008, 3000)
axe.set_xlabel("nodes", fontsize=16); axe.set_ylabel("time per grid", fontsize=16)
style_axes(axe, "y")

ptitle(fig, axa, "a", "When each encoding set transfers", y_override=0.945, x_override=0.012)
for ax, l in zip(axes_lc, "bcd"):
    ptitle(fig, ax, l, ax._t, y_override=0.945)
ptitle(fig, axe, "e", "Computing time", y_override=0.393, x_override=0.468)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig3_transfer.png"), dpi=300)
fig.savefig(os.path.join(OUT, "fig3_transfer.pdf"))
print("saved")
