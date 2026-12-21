"""Fig. 2: benchmark under the convergence protocol. Input: results/figdata_bridge.json."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter, FixedLocator, NullLocator
from figstyle import *

setup(17)
HERE = os.path.dirname(os.path.abspath(__file__))
FD = json.load(open(os.environ["FIGDATA"]))
OUT = os.environ.get("FIGOUT", os.path.join(HERE, "out"))
META, MAIN, PUB, SET = FD["meta"], FD["main"], FD["published"], FD["settings"]
SLAB = {"tr20ev20": "20→20", "tr100ev100": "100→100", "tr20ev100": "20→100", "tr20evTexas": "20→TX", "tr100evTexas": "100→TX"}
FAMC = {"ours": (OURS2, OURS), "enc-gnn": ("#BFDBFE", "#1D4ED8"), "p-gnn": ("#A7F3D0", "#0F766E")}
OURSC = {"Final": OURS, "Final-noOP": OURS2}
RANK = sorted([m for m in MAIN if "avg_r2" in MAIN[m]], key=lambda m: -MAIN[m]["avg_r2"])

W, H = 16.0 * FIG_SCALE, 9.65 * FIG_SCALE
fig = plt.figure(figsize=(W, H))

# (a) mean R2 over the five settings
rows = [(m, MAIN[m]["avg_r2"], MAIN[m].get("avg_r2_std", 0), META.get(m, (m, "p-gnn"))) for m in RANK]
for name, v in PUB.items():
    if all(x is not None for x in v): rows.append((name, np.mean(v) / 100, 0.0, (name, "published")))
rows.sort(key=lambda t: t[1])
axa = fig.add_axes([0.218, 0.226, 0.172, 0.716])
xmin = 0.0
axa.set_xlim(xmin, max(r[1] for r in rows) + 0.17); axa.set_ylim(-0.6, len(rows) - 0.4)
for i, (m, v, sd, (lab, fam)) in enumerate(rows):
    if fam == "published":
        rbar(axa, xmin, v, i, 0.66, None, None, fc="white", ec=ROSE, lw=2.2, ls=(0, (3, 2)))
    elif fam == "ours":
        rbar(axa, xmin, v, i, 0.84, OURSC[m], OURSC[m])
    else:
        rbar(axa, xmin, v, i, 0.70, *FAMC[fam])
    if sd > 0 and fam != "published": axa.plot([max(v - sd, xmin), v + sd], [i, i], color=INK, lw=2.4, zorder=6, solid_capstyle="round")
    axa.text(v + 0.012 + (sd if fam != "published" else 0), i, f"{v:.3f}", va="center", ha="left",
             fontsize=15 if fam != "ours" else 16.5, color=ROSE if fam == "published" else (OURSC.get(m, INK) if fam == "ours" else INK),
             fontweight="bold" if fam == "ours" else "regular", zorder=6)
axa.set_yticks(range(len(rows))); axa.set_yticklabels([r[3][0] for r in rows], fontsize=15)
for tl, r in zip(axa.get_yticklabels(), rows):
    fam = r[3][1]
    tl.set_color(OURSC.get(r[0], INK) if fam == "ours" else (ROSE if fam == "published" else INK))
    if fam == "ours": tl.set_fontweight("bold"); tl.set_fontsize(16.5)
    if fam == "published": tl.set_style("italic")
axa.set_xlabel(r"mean $R^2$ over the five settings", fontsize=16)
style_axes(axa, "x"); axa.tick_params(axis="y", length=0); axa.spines["left"].set_visible(False)
axa.set_xticks([0, 0.25, 0.5, 0.75]); axa.set_xticklabels(["0", "0.25", "0.50", "0.75"])
leg = [Line2D([0], [0], color=OURS, lw=10, label="ours"), Line2D([0], [0], color=FAMC["enc-gnn"][1], lw=10, label="GNN + our encodings"),
       Line2D([0], [0], color=FAMC["p-gnn"][1], lw=10, label="power-only GNN"),
       Rectangle((0, 0), 1, 1, fc="white", ec=ROSE, ls=(0, (3, 2)), lw=2.0, label="published results")]
fig.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.012, 0.004), fontsize=15, ncol=2, handlelength=1.2,
           columnspacing=1.2, labelspacing=0.30, borderaxespad=0, handletextpad=0.5)

# (b) per-setting heat map, trained models + published
rr = RANK
pubrows = ["TAGNet (published)", "ArmaNet (published)", "DBGNN (published)"]
M = np.array([[MAIN[m][s]["r2"] for s in SET] for m in rr] + [[(np.nan if v is None else v / 100) for v in PUB[p]] for p in pubrows])
labels = [META[m][0] for m in rr] + pubrows
axb = fig.add_axes([0.598, 0.543, 0.216, 0.324])
vmin, vmax = np.nanmin(M) - 0.08, np.nanmax(M)
axb.imshow(np.ma.masked_invalid(M), cmap=CM_HEAT, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
best = np.nanargmax(M[:len(rr)], 0)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        if np.isnan(v):
            axb.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#F8FAFC", ec="#CBD5E1", hatch="////", lw=0))
            axb.text(j, i, "n/a", ha="center", va="center", fontsize=15, color=MUTED); continue
        tc = "white" if (v - vmin) / (vmax - vmin) > 0.55 else INK
        axb.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=14.2, color=tc)
        if i < len(rr) and best[j] == i:
            axb.add_patch(Rectangle((j - 0.46, i - 0.43), 0.92, 0.86, fc="none", ec="#FDE047", lw=2.8, zorder=6))
axb.axhline(len(rr) - 0.5, color="white", lw=6)
axb.set_xticks([])
TRTE = {"tr20ev20": ("20", "20"), "tr100ev100": ("100", "100"), "tr20ev100": ("20", "100"), "tr20evTexas": ("20", "TX"),
        "tr100evTexas": ("100", "TX")}
for j, s_ in enumerate(SET):
    axb.text(j, -2.12, TRTE[s_][0], ha="center", va="center", fontsize=15.5, color=INK2, clip_on=False)
    axb.text(j, -1.06, TRTE[s_][1], ha="center", va="center", fontsize=15.5, color=INK, fontweight="bold", clip_on=False)
axb.text(-0.62, -2.12, "train", ha="right", va="center", fontsize=15.5, color=MUTED, style="italic", clip_on=False)
axb.text(-0.62, -1.06, "test", ha="right", va="center", fontsize=15.5, color=MUTED, style="italic", clip_on=False)
axb.set_ylim(len(labels) - 0.5, -0.5)
axb.set_yticks(range(len(labels))); axb.set_yticklabels(labels, fontsize=15)
for k, tl in enumerate(axb.get_yticklabels()):
    if k < len(rr) and rr[k] in OURSC: tl.set_color(OURSC[rr[k]]); tl.set_fontweight("bold")
    if k >= len(rr): tl.set_color(ROSE); tl.set_style("italic")
axb.tick_params(length=0)
for sp in axb.spines.values(): sp.set_visible(False)

# (c) paired bootstrap of both SwingGNN variants against two baselines
CMP = [("Final", "DBGNN+onecycle"), ("Final-noOP", "DBGNN+onecycle"), ("Final", "TAG+int"), ("Final-noOP", "TAG+int")]
CMP = [(r, b) for r, b in CMP if any(b in FD["boot2"].get(s, {}).get(r, {}) for s in SET)]
axc = fig.add_axes([0.896, 0.543, 0.090, 0.324])
for j in range(5):
    if j % 2 == 0: axc.axhspan(j - 0.5, j + 0.5, color="#F5F3FF", zorder=0, lw=0)
allD = []
for j, s in enumerate(SET):
    for k, (r, b) in enumerate(CMP):
        d = FD["boot2"].get(s, {}).get(r, {}).get(b)
        if d is None: continue
        y = j + (k - (len(CMP) - 1) / 2) * 0.20; allD.append(d)
        mk = "o" if b == "DBGNN+onecycle" else "s"
        axc.plot([d["lo"], d["hi"]], [y, y], color=OURSC[r], lw=3.8, solid_capstyle="round", zorder=3)
        axc.scatter([d["mean"]], [y], s=80, marker=mk, color=OURSC[r], ec="white", lw=1.4, zorder=4)
axc.axvline(0, color=INK2, lw=2.0, ls=(0, (4, 3)), zorder=2)
axc.set_yticks(range(5)); axc.set_yticklabels([SLAB[s] for s in SET], fontsize=15); axc.set_ylim(4.55, -0.55)
axc.set_xlabel(r"$\Delta R^2$", fontsize=15.5)
style_axes(axc, "x"); axc.tick_params(axis="y", length=0)
if allD:
    lo_, hi_ = min(d["lo"] for d in allD), max(d["hi"] for d in allD)
    pad_ = 0.06 * (hi_ - lo_); axc.set_xlim(min(lo_ - pad_, -0.02), hi_ + pad_)
axc.xaxis.set_major_locator(MaxNLocator(2, steps=[1, 2, 5, 10]))
axc.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "0" if abs(v) < 1e-9 else f"{v:+.2f}".rstrip("0").replace("-", "−")))

# (d)(e) best validation R2 up to each epoch (log epoch axis)
CURVE = [m for m in ["Final", "Final-noOP", "DBGNN+onecycle", "TAGNet-official", "PNA", "TAG+int"] if m in MAIN]
axes_de = []
for k, ds in enumerate(["ds20", "ds100"]):
    ax = fig.add_axes([0.497 + k * 0.278, 0.098, 0.210, 0.216])
    ymin_all = []
    for m in CURVE:
        h = MAIN[m].get("hist", {}).get(ds)
        if not h: continue
        h = np.array(h); ymin_all.append(h[min(4, len(h) - 1)])
        c = OURSC.get(m, MCOL.get(m, SLATE))
        ln, = ax.plot(np.arange(1, len(h) + 1), h, color=c, lw=4.0 if m in OURSC else 2.8, zorder=4 if m in OURSC else 3)
        if m == "Final": ours_glow(ln)
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1", "10", "100", "1,000"])
    top = max(np.max(MAIN[m]["hist"][ds]) for m in CURVE if MAIN[m].get("hist", {}).get(ds))
    ax.set_xlim(1, 1600); ax.set_ylim(max(0.0, np.floor((min(ymin_all) - 0.02) * 50) / 50), top + 0.012)
    ax.set_xlabel("epoch", fontsize=16); ax.set_ylabel(r"validation $R^2$", fontsize=16)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.2f}"))
    style_axes(ax, "y"); ax.yaxis.set_major_locator(MaxNLocator(4))
    axes_de.append(ax)

# shared legend (panels c, d, e)
hd = [Line2D([0], [0], color=OURSC.get(m, MCOL.get(m, SLATE)), lw=5 if m in OURSC else 4, label=META[m][0]) for m in CURVE]
hd += [Line2D([0], [0], ls="", marker="o", color=INK2, ms=8, label="vs. DBGNN"), Line2D([0], [0], ls="", marker="s", color=INK2, ms=8, label="vs. TAG + enc.")]
fig.legend(handles=hd, loc="center", bbox_to_anchor=(0.715, 0.422), fontsize=15, ncol=4, handlelength=1.3, columnspacing=1.2,
           labelspacing=0.35, borderaxespad=0)

ptitle(fig, axa, "a", "Mean accuracy", x_override=0.012, y_override=0.958)
ptitle(fig, axb, "b", r"$R^2$ per setting", y_override=0.958, x_override=0.420)
ptitle(fig, axc, "c", r"Paired $\Delta R^2$", y_override=0.958, x_override=0.814)
ptitle(fig, axes_de[0], "d", "20-node grids", x_override=0.448, y_override=0.335)
ptitle(fig, axes_de[1], "e", "100-node grids", y_override=0.335)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig2_benchmark.png"), dpi=300)
fig.savefig(os.path.join(OUT, "fig2_benchmark.pdf"))
print("saved")
