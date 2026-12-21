"""Fig. 4: ablations, encoding groups, encoding dropout and learned line weights."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from figstyle import *

setup(17)
HERE = os.path.dirname(os.path.abspath(__file__))
FD = json.load(open(os.environ.get("FIGDATA", os.path.join(HERE, "..", "analysis", "figdata.json"))))
AB = FD["abl"]; F0 = AB["Final"]
S3 = ["tr20ev20", "tr20ev100", "tr20evTexas"]
S3L = {"tr20ev20": "20→20", "tr20ev100": "20→100", "tr20evTexas": "20→TX"}
S3C = {"tr20ev20": INDIGO, "tr20ev100": TEAL, "tr20evTexas": CORAL}
SHORT = {"tr20ev20": "20→20", "tr20ev100": "20→100", "tr20evTexas": "20→TX"}
W, H = 16.0 * FIG_SCALE, 9.6 * FIG_SCALE
fig = plt.figure(figsize=(W, H))
TOPY, BOTY = 0.585, 0.095


def delta(m, s):
    if m not in AB or s not in AB[m]: return np.nan, 0
    return AB[m][s]["r2"] - F0[s]["r2"], np.sqrt(AB[m][s]["r2_std"] ** 2 + F0[s]["r2_std"] ** 2)


# (a) architecture ablations
VAR = [("noMP@Final", "no message passing"), ("GCNlayer@Final", "GCN layer"), ("noPhys@Final", "power input only"),
       ("Final-noEdge", "constant line encodings"), ("Final-pd0", "no encoding dropout"), ("Final-full", "+ size-dependent inputs")]
axa = fig.add_axes([0.205, TOPY, 0.172, 0.345])
hb = 0.25
allv = []
for i, (m, lab) in enumerate(VAR):
    yy = len(VAR) - 1 - i
    if i % 2 == 0: axa.axhspan(yy - 0.5, yy + 0.5, color="#F8FAFC", zorder=0, lw=0)
    for k, s in enumerate(S3):
        d, e = delta(m, s); allv.append(d)
        y = yy + (1 - k) * hb
        if np.isnan(d): continue
        axa.barh(y, d, height=hb * 0.88, color=S3C[s], zorder=3, ec="white", lw=0)
        axa.plot([d - e, d + e], [y, y], color=INK, lw=2.0, zorder=4, solid_capstyle="round")
axa.plot([0, 0], [-0.6, len(VAR) - 0.4], color=INK, lw=2.0, zorder=5, solid_capstyle="butt")
axa.set_yticks(range(len(VAR))); axa.set_yticklabels([v[1] for v in VAR][::-1], fontsize=15.5)
axa.set_ylim(-0.6, len(VAR) - 0.4)
lo_e = [delta(m, s)[0] - delta(m, s)[1] for m, _ in VAR for s in S3 if not np.isnan(delta(m, s)[0])]
hi_e = [delta(m, s)[0] + delta(m, s)[1] for m, _ in VAR for s in S3 if not np.isnan(delta(m, s)[0])]
axa.set_xlim(min(lo_e) - 0.02 if lo_e else -0.1, max(0.03, max(hi_e) + 0.02) if hi_e else 0.05)
axa.set_xlabel(r"$\Delta R^2$ vs. full model", fontsize=16)
style_axes(axa, "x"); axa.tick_params(axis="y", length=0)
axa.set_xticks([-0.4, -0.2, 0.0]); axa.set_xticklabels(["−0.4", "−0.2", "0"])
axa.set_ylim(-0.6, len(VAR) + 0.42); axa.spines["left"].set_bounds(-0.6, len(VAR) - 0.4)
axa.legend(handles=[Line2D([0], [0], color=S3C[s], lw=9, label=SHORT[s]) for s in S3], loc="upper center",
           bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=15, handlelength=0.9, columnspacing=0.8, borderaxespad=0.0,
           handletextpad=0.35, frameon=True, framealpha=1.0, edgecolor="none").set_zorder(20)

# (b) removing one encoding group
GR = [("local", "local topology"), ("resist", r"resistance $L^{+}$"), ("stabres", r"stability resistance $L_J^{+}$"),
      ("flow", "flow and margin"), ("linresp", "kick response"), ("tree", "tree structure")]
M = np.array([[delta("Final-drop-" + g, s)[0] for s in S3] for g, _ in GR])
axb = fig.add_axes([0.553, TOPY, 0.184, 0.312])
cm = LinearSegmentedColormap.from_list("abl", ["#9F1239", "#F43F5E", "#FECDD3", "#FFFFFF", "#CCFBF1", "#14B8A6", "#115E59"])
vlim = np.nanmax(np.abs(M)) if np.isfinite(np.nanmax(np.abs(M))) else 0.05
axb.imshow(M, cmap=cm, norm=TwoSlopeNorm(0, -vlim, vlim), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        if np.isnan(v): continue
        axb.text(j, i, f"{v:+.3f}".replace("-", "−"), ha="center", va="center", fontsize=15.5,
                 color="white" if abs(v) > 0.55 * vlim else INK, fontweight="bold" if abs(v) > 0.55 * vlim else "regular")
axb.set_xticks(range(3)); axb.set_xticklabels(["20→20", "20→100", "20→TX"], fontsize=15, rotation=0)
axb.xaxis.tick_top()
axb.set_yticks(range(len(GR))); axb.set_yticklabels([g[1] for g in GR], fontsize=15.5)
axb.tick_params(length=0)
for sp in axb.spines.values(): sp.set_visible(False)
for j in range(1, 3): axb.axvline(j - 0.5, color="white", lw=3)
for i in range(1, len(GR)): axb.axhline(i - 0.5, color="white", lw=3)

# (c) encoding-dropout sensitivity
PS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
key = {0.0: "Final-pd0", 0.1: "Final-pd0.1", 0.2: "Final-pd0.2", 0.3: "Final", 0.5: "Final-pd0.5", 0.7: "Final-pd0.7"}
axc = fig.add_axes([0.822, TOPY, 0.163, 0.345])
axc.axvspan(0.27, 0.33, color="#EDE9FE", zorder=0)
axc.text(0.30, 0.015, "p = 0.3", transform=axc.get_xaxis_transform(), ha="center", va="bottom", fontsize=15,
         color=OURS, linespacing=1.0, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
for s in S3:
    ys, es, xs = [], [], []
    for p in PS:
        m = key[p]
        if m in AB and s in AB[m] and "Final-pd0" in AB and s in AB["Final-pd0"]:
            xs.append(p); ys.append(AB[m][s]["r2"] - AB["Final-pd0"][s]["r2"]); es.append(AB[m][s]["r2_std"])
    if not xs: continue
    xs, ys, es = map(np.array, (xs, ys, es))
    axc.fill_between(xs, ys - es, ys + es, color=S3C[s], alpha=0.13, lw=0)
    axc.plot(xs, ys, color=S3C[s], lw=3.4, marker="o", ms=9, mec="white", mew=1.5, zorder=4)
axc.axhline(0, color=INK2, lw=1.8, ls=(0, (4, 3)))
axc.set_xlabel("dropout rate $p$", fontsize=16); axc.set_ylabel(r"$\Delta R^2$ vs. $p=0$", fontsize=16)
axc.set_xticks([0, 0.3, 0.5, 0.7]); axc.set_xticklabels(["0", "0.3", "0.5", "0.7"]); style_axes(axc, "y"); axc.yaxis.set_major_locator(MaxNLocator(5))

# (d) what the learned weights track: Spearman rho per layer
WG = FD.get("weights", {})
Q = [("R", r"$R_{ij}$"), ("RJ", r"$R^{J}_{ij}$"), ("load", r"$|\sin\Delta\theta^\ast|$"), ("cos", r"$\cos\Delta\theta^\ast$")]
axd = fig.add_axes([0.092, BOTY, 0.192, 0.338])
if WG:
    RH = np.array([[np.mean([np.mean(np.array(WG[d]["spearman"][q]), 0)[l] for d in WG]) for l in range(4)] for q, _ in Q])
    cmr = LinearSegmentedColormap.from_list("rho", ["#0E7490", "#67E8F9", "#FFFFFF", "#F0ABFC", "#86198F"])
    axd.imshow(RH, cmap=cmr, vmin=-1, vmax=1, aspect="auto")
    for i in range(RH.shape[0]):
        for j in range(RH.shape[1]):
            axd.text(j, i, f"{RH[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=14.8,
                     color="white" if abs(RH[i, j]) > 0.6 else INK, fontweight="bold" if abs(RH[i, j]) > 0.6 else "regular")
    axd.set_xticks(range(4)); axd.set_xticklabels([f"L{l + 1}" for l in range(4)], fontsize=15.5)
    axd.set_yticks(range(len(Q))); axd.set_yticklabels([q[1] for q in Q], fontsize=16)
    axd.tick_params(length=0); axd.set_xlabel("swing layer", fontsize=16)
    for sp in axd.spines.values(): sp.set_visible(False)
    for j in range(1, 4): axd.axvline(j - 0.5, color="white", lw=3)
    for i in range(1, len(Q)): axd.axhline(i - 0.5, color="white", lw=3)

# (e) seed consistency: rho(w, R_ij) per layer and seed
axes_ef = []
if WG:
    ax = fig.add_axes([0.362, BOTY, 0.132, 0.338])
    DSC = {"ds100": (INDIGO, "o", "100-node grids"), "texas": (CORAL, "D", "Texas")}
    for d_, (c_, mk_, lab_) in DSC.items():
        if d_ not in WG: continue
        A_ = np.array(WG[d_]["spearman"]["R"])                      # (seeds, layers)
        for l in range(A_.shape[1]):
            off = -0.13 if d_ == "ds100" else 0.13
            jit = np.linspace(-0.05, 0.05, A_.shape[0])
            ax.scatter(l + off + jit, A_[:, l], s=85, marker=mk_, color=c_, ec="white", lw=1.2, zorder=4,
                       label=lab_ if l == 0 else None)
            ax.plot([l + off - 0.10, l + off + 0.10], [A_[:, l].mean()] * 2, color=c_, lw=3.6, zorder=5, solid_capstyle="round")
    ax.axhline(0, color=INK2, lw=1.8, ls=(0, (4, 3)))
    ax.set_xticks(range(4)); ax.set_xticklabels([f"L{l + 1}" for l in range(4)], fontsize=15.5)
    ax.set_ylim(-1.08, 1.62); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("swing layer", fontsize=16); ax.set_ylabel(r"Spearman $\rho$", fontsize=16)
    style_axes(ax, "y"); ax.tick_params(axis="x", length=0)
    ax.axhspan(1.13, 1.7, color="white", zorder=3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=15, handletextpad=0.05, borderaxespad=0.05, ncol=2,
              columnspacing=0.6, frameon=False, markerscale=1.1)
    ax._t = r"$\rho(w_{ij}, R_{ij})$"; axes_ef.append(ax)

# (f) layer-2 weight against effective resistance
    ax = fig.add_axes([0.567, BOTY, 0.128, 0.338])
    R = np.concatenate([np.array(WG[d]["R"]) for d in WG]); w = np.concatenate([np.array(WG[d]["w_mean"][1]) for d in WG])
    ax.hexbin(np.log10(R), np.log10(w), gridsize=30, cmap=CM_HEAT, mincnt=1, bins="log", linewidths=0, zorder=2)
    lr = np.log10(R); edges = np.unique(np.quantile(lr, np.linspace(0, 1, 15))); mid, med = [], []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        sel = (lr >= a_) & (lr <= b_)
        if sel.sum() > 30: mid.append(np.median(lr[sel])); med.append(np.median(np.log10(w[sel])))
    ax.plot(mid, med, color=AMBER, lw=3.6, marker="o", ms=7.5, mec="white", mew=1.3, zorder=4)
    ax.set_ylim(np.quantile(np.log10(w), 0.002) - 0.05, np.quantile(np.log10(w), 0.999) + 0.05)
    ax.set_xlabel(r"$R_{ij}$", fontsize=16)
    ax.set_ylabel(r"$w_{ij}$ / median", fontsize=16)
    style_axes(ax, None)
    xv = [0.3, 0.5, 1.0]; yv = [0.7, 1.0, 1.4]
    ax.set_xticks(np.log10(xv)); ax.set_xticklabels(["0.3", "0.5", "1.0"])
    ax.set_yticks(np.log10(yv)); ax.set_yticklabels(["0.7", "1.0", "1.4"])
    ax._t = r"Layer-2 $w_{ij}$ vs. $R_{ij}$"; axes_ef.append(ax)

# (g) capacity: widening a baseline to our size
MAIN, META = FD["main"], FD["meta"]
def r20(rec): return np.mean([rec[s]["r2"] for s in S3]) if all(s in rec for s in S3) else None
axg = fig.add_axes([0.842, BOTY, 0.143, 0.338])
CAP = [("Final", None, "ours", OURS), ("ResGatedGCN", "ResGatedGCN-wide", "ResGatedGCN", TEAL),
       ("GraphConv+int-pd", "GraphConv+int-pd-wide", "GraphConv\n+ enc. + drop.", BLUE)]
def kfmt(n): return f"{n:,}"
xs_all = []
for i, (m, mw, lab, c) in enumerate(CAP):
    yy = len(CAP) - 1 - i
    if i % 2 == 0: axg.axhspan(yy - 0.5, yy + 0.5, color="#F8FAFC", zorder=0, lw=0)
    if mw is None:
        x0 = r20(MAIN[m]); xs_all.append(x0)
        axg.scatter([x0], [yy], s=560, marker="*", color=c, ec="white", lw=1.4, zorder=5)
        axg.annotate(kfmt(MAIN[m]["n_params"]), (x0, yy), xytext=(0, 13), textcoords="offset points", ha="center",
                     va="bottom", fontsize=15, color=c, fontweight="bold")
        continue
    x0, x1 = r20(MAIN[m]), r20(AB[mw]); xs_all += [x0, x1]
    y0_, y1_ = yy + 0.10, yy - 0.16                       # original above, widened below (same category)
    axg.annotate("", xy=(x1, y1_), xytext=(x0, y0_), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3",
                 color=c, lw=2.8, alpha=0.9, shrinkA=8, shrinkB=9, connectionstyle="arc3,rad=0"), zorder=3)
    axg.scatter([x0], [y0_], s=170, marker="o", color="white", ec=c, lw=2.6, zorder=5)
    axg.scatter([x1], [y1_], s=170, marker="D", color=c, ec="white", lw=1.4, zorder=5)
    axg.annotate(kfmt(MAIN[m]["n_params"]), (x0, y0_), xytext=(0, 11), textcoords="offset points", ha="center",
                 va="bottom", fontsize=15, color=c)
    side = mw == "ResGatedGCN-wide"
    axg.annotate(kfmt(AB[mw]["n_params"]), (x1, y1_), xytext=(-14, 0) if side else (0, -11), textcoords="offset points",
                 ha="right" if side else "center", va="center" if side else "top", fontsize=15, color=c, fontweight="bold")
axg.set_yticks(range(len(CAP))); axg.set_yticklabels([c[2] for c in CAP][::-1], fontsize=15.5, linespacing=1.0)
for tl, c in zip(axg.get_yticklabels(), CAP[::-1]):
    tl.set_color(c[3])
    if c[0] == "Final": tl.set_fontweight("bold")
axg.set_ylim(-0.62, len(CAP) - 0.38)
lo, hi = min(xs_all), max(xs_all); pad = 0.16 * (hi - lo)
axg.set_xlim(lo - pad, hi + pad)
axg.set_xlabel(r"mean $R^2$", fontsize=16)
style_axes(axg, "x"); axg.tick_params(axis="y", length=0); axg.spines["left"].set_visible(False)
axg.xaxis.set_major_locator(MaxNLocator(3))

YT1, YT2 = 0.948, 0.452
ptitle(fig, axa, "a", "Component removed or replaced", x_override=0.012, y_override=YT1)
ptitle(fig, axb, "b", "Encoding group removed", x_override=0.392, y_override=YT1)
ptitle(fig, axc, "c", "Dropout rate", x_override=0.748, y_override=YT1)
if WG:
    ptitle(fig, axd, "d", r"$\rho(w_{ij},\cdot)$ per layer", x_override=0.012, y_override=YT2)
    for ax, l in zip(axes_ef, "ef"): ptitle(fig, ax, l, ax._t, y_override=YT2)
ptitle(fig, axg, "g", "Model size", x_override=0.748, y_override=YT2)
OUT = os.environ.get("FIGOUT", os.path.join(HERE, "out")); os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig4_ablation.png"), dpi=300)
fig.savefig(os.path.join(OUT, "fig4_ablation.pdf"))
print("saved")
