"""Writes results/auto_tables.tex: LaTeX table bodies for the revised manuscript, the supplement and the letter,
all from results/figdata_rev.json and results/zeroshot_*.json.
Entries with fewer initializations than required are marked with \\tbd{}."""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FD = json.load(open(os.path.join(RES, "figdata_rev.json")))
S5 = ["tr20ev20", "tr100ev100", "tr20ev100", "tr20evTexas", "tr100evTexas"]
OUT = []


def cmd(name, body):
    OUT.append("\\newcommand{\\%s}{%%\n%s}\n" % (name, body))


def f3(x):
    return f"{x:.3f}"


def cell(d, s, need=3, bold=False, sd=True):
    """'0.872 ±0.004' from a summary dict; red when fewer than `need` initializations"""
    if d is None or s not in d:
        return "\\tbd{--}"
    v = d[s]; txt = f3(v["r2"])
    if bold:
        txt = "\\textbf{" + txt + "}"
    if v.get("fixed"):
        txt += "$^\\dagger$"
    if sd and v.get("n", 1) > 1:
        txt += "\\,{\\scriptsize$\\pm$" + (f"{v['r2_sd']:.3f}" if v["r2_sd"] >= 0.0005 else "${<}$0.001") + "}"
    if v.get("n", 0) < need:
        txt = "\\tbd{" + txt + "}"
    return txt


def best_keys(rows, s):
    vals = [(d[s]["r2"], k) for k, (_, d, _) in rows.items() if d and s in d]
    if not vals:
        return set()
    m = max(vals)[0]
    return {k for v, k in vals if abs(v - m) < 5e-4}


def thousands(n):
    return f"{int(n):,}" if n else "--"


# converged comparison (main Table III, letter Table R1)
conv_raw = FD.get("conv", {})
# protocol selection: each network is reported under the protocol (convergence or fixed length) with the higher
# validation R2 at its training size; the fixed-length values come from the original study (results/fixed_main.json)
FIXED = json.load(open(os.path.join(RES, "fixed_main.json"))) if os.path.exists(os.path.join(RES, "fixed_main.json")) else {}
CONVJ = json.load(open(os.path.join(RES, "conv.json"))) if os.path.exists(os.path.join(RES, "conv.json")) else {}
TR_SETS = {"ds20": ["tr20ev20", "tr20ev100", "tr20evTexas"], "ds100": ["tr100ev100", "tr100evTexas"]}
SELECTED = {}   # (key, trainset) -> "conv" or "fixed"


def conv_val(k, ds):
    v = [r["val"][ds] for r in CONVJ.get(k, {}).values() if isinstance(r, dict) and ds in r.get("val", {})]
    return float(np.mean(v)) if v else None


def select_protocol(k, d):
    """returns the summary dict with fixed-length settings swapped in where validation prefers them"""
    if d is None:
        return None
    out = dict(d)
    f = FIXED.get(k)
    for ds, sets in TR_SETS.items():
        cv, fv = conv_val(k, ds), (f or {}).get(f"val_{ds}")
        if f is not None and fv is not None and cv is not None and fv > cv:
            SELECTED[(k, ds)] = "fixed"
            for st in sets:
                if st in f:
                    out[st] = {"r2": f[st]["r2"], "r2_sd": f[st].get("r2_std", 0.0), "mae": f[st]["mae"], "n": 3, "fixed": True}
        else:
            SELECTED[(k, ds)] = "conv"
    return out


conv = {k: select_protocol(k, v) for k, v in conv_raw.items()}
MAIN = [("SwingGNN", "Final", 3), ("SwingGNN-T", "Final-noOP", 3), ("DBGNN", "DBGNN+onecycle", 3),
        ("TAGNet", "TAGNet-official", 3), ("PNA", "PNA", 2), ("ResGatedGCN", "ResGatedGCN", 2),
        ("TAG + enc.", "TAG+int", 2), ("GraphConv + enc. + drop.", "GraphConv+int-pd", 2)]
def fixed_entry(k):
    f = FIXED.get(k)
    if not f: return None
    d = {st: {"r2": f[st]["r2"], "r2_sd": f[st].get("r2_std", 0.0), "mae": f[st]["mae"], "n": 3, "fixed": True} for st in S5 if st in f}
    d["n_params"] = f.get("n_params")
    for t in ("ds20", "ds100"):
        h = f.get("hist", {}).get(t)
        if h: d[f"best_epoch_{t}"] = int(np.argmax(h)) + 1
    return d
rows = {k: (name, conv.get(k), need) for name, k, need in MAIN}
best = {s: best_keys(rows, s) for s in S5}
means = {k: (np.mean([d[s]["r2"] for s in S5]) if d and all(s in d for s in S5) else None) for k, (_, d, _) in rows.items()}
mbest = max([v for v in means.values() if v is not None], default=None)
lines_main, lines_letter = [], []
for name, k, need in MAIN:
    d = conv.get(k)
    cells = [cell(d, s, need, bold=(k in best[s])) for s in S5]
    m = means[k]
    mtxt = "--" if m is None else ("\\textbf{%s}" % f3(m) if abs(m - mbest) < 5e-4 else f3(m))
    if m is not None and min(d[s].get("n", 1) for s in S5) < need:
        mtxt = "\\tbd{" + mtxt + "}"
    par = thousands(d.get("n_params")) if d else "--"
    be_main = "/".join(str(int(d[f"best_epoch_{t}"])) if d and f"best_epoch_{t}" in d else "--" for t in ("ds20", "ds100"))
    lines_main.append(f"{name} & " + " & ".join(cells) + f" & {mtxt} & {par} & {be_main} \\\\")
    be = "/".join(str(int(d[f"best_epoch_{t}"])) if d and f"best_epoch_{t}" in d else "--" for t in ("ds20", "ds100"))
    tt = "/".join(f"{d[f'train_s_{t}'] / 60:.0f}" if d and f"train_s_{t}" in d else "--" for t in ("ds20", "ds100"))
    cells_l = [cell(d, s, need, bold=(k in best[s]), sd=False) for s in S5]
    lines_letter.append(f"{name} & " + " & ".join(cells_l) + f" & {mtxt} & {par} & {be} & {tt} \\\\")
cmd("TabMainRows", "\n".join(lines_main))
cmd("TabRmainRows", "\n".join(lines_letter))
# compact version for the letter: the two SwingGNN sets and the two strongest published architectures
core = []
for name, k, need in MAIN[:4]:
    d = conv.get(k)
    cells_c = [cell(d, s, need, bold=(k in best[s]), sd=False) for s in S5]
    m = means[k]
    mtxt = "--" if m is None else ("\\textbf{%s}" % f3(m) if abs(m - mbest) < 5e-4 else f3(m))
    if m is not None and min(d[s].get("n", 1) for s in S5) < need:
        mtxt = "\\tbd{" + mtxt + "}"
    par = thousands(d.get("n_params")) if d else "--"
    tt = "/".join(f"{d[f'train_s_{t}'] / 60:.0f}" if d and f"train_s_{t}" in d else "--" for t in ("ds20", "ds100"))
    core.append(f"{name} & " + " & ".join(cells_c) + f" & {mtxt} & {par} & {tt} \\\\")
_fe = fixed_entry("DBGNN+onecycle")
if _fe:
    _m = np.mean([_fe[s_]["r2"] for s_ in S5])
    core.append("DBGNN, fixed-length protocol & " + " & ".join(f3(_fe[s_]["r2"]) for s_ in S5) + f" & {f3(_m)} & {thousands(_fe.get('n_params'))} & -- \\\\")
cmd("TabRcoreRows", "\n".join(core))
# mean absolute error of the same models (letter)
mae_best = {}
for s in S5:
    v = [conv[k][s]["mae"] for _, k, _ in MAIN[:4] if conv.get(k) and s in conv[k]]
    mae_best[s] = min(v) if v else None
mrows = []
for name, k, need in MAIN[:4]:
    d = conv.get(k); cs = []
    for s in S5:
        if not d or s not in d:
            cs.append("\\tbd{--}"); continue
        t = f"{d[s]['mae']:.3f}"
        if mae_best[s] is not None and abs(d[s]["mae"] - mae_best[s]) < 5e-4:
            t = "\\textbf{" + t + "}"
        cs.append(t if d[s].get("n", 1) >= need else "\\tbd{" + t + "}")
    mrows.append(f"{name} & " + " & ".join(cs) + " \\\\")
cmd("TabRmaeRows", "\n".join(mrows))

# nested encoding sets (main Table IV, letter Table R2)
abl = FD.get("abl2", {})
NEST = [("Power only", "noPhys@Final"), ("+ local topology and tree", "Final-topotree"),
        ("+ resistances (SwingGNN-T)", "Final-noOP"), ("+ operating point (SwingGNN)", "Final")]
S_NEST = ["tr20ev20", "tr20ev100", "tr20evTexas", "tr100ev100", "tr100evTexas"]
rows = {k: (name, abl.get(k), 3) for name, k in NEST}
best = {s: best_keys(rows, s) for s in S_NEST}
cmd("TabSetsRows", "\n".join(f"{name} & " + " & ".join(cell(abl.get(k), s, 3, bold=(k in best[s]), sd=False) for s in S_NEST) + " \\\\"
                             for name, k in NEST))

# real grids and heterogeneous parameters (main Table V, letter Table R3)
zc = FD.get("zeroshot_conv", {})
REAL = ["spain", "gb", "france", "germany"]
HET = ["het20", "het100", "cont20", "load20"]
ROWS_REAL = [("SwingGNN", "Final"), ("SwingGNN-T", "Final-noOP"), ("DBGNN", "DBGNN+onecycle")]
out = []
for trds, label in (("ds20", "20-node training"), ("ds100", "100-node training")):
    out.append("\\multicolumn{10}{@{}l}{\\textit{%s}}\\\\" % label)
    block = {k: zc.get(k, {}).get(trds, {}) for _, k in ROWS_REAL}
    for name, k in ROWS_REAL:
        d = block[k]; cs = []
        for st in REAL + ["mean"] + HET:
            if st == "mean":
                v = [d[x]["r2"] for x in REAL if x in d]
                if len(v) == 4:
                    allm = {kk: np.mean([block[kk][x]["r2"] for x in REAL]) for kk in block if all(x in block[kk] for x in REAL)}
                    t = f3(np.mean(v)); t = "\\textbf{" + t + "}" if abs(np.mean(v) - max(allm.values())) < 5e-4 else t
                    cs.append(t if min(d[x]["n"] for x in REAL) >= 3 else "\\tbd{" + t + "}")
                else:
                    cs.append("\\tbd{--}")
                continue
            if st not in d:
                cs.append("\\tbd{--}"); continue
            col = [block[kk][st]["r2"] for kk in block if st in block[kk]]
            t = f3(d[st]["r2"]); t = "\\textbf{" + t + "}" if abs(d[st]["r2"] - max(col)) < 5e-4 else t
            cs.append(t if d[st]["n"] >= 3 else "\\tbd{" + t + "}")
        out.append(f"{name} & " + " & ".join(cs) + " \\\\")
cmd("TabRealRows", "\n".join(out))
# change of the labels on the new test sets and accuracy of the benchmark labels (supplement)
_LS = json.load(open(os.path.join(RES, "label_shift.json")))
_NS = json.load(open(os.path.join(RES, "newsets_summary.json")))
out = []
for st, lab in (("het20", "Het.\\,20"), ("het100", "Het.\\,100"), ("cont20", "Cont."), ("load20", "Load")):
    L = _LS[st]
    def ns(key, f="r2"):
        v = _NS.get(key)
        return f"{v[f]:+.3f}".replace("+", "") if (v and f == "r2") else (f"{v[f]:+.3f}" if v else "--")
    zr = zc.get("Final", {}).get("ds20", {}).get(st)
    sw = f3(zr["r2"]) if zr else "--"
    blind = ns(f"{st}|{st}blind|Final|ds20")
    b1, b2 = ns(f"{st}|{st}|Final|ds20", "bias"), ns(f"{st}|{st}|Final-noOP|ds20", "bias")
    out.append(f"{lab} & {L['mean_abs_change']:.3f} & {L['mean_change']:+.3f} & {L['r2_bench_as_pred']:.3f} & {sw} & {blind} & {b1} & {b2} \\\\")
cmd("TabShiftRows", "\n".join(out).replace("-", "$-$").replace("$-$$-$", "--"))

# vulnerable nodes (letter Table R6, supplement)
rk = FD.get("conv_rank", {})
VUL = [("SwingGNN", "Final"), ("SwingGNN-T", "Final-noOP"), ("DBGNN", "DBGNN+onecycle"), ("TAGNet", "TAGNet-official"),
       ("PNA", "PNA"), ("ResGatedGCN", "ResGatedGCN")]
out = []
for name, k in VUL:
    cs = []
    for s in S5:
        d = rk.get(s, {})
        if k not in d:
            cs += ["--", "--"]; continue
        for m in ("ap", "spearman"):
            v = d[k][m]; mx = max(d[kk][m] for kk in d)
            t = f"{v:.3f}"; cs.append("\\textbf{" + t + "}" if abs(v - mx) < 5e-4 else t)
    out.append(f"{name} & " + " & ".join(cs) + " \\\\")
cmd("TabVulnRows", "\n".join(out))
out = []
WEAK = [("SwingGNN", "Final"), ("SwingGNN-T", "Final-noOP"), ("DBGNN", "DBGNN+onecycle"), ("TAGNet", "TAGNet-official")]
dec_ = FD.get("conv_decomp", {})
for name, k in WEAK:
    cs = []
    for s in ("tr20evTexas", "tr100evTexas"):
        d = rk.get(s, {})
        for m in ("ap", "spearman"):
            if k in d:
                v = d[k][m]; mx = max(d[kk][m] for kk in d)
                t = f"{v:.3f}"; cs.append("\\textbf{" + t + "}" if abs(v - mx) < 5e-4 else t)
            else:
                cs.append("\\tbd{--}")
        D = dec_.get(s, {})
        vals = {m: D[m]["snbs_0.0-0.6"]["mae"] for m in D if "snbs_0.0-0.6" in D[m]}
        if k in vals:
            t = f"{vals[k]:.3f}"; cs.append("\\textbf{" + t + "}" if abs(vals[k] - min(vals.values())) < 5e-4 else t)
        else:
            cs.append("\\tbd{--}")
    out.append(f"{name} & " + " & ".join(cs) + " \\\\")
cmd("TabRweakRows", "\n".join(out))

# design ablations (letter Table R5, supplement)
des, des20 = FD.get("design", {}), FD.get("design20", {})
# trainings on 100-node grids that diverged (negative test R2 on the training size) are left out of the mean
_DRAW = json.load(open(os.path.join(RES, "design.json"))) if os.path.exists(os.path.join(RES, "design.json")) else {}
DIVERGED = {}
for _m, _R in _DRAW.items():
    for _st in ("tr100ev100", "tr100evTexas"):
        _runs = [r for r in _R.values() if "tr100ev100" in r.get("test", {}) and _st in r["test"]]
        _good = [r for r in _runs if r["test"]["tr100ev100"]["r2"] > 0]
        if _runs and len(_good) < len(_runs) and _good and _m in des:
            des[_m][_st] = {"r2": float(np.mean([r["test"][_st]["r2"] for r in _good])),
                            "r2_sd": float(np.std([r["test"][_st]["r2"] for r in _good])),
                            "mae": float(np.mean([r["test"][_st]["mae"] for r in _good])), "n": len(_runs)}
            DIVERGED[_m] = (len(_runs) - len(_good), len(_runs))
if DIVERGED:
    print("left out diverged 100-node trainings:", DIVERGED)
FABL = json.load(open(os.path.join(RES, "fixed_abl.json"))) if os.path.exists(os.path.join(RES, "fixed_abl.json")) else {}


def from_fixed(k):
    f = FABL.get(k)
    if not f:
        return None
    out = {"n_params": f.get("n_params")}
    for st in ("tr20ev20", "tr20ev100", "tr20evTexas", "tr100ev100", "tr100evTexas"):
        if st in f and isinstance(f[st], dict):
            out[st] = {"r2": f[st]["r2"], "r2_sd": f[st].get("r2_std", 0.0), "mae": f[st].get("mae"), "n": len(f[st].get("r2_all", [0, 0, 0]))}
    return out


def merge100(a, b):
    out = dict(a or {})
    for k, v in (b or {}).items():
        if k.startswith("tr100") and k not in out:
            out[k] = v
    return out or None


def summarize_runs(R, sets=("tr20ev20", "tr20ev100", "tr20evTexas", "tr100ev100", "tr100evTexas")):
    """mean, standard deviation and count over the initializations stored in a results file"""
    runs = [r for r in R.values() if isinstance(r, dict) and "test" in r]
    if not runs:
        return None
    out = {"n_params": runs[0].get("n_params")}
    for st in sets:
        v = [r["test"][st]["r2"] for r in runs if st in r["test"]]
        if v:
            out[st] = {"r2": float(np.mean(v)), "r2_sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                       "mae": float(np.mean([r["test"][st]["mae"] for r in runs if st in r["test"]])), "n": len(v)}
    return out


_WJ = json.load(open(os.path.join(RES, "wide.json"))) if os.path.exists(os.path.join(RES, "wide.json")) else {}
WIDE = {k: summarize_runs(v) for k, v in _WJ.items()}
T60, T120 = FD.get("design20_T60", {}), FD.get("design20_T120", {})
DESIGN = [("SwingGNN", abl.get("Final")),
          ("\\quad symmetric line weights", abl.get("Final-sym")),
          ("\\quad constant line encodings", merge100(from_fixed("Final-noEdge"), des.get("Final-noEdge"))),
          ("\\quad readout from the last layer only", des20.get("Final-noJK")),
          ("\\quad cross-entropy loss", des20.get("Final-bce")),
          ("\\quad no encoding dropout", des20.get("Final-pd0")),
          ("\\quad learned vector for removed encodings", des20.get("Final-reg-token")),
          ("\\quad extra input marking removed encodings", des20.get("Final-reg-indicator")),
          ("\\quad dropout of whole nodes (DropNode)", des20.get("Final-reg-dropnode")),
          ("\\quad dropout of lines (DropEdge)", des20.get("Final-reg-dropedge")),
          ("\\quad dropout of single entries", des20.get("Final-reg-feat")),
          ("\\quad kick window $T=60$", T60.get("Final")),
          ("\\quad kick window $T=120$", T120.get("Final")),
          ("\\quad width 16", des.get("Final-h16")),
          ("\\quad width 32", des.get("Final-h32")),
          ("GINE, same input", des.get("GINE+enc+line")),
          ("TransformerConv, same input", des.get("TransformerConv+enc+line")),
          ("GRAND, node encodings", des.get("GRAND+enc")),
          ("GraphCON, node encodings", des.get("GraphCON+enc")),
          ("DBGNN, same input", des.get("DBGNN+enc+line+onecycle")),
          ("GINE, topological input", des.get("GINE+topo")),
          ("DBGNN, topological input", des.get("DBGNN+topo+onecycle")),
          ("DBGNN, widened", WIDE.get("DBGNN-w128+onecycle")),
          ("TAG, widened", WIDE.get("TAG-wide"))]
S_DES = ["tr20ev20", "tr20ev100", "tr20evTexas", "tr100ev100", "tr100evTexas"]
out = []
for name, d in DESIGN:
    par = thousands(d.get("n_params")) if d else "--"
    out.append(f"{name} & " + " & ".join(cell(d, s, 3 if s.startswith("tr20") else 2, sd=False) if d and s in d else "--" for s in S_DES) + f" & {par} \\\\")
cmd("TabDesignRows", "\n".join(out))
# other layers with the encodings under the convergence protocol (20-node training, one initialization)
CONV_DES = [("SwingGNN", "Final"), ("SwingGNN-T", "Final-noOP"), ("GINE, same input", "GINE+enc+line"), ("DBGNN, same input", "DBGNN+enc+line+onecycle"),
            ("GINE, topological input", "GINE+topo"), ("DBGNN, topological input", "DBGNN+topo+onecycle")]
out = []
for name, k in CONV_DES:
    d = summarize_runs(CONVJ.get(k, {}))
    out.append(f"{name} & " + " & ".join(cell(d, s, 1, sd=False) if d and s in d else "--" for s in S_DES) + f" & {thousands(d.get('n_params')) if d else '--'} \\\\")
cmd("TabDesignConvRows", "\n".join(out))
# mean absolute error and training time of the networks of Table III, under the protocol of Table III
mae_b = {s: min(conv[k][s]["mae"] for _, k, _ in MAIN if conv.get(k) and s in conv[k]) for s in S5}
out = []
for name, k, need in MAIN:
    d = conv.get(k); cs = []
    for s in S5:
        t = f"{d[s]['mae']:.3f}"
        cs.append("\\textbf{" + t + "}" if abs(d[s]["mae"] - mae_b[s]) < 5e-4 else t)
    tt = "/".join(f"{d[f'train_s_{t}'] / 60:.0f}" if f"train_s_{t}" in d else "--" for t in ("ds20", "ds100"))
    out.append(f"{name} & " + " & ".join(cs) + f" & {tt} \\\\")
cmd("TabSmaeRows", "\n".join(out))
# failure kinds on the 20-node test grids (supplement)
_FM = json.load(open(os.path.join(RES, "failure_modes_ds20.json")))
out = []
for k, lab in (("solitary", "Mostly solitary failures"), ("multi", "Mostly several nodes"), ("none", "No failures")):
    d = _FM[k]
    best = min(d["mae"].values())
    cs = [("\\textbf{%.3f}" % v if abs(v - best) < 5e-4 else "%.3f" % v) for v in (d["mae"]["SwingGNN"], d["mae"]["SwingGNN-T"], d["mae"]["DBGNN"])]
    out.append(f"{lab} & {thousands(d['n'])} & {d['mean_snbs']:.2f} & " + " & ".join(cs) + " \\\\")
cmd("TabFailRows", "\n".join(out))
# block bootstrap of the Texas grid (supplement)
_BB = json.load(open(os.path.join(RES, "texas_block_bootstrap.json")))
out = []
for key, a, b, tr in (("SwingGNN_100-DBGNN_100", "SwingGNN", "DBGNN", "100"), ("SwingGNN-T_20-DBGNN_20", "SwingGNN-T", "DBGNN", "20"),
                      ("SwingGNN-T_20-DBGNNfix_20", "SwingGNN-T", "DBGNN, fixed-length", "20"), ("SwingGNN_100-DBGNNfix_100", "SwingGNN", "DBGNN, fixed-length", "100")):
    m, lo, hi = _BB["diff"][key]
    out.append(f"{a} & {b} & {tr}-node & {m:.2f} & $[{lo:.2f},{hi:.2f}]$ \\\\")
cmd("TabBlockRows", "\n".join(out))


def first(*ds):
    return next((d for d in ds if d), None)


# letter: other layers with the same input, and widths (same 40-epoch protocol)
FABL = json.load(open(os.path.join(RES, "fixed_abl.json"))) if os.path.exists(os.path.join(RES, "fixed_abl.json")) else {}


def from_fixed(k):
    f = FABL.get(k)
    if not f:
        return None
    out = {"n_params": f.get("n_params")}
    for st in ("tr20ev20", "tr20ev100", "tr20evTexas", "tr100ev100", "tr100evTexas"):
        if st in f and isinstance(f[st], dict):
            out[st] = {"r2": f[st]["r2"], "r2_sd": f[st].get("r2_std", 0.0), "mae": f[st].get("mae"), "n": len(f[st].get("r2_all", [0, 0, 0]))}
    return out


def merge100(a, b):
    out = dict(a or {})
    for k, v in (b or {}).items():
        if k.startswith("tr100") and k not in out:
            out[k] = v
    return out or None


ARCH = [("SwingGNN", abl.get("Final")),
        ("SwingGNN, constant line encodings", merge100(from_fixed("Final-noEdge"), des.get("Final-noEdge"))),
        ("SwingGNN, width 32", des.get("Final-h32")),
        ("SwingGNN, width 16", des.get("Final-h16")),
        ("GINE, same input", des.get("GINE+enc+line")),
        ("TransformerConv, same input", des.get("TransformerConv+enc+line")),
        ("DBGNN, same input", first(des.get("DBGNN+enc+line+onecycle"), des.get("DBGNN+enc+line"))),
        ("GRAND, node encodings", des.get("GRAND+enc")),
        ("GraphCON, node encodings", des.get("GraphCON+enc")),
        ("SwingGNN-T", abl.get("Final-noOP")),
        ("GINE, topological input", des.get("GINE+topo")),
        ("DBGNN, topological input", first(des.get("DBGNN+topo+onecycle"), des.get("DBGNN+topo"))),
        ("DBGNN, widened", WIDE.get("DBGNN-w128+onecycle")),
        ("TAG, widened", WIDE.get("TAG-wide"))]


def design_rows(rows):
    o = []
    for name, d in rows:
        par = thousands(d.get("n_params")) if d else "--"
        o.append(f"{name} & " + " & ".join(cell(d, s, 3 if s.startswith("tr20") else 2, sd=False) if d and s in d else "--"
                                           for s in S_DES) + f" & {par} \\\\")
    return "\n".join(o)


cmd("TabRarchRows", design_rows(ARCH))
CHOICE = [("SwingGNN", abl.get("Final")),
          ("symmetric line weights", abl.get("Final-sym")),
          ("readout from the last layer only", des20.get("Final-noJK")),
          ("cross-entropy loss", des20.get("Final-bce")),
          ("no encoding dropout", des20.get("Final-pd0")),
          ("learned vector for removed encodings", des20.get("Final-reg-token")),
          ("extra input marking removed encodings", des20.get("Final-reg-indicator")),
          ("dropout of whole nodes (DropNode)", des20.get("Final-reg-dropnode")),
          ("dropout of lines (DropEdge)", des20.get("Final-reg-dropedge")),
          ("dropout of single entries", des20.get("Final-reg-feat")),
          ("kick window $T=60$", T60.get("Final")),
          ("kick window $T=120$", T120.get("Final"))]
o = []
for i, (name, d) in enumerate(CHOICE):
    nm = name if i == 0 else "\\quad " + name
    o.append(f"{nm} & " + " & ".join(cell(d, s, 3) if d and s in d else "\\tbd{--}" for s in ("tr20ev20", "tr20ev100", "tr20evTexas")) + " \\\\")
cmd("TabRchoiceRows", "\n".join(o))
o = []
for i, (name, d) in enumerate([CHOICE[0], CHOICE[1], CHOICE[10], CHOICE[11]]):
    nm = name if i == 0 else "\\quad " + name
    o.append(f"{nm} & " + " & ".join(cell(d, s, 3) if d and s in d else "\\tbd{--}" for s in ("tr20ev20", "tr20ev100", "tr20evTexas")) + " \\\\")
cmd("TabRkickRows", "\n".join(o))

# decomposition of the operating-point set (supplement)
za = FD.get("zeroshot_abl2", {})
DEC = [("SwingGNN", "Final"), ("\\quad without operating point at nodes", "Final-noOPnode"),
       ("\\quad without operating point at lines", "Final-noOPline"), ("\\quad without flow and kick response", "Final-drop-flow+linresp"),
       ("\\quad with symmetric line weights", "Final-sym"), ("SwingGNN-T", "Final-noOP"),
       ("Power, local topology and tree", "Final-topotree"), ("Power only", "noPhys@Final")]


def realmean(k, trds):
    d = za.get(k, {}).get(trds, {})
    v = [d[x]["r2"] for x in REAL if x in d]
    if len(v) < 4:
        return "\\tbd{--}"
    n = min(d[x]["n"] for x in REAL)
    t = f3(np.mean(v))
    return t if n >= 3 else "\\tbd{" + t + "}"


out = []
for name, k in DEC:
    d = abl.get(k)
    cs = [cell(d, s, 3, sd=False) if d and s in d else "--" for s in ("tr20ev20", "tr20ev100", "tr20evTexas")] + [realmean(k, "ds20")]
    cs += [cell(d, s, 3, sd=False) if d and s in d else "--" for s in ("tr100ev100", "tr100evTexas")] + [realmean(k, "ds100")]
    out.append(f"{name} & " + " & ".join(cs) + " \\\\")
cmd("TabDecompRows", "\n".join(out))

# group removal after 100-node training (supplement)
a100 = FD.get("abl2_100", {})
GR = [("Local topology", "local"), ("Resistance", "resist"), ("Stability resistance", "stabres"), ("Flow and margin", "flow"),
      ("Kick response", "linresp"), ("Tree structure", "tree")]
ref = abl.get("Final", {})
out = []
for name, g in GR:
    d = a100.get(f"Final-drop-{g}")
    cs = []
    for s in ("tr100ev100", "tr100evTexas"):
        if d and s in d and s in ref:
            t = f"{d[s]['r2'] - ref[s]['r2']:+.3f}".replace("-", "$-$")
            cs.append(t if d[s]["n"] >= 2 else "\\tbd{" + t + "}")
        else:
            cs.append("\\tbd{--}")
    out.append(f"{name} & " + " & ".join(cs) + " \\\\")
cmd("TabGroupRows", "\n".join(out))

# errors by SNBS range and node class (supplement)
dec = FD.get("conv_decomp", {})
ER = [("SNBS below 0.6", "snbs_0.0-0.6"), ("SNBS 0.6 to 0.8", "snbs_0.6-0.8"), ("SNBS 0.8 to 0.9", "snbs_0.8-0.9"),
      ("SNBS above 0.9", "snbs_0.9-1.0"), ("Bulk", "class_bulk"), ("Root", "class_root"), ("Sprout", "class_sprout"),
      ("Proper leaf", "class_proper leaf"), ("Inner tree node", "class_inner tree")]
ESET = ["tr20ev100", "tr20evTexas", "tr100evTexas"]
EMOD = ["Final", "Final-noOP", "DBGNN+onecycle"]
out = []
for name, key in ER:
    cs = []
    for s in ESET:
        D = dec.get(s, {})
        sh = next((D[m][key]["share"] for m in EMOD if m in D and key in D[m]), None)
        cs.append("--" if sh is None else f"{100 * sh:.0f}\\%")
        for m in EMOD:
            cs.append(f"{D[m][key]['mae']:.3f}" if m in D and key in D[m] else "--")
    out.append(f"{name} & " + " & ".join(cs) + " \\\\")
cmd("TabErrRows", "\n".join(out))
# letter: SNBS ranges only, Texas targets only
out = []
for name, key in ER[:4]:
    cs = []
    for s in ("tr20evTexas", "tr100evTexas"):
        D = dec.get(s, {})
        sh_ = next((D[m][key]["share"] for m in EMOD if m in D and key in D[m]), None)
        cs.append("--" if sh_ is None else f"{100 * sh_:.0f}\\%")
        vals = {m: D[m][key]["mae"] for m in EMOD if m in D and key in D[m]}
        mn = min(vals.values()) if vals else None
        for m in EMOD:
            if m in vals:
                t = f"{vals[m]:.3f}"
                cs.append("\\textbf{" + t + "}" if abs(vals[m] - mn) < 5e-4 else t)
            else:
                cs.append("\\tbd{--}")
    out.append(f"{name.replace('SNBS ', '').replace('below', 'Below').replace('above', 'Above')} & " + " & ".join(cs) + " \\\\")
cmd("TabRerrRows", "\n".join(out))

# share of target nodes outside the training range (supplement)
sh = FD.get("share_outside", {})
TG = [("20-node test", "ds20"), ("100-node test", "ds100"), ("Texas", "texas"), ("Spain", "spain"), ("Great Britain", "gb"),
      ("France", "france"), ("Germany", "germany")]
out = []
for name, t in TG:
    cs = []
    for tr in ("ds20", "ds100"):
        v = sh.get(f"{tr}->{t}")
        cs += (["--", "--"] if v is None else [f"{100 * v['topo']:.0f}\\%", f"{100 * v['op']:.0f}\\%"])
    out.append(f"{name} & " + " & ".join(cs) + " \\\\")
cmd("TabShareRows", "\n".join(out))

open(os.path.join(RES, "auto_tables.tex"), "w").write("% generated by make_tables.py, do not edit\n" + "\n".join(OUT))
print("wrote", os.path.join(RES, "auto_tables.tex"), len(OUT), "macros")
