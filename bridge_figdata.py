"""Builds results/figdata_bridge.json in the format of the original figure scripts (figure_code/*.py), with the
converged results of the revision in place of the fixed-length ones. Fixed-length parts (ablations, learning curves,
line weights) are copied from the original figdata.json unchanged.
usage: python3 bridge_figdata.py <original figdata.json>"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import analysis_rev as A

OLD = json.load(open(sys.argv[1]))
FD = json.load(open(os.path.join(A.RES, "figdata_rev.json")))
CONV = ["Final", "Final-noOP", "DBGNN+onecycle", "TAGNet-official", "PNA", "ResGatedGCN", "TAG+int", "GraphConv+int-pd"]
out = {k: OLD[k] for k in ("published", "published_std", "settings", "abl", "lc", "weights", "timing")}
out["meta"] = dict(OLD["meta"]); out["meta"]["Final"] = ["SwingGNN", "ours"]; out["meta"]["Final-noOP"] = ["SwingGNN-T", "ours"]

# converged summaries with validation histories
R = A.load_results("conv"); main = {}
for k in CONV:
    if k not in R: continue
    runs = R[k]; e = {"seeds": sorted(runs)}
    for s in A.SETTINGS:
        v = [runs[sd]["test"][s]["r2"] for sd in runs if s in runs[sd].get("test", {})]
        m = [runs[sd]["test"][s]["mae"] for sd in runs if s in runs[sd].get("test", {})]
        if v: e[s] = {"r2": float(np.mean(v)), "r2_std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "mae": float(np.mean(m)),
                      "mae_std": float(np.std(m, ddof=1)) if len(m) > 1 else 0.0, "r2_all": v}
    if all(s in e for s in A.SETTINGS):
        per_seed = [np.mean([runs[sd]["test"][s]["r2"] for s in A.SETTINGS]) for sd in runs if all(s in runs[sd]["test"] for s in A.SETTINGS)]
        e["avg_r2"] = float(np.mean([e[s]["r2"] for s in A.SETTINGS])); e["avg_r2_std"] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0
    e["n_params"] = next(iter(runs.values())).get("n_params")
    e["hist"] = {}
    for ds in ("ds20", "ds100"):
        H = [runs[sd]["hist"][ds] for sd in runs if ds in runs[sd].get("hist", {}) and runs[sd]["hist"][ds]]
        if H:  # best-so-far validation R2, averaged over initializations on the common epoch range
            L = min(len(h) for h in H); e["hist"][ds] = np.mean([np.maximum.accumulate(np.array(h[:L], float)) for h in H], 0).tolist()
    main[k] = e
out["main"] = main

# paired bootstrap of both SwingGNN variants against two baselines
boot = {}
for ref_name, ref in (("SwingGNN", "Final"), ("SwingGNN-T", "Final-noOP")):
    for s, D in FD.get("conv_boot", {}).get(ref_name, {}).items():
        for k, d in D.items():
            boot.setdefault(s, {}).setdefault(ref, {})[k] = {"point": d["diff"], "mean": d["diff"], "lo": d["lo"], "hi": d["hi"]}
out["boot2"] = boot

# Texas maps, node classes and prediction densities
TX = dict(OLD["texas"]); TX["pred"] = {}
for s in ("tr100evTexas", "tr20evTexas"):
    TX["pred"][s] = {}
    for k in ("Final", "Final-noOP", "DBGNN+onecycle"):
        p, n = A.ensemble("conv", k, s)
        if p is not None: TX["pred"][s][k] = p.tolist()
out["texas"] = TX
CL = {"bulk": "is_bulk", "root": "is_root", "sprout": "is_sprout", "proper leaf": "is_prop_leaf", "inner tree": "is_inner_tree"}
classes = {}
for s in ("tr100ev100", "tr100evTexas", "tr20ev100", "tr20evTexas"):
    y, gid, feats = A.labels(A.SET_DS[s])
    C = {"counts": {c: int((feats[f] > 0.5).sum()) for c, f in CL.items()}, "mean_y": {}, "mae": {}, "r2": {}}
    for c, f in CL.items(): C["mean_y"][c] = float(y[feats[f] > 0.5].mean())
    for k in ("Final", "Final-noOP", "DBGNN+onecycle", "TAG+int", "PNA"):
        p, n = A.ensemble("conv", k, s)
        if p is None: continue
        C["mae"][k] = {c: float(np.abs(p - y)[feats[f] > 0.5].mean()) for c, f in CL.items()}
    classes[s] = C
out["classes"] = classes
y, _, _ = A.labels("ds100"); sc = {"y": y.tolist(), "pred": {}}
for k in ("Final", "Final-noOP", "DBGNN+onecycle"):
    p, n = A.ensemble("conv", k, "tr20ev100")
    if p is not None: sc["pred"][k] = p.tolist()
out["scatter"] = {"tr20ev100": sc}

# share outside vs advantage of SwingGNN-T, and scaling
SET_OF = {"ds20->ds20": "tr20ev20", "ds100->ds100": "tr100ev100", "ds20->ds100": "tr20ev100", "ds20->texas": "tr20evTexas", "ds100->texas": "tr100evTexas"}
pairs = []
for key, v in FD.get("share_outside", {}).items():
    tr, tgt = key.split("->")
    if key in SET_OF:
        a, b = main.get("Final-noOP", {}).get(SET_OF[key]), main.get("Final", {}).get(SET_OF[key])
        if not (a and b): continue
        a, b = a["r2"], b["r2"]
    else:
        Z = FD.get("zeroshot_conv", {})
        try: a, b = Z["Final-noOP"][tr][tgt]["r2"], Z["Final"][tr][tgt]["r2"]
        except KeyError: continue
    pairs.append({"tr": tr, "tgt": tgt, "share": v["op"], "d": a - b})
out["share_pairs"] = pairs
out["scaling_curve"] = FD.get("scaling_curve"); out["profile_texas"] = FD.get("profile_texas"); out["scaling_texas"] = FD.get("scaling_texas")
json.dump(out, open(os.path.join(A.RES, "figdata_bridge.json"), "w"))
print("wrote figdata_bridge.json:", sorted(main), len(pairs), "pairs")
