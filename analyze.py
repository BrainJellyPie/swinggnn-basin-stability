"""Aggregate all results into analysis/figdata.json (paired bootstrap, node classes, learned weights, timing).
usage: python analyze.py [--timing] [--weights]"""
import os, sys, json, glob, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import numpy as np
from common import load_raw, r2, mae, SETTINGS

RES, PRED, AN = os.path.join(ROOT, "results"), os.path.join(ROOT, "preds"), os.path.join(ROOT, "analysis")
os.makedirs(AN, exist_ok=True)
SET = [s[0] for s in SETTINGS]
TEST_OF = {s: t for s, _, t in SETTINGS}

# display names / families (family drives colour)
META = {
    "Final": ("SwingGNN (ours)", "ours"),
    "GraphConv+int-pd": ("GraphConv + enc. + drop.", "enc-gnn"), "GraphConv+int": ("GraphConv + enc.", "enc-gnn"),
    "TAG+int": ("TAG + enc.", "enc-gnn"),
    "DBGNN+onecycle": ("DBGNN (re-trained)", "p-gnn"), "ResGatedGCN": ("ResGatedGCN", "p-gnn"), "PNA": ("PNA", "p-gnn"),
    "TAG": ("TAG", "p-gnn"), "GraphConv": ("GraphConv", "p-gnn"), "GIN": ("GIN", "p-gnn"), "GCN": ("GCN", "p-gnn"),
    "Cheb": ("Cheb", "p-gnn"), "TAGNet-official": ("TAGNet (re-trained)", "p-gnn"),
    "XGB-int": ("XGBoost + enc.", "classic"), "LGBM-int": ("LightGBM + enc.", "classic"),
    "LGBM-official": ("LightGBM (6 measures)", "classic"), "MLP1-official": ("MLP1 (measures)", "classic"),
    "LinReg-official": ("LinReg (measures)", "classic"), "Ridge-phys": ("Ridge (37 enc.)", "classic"),
}
# numbers as published (R2 in %, their own training budgets); arXiv 2212.11130 Tab.1 and arXiv 2407.12419 Tab.1
PUBLISHED = {   # Nauck et al., Chaos 33, 103103 (2023), Table I; Nauck et al., PMLR 251 (2024), Table 1 (DBGNN)
    "TAGNet [Nauck'23]": [82.50, 88.32, 66.32, 58.43, 83.31],
    "ArmaNet [Nauck'23]": [82.22, 88.35, 67.12, 52.50, 63.95],
    "GCNNet [Nauck'23]": [70.74, 75.19, 58.24, 50.17, 48.56],
    "SAGENet [Nauck'23]": [65.65, 75.44, 52.30, 33.45, 54.38],
    "DBGNN [Nauck'24]": [85.68, 90.08, 73.73, None, None],
}
PUB_STD = {"TAGNet [Nauck'23]": [0.36, 0.10, 0.74, 1.25, 1.46], "ArmaNet [Nauck'23]": [0.12, 0.12, 0.80, 2.68, 2.27],
           "GCNNet [Nauck'23]": [0.15, 0.14, 0.47, 3.60, 1.02], "SAGENet [Nauck'23]": [0.13, 0.33, 0.35, 1.00, 0.41],
           "DBGNN [Nauck'24]": [0.10, 0.02, 0.07, None, None]}


def load_res(tag):
    p = os.path.join(RES, f"{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def truth():
    T, groups, cls = {}, {}, {}
    names = None
    for ds in ["ds20", "ds100", "texas"]:
        r = load_raw(ds, "test")
        names = r["names"]
        T[ds] = r["y"][:, 0].astype(np.float64)
        groups[ds] = np.repeat(np.arange(len(r["nnodes"])), r["nnodes"]) if ds != "texas" else np.arange(r["nnodes"][0])
        X = r["node"]
        c = np.full(len(X), "bulk", dtype=object)
        for flag, lab in [("is_root", "root"), ("is_inner_tree", "inner tree"), ("is_prop_leaf", "proper leaf"),
                          ("is_sprout", "sprout")]:
            c[X[:, names.index(flag)] > 0.5] = lab
        cls[ds] = c
    return T, groups, cls


def summarize(res, settings=SET):
    out = {}
    for m, seeds in res.items():
        rec = {"seeds": sorted(int(s) for s in seeds)}
        for s in settings:
            v = [seeds[k]["test"][s]["r2"] for k in seeds if s in seeds[k]["test"]]
            a = [seeds[k]["test"][s]["mae"] for k in seeds if s in seeds[k]["test"]]
            if v: rec[s] = {"r2": float(np.mean(v)), "r2_std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                            "mae": float(np.mean(a)), "mae_std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, "r2_all": v}
        for k in ["ds20", "ds100", "shift"]:
            v = [seeds[q]["val"][k] for q in seeds if k in seeds[q]["val"]]
            if v: rec["val_" + k] = float(np.mean(v))
        if all(s in rec for s in settings):
            rec["avg_r2"] = float(np.mean([rec[s]["r2"] for s in settings]))
            per_seed = [np.mean([seeds[k]["test"][s]["r2"] for s in settings]) for k in seeds]
            rec["avg_r2_std"] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0
        any_ = next(iter(seeds.values()))
        rec["n_params"] = any_.get("n_params"); rec["time_s"] = float(np.mean([seeds[k]["time_s"] for k in seeds]))
        if "hist" in any_:
            rec["hist"] = {ds: np.mean([seeds[k]["hist"][ds] for k in seeds if ds in seeds[k]["hist"]], 0).tolist()
                           for ds in any_["hist"]}
        out[m] = rec
    return out


def preds_of(tag, m, setting):
    P = []
    for f in sorted(glob.glob(os.path.join(PRED, f"{tag}__{m}__s*.npz"))):
        d = np.load(f)
        if setting in d: P.append(d[setting].astype(np.float64))
    return np.array(P)            # (seeds, nodes)


def grid_stats(y, P, g):
    G = g.max() + 1
    sy = np.bincount(g, y, G); syy = np.bincount(g, y * y, G); cnt = np.bincount(g, None, G)
    sse = np.stack([np.bincount(g, (y - p) ** 2, G) for p in P], 1)      # (G, seeds)
    sae = np.stack([np.bincount(g, np.abs(y - p), G) for p in P], 1)
    return cnt, sy, syy, sse, sae


def boot_r2(stats, counts):
    cnt, sy, syy, sse, _ = stats
    N = counts @ cnt; Sy = counts @ sy; Syy = counts @ syy; SSE = counts @ sse          # (B,) (B,seeds)
    sst = Syy - Sy ** 2 / N
    return 1 - SSE / sst[:, None]                                                        # (B, seeds)


def bootstrap(tag, methods, ref="Final", B=2000, seed=0):
    T, groups, _ = truth()
    out = {}
    rng = np.random.default_rng(seed)
    for s in SET:
        ds = TEST_OF[s]; y = T[ds]; g = groups[ds]; G = g.max() + 1
        idx = rng.integers(0, G, size=(B, G)); counts = np.zeros((B, G))
        np.add.at(counts, (np.repeat(np.arange(B), G), idx.ravel()), 1)
        Pr = preds_of(tag, ref, s)
        if len(Pr) == 0: continue
        Pr = Pr.mean(0, keepdims=True)                       # seed-averaged predictions
        br = boot_r2(grid_stats(y, Pr, g), counts)[:, 0]
        out[s] = {"ref_point": float(r2(y, Pr[0]))}
        out[s].update({"ref_ci": [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))], "delta": {}})
        for m in methods:
            if m == ref: continue
            Pm = preds_of(tag, m, s)
            if len(Pm) == 0: continue
            Pm = Pm.mean(0, keepdims=True)
            bm = boot_r2(grid_stats(y, Pm, g), counts)[:, 0]
            d = br - bm
            out[s]["delta"][m] = {"point": float(r2(y, Pr[0]) - r2(y, Pm[0])), "mean": float(d.mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                                  "p_le0": float((d <= 0).mean()), "ci_m": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]}
    return out


def node_classes(tag, methods):
    T, groups, cls = truth()
    out = {}
    for s in ["tr100ev100", "tr20ev100", "tr100evTexas", "tr20evTexas"]:
        ds = TEST_OF[s]; y = T[ds]; c = cls[ds]
        out[s] = {"counts": {k: int((c == k).sum()) for k in ["bulk", "root", "inner tree", "proper leaf", "sprout"]},
                  "mean_y": {k: float(y[c == k].mean()) for k in ["bulk", "root", "inner tree", "proper leaf", "sprout"] if (c == k).any()},
                  "mae": {}, "r2": {}}
        for m in methods:
            P = preds_of(tag, m, s)
            if len(P) == 0: continue
            out[s]["mae"][m] = {k: float(np.mean([np.abs(y[c == k] - p[c == k]).mean() for p in P]))
                                for k in out[s]["counts"] if (c == k).sum() > 0}
            out[s]["r2"][m] = {k: float(np.mean([r2(y[c == k], p[c == k]) for p in P]))
                               for k in out[s]["counts"] if (c == k).sum() > 5}
    return out


def texas_maps(tag, methods):
    T, _, cls = truth()
    r = load_raw("texas", "test")
    lp = os.path.join(AN, "texas_layout_spring.npy")
    if not os.path.exists(lp):   # 2-D drawing positions of the Texas grid, used only for visualisation
        import networkx as nx
        G = nx.Graph(); G.add_nodes_from(range(int(r["nnodes"][0]))); G.add_edges_from(r["ei"].tolist())
        pos = nx.spring_layout(G, seed=0); np.save(lp, np.array([pos[i] for i in range(G.number_of_nodes())]))
    lay = np.load(lp)
    ei = r["ei"]; und = ei[ei[:, 0] < ei[:, 1]]
    out = {"xy": np.round(lay, 4).tolist(), "edges": und.tolist(), "y": np.round(T["texas"], 4).tolist(),
           "cls": list(cls["texas"]), "pred": {}}
    for s in ["tr100evTexas", "tr20evTexas"]:
        out["pred"][s] = {}
        for m in methods:
            P = preds_of(tag, m, s)
            if len(P): out["pred"][s][m] = np.round(P.mean(0), 4).tolist()
    return out


def scatter_sample(tag, methods, settings=("tr20ev100", "tr100evTexas", "tr20evTexas"), n=40000, seed=0):
    T, _, _ = truth(); rng = np.random.default_rng(seed); out = {}
    for s in settings:
        y = T[TEST_OF[s]]; idx = np.arange(len(y)) if len(y) <= n else np.sort(rng.choice(len(y), n, replace=False))
        out[s] = {"y": np.round(y[idx], 4).tolist(), "pred": {}}
        for m in methods:
            P = preds_of(tag, m, s)
            if len(P): out[s]["pred"][m] = np.round(P.mean(0)[idx], 4).tolist()
    return out


def learned_weights(seeds=(0, 1, 2, 3, 4), n=30000):
    """softplus(phi(e_ij)) of every swing layer of the trained ds100 models, on Texas + ds100 test lines."""
    import torch, exp as E
    from common import Scaler, to_graphs
    from torch_geometric.data import Batch
    import torch.nn.functional as F
    tr = load_raw("ds100", "train"); sc = Scaler().fit(tr)
    out = {}
    rng = np.random.default_rng(0)
    for ds in ["texas", "ds100"]:
        r = load_raw(ds, "test", 1 if ds == "texas" else 300)
        gl = to_graphs(r, sc); b = Batch.from_data_list(gl)
        raw_e = r["edge"]                             # load, cos, R, RJ*K, signed flow (directed edges)
        W = []
        for s in seeds:
            p = os.path.join(ROOT, "ckpt", f"main__Final__ds100__s{s}.pt")
            if not os.path.exists(p): continue
            m = E.build("Final"); m.load_state_dict(torch.load(p)); m.eval()
            with torch.no_grad():
                ws = [F.softplus(l.wnet(b.ea)).squeeze(-1).numpy() for l in m.trunk.layers]
            W.append(np.stack(ws, 0))
        if not W: continue
        W = np.stack(W, 0)                            # (seeds, layers, E)
        Wn = W / np.median(W, axis=2, keepdims=True)  # scale-free per layer
        und = np.where(r["ei"][:, 0] < r["ei"][:, 1])[0]
        idx = und if len(und) <= n else np.sort(rng.choice(und, n, replace=False))
        from scipy.stats import spearmanr
        rho = {q: [[float(spearmanr(raw_e[und, k], W[s_, l, und]).correlation) for l in range(W.shape[1])]
                   for s_ in range(W.shape[0])] for q, k in [("load", 0), ("cos", 1), ("R", 2), ("RJ", 3)]}
        out[ds] = {"load": np.round(raw_e[idx, 0], 5).tolist(), "R": np.round(raw_e[idx, 2], 5).tolist(),
                   "RJ": np.round(raw_e[idx, 3], 5).tolist(),
                   "w_mean": np.round(Wn[:, :, idx].mean(0), 5).tolist(), "spearman": rho, "n_seeds": int(W.shape[0])}
    return out


def timing():
    """wall-clock per grid: physics encodings (features.py) and model inference, single CPU thread."""
    import torch, h5py, exp as E, features as Fe
    from common import Scaler, to_graphs
    from torch_geometric.data import Batch
    torch.set_num_threads(1)
    out = {}
    tr = load_raw("ds20", "train", 1000); sc = Scaler().fit(tr)
    m = E.build("Final"); m.eval()
    for ds, ng in [("ds20", 200), ("ds100", 100), ("texas", 1)]:
        d = os.path.join(Fe.DATA, Fe.SPLIT_DIR[(ds, "test")])
        f = h5py.File(os.path.join(d, "input_data.h5"), "r")["grids"]
        keys = sorted(f.keys(), key=int)[:ng]
        t0 = time.time()
        for k in keys:
            P = np.array(f[k]["node_features"], float); ei = np.array(f[k]["edge_index"], dtype=np.int64) - 1
            nn_ = len(P); A = np.zeros((nn_, nn_)); A[ei[:, 0], ei[:, 1]] = 1
            Fe.grid_features(A, P, ei)
        tf = (time.time() - t0) / ng
        r = load_raw(ds, "test", ng); gl = to_graphs(r, sc)
        with torch.no_grad():
            t0 = time.time()
            for rep in range(3):
                for g in gl: m(Batch.from_data_list([g]))
            ti = (time.time() - t0) / (3 * ng)
        out[ds] = {"n": int(r["nnodes"][0]), "features_s": tf, "inference_s": ti}
        print(ds, out[ds], flush=True)
    # Monte-Carlo label cost as reported by Nauck et al. (arXiv 2212.11130): 127,000 CPU h for the Texas grid
    out["reported_mc"] = {"texas_cpu_h": 127000, "synthetic_cpu_h": 550000, "synthetic_grids": 20000}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--timing", action="store_true"); ap.add_argument("--weights", action="store_true")
    a = ap.parse_args()
    path = os.path.join(AN, "figdata.json")
    FD = json.load(open(path)) if os.path.exists(path) else {}
    main = load_res("main")
    FD["meta"] = META; FD["published"] = PUBLISHED; FD["published_std"] = PUB_STD; FD["settings"] = SET
    FD["main"] = summarize(main)
    methods = list(main.keys())
    FD["boot"] = bootstrap("main", methods)
    key_m = [m for m in ["Final", "GraphConv+int-pd", "XGB-int", "DBGNN+onecycle", "ResGatedGCN", "TAG", "PNA",
                         "GraphConv+int", "LGBM-official", "TAG+int", "LGBM-int"] if m in main]
    FD["classes"] = node_classes("main", key_m)
    FD["texas"] = texas_maps("main", key_m)
    FD["scatter"] = scatter_sample("main", key_m)
    # ds20-trained experiments: ablations, dropout sweep, learning curves (Final@7000 and baselines@7000 reuse main)
    abl = summarize(load_res("abl"), ["tr20ev20", "tr20ev100", "tr20evTexas"])
    m20 = summarize({m: v for m, v in main.items()}, ["tr20ev20", "tr20ev100", "tr20evTexas"])
    abl["Final"] = m20.get("Final", {})
    FD["abl"] = abl
    lc = {}
    for n in [250, 500, 1000, 2000, 4000]:
        lc[str(n)] = summarize(load_res(f"lc{n}"), ["tr20ev20", "tr20ev100", "tr20evTexas"])
    lc["7000"] = {m: m20[m] for m in ["Final", "GraphConv+int-pd", "ResGatedGCN", "TAG", "PNA", "XGB-int", "DBGNN+onecycle"] if m in m20}
    FD["lc"] = lc
    if a.weights: FD["weights"] = learned_weights()
    if a.timing: FD["timing"] = timing()
    elif os.path.exists(os.path.join(AN, "timing_saved.json")): FD["timing"] = json.load(open(os.path.join(AN, "timing_saved.json")))
    json.dump(FD, open(path, "w"))
    # console summary
    rows = sorted(FD["main"].items(), key=lambda kv: -kv[1].get("avg_r2", -9))
    print(f"{'method':24s} " + " ".join(f"{s:>12s}" for s in SET) + "   avg")
    for m, r in rows:
        print(f"{m:24s} " + " ".join(f"{r[s]['r2']:.3f}±{r[s]['r2_std']:.3f}" if s in r else f"{'-':>12s}" for s in SET)
              + (f"  {r['avg_r2']:.3f}" if 'avg_r2' in r else "") + f"  n={len(r['seeds'])}")
