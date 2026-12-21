"""Analyses of the revision that read cached encodings, Monte Carlo outputs and saved predictions; nothing is trained here.

usage: python3 revision_analyses.py <analysis> [<analysis> ...]

  phys       smallest eigenvalue gap of the stability Laplacian, static margins and winding numbers of every test grid
             -> results/phys_checks.json
  growth     encoding ranges, eigenvalue gap and margins of growth-model grids with 1,000 to 100,000 nodes
             -> results/growth_stats.json
  failures   solitary and multi-node failures (from failure_modes.py) and the errors of the trained models on such nodes
             -> results/failure_modes_ds20.json
  clip       Texas and test-grid accuracy of the 20-node models when every encoding is clipped to the central 99%
             of its training values -> results/clipping_ds20.json
  bootstrap  block bootstrap over 21 modularity regions of the Texas grid -> results/texas_block_bootstrap.json
  knn        spread of SNBS among the 20 nearest training nodes in encoding space, and the error of each model
             on the tenth of the Texas nodes with the widest spread -> results/knn_spread_texas.json
  labels     change of the SNBS labels under heterogeneous parameters, continuous injections and higher loading
             -> results/label_shift.json
  newsets    accuracy, rank correlation and mean signed error of the trained models on the 20-node grids with
             heterogeneous parameters, continuous injections and higher loading, with the encodings of each set and,
             where marked "blind", with the encodings of the benchmark parameters -> results/newsets_summary.json

Predictions are averaged over the initializations of each model (convergence protocol) unless stated otherwise."""
import os, sys, json, time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import analysis_rev as A

RES = os.path.join(ROOT, "results")
K, ALPHA = 9.0, 0.1


def avg_pred(tag, key, setting):
    P = A.preds(tag, key)
    return np.mean([v[setting] for v in P.values() if setting in v], axis=0)


def dump(obj, name):
    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, indent=1)
    print("wrote results/" + name)


def phys():
    import networkx as nx
    out = {}
    for ds in ["ds20", "ds100", "texas", "spain", "gb", "france", "germany"]:
        d = np.load(os.path.join(ROOT, "cache", f"{ds}_test.npz"))
        nn_, ne_ = d["nnodes"], d["nedges"]; offn = np.r_[0, np.cumsum(nn_)]; offe = np.r_[0, np.cumsum(ne_)]
        lam2, marg, wind, nloops = [], [], [], 0
        for g in range(len(nn_)):
            ei = d["ei"][offe[g]:offe[g + 1]].astype(int); ef = d["edge"][offe[g]:offe[g + 1]].astype(float)
            if ei.min() >= offn[g] and offn[g] > 0:
                ei = ei - offn[g]
            n = int(nn_[g]); dth = np.arctan2(ef[:, 4], ef[:, 1])
            und = ei[:, 0] < ei[:, 1]; u, v = ei[und, 0], ei[und, 1]; dt = dth[und]
            W = np.zeros((n, n)); W[u, v] = K * np.cos(dt); W[v, u] = W[u, v]
            LJ = np.diag(W.sum(1)) - W
            lam2.append(np.linalg.eigvalsh(LJ)[1]); marg.append(np.pi / 2 - np.abs(dt).max())
            Gx = nx.Graph(); Gx.add_edges_from(zip(u, v))
            dmap = {(a, b): x for a, b, x in zip(u, v, dt)}
            for cyc in nx.cycle_basis(Gx):
                s = sum(dmap[(a, b)] if (a, b) in dmap else -dmap[(b, a)] for a, b in zip(cyc, cyc[1:] + cyc[:1]))
                nloops += 1
                if int(round(s / (2 * np.pi))) != 0:
                    wind.append(g)
        lam2, marg = np.array(lam2), np.array(marg)
        per = 2 * np.pi / np.sqrt(np.clip(lam2 - ALPHA ** 2 / 4, 1e-12, None))
        out[ds] = dict(n_grids=len(nn_), lam2_min=float(lam2.min()), lam2_med=float(np.median(lam2)), margin_min=float(marg.min()),
                       period_max=float(per.max()), period_med=float(np.median(per)), share_period_gt_30=float((per > 30).mean()),
                       loops=nloops, nonzero_winding=len(wind))
        print(ds, out[ds], flush=True)
    dump(out, "phys_checks.json")


def growth(sizes=(1000, 2000, 3000, 5000, 10000, 20000, 50000, 100000)):
    import scipy.sparse as sp, scipy.sparse.linalg as spla
    sys.argv = sys.argv[:1]
    import scaling as SC, features_sparse as FS
    out = {}
    for n in sizes:
        t0 = time.time()
        E, P = SC.grid(n)
        ei = np.concatenate([E, E[:, ::-1]], 0)
        feats, ef, info = FS.grid_features_sparse(P, ei, k=1024, h=6)
        q = {c: [float(np.median(v)), float(np.quantile(v, 0.005)), float(np.quantile(v, 0.995)), float(np.max(v))]
             for c, v in ((c, np.asarray(v, float)) for c, v in feats.items()) if v.shape[0] == n}
        und = ei[:, 0] < ei[:, 1]; u, v_ = ei[und, 0], ei[und, 1]; w = K * ef[und, 1]
        W = sp.coo_matrix((np.r_[w, w], (np.r_[u, v_], np.r_[v_, u])), shape=(n, n)).tocsr()
        LJ = sp.diags(np.asarray(W.sum(1)).ravel()) - W
        vals = np.sort(spla.eigsh(LJ.tocsc(), k=3, sigma=-1e-4, which="LM", return_eigenvectors=False))
        out[n] = dict(q=q, lam2=float(vals[1]), margin_min=float((np.pi / 2 - np.arccos(np.clip(ef[und, 1], -1, 1))).min()),
                      seconds=time.time() - t0)
        print(n, round(out[n]["lam2"], 5), round(out[n]["margin_min"], 3), f"{time.time() - t0:.0f}s", flush=True)
        dump(out, "growth_stats.json")


def failures():
    Fs = [np.load(os.path.join(ROOT, "failures", f)) for f in ("ds20_0_30.npz", "ds20_30_60.npz")]
    cat = lambda k: np.concatenate([f[k] for f in Fs])
    sb, sol, nf, md, smc = cat("snbs_bench"), cat("solitary"), cat("n_fail"), cat("mean_desync"), cat("snbs_mc")
    n0 = len(sb); y20 = A.labels("ds20")[0]
    assert np.abs(y20[:n0] - sb).max() < 1e-6
    preds = {k: avg_pred("conv", m, "tr20ev20")[:n0] for k, m in (("SwingGNN", "Final"), ("SwingGNN-T", "Final-noOP"), ("DBGNN", "DBGNN+onecycle"))}
    has = nf > 0; w = nf[has]
    out = {"grids": int(n0 // 20), "nodes": int(n0), "M": 200, "failures": int(w.sum()),
           "share_solitary": float(np.nansum(sol[has] * w) / w.sum()), "median_desync_nodes": float(np.median(md[has])),
           "mc_vs_bench_mae": float(np.mean(np.abs(smc - sb))),
           "note": "a node is solitary if at least half of its failures desynchronize one node; tr20ev20; predictions averaged over initializations"}
    for nm, m in (("solitary", has & (sol >= 0.5)), ("multi", has & (sol < 0.5)), ("none", ~has)):
        out[nm] = {"n": int(m.sum()), "mean_snbs": float(sb[m].mean()), "mae": {k: float(np.abs(p[m] - sb[m]).mean()) for k, p in preds.items()}}
        print(nm, out[nm])
    dump(out, "failure_modes_ds20.json")


def clip():
    import torch
    from torch_geometric.data import Batch
    from common import load_raw, Scaler, to_graphs
    import exp as EX
    torch.set_num_threads(1)
    raw_tr = load_raw("ds20", "train", 7000); sc = Scaler().fit(raw_tr)
    keep = np.array([n not in EX.EXTENSIVE for n in raw_tr["names"]])
    lo, hi = np.quantile(sc.node(raw_tr["node"])[:, keep], [0.005, 0.995], axis=0).astype(np.float32)
    elo, ehi = np.quantile(sc.edge(raw_tr["edge"]), [0.005, 0.995], axis=0).astype(np.float32)
    G = {ds: to_graphs(load_raw(ds, "test", None), sc, "snbs") for ds in ("ds20", "ds100", "texas")}

    def predict(m, ds, clipped, bs=200):
        ys, ps = [], []
        with torch.no_grad():
            for i in range(0, len(G[ds]), bs):
                b = Batch.from_data_list(G[ds][i:i + bs])
                if clipped:
                    x = torch.tensor(np.clip(b.xi.numpy(), lo, hi)); x[:, 0] = b.xi[:, 0]; b.xi = x
                    b.ea = torch.tensor(np.clip(b.ea.numpy(), elo, ehi))
                ps.append(m(b).numpy()); ys.append(b.y.numpy().reshape(len(b.y), -1)[:, 0])
        return np.concatenate(ys), np.concatenate(ps)

    out = {}
    for name in ("Final", "Final-noOP"):
        for seed in (0, 1, 2):
            torch.manual_seed(0); m = EX.build(name)
            m.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", f"conv__{name}__ds20__s{seed}.pt"))); m.eval()
            for ds in ("ds20", "ds100", "texas"):
                y0, p0 = predict(m, ds, False); y1, p1 = predict(m, ds, True)
                out[f"{name}|s{seed}|{ds}"] = {"base": A.r2(y0, p0), "clip": A.r2(y1, p1)}
            print(name, seed, {k: v for k, v in out.items() if k.startswith(f"{name}|s{seed}")}, flush=True)
    out["note"] = ("convergence protocol, 20-node training; node and line encodings clipped to the 0.5/99.5% quantiles of the "
                   "20-node training grids, the injected power not clipped")
    dump(out, "clipping_ds20.json")


def bootstrap(B=2000):
    import networkx as nx
    d = np.load(os.path.join(ROOT, "cache", "texas_test.npz")); ei = d["ei"].astype(int); n = int(d["nnodes"][0])
    Gt = nx.Graph(); Gt.add_nodes_from(range(n)); Gt.add_edges_from(map(tuple, ei[ei[:, 0] < ei[:, 1]]))
    comms = nx.community.louvain_communities(Gt, resolution=1.0, seed=0)
    members = [np.array(sorted(c)) for c in comms]
    yt = A.labels("texas")[0]
    P = {f"{nm}_{s}": avg_pred("conv", m, f"tr{s}evTexas") for nm, m in (("SwingGNN", "Final"), ("SwingGNN-T", "Final-noOP"), ("DBGNN", "DBGNN+onecycle"))
         for s in ("20", "100")}
    fx = np.load(os.path.join(ROOT, "preds", "fixed__DBGNN+onecycle__s0.npz"))
    P["DBGNNfix_20"], P["DBGNNfix_100"] = fx["tr20evTexas"], fx["tr100evTexas"]
    pairs = [("SwingGNN-T_20", "DBGNN_20"), ("SwingGNN_20", "DBGNN_20"), ("SwingGNN_100", "DBGNN_100"), ("SwingGNN-T_100", "DBGNN_100"),
             ("SwingGNN-T_20", "SwingGNN_20"), ("SwingGNN-T_20", "DBGNNfix_20"), ("SwingGNN_100", "DBGNNfix_100"), ("SwingGNN-T_100", "DBGNNfix_100")]

    def r2_sel(p, sel):
        yy = yt[sel]; return 1 - ((yy - p[sel]) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()

    rs = np.random.default_rng(0); R = len(members); single = {k: [] for k in P}; diffs = {p: [] for p in pairs}
    for _ in range(B):
        sel = np.concatenate([members[r] for r in rs.integers(0, R, R)])
        vals = {k: r2_sel(p, sel) for k, p in P.items()}
        for k in P: single[k].append(vals[k])
        for a, b in pairs: diffs[(a, b)].append(vals[a] - vals[b])
    J = {"regions": R, "B": B, "note": "predictions averaged over initializations; DBGNNfix = fixed-length DBGNN, seed 0; Louvain regions",
         "single": {k: [A.r2(yt, P[k]), *map(float, np.percentile(single[k], [2.5, 97.5]))] for k in P},
         "diff": {f"{a}-{b}": [A.r2(yt, P[a]) - A.r2(yt, P[b]), *map(float, np.percentile(diffs[(a, b)], [2.5, 97.5]))] for a, b in pairs}}
    dump(J, "texas_block_bootstrap.json")


def knn(k=20):
    from scipy.spatial import cKDTree
    import common
    dt = np.load(os.path.join(ROOT, "cache", "texas_test.npz")); names = list(dt["names"])
    cols = [i for i, n in enumerate(names) if n not in common.EXTENSIVE]
    binary = {n for n in names if n.startswith("is_") or n == "in_core"}

    def tf(X):
        X = X[:, cols].astype(float).copy()
        for j, i in enumerate(cols):
            if names[i] not in binary: X[:, j] = A._slog(X[:, j])
        return X

    y = dt["y"][:, 0].astype(float); out = {}
    for trds, setting in (("ds100", "tr100evTexas"), ("ds20", "tr20evTexas")):
        dd = np.load(os.path.join(ROOT, "cache", f"{trds}_train.npz"))
        Xtr = tf(dd["node"]); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        _, idx = cKDTree((Xtr - mu) / sd).query((tf(dt["node"]) - mu) / sd, k=k)
        ytr = dd["y"][:, 0].astype(float); spread = ytr[idx].std(1)
        top = spread >= np.quantile(spread, 0.9)
        out[setting] = {"median_spread": float(np.median(spread)), "knn_mean_r2": A.r2(y, ytr[idx].mean(1))}
        for key in ("Final", "Final-noOP", "DBGNN+onecycle"):
            e = np.abs(avg_pred("conv", key, setting) - y)
            out[setting][key] = {"mae_top_decile": float(e[top].mean()), "mae_rest": float(e[~top].mean())}
        print(setting, out[setting])
    dump(out, "knn_spread_texas.json")


def labels():
    import glob
    out = {}
    for mode in ("ds20", "ds100", "cont20", "load20"):
        R = [r for f in sorted(glob.glob(os.path.join(ROOT, "het", f"{mode}_*_*.npy"))) for r in np.load(f, allow_pickle=True)]
        if not R: continue
        y = np.concatenate([r["snbs"] for r in R]); b = np.concatenate([r["bench"] for r in R])
        out[{"ds20": "het20", "ds100": "het100"}.get(mode, mode)] = {
            "grids": len(R), "nodes": int(len(y)), "mean_abs_change": float(np.abs(y - b).mean()), "mean_change": float((y - b).mean()),
            "r2_bench_as_pred": A.r2(y, b)}
    print(out)
    dump(out, "label_shift.json")


def newsets():
    import glob
    from scipy.stats import spearmanr
    out = {}
    for tag in ("het20", "cont20", "load20"):
        d = np.load(os.path.join(ROOT, "cache", f"{tag}_test.npz"))
        y = d["y"]; y = (y[:, 0] if y.ndim > 1 else y).astype(float); ok = np.isfinite(y)
        keys = [tag] + ([tag + "blind"] if tag in ("het20", "load20") else [])
        for m in ("Final", "Final-noOP", "DBGNN+onecycle"):
            for tr in ("ds20", "ds100"):
                fs = sorted(glob.glob(os.path.join(ROOT, "preds", f"zeroshot_conv__{m}__{tr}__s*.npz")))
                for key in keys:
                    P = [np.load(f)[key] for f in fs if key in np.load(f).files]
                    if not P:
                        continue
                    out["|".join((tag, key, m, tr))] = dict(
                        n=len(P), r2=float(np.mean([A.r2(y[ok], p[ok]) for p in P])),
                        rho=float(np.mean([spearmanr(y[ok], p[ok])[0] for p in P])),
                        mae=float(np.mean([np.abs(y[ok] - p[ok]).mean() for p in P])),
                        bias=float(np.mean([np.mean(p[ok] - y[ok]) for p in P])))
    out["note"] = "mean over initializations; rho = Spearman over all nodes; bias = mean(pred - label)"
    dump(out, "newsets_summary.json")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["phys", "failures", "clip", "bootstrap", "knn", "labels", "newsets"]
    for name in todo:
        globals()[name]()
