"""Computing time and memory of the encodings for large grids.
usage:
  python3 scaling.py texas             approximate encodings on the Texas grid for several settings; accuracy against
                                       the exact encodings; writes cache/texas_sp<k>h<h>_test.npz, results/scaling_texas.json
  python3 scaling.py one <n> <method>  one measurement (method dense or sparse) on a growth-model grid; prints JSON
  python3 scaling.py curve             all sizes, each measurement in its own process; results/scaling_curve.json"""
import os, sys, json, time, resource, subprocess
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import numpy as np
import features as FE, features_sparse as FS
GRIDS = os.path.join(ROOT, "scaling_grids"); os.makedirs(GRIDS, exist_ok=True)
SIZES = [1000, 2000, 3000, 5000, 10000, 20000, 50000, 100000]
DENSE_MAX = 3000


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def texas():
    d = np.load(os.path.join(ROOT, "cache", "texas_test.npz")); names = list(d["names"]); X = d["node"].astype(float); E = d["edge"].astype(float)
    ei = d["ei"]; P = X[:, names.index("P")]
    out = {}
    for k, h in [(256, 6), (256, 8), (1024, 6), (1024, 8), (1024, 10)]:
        T = {}; t0 = time.perf_counter()
        feats, ef, info = FS.grid_features_sparse(P, ei, k=k, h=h, timings=T)
        tot = time.perf_counter() - t0
        acc = {}
        for c in names:
            if c in FS.EXCLUDED: continue
            a, b = X[:, names.index(c)], np.asarray(feats[c], float)
            if a.std() == 0: continue
            acc[c] = {"pearson_slog": float(np.corrcoef(slog(a), slog(b))[0, 1]),
                      "median_rel_err": float(np.median(np.abs(a - b) / (np.abs(a) + 1e-12)))}
        for j, c in enumerate(["line_load", "line_cos", "line_R", "line_RJ", "line_signed_flow"]):
            acc[c] = {"pearson_slog": float(np.corrcoef(slog(E[:, j]), slog(ef[:, j]))[0, 1]),
                      "median_rel_err": float(np.median(np.abs(E[:, j] - ef[:, j]) / (np.abs(E[:, j]) + 1e-12)))}
        out[f"k{k}_h{h}"] = {"k": k, "h": h, "total_s": tot, "stages_s": T, "info": info, "accuracy": acc}
        node = np.stack([np.asarray(feats[c], float) for c in names], 1).astype(np.float32)
        np.savez_compressed(os.path.join(ROOT, "cache", f"texas_sp{k}h{h}_test.npz"), node=node, edge=ef.astype(np.float32), ei=ei,
                            graph=d["graph"], y=d["y"], csv=d["csv"], gid=d["gid"], nnodes=d["nnodes"], nedges=d["nedges"], names=d["names"])
        print(k, h, f"{tot:.1f}s", {a: round(b, 2) for a, b in T.items()},
              "min pearson", round(min(v["pearson_slog"] for v in acc.values()), 4), flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", "scaling_texas.json"), "w"), indent=1)


def paired_power(xy, rng):
    """sources and sinks in pairs of spatially adjacent nodes (Morton order of the coordinates), so that every region of
    the grid is balanced; the sign within each pair is random"""
    n = len(xy); q = np.clip((xy * 65535).astype(np.int64), 0, 65535)
    def spread(v):
        v = (v | (v << 8)) & 0x00FF00FF; v = (v | (v << 4)) & 0x0F0F0F0F
        v = (v | (v << 2)) & 0x33333333; v = (v | (v << 1)) & 0x55555555; return v
    order = np.argsort(spread(q[:, 0]) | (spread(q[:, 1]) << 1), kind="stable")
    P = np.zeros(n); m = n // 2 * 2
    sign = rng.choice([-1.0, 1.0], size=m // 2)
    P[order[0:m:2]] = sign; P[order[1:m:2]] = -sign
    return P


def grid(n):
    import gen_growth as GG
    f = os.path.join(GRIDS, f"grid_{n}.npz")
    if os.path.exists(f):
        z = np.load(f); return z["E"], z["P"]
    xy, E = GG.grow(n, seed=n)
    rng = np.random.default_rng(n)
    s, d = E[:, 0], E[:, 1]
    for attempt in range(50):
        P = paired_power(xy, rng)
        th, ok, it = FS.operating_point(n, s, d, P)
        # accept only a stable operating point: converged and every line within its static limit pi/2
        if ok and np.all(np.cos(th[s] - th[d]) > 0): break
    else:
        raise RuntimeError(f"no stable operating point for n={n}")
    np.savez_compressed(f, E=E, P=P, xy=xy, attempts=attempt + 1)
    return E, P


def one(n, method):
    E, P = grid(n)
    ei = np.concatenate([E, E[:, ::-1]], 0)
    T = {}; t0 = time.perf_counter()
    if method == "dense":
        A = np.zeros((n, n)); A[ei[:, 0], ei[:, 1]] = 1.0
        t = time.perf_counter(); FE.grid_features(A, P, ei); T["all stages"] = time.perf_counter() - t
        info = {}
    else:
        feats, ef, info = FS.grid_features_sparse(P, ei, k=1024, h=6, timings=T)
    tot = time.perf_counter() - t0
    res = {"n": n, "lines": int(len(E)), "method": method, "total_s": tot, "stages_s": T, "info": info,
           "max_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    if method == "sparse":
        import torch; torch.set_num_threads(1)
        from torch_geometric.data import Data
        sys.argv = [sys.argv[0]]
        import exp as EX
        torch.manual_seed(0); model = EX.build("Final").eval()
        names = list(np.load(os.path.join(ROOT, "cache", "ds20_test.npz"))["names"])
        keep = [c for c in names if c not in FS.EXCLUDED]
        X = np.stack([np.asarray(feats[c], float) for c in keep], 1); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        Ea = (ef - ef.mean(0)) / (ef.std(0) + 1e-6)
        g = Data(xp=torch.tensor(P[:, None], dtype=torch.float32), xi=torch.tensor(X, dtype=torch.float32),
                 edge_index=torch.tensor(ei.T.copy()), ea=torch.tensor(Ea, dtype=torch.float32), num_nodes=n)
        g.batch = torch.zeros(n, dtype=torch.long)
        ts = []
        with torch.no_grad():
            for _ in range(3):
                t = time.perf_counter(); model(g); ts.append(time.perf_counter() - t)
        res["network_s"] = float(np.median(ts))
        res["max_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        # grid statistics, computed after all time and memory measurements
        import scipy.sparse as sp, scipy.sparse.linalg as spla
        q = {}
        for c, v in feats.items():
            v = np.asarray(v, float)
            if v.shape[0] == n:
                q[c] = [float(np.median(v)), float(np.quantile(v, 0.005)), float(np.quantile(v, 0.995)), float(v.max())]
        und = ei[:, 0] < ei[:, 1]; u, v_ = ei[und, 0], ei[und, 1]; w = FS.K * ef[und, 1]
        W = sp.coo_matrix((np.r_[w, w], (np.r_[u, v_], np.r_[v_, u])), shape=(n, n)).tocsr()
        LJ = (sp.diags(np.asarray(W.sum(1)).ravel()) - W).tocsc()
        lam = np.sort(spla.eigsh(LJ, k=3, sigma=-1e-4, which="LM", return_eigenvectors=False))
        res["stats"] = {"quantiles": q, "lambda2": float(lam[1]),
                        "margin_min": float((np.pi / 2 - np.arccos(np.clip(ef[und, 1], -1, 1))).min())}
    print("RESULT " + json.dumps(res), flush=True)


def curve():
    path = os.path.join(ROOT, "results", "scaling_curve.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for n in SIZES:
        grid(n)
        for method in (["sparse", "dense"] if n <= DENSE_MAX else ["sparse"]):
            key = f"{method}_{n}"
            if key in res: continue
            p = subprocess.run([sys.executable, __file__, "one", str(n), method], capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                print("failed", key, p.stderr[-2000:], flush=True); continue
            res[key] = json.loads(line[-1][7:])
            json.dump(res, open(path, "w"), indent=1)
            print(key, f"{res[key]['total_s']:.1f}s", f"{res[key]['max_rss_MB']:.0f}MB", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "texas": texas()
    elif sys.argv[1] == "one": one(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "curve": curve()
