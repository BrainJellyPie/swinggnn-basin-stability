"""Stage-wise wall-clock time and peak memory of the encodings for one grid (single core).
usage: python3 profile_encodings.py texas   -> results/profile_texas.json"""
import os, sys, time, json, resource, tracemalloc
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FE

ROOT = os.path.dirname(os.path.abspath(__file__))


def load_grid(ds="texas", split="test", idx=0):
    d = os.path.join(FE.DATA, FE.SPLIT_DIR[(ds, split)])
    f = h5py.File(os.path.join(d, "input_data.h5"), "r")["grids"]
    k = sorted(f.keys(), key=int)[idx]
    P = np.array(f[k]["node_features"], dtype=float).ravel()
    ei = np.array(f[k]["edge_index"], dtype=np.int64) - 1
    n = len(P); A = np.zeros((n, n)); A[ei[:, 0], ei[:, 1]] = 1.0
    return A, P, ei


def profile(A, P, ei, reps=3):
    out = {}
    tracemalloc.start()
    T = {}
    def tic(): return time.perf_counter()
    for r in range(reps):
        t = tic(); th, L, Lp, ok = FE.solve_fixed_point(A, P); T.setdefault("operating point (Newton, L+)", []).append(tic() - t)
        t = tic(); D = th[:, None] - th[None, :]; W = FE.K * A * np.cos(D); LJ = np.diag(W.sum(1)) - W; LJp = FE.lap_pinv(LJ)
        T.setdefault("stability Laplacian and its pseudoinverse", []).append(tic() - t)
        t = tic(); dL = np.diag(Lp); R = dL[:, None] + dL[None, :] - 2 * Lp; dJ = np.diag(LJp); RJ = dJ[:, None] + dJ[None, :] - 2 * LJp
        T.setdefault("resistances", []).append(tic() - t)
        t = tic(); ts = FE.tree_structure(A); T.setdefault("tree structure", []).append(tic() - t)
        t = tic(); lam, V = np.linalg.eigh(LJ); T.setdefault("eigendecomposition of L_J", []).append(tic() - t)
        t = tic()
        lam = np.clip(lam, 0, None); lk = lam[1:]; wd = np.sqrt(np.clip(lk - FE.ALPHA ** 2 / 4, 1e-9, None))
        E = np.exp(-FE.ALPHA * FE.T_GRID / 2)[None, :]
        X = E * np.sin(wd[:, None] * FE.T_GRID[None, :]) / wd[:, None]
        Vk = V[:, 1:]; own_th = (Vk ** 2) @ X
        T.setdefault("own kick response (modal sum)", []).append(tic() - t)
        t = tic()
        src, dst = ei[:, 0], ei[:, 1]; und = src < dst; s_, d_ = src[und], dst[und]
        marg = (np.pi / 2 - np.abs(D[s_, d_]))
        FE.line_excursion(Vk, X, s_, d_, marg, LJ, len(P))
        T.setdefault("line excursions of all kicks", []).append(tic() - t)
    cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    out["stages_s"] = {k: float(np.median(v)) for k, v in T.items()}
    out["total_s"] = float(sum(out["stages_s"].values()))
    t = time.perf_counter(); FE.grid_features(A, P, ei); out["grid_features_s"] = time.perf_counter() - t
    out["peak_traced_MB"] = peak / 2 ** 20
    out["max_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out["n"], out["lines"] = int(len(P)), int((ei[:, 0] < ei[:, 1]).sum())
    return out


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "texas"
    A, P, ei = load_grid(ds, "test", 0)
    res = profile(A, P, ei, reps=1 if ds == "texas" else 5)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", f"profile_{ds}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
