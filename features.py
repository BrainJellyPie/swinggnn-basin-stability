"""Physics feature extraction for the Nauck et al. synthetic power-grid stability datasets.

For every grid we compute:
  * the synchronous fixed point theta* of the second-order Kuramoto (swing) model
      theta_i'' = -alpha theta_i' + P_i - K sum_j A_ij sin(theta_i - theta_j),   K=9, alpha=0.1
  * the stability (Jacobian) Laplacian L_J with weights K cos(theta_i*-theta_j*)
  * node features (graph-level physics positional encodings) and edge features.
Results are cached as .npz per (dataset, split).
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np, h5py, pandas as pd

K = 9.0
ALPHA = 0.1
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(ROOT, "cache"); os.makedirs(CACHE, exist_ok=True)

SPLIT_DIR = {("ds20", "train"): "ds20/ds20/train", ("ds20", "valid"): "ds20/ds20/valid", ("ds20", "test"): "ds20/ds20/test",
             ("ds100", "train"): "ds100/ds100/train", ("ds100", "valid"): "ds100/ds100/valid", ("ds100", "test"): "ds100/ds100/test",
             ("texas", "test"): "texas/texas"}
# real grid topologies of the companion data of Nauck et al. (Zenodo 10686691), same dynamics and label protocol as Texas
_REAL = os.path.join(DATA, "europe", "datasets")
SPLIT_DIR.update({("spain", "test"): os.path.join(_REAL, "osf_spain"), ("gb", "test"): os.path.join(_REAL, "osf_gb"),
                  ("france", "test"): os.path.join(_REAL, "osf_france"), ("germany", "test"): os.path.join(_REAL, "elmod")})
CSV_COLS = ["P", "degree", "average_neighbor_degree", "clustering", "current_flow_betweenness_centrality", "closeness_centrality"]
KICK_T = float(os.environ.get("KICK_T", "30"))           # window of the linear kick response
T_GRID = np.linspace(0.0, KICK_T, int(round(8 * KICK_T)) + 1)[1:]  # linear-response time grid (step 0.125)
CACHE_SUFFIX = os.environ.get("CACHE_SUFFIX", "")


def lap_pinv(L):
    """Moore-Penrose inverse of a connected-graph Laplacian: (L + 11^T/n)^-1 - 11^T/n (numerically robust)."""
    n = L.shape[0]
    J = np.full((n, n), 1.0 / n)
    return np.linalg.inv(L + J) - J


def solve_fixed_point(A, P):
    n = len(P)
    L = np.diag(A.sum(1)) - A
    Lp = lap_pinv(L)
    th = Lp @ P / K
    for _ in range(50):
        D = th[:, None] - th[None, :]
        f = P - K * (A * np.sin(D)).sum(1)
        W = K * A * np.cos(D)
        J = np.diag(W.sum(1)) - W  # = -df/dtheta
        step = np.linalg.lstsq(J, f, rcond=None)[0]
        th = th + step
        th -= th.mean()
        if np.abs(f).max() < 1e-10:
            break
    D = th[:, None] - th[None, :]
    ok = np.abs(P - K * (A * np.sin(D)).sum(1)).max() < 1e-6
    return th, L, Lp, ok


def tree_structure(A):
    """2-core peeling: returns in_core, depth (distance to core), branch size (nodes hanging below incl. self),
    tree nodes attached to a root, and Nitzbon-style classes."""
    n = A.shape[0]
    deg = A.sum(1).astype(int)
    alive = np.ones(n, bool); d = deg.copy()
    order = []
    leaves = list(np.where(d <= 1)[0])
    while leaves:
        v = leaves.pop()
        if not alive[v]:
            continue
        alive[v] = False; order.append(v)
        for u in np.where(A[v] > 0)[0]:
            if alive[u]:
                d[u] -= 1
                if d[u] == 1:
                    leaves.append(u)
    in_core = alive.copy()
    if not in_core.any():  # pure tree: use the node removed last as core
        in_core[order[-1]] = True
    # parent: for a removed node, the neighbor that was still alive when it was removed (towards the core)
    removed_at = {v: i for i, v in enumerate(order)}
    parent = -np.ones(n, int)
    for v in order:
        if in_core[v]:
            continue
        nb = np.where(A[v] > 0)[0]
        cand = [u for u in nb if in_core[u] or removed_at.get(u, 1e18) > removed_at[v]]
        parent[v] = cand[0] if cand else -1
    branch = np.ones(n)
    for v in order:  # leaves first
        if not in_core[v] and parent[v] >= 0:
            branch[parent[v]] += branch[v]
    depth = np.zeros(n)
    for v in reversed(order):
        if not in_core[v] and parent[v] >= 0:
            depth[v] = depth[parent[v]] + 1
    attached = np.where(in_core, branch - 1, 0.0)
    is_leaf = deg == 1
    is_root = in_core & (attached > 0)
    is_bulk = in_core & (attached == 0)
    is_sprout = np.zeros(n, bool); is_prop_leaf = np.zeros(n, bool)
    for v in np.where(is_leaf)[0]:
        p = np.where(A[v] > 0)[0][0]
        if in_core[p]:
            is_sprout[v] = True
        else:
            is_prop_leaf[v] = True
    is_inner_tree = (~in_core) & (~is_leaf)
    # tree size of the whole appendage the node belongs to
    top = np.arange(n)
    for v in reversed(order):
        if not in_core[v] and parent[v] >= 0 and not in_core[parent[v]]:
            top[v] = top[parent[v]]
    tree_size = np.where(in_core, attached, branch[top])
    return dict(in_core=in_core.astype(float), depth=depth, branch=branch, attached=attached, tree_size=tree_size,
                is_leaf=is_leaf.astype(float), is_root=is_root.astype(float), is_bulk=is_bulk.astype(float),
                is_sprout=is_sprout.astype(float), is_prop_leaf=is_prop_leaf.astype(float), is_inner_tree=is_inner_tree.astype(float))


def line_excursion(Vk, X, s_, d_, marg, LJ, n):
    """For a unit frequency kick at node i in the linearised swing equation, the maximum over time of
    |dtheta_a - dtheta_b| / (pi/2 - |theta*_ab|) over all lines (worst) and over lines incident to i (worst_own)."""
    m = len(s_)
    worst = np.zeros(n); worst_own = np.zeros(n)
    if n <= 300:
        dV = Vk[s_] - Vk[d_]                                                        # (m, n-1)
        chunk = max(1, int(1.5e7 // (m * max(n, X.shape[1]) + 1)))
        for c0 in range(0, n, chunk):
            idx = np.arange(c0, min(n, c0 + chunk))
            coef = Vk[idx][:, None, :] * dV[None, :, :]                             # (c, m, n-1)
            resp = np.abs(coef @ X).max(2) / marg[None, :]                         # (c, m)
            worst[idx] = resp.max(1)
            inc = (s_[None, :] == idx[:, None]) | (d_[None, :] == idx[:, None])
            worst_own[idx] = np.where(inc, resp, 0).max(1)
        return worst, worst_own
    # large grids: velocity-Verlet time stepping of all n kicks at once (sparse Jacobian Laplacian)
    import scipy.sparse as sp
    Ls = sp.csr_matrix(LJ)
    dt = 0.025; nsteps = int(T_GRID[-1] / dt)
    Th = np.zeros((n, n)); Om = np.eye(n) - 1.0 / n
    acc = -ALPHA * Om - Ls @ Th
    best = np.zeros((m, n))
    for st in range(nsteps):
        Om_half = Om + 0.5 * dt * acc
        Th = Th + dt * Om_half
        acc_new = -ALPHA * Om_half - Ls @ Th
        Om = Om_half + 0.5 * dt * acc_new
        acc = -ALPHA * Om - Ls @ Th
        if st % 5 == 4:
            np.maximum(best, np.abs(Th[s_] - Th[d_]), out=best)
    resp = best / marg[:, None]                                                     # (m, n) column = kicked node
    worst = resp.max(0)
    for e in range(m):
        worst_own[s_[e]] = max(worst_own[s_[e]], resp[e, s_[e]])
        worst_own[d_[e]] = max(worst_own[d_[e]], resp[e, d_[e]])
    return worst, worst_own


def grid_features(A, P, ei):
    """A: dense adjacency (n,n) 0/1; P: (n,); ei: (m,2) directed edges (both directions)."""
    n = len(P)
    th, L, Lp, ok = solve_fixed_point(A, P)
    D = th[:, None] - th[None, :]
    W = K * A * np.cos(D)
    LJ = np.diag(W.sum(1)) - W
    LJp = lap_pinv(LJ)
    deg = A.sum(1)
    ts = tree_structure(A)
    # resistance distances
    dL = np.diag(Lp); R = dL[:, None] + dL[None, :] - 2 * Lp
    dJ = np.diag(LJp); RJ = dJ[:, None] + dJ[None, :] - 2 * LJp
    Rn = np.where(A > 0, R, np.nan)
    RJn = np.where(A > 0, RJ, np.nan)
    load = np.abs(np.sin(D)) * A  # |F_ij|/K  (line loading)
    margin = np.where(A > 0, np.pi / 2 - np.abs(D), np.nan)
    # spectral of LJ
    lam, V = np.linalg.eigh(LJ)
    lam = np.clip(lam, 0, None)
    lam2 = lam[1]
    k3 = min(4, n)
    low_part = (V[:, 1:k3] ** 2).sum(1) * n
    fiedler = np.abs(V[:, 1]) * np.sqrt(n)
    # linear response of the swing equation to a unit frequency kick at node i
    # mode k: x'' + alpha x' + lam_k x = 0, x(0)=0, x'(0)=1
    lk = lam[1:]
    wd = np.sqrt(np.clip(lk - ALPHA ** 2 / 4, 1e-9, None))
    E = np.exp(-ALPHA * T_GRID / 2)[None, :]
    X = E * np.sin(wd[:, None] * T_GRID[None, :]) / wd[:, None]                    # (n-1, T) phase
    Xd = E * (np.cos(wd[:, None] * T_GRID[None, :]) - (ALPHA / (2 * wd[:, None])) * np.sin(wd[:, None] * T_GRID[None, :]))
    Vk = V[:, 1:]                                                                  # (n, n-1)
    # own frequency response (minus the mean mode) and own phase response
    Vk2 = Vk ** 2
    own_w = Vk2 @ Xd + (1.0 / n) * np.exp(-ALPHA * T_GRID)[None, :]               # (n, T)
    own_th = Vk2 @ X
    e_w = (own_w ** 2).mean(1)
    e_th = (own_th ** 2).mean(1)
    peak_th = np.abs(own_th).max(1)
    # max line phase-difference excursion for kick at node i, relative to line margin
    src, dst = ei[:, 0], ei[:, 1]
    und = src < dst
    s_, d_ = src[und], dst[und]
    marg = (np.pi / 2 - np.abs(D[s_, d_]))                                          # (m,)
    worst, worst_own = line_excursion(Vk, X, s_, d_, marg, LJ, n)
    # neighborhood P aggregates
    AP = A @ P; A2P = A @ AP
    feats = {
        "P": P, "degree": deg, "AP": AP, "A2P": A2P,
        "nb_deg_mean": (A @ deg) / np.maximum(deg, 1), "nb_deg_min": np.where(A > 0, deg[None, :], np.inf).min(1),
        "nb_deg_max": np.where(A > 0, deg[None, :], -np.inf).max(1),
        "Lp_ii": dL * n / max(np.trace(Lp), 1e-9), "Lp_ii_raw": dL,
        "R_nb_mean": np.nanmean(Rn, 1), "R_nb_max": np.nanmax(Rn, 1), "R_nb_min": np.nanmin(Rn, 1),
        "LJp_ii": dJ * n / max(np.trace(LJp), 1e-9), "LJp_ii_raw": dJ * K,
        "RJ_nb_max": np.nanmax(RJn, 1) * K, "RJ_nb_mean": np.nanmean(RJn, 1) * K,
        "load_max": load.max(1), "load_sum": load.sum(1), "margin_min": np.nanmin(margin, 1),
        "fiedler": fiedler, "low_part": low_part,
        "lr_e_w": e_w, "lr_e_th": e_th, "lr_peak_th": peak_th, "lr_worst": worst, "lr_worst_own": worst_own,
    }
    feats.update(ts)
    gfeat = {"n": n, "lam2": lam2, "kirchhoff": n * np.trace(Lp), "ok": ok, "mean_deg": deg.mean()}
    # edge features (for each directed edge in ei)
    ef = np.stack([load[src, dst], np.cos(D[src, dst]), R[src, dst], RJ[src, dst] * K,
                   np.sign(D[src, dst]) * np.abs(np.sin(D[src, dst]))], 1)
    return feats, gfeat, ef


def process(ds, split, idx_range=None):
    d = os.path.join(DATA, SPLIT_DIR[(ds, split)])
    f = h5py.File(os.path.join(d, "input_data.h5"), "r")["grids"]
    keys = sorted(f.keys(), key=int)
    if idx_range is not None:
        keys = keys[idx_range[0]:idx_range[1]]
    tgt = {t: h5py.File(os.path.join(d, f"{t}.h5"), "r") for t in ["snbs", "mfd", "tm"] if os.path.exists(os.path.join(d, f"{t}.h5"))}
    csv = pd.read_csv(os.path.join(d, "input_features.csv"), index_col=0)
    if "P" not in csv.columns:  # companion files have no index column
        csv = pd.read_csv(os.path.join(d, "input_features.csv"))
    allkeys = sorted(f.keys(), key=int)
    sizes = {k: len(f[k]["node_features"]) for k in allkeys[:1]}
    n0 = sizes[allkeys[0]]
    out = {"node": [], "edge": [], "ei": [], "graph": [], "y": [], "csv": [], "gid": [], "nnodes": []}
    names = None
    t0 = time.time()
    off_csv = {k: i * n0 for i, k in enumerate(allkeys)} if len(allkeys) > 1 else {allkeys[0]: 0}
    for gi, k in enumerate(keys):
        P = np.array(f[k]["node_features"], dtype=float)
        ei = np.array(f[k]["edge_index"], dtype=np.int64) - 1
        n = len(P)
        A = np.zeros((n, n)); A[ei[:, 0], ei[:, 1]] = 1.0
        feats, gfeat, ef = grid_features(A, P, ei)
        if names is None:
            names = list(feats.keys())
        out["node"].append(np.stack([feats[c] for c in names], 1).astype(np.float32))
        out["edge"].append(ef.astype(np.float32)); out["ei"].append(ei)
        out["graph"].append([gfeat["n"], gfeat["lam2"], gfeat["kirchhoff"], float(gfeat["ok"]), gfeat["mean_deg"]])
        out["y"].append(np.stack([np.array(tgt[t][k]) if t in tgt else np.full(n, np.nan) for t in ["snbs", "mfd", "tm"]], 1).astype(np.float32))
        o = off_csv[k]
        out["csv"].append(csv.iloc[o:o + n][CSV_COLS].values.astype(np.float32))
        out["gid"].append(int(k)); out["nnodes"].append(n)
        if gi % 500 == 0:
            print(ds, split, gi, len(keys), f"{time.time() - t0:.1f}s", flush=True)
    nn_ = np.array(out["nnodes"]); ne = np.array([len(e) for e in out["ei"]])
    np.savez_compressed(os.path.join(CACHE, f"{ds}_{split}{CACHE_SUFFIX}.npz"), node=np.concatenate(out["node"]), edge=np.concatenate(out["edge"]),
                        ei=np.concatenate(out["ei"]), graph=np.array(out["graph"]), y=np.concatenate(out["y"]),
                        csv=np.concatenate(out["csv"]), gid=np.array(out["gid"]), nnodes=nn_, nedges=ne, names=np.array(names))
    print("saved", ds, split, len(keys), f"{time.time() - t0:.1f}s", "fixed-point ok frac", np.mean([g[3] for g in out["graph"]]), flush=True)


if __name__ == "__main__":
    jobs = sys.argv[1:]
    for j in jobs:
        ds, split, a, b = j.split(":")
        process(ds, split, (int(a), int(b)))
