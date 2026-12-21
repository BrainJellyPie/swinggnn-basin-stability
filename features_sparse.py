"""Sparse and approximate computation of the SwingGNN encodings for large grids.

Differences from the dense computation in features.py:
  * operating point: Newton iteration with sparse LU factorizations of the grounded stability Laplacian
  * resistances: random projections (Spielman and Srivastava) with k right-hand sides of one sparse factorization;
    the same projections give the diagonal of the Laplacian pseudoinverse, L+_ii = ||W^1/2 B L+ e_i||^2
  * kick response: the linearized dynamics after a kick at node i are integrated on the ball of radius h hops around i,
    with the nodes outside the ball held at the operating point (principal submatrix of L_J); many balls are
    integrated together as one block-diagonal system
  * tree structure and local topology: adjacency lists, O(n + m)
The five size-dependent quantities that SwingGNN excludes are not computed (set to zero)."""
import os, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from features import K, ALPHA, T_GRID

EXCLUDED = ["Lp_ii_raw", "LJp_ii_raw", "lr_e_w", "fiedler", "low_part"]


def laplacian(n, s, d, w):
    W = sp.coo_matrix((np.r_[w, w], (np.r_[s, d], np.r_[d, s])), shape=(n, n)).tocsr()
    return (sp.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()


def grounded_lu(L):
    return splu(L[1:, 1:].tocsc(), permc_spec="COLAMD")


def operating_point(n, s, d, P, maxit=50):
    L = laplacian(n, s, d, np.ones(len(s)))
    th = np.zeros(n); th[1:] = grounded_lu(L).solve(P[1:] / K); th -= th.mean()
    for it in range(maxit):
        fl = K * np.sin(th[s] - th[d])
        f = P - (np.bincount(s, fl, n) - np.bincount(d, fl, n))
        if np.abs(f).max() < 1e-10:
            break
        LJ = laplacian(n, s, d, K * np.cos(th[s] - th[d]))
        step = np.zeros(n); step[1:] = grounded_lu(LJ).solve(f[1:]); th += step; th -= th.mean()
    fl = K * np.sin(th[s] - th[d]); f = P - (np.bincount(s, fl, n) - np.bincount(d, fl, n))
    return th, bool(np.abs(f).max() < 1e-6), it + 1


def jl_resistances(n, s, d, w, k, rng, chunk=128):
    """returns line resistances R_e (len m) and the diagonal of L+ (len n), estimated with k random projections;
    the projections are processed in chunks of `chunk` columns to bound the memory"""
    m = len(s)
    lu = grounded_lu(laplacian(n, s, d, w))
    B = sp.coo_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[s, d])), shape=(m, n)).tocsr()
    sw = np.sqrt(w)[:, None]
    Re = np.zeros(m); dg = np.zeros(n)
    for c0 in range(0, k, chunk):
        kc = min(chunk, k - c0)
        Q = (rng.integers(0, 2, size=(m, kc)) * 2.0 - 1.0) / np.sqrt(k) * sw
        Y = np.asarray(B.T @ Q)
        Z = np.zeros((n, kc)); Z[1:] = lu.solve(Y[1:]); Z -= Z.mean(0)
        Re += ((Z[s] - Z[d]) ** 2).sum(1); dg += (Z ** 2).sum(1)
    return Re, dg


def tree_structure_sparse(n, indptr, indices):
    deg = np.diff(indptr)
    alive = np.ones(n, bool); dd = deg.copy(); order = []
    leaves = list(np.where(dd <= 1)[0])
    while leaves:
        v = leaves.pop()
        if not alive[v]:
            continue
        alive[v] = False; order.append(v)
        for u in indices[indptr[v]:indptr[v + 1]]:
            if alive[u]:
                dd[u] -= 1
                if dd[u] == 1:
                    leaves.append(u)
    in_core = alive.copy()
    if not in_core.any():
        in_core[order[-1]] = True
    removed_at = np.full(n, np.inf); removed_at[order] = np.arange(len(order))
    parent = -np.ones(n, int)
    for v in order:
        if in_core[v]:
            continue
        for u in indices[indptr[v]:indptr[v + 1]]:
            if in_core[u] or removed_at[u] > removed_at[v]:
                parent[v] = u; break
    branch = np.ones(n)
    for v in order:
        if not in_core[v] and parent[v] >= 0:
            branch[parent[v]] += branch[v]
    depth = np.zeros(n)
    for v in reversed(order):
        if not in_core[v] and parent[v] >= 0:
            depth[v] = depth[parent[v]] + 1
    attached = np.where(in_core, branch - 1, 0.0)
    is_leaf = deg == 1
    is_root = in_core & (attached > 0); is_bulk = in_core & (attached == 0)
    first_nb = indices[indptr[:-1]]
    is_sprout = is_leaf & in_core[first_nb]; is_prop_leaf = is_leaf & ~in_core[first_nb]
    is_inner_tree = (~in_core) & (~is_leaf)
    top = np.arange(n)
    for v in reversed(order):
        if not in_core[v] and parent[v] >= 0 and not in_core[parent[v]]:
            top[v] = top[parent[v]]
    tree_size = np.where(in_core, attached, branch[top])
    f = lambda x: x.astype(float)
    return dict(in_core=f(in_core), depth=depth, branch=branch, attached=attached, tree_size=tree_size, is_leaf=f(is_leaf),
                is_root=f(is_root), is_bulk=f(is_bulk), is_sprout=f(is_sprout), is_prop_leaf=f(is_prop_leaf),
                is_inner_tree=f(is_inner_tree))


def kick_local(n, A, LJ, s, d, marg, h, target_block=200000):
    """own phase response (mean square, peak) and largest line excursion relative to the margin
    (over the lines of the ball and over the lines of the kicked node), for a unit frequency kick at every node"""
    AI = (A + sp.identity(n, format="csr")).tocsr(); AI.data[:] = 1.0
    line_id = sp.coo_matrix((np.arange(1, len(s) + 1), (s, d)), shape=(n, n)).tocsr()
    line_id = (line_id + line_id.T).tocsr()
    LJ = LJ.tocsr()
    dt = 0.025; nsteps = int(round(T_GRID[-1] / dt)); every = int(round((T_GRID[1] - T_GRID[0]) / dt))
    e_th = np.zeros(n); peak = np.zeros(n); worst = np.zeros(n); worst_own = np.zeros(n)
    src_all = np.arange(n); pos = 0
    ball_size = []
    while pos < n:
        # grow the batch until the stacked system reaches the target size
        b = 256
        while True:
            srcs = src_all[pos:pos + b]
            X = sp.csc_matrix((np.ones(len(srcs)), (srcs, np.arange(len(srcs)))), shape=(n, len(srcs)))
            for _ in range(h):
                X = (AI @ X).tocsc(); X.data[:] = 1.0
            if X.nnz >= target_block or pos + b >= n or b >= 65536:
                break
            b *= 2
        X.sort_indices()
        nodes = X.indices; ptr = X.indptr; S = len(nodes); nb = len(srcs)
        ball_size += list(np.diff(ptr))
        blocks = [LJ[nodes[ptr[j]:ptr[j + 1]]][:, nodes[ptr[j]:ptr[j + 1]]] for j in range(nb)]
        Lb = sp.block_diag(blocks, format="csr")
        # lines inside each ball, as positions in the stacked vector
        la, lb_, lm, lsrc, lball = [], [], [], [], []
        for j in range(nb):
            nd = nodes[ptr[j]:ptr[j + 1]]
            sub = sp.triu(line_id[nd][:, nd], 1).tocoo()
            la.append(sub.row + ptr[j]); lb_.append(sub.col + ptr[j]); lm.append(marg[sub.data - 1])
            i_loc = np.searchsorted(nd, srcs[j])
            lsrc.append((sub.row == i_loc) | (sub.col == i_loc)); lball.append(np.full(len(sub.row), j))
        la, lb_, lm, lsrc, lball = map(np.concatenate, (la, lb_, lm, lsrc, lball))
        own_pos = ptr[:-1] + np.array([np.searchsorted(nodes[ptr[j]:ptr[j + 1]], srcs[j]) for j in range(nb)])
        Th = np.zeros(S); Om = np.zeros(S); Om[own_pos] = 1.0
        LTh = Lb @ Th; acc = -ALPHA * Om - LTh
        best = np.zeros(len(la)); own = []
        for st in range(nsteps):
            Omh = Om + 0.5 * dt * acc; Th = Th + dt * Omh
            LTh = Lb @ Th
            acc_new = -ALPHA * Omh - LTh; Om = Omh + 0.5 * dt * acc_new; acc = -ALPHA * Om - LTh
            if (st + 1) % every == 0:
                own.append(Th[own_pos].copy())
                np.maximum(best, np.abs(Th[la] - Th[lb_]), out=best)
        own = np.array(own)
        e_th[srcs] = (own ** 2).mean(0); peak[srcs] = np.abs(own).max(0)
        r = best / lm
        wmax = np.zeros(nb); np.maximum.at(wmax, lball, r); worst[srcs] = wmax
        wown = np.zeros(nb); np.maximum.at(wown, lball[lsrc], r[lsrc]); worst_own[srcs] = wown
        pos += nb
    return e_th, peak, worst, worst_own, np.array(ball_size)


def grid_features_sparse(P, ei, k=1024, h=6, seed=0, timings=None):
    """P: (n,), ei: (2m, 2) directed lines (both directions), 0-based. Returns node encodings, line encodings, info"""
    T = timings if timings is not None else {}
    tic = time.perf_counter
    n = len(P); src, dst = ei[:, 0], ei[:, 1]
    und = src < dst; s, d = src[und], dst[und]; m = len(s)
    t = tic(); th, ok, iters = operating_point(n, s, d, P); T["operating point"] = tic() - t
    t = tic()
    A = sp.coo_matrix((np.ones(2 * m), (np.r_[s, d], np.r_[d, s])), shape=(n, n)).tocsr(); A.sort_indices()
    indptr, indices = A.indptr, A.indices
    deg = np.diff(indptr).astype(float)
    dth = th[s] - th[d]; load = np.abs(np.sin(dth)); cosd = np.cos(dth); marg = np.pi / 2 - np.abs(dth)
    LJ = laplacian(n, s, d, K * cosd)
    T["stability Laplacian"] = tic() - t
    rng = np.random.default_rng(seed)
    t = tic(); Re, dL = jl_resistances(n, s, d, np.ones(m), k, rng); T["resistances (L)"] = tic() - t
    t = tic(); RJe, dJ = jl_resistances(n, s, d, K * cosd, k, rng); T["stability resistances (L_J)"] = tic() - t
    t = tic(); ts = tree_structure_sparse(n, indptr, indices); T["tree structure"] = tic() - t
    t = tic()
    # per directed line in CSR order
    lid = sp.coo_matrix((np.arange(1, m + 1), (s, d)), shape=(n, n)).tocsr(); lid = (lid + lid.T).tocsr(); lid.sort_indices()
    e_csr = lid.data.astype(int) - 1
    row_start = indptr[:-1]
    red = lambda fn, x: fn.reduceat(x, row_start)
    AP = A @ P; A2P = A @ AP
    feats = {"P": P, "degree": deg, "AP": AP, "A2P": A2P,
             "nb_deg_mean": (A @ deg) / np.maximum(deg, 1), "nb_deg_min": red(np.minimum, deg[indices]),
             "nb_deg_max": red(np.maximum, deg[indices]),
             "Lp_ii": dL * n / dL.sum(), "R_nb_mean": red(np.add, Re[e_csr]) / deg, "R_nb_max": red(np.maximum, Re[e_csr]),
             "R_nb_min": red(np.minimum, Re[e_csr]),
             "LJp_ii": dJ * n / dJ.sum(), "RJ_nb_max": red(np.maximum, RJe[e_csr]) * K, "RJ_nb_mean": red(np.add, RJe[e_csr]) / deg * K,
             "load_max": red(np.maximum, load[e_csr]), "load_sum": red(np.add, load[e_csr]), "margin_min": red(np.minimum, marg[e_csr])}
    T["local, flow and resistance aggregates"] = tic() - t
    t = tic(); e_th, peak, worst, worst_own, bs = kick_local(n, A, LJ, s, d, marg, h); T["kick response"] = tic() - t
    feats.update({"lr_e_th": e_th, "lr_peak_th": peak, "lr_worst": worst, "lr_worst_own": worst_own})
    feats.update(ts)
    for c in EXCLUDED: feats[c] = np.zeros(n)
    # line encodings for the directed lines of ei
    lid_d = np.asarray(lid[src, dst]).ravel().astype(int) - 1
    sign = np.where(src < dst, 1.0, -1.0)
    ef = np.stack([load[lid_d], cosd[lid_d], Re[lid_d], RJe[lid_d] * K, sign * np.sign(dth[lid_d]) * load[lid_d]], 1)
    info = {"n": n, "lines": m, "ok": ok, "newton_iterations": iters, "mean_ball": float(bs.mean()), "max_ball": int(bs.max())}
    return feats, ef, info
