"""Random growth model for spatially embedded power grids (Schultz, Heitzig and Kurths, 2014), for large n.
Each new node is placed uniformly in the unit square and linked to its nearest existing node. With probability p it
receives a redundant line to the node j that maximizes (d_G(i, j) + 1)^r / dist(i, j); with probability q a random
existing node receives such a line; with probability s an existing line is split by the new node instead.
For speed, the candidates j are the `cand` spatially nearest existing nodes and the graph distance d_G is
found by a breadth-first search of at most `dmax` hops (larger distances count as dmax)."""
import numpy as np
from scipy.spatial import cKDTree
from collections import deque


def grow(n, p=0.2, q=0.3, r=1.0 / 3.0, s=0.1, cand=30, dmax=30, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.zeros((n, 2)); adj = [set() for _ in range(n)]
    edges = []
    def add(a, b):
        adj[a].add(b); adj[b].add(a); edges.append((a, b))
    def nearest_existing(x, cnt, k):
        if cnt <= 4000:
            d = np.hypot(*(xy[:cnt] - x).T); idx = np.argsort(d)[:k]; return idx, d[idx]
        tree = state["tree"]
        if tree is None or state["tree_n"] * 1.05 < cnt:
            state["tree"] = cKDTree(xy[:cnt]); state["tree_n"] = cnt; tree = state["tree"]
        d, idx = tree.query(x, k=k); d, idx = np.atleast_1d(d), np.atleast_1d(idx)
        # nodes added since the last rebuild
        extra = np.arange(state["tree_n"], cnt)
        if len(extra):
            de = np.hypot(*(xy[extra] - x).T); idx = np.r_[idx, extra]; d = np.r_[d, de]
        o = np.argsort(d)[:k]; return idx[o], d[o]
    state = {"tree": None, "tree_n": 0}
    def graph_dist(i, targets):
        targets = set(int(t) for t in targets); out = {}
        seen = {i: 0}; dq = deque([i])
        while dq and len(out) < len(targets):
            v = dq.popleft(); dv = seen[v]
            if v in targets: out[v] = dv
            if dv >= dmax: continue
            for u in adj[v]:
                if u not in seen:
                    seen[u] = dv + 1; dq.append(u)
        return np.array([out.get(int(t), dmax) for t in targets_list(targets)])
    def targets_list(t):
        return sorted(t)
    def redundant(i, cnt):
        idx, d = nearest_existing(xy[i], cnt, cand + len(adj[i]) + 1)
        keep = [(j, dj) for j, dj in zip(idx, d) if j != i and j not in adj[i] and dj > 0]
        if not keep: return
        js = np.array([k for k, _ in keep]); ds = np.array([dj for _, dj in keep])
        order = np.argsort(js); js, ds = js[order], ds[order]
        dg = graph_dist(i, js)
        j = js[np.argmax((dg + 1.0) ** r / ds)]
        add(i, int(j))
    # initial node
    xy[0] = rng.random(2); cnt = 1
    while cnt < n:
        i = cnt
        if rng.random() < s and len(edges) > 0:
            e = rng.integers(len(edges)); a, b = edges[e]
            if b in adj[a]:
                adj[a].discard(b); adj[b].discard(a); edges[e] = edges[-1]; edges.pop()
                xy[i] = (xy[a] + xy[b]) / 2; cnt += 1; add(i, a); add(i, b)
                continue
        xy[i] = rng.random(2)
        idx, d = nearest_existing(xy[i], cnt, 1)
        cnt += 1; add(i, int(idx[0]))
        if rng.random() < p:
            redundant(i, cnt)
        if rng.random() < q:
            redundant(int(rng.integers(cnt)), cnt)
    E = np.array(sorted({(min(a, b), max(a, b)) for a in range(n) for b in adj[a]}))
    return xy, E


def balanced_power(n, rng):
    P = np.ones(n); P[rng.permutation(n)[: n // 2]] = -1.0
    if n % 2: P[np.argmax(P)] = 0.0
    return P
