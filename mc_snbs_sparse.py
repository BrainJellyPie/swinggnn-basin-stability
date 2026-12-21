"""Monte Carlo SNBS for large grids: the integrator of mc_snbs.py with sparse incidence operations, for a sample of
nodes of one grid. Same perturbation region, step sizes, horizon and synchronization criterion as mc_snbs.snbs.
usage: python3 mc_snbs_sparse.py <n> <n_nodes> <M> <start> <end>
  grid  : growth-model grid scaling_grids/grid_<n>.npz (as in scaling.py)
  nodes : n_nodes nodes drawn once with seed n; this job labels nodes [start, end) of that sample
writes large/grid<n>_nodes<start>_<end>.npz with node ids, SNBS estimates and the final-state class of each failure"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, scipy.sparse as sp
import features_sparse as FS

ROOT = os.path.dirname(os.path.abspath(__file__))


def snbs_sparse(P, s, d, K, nodes, M, seed, tmax=500.0, dt=0.05, dt_fast=0.02, t_fast=50.0, check_every=2.0, batch=2000,
                alpha=0.1, return_wbar=False):
    n, m = len(P), len(s)
    th_star, ok, _ = FS.operating_point(n, s, d, P)
    inc = sp.coo_matrix((np.r_[np.full(m, K), np.full(m, -K)], (np.r_[np.arange(m), np.arange(m)], np.r_[s, d])), shape=(m, n)).tocsr()
    incT = inc.T.tocsr()
    rng = np.random.default_rng(seed)
    jobs = np.repeat(nodes, M)
    du = rng.uniform(-np.pi, np.pi, len(jobs)); dw = rng.uniform(-15.0, 15.0, len(jobs))
    stable = np.zeros(len(jobs), bool); n_desync = np.zeros(len(jobs), int)
    wbar_all = np.full((len(jobs), n), np.nan, np.float32) if return_wbar else None
    dstar = th_star[s] - th_star[d]

    def acc(th, om):  # th, om: (n, B)
        fl = np.sin(th[s] - th[d])                     # (m, B)
        return P[:, None] - incT @ fl - alpha * om

    for b0 in range(0, len(jobs), batch):
        idx = np.arange(b0, min(len(jobs), b0 + batch)); B = len(idx)
        th = np.repeat(th_star[:, None], B, 1); om = np.zeros((n, B))
        th[jobs[idx], np.arange(B)] += du[idx]; om[jobs[idx], np.arange(B)] = dw[idx]
        alive = np.arange(B); t = 0.0; th_snap = None
        while t < tmax - 1e-9 and len(alive):
            if th_snap is None and t >= tmax - 20.0 - 1e-9:
                th_snap = th.copy(); alive_snap = alive.copy()
            h = dt_fast if t < t_fast - 1e-9 else dt
            for _ in range(int(round(check_every / h))):
                k1o = acc(th, om); k1t = om
                k2o = acc(th + 0.5 * h * k1t, om + 0.5 * h * k1o); k2t = om + 0.5 * h * k1o
                k3o = acc(th + 0.5 * h * k2t, om + 0.5 * h * k2o); k3t = om + 0.5 * h * k2o
                k4o = acc(th + h * k3t, om + h * k3o); k4t = om + h * k3o
                th = th + h / 6 * (k1t + 2 * k2t + 2 * k3t + k4t)
                om = om + h / 6 * (k1o + 2 * k2o + 2 * k3o + k4o)
            t += check_every
            dev = np.abs(np.angle(np.exp(1j * ((th[s] - th[d]) - dstar[:, None])))).max(0)
            near = (np.abs(om).max(0) < 0.01) & (dev < 0.1)
            if near.any():
                stable[idx[alive[near]]] = True
                keep = ~near; alive, th, om = alive[keep], th[:, keep], om[:, keep]
        if len(alive):
            fin = np.abs(om)
            stable[idx[alive]] = fin.max(0) < 0.1
            # nodes that keep rotating: mean frequency over the last 20 time units, relative to the median frequency,
            # which is that of the synchronized majority; relative to the grid mean, the rest of a 20-node grid drifts
            # by about 0.5 when a single node rotates
            pos = np.searchsorted(alive_snap, alive)
            wbar = (th - th_snap[:, pos]) / 20.0
            if return_wbar:
                wbar_all[idx[alive]] = wbar.T
            wbar = wbar - np.median(wbar, 0, keepdims=True)
            n_desync[idx[alive]] = np.where(stable[idx[alive]], 0, np.maximum((np.abs(wbar) > 0.5).sum(0), 1))
    if return_wbar:
        return stable.reshape(len(nodes), M).mean(1), n_desync.reshape(len(nodes), M), ok, wbar_all.reshape(len(nodes), M, n)
    return stable.reshape(len(nodes), M).mean(1), n_desync.reshape(len(nodes), M), ok


if __name__ == "__main__":
    n, nn_, M, a, b = (int(x) for x in sys.argv[1:6])
    z = np.load(os.path.join(ROOT, "scaling_grids", f"grid_{n}.npz")); E, P = z["E"], z["P"]
    nodes_all = np.sort(np.random.default_rng(n).choice(n, nn_, replace=False))
    nodes = nodes_all[a:b]
    t0 = time.time()
    est, nds, ok = snbs_sparse(P, E[:, 0], E[:, 1], 9.0, nodes, M, seed=1000 * n + a)
    os.makedirs(os.path.join(ROOT, "large"), exist_ok=True)
    np.savez(os.path.join(ROOT, "large", f"grid{n}_nodes{a}_{b}.npz"), nodes=nodes, snbs=est, n_desync=nds, M=M, ok=ok,
             seconds=time.time() - t0)
    print(n, a, b, f"{time.time() - t0:.0f}s ok={ok} mean={est.mean():.3f}", flush=True)
