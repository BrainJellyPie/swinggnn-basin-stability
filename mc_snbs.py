"""Batched Monte Carlo estimate of single-node basin stability (SNBS) for the swing equation
    m_i theta_i'' = P_i - d_i theta_i' - sum_j K_ij sin(theta_i - theta_j).
A perturbation of node i sets (theta_i, omega_i) = (theta*_i + u, w) with (u, w) uniform on [-pi, pi] x [-15, 15];
all other nodes start at the operating point. A trajectory counts as synchronized when max_j |omega_j| < 0.1 at
t_max = 500 (Nauck et al.). Trajectories that enter a small neighborhood of the operating point earlier are
classified as synchronized at that time. Fourth-order Runge-Kutta with a fixed step."""
import numpy as np


def operating_point(P, edges, Kij, iters=100):
    n = len(P); u, v = edges[:, 0], edges[:, 1]
    W = np.zeros((n, n)); W[u, v] = Kij; W[v, u] = Kij
    L = np.diag(W.sum(1)) - W
    J1 = np.full((n, n), 1.0 / n)
    th = (np.linalg.inv(L + J1) - J1) @ P
    for _ in range(iters):
        D = th[:, None] - th[None, :]
        f = P - (W * np.sin(D)).sum(1)
        Wc = W * np.cos(D); J = np.diag(Wc.sum(1)) - Wc
        th = th + np.linalg.lstsq(J, f, rcond=None)[0]; th -= th.mean()
        if np.abs(f).max() < 1e-10:
            break
    D = th[:, None] - th[None, :]
    ok = np.abs(P - (W * np.sin(D)).sum(1)).max() < 1e-6 and np.all(np.cos(th[u] - th[v]) > 0)
    return th, ok


def snbs(P, edges, Kij, m, d, M=1000, seed=0, tmax=500.0, dt=0.05, check_every=2.0, batch=20000, nodes=None,
         dt_fast=0.02, t_fast=50.0):
    """Returns SNBS estimates for the requested nodes (default: all). The step is dt_fast up to t_fast, where the
    perturbed trajectories move fast, and dt afterwards."""
    rng = np.random.default_rng(seed)
    n = len(P); u, v = edges[:, 0], edges[:, 1]
    th_star, ok = operating_point(P, edges, Kij)
    inc = np.zeros((len(u), n)); inc[np.arange(len(u)), u] = 1.0; inc[np.arange(len(u)), v] = -1.0
    Kinc = Kij[:, None] * inc                       # (m, n)
    minv, dm = 1.0 / m, d / m
    nodes = np.arange(n) if nodes is None else np.asarray(nodes)
    jobs = np.repeat(nodes, M)
    du = rng.uniform(-np.pi, np.pi, len(jobs)); dw = rng.uniform(-15.0, 15.0, len(jobs))
    stable = np.zeros(len(jobs), bool)
    dstar = th_star[u] - th_star[v]

    def acc(th, om):
        s = np.sin(th[:, u] - th[:, v])                   # (B, m)
        return (P - s @ Kinc) * minv - dm * om

    for b0 in range(0, len(jobs), batch):
        idx = np.arange(b0, min(len(jobs), b0 + batch)); B = len(idx)
        th = np.tile(th_star, (B, 1)); om = np.zeros((B, n))
        th[np.arange(B), jobs[idx]] += du[idx]; om[np.arange(B), jobs[idx]] = dw[idx]
        alive = np.arange(B); t = 0.0
        while t < tmax - 1e-9 and len(alive):
            h = dt_fast if t < t_fast - 1e-9 else dt
            for _ in range(int(round(check_every / h))):
                a1 = acc(th, om); k1t, k1o = om, a1
                a2 = acc(th + 0.5 * h * k1t, om + 0.5 * h * k1o); k2t, k2o = om + 0.5 * h * k1o, a2
                a3 = acc(th + 0.5 * h * k2t, om + 0.5 * h * k2o); k3t, k3o = om + 0.5 * h * k2o, a3
                a4 = acc(th + h * k3t, om + h * k3o); k4t, k4o = om + h * k3o, a4
                th = th + h / 6 * (k1t + 2 * k2t + 2 * k3t + k4t)
                om = om + h / 6 * (k1o + 2 * k2o + 2 * k3o + k4o)
            t += check_every
            # early classification: inside a small neighborhood of the operating point
            dev = np.abs(np.angle(np.exp(1j * ((th[:, u] - th[:, v]) - dstar)))).max(1)
            near = (np.abs(om).max(1) < 0.01) & (dev < 0.1)
            if near.any():
                stable[idx[alive[near]]] = True
                keep = ~near; alive, th, om = alive[keep], th[keep], om[keep]
        if len(alive):
            stable[idx[alive]] = np.abs(om).max(1) < 0.1
    est = stable.reshape(len(nodes), M).mean(1)
    return est, ok
