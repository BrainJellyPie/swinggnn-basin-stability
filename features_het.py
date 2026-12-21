"""SwingGNN encodings for grids with heterogeneous line couplings K_ij, inertias m_i and damping d_i:
    m_i theta_i'' = P_i - d_i theta_i' - sum_j K_ij sin(theta_i - theta_j).
The definitions follow features.py and reduce to it for K_ij = K, m_i = 1, d_i = alpha. Resistances use the
line admittances K_ij / K, and the kick response is obtained by integrating the linearized dynamics
M xi'' = -D xi' - L_J xi for a unit frequency kick at every node (velocity Verlet, step 0.025)."""
import numpy as np
from features import K, lap_pinv, tree_structure, T_GRID


def grid_features_het(A, P, ei, Kmat, m, d):
    n = len(P)
    W0 = Kmat * A
    Ltop = (np.diag(W0.sum(1)) - W0) / K
    Lp = lap_pinv(Ltop)
    th = Lp @ P / K
    for _ in range(100):
        D = th[:, None] - th[None, :]
        f = P - (W0 * np.sin(D)).sum(1)
        Wc = W0 * np.cos(D); J = np.diag(Wc.sum(1)) - Wc
        th = th + np.linalg.lstsq(J, f, rcond=None)[0]; th -= th.mean()
        if np.abs(f).max() < 1e-10:
            break
    D = th[:, None] - th[None, :]
    ok = np.abs(P - (W0 * np.sin(D)).sum(1)).max() < 1e-6
    Wc = W0 * np.cos(D); LJ = np.diag(Wc.sum(1)) - Wc
    LJp = lap_pinv(LJ)
    deg = A.sum(1); ts = tree_structure(A)
    dL = np.diag(Lp); R = dL[:, None] + dL[None, :] - 2 * Lp
    dJ = np.diag(LJp); RJ = dJ[:, None] + dJ[None, :] - 2 * LJp
    Rn = np.where(A > 0, R, np.nan); RJn = np.where(A > 0, RJ, np.nan)
    load = np.abs(np.sin(D)) * A
    margin = np.where(A > 0, np.pi / 2 - np.abs(D), np.nan)
    # mass-weighted spectrum (used only by the size-dependent quantities that SwingGNN excludes)
    ms = 1.0 / np.sqrt(m)
    lam, V = np.linalg.eigh(ms[:, None] * LJ * ms[None, :])
    fiedler = np.abs(V[:, 1]) * np.sqrt(n); low_part = (V[:, 1:min(4, n)] ** 2).sum(1) * n
    # linear kick response by direct integration, all n kicks at once (column = kicked node)
    src, dst = ei[:, 0], ei[:, 1]; und = src < dst; s_, d_ = src[und], dst[und]
    marg = np.pi / 2 - np.abs(D[s_, d_])
    dt = 0.025; nsteps = int(round(T_GRID[-1] / dt)); every = int(round((T_GRID[1] - T_GRID[0]) / dt))
    Th = np.zeros((n, n)); Om = np.eye(n)
    minv = (1.0 / m)[:, None]; dm = (d / m)[:, None]
    acc = lambda th, om: -dm * om - minv * (LJ @ th)
    a = acc(Th, Om)
    own_th, own_w, best = [], [], np.zeros((len(s_), n))
    for st in range(nsteps):
        Omh = Om + 0.5 * dt * a; Th = Th + dt * Omh
        a_new = acc(Th, Omh); Om = Omh + 0.5 * dt * a_new; a = acc(Th, Om)
        if (st + 1) % every == 0:
            thc = Th - Th.mean(0, keepdims=True)              # remove the common phase drift
            own_th.append(np.diag(thc).copy()); own_w.append(np.diag(Om).copy())
            np.maximum(best, np.abs(Th[s_] - Th[d_]), out=best)
    own_th, own_w = np.array(own_th).T, np.array(own_w).T     # (n, T)
    e_w = (own_w ** 2).mean(1); e_th = (own_th ** 2).mean(1); peak_th = np.abs(own_th).max(1)
    resp = best / marg[:, None]
    worst = resp.max(0); worst_own = np.zeros(n)
    for e in range(len(s_)):
        worst_own[s_[e]] = max(worst_own[s_[e]], resp[e, s_[e]]); worst_own[d_[e]] = max(worst_own[d_[e]], resp[e, d_[e]])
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
    ef = np.stack([load[src, dst], np.cos(D[src, dst]), R[src, dst], RJ[src, dst] * K,
                   np.sign(D[src, dst]) * np.abs(np.sin(D[src, dst]))], 1)
    return feats, ok, ef, th
