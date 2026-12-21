"""Monte Carlo SNBS labels for (i) a check against the benchmark labels and (ii) grids with heterogeneous
line couplings, inertias and damping.
usage: python3 het_dataset.py validate <start> <end>    benchmark 20-node test grids, homogeneous parameters
       python3 het_dataset.py ds20 <start> <end>        heterogeneous parameters on 20-node test topologies
       python3 het_dataset.py ds100 <start> <end>       heterogeneous parameters on 100-node test topologies
Heterogeneous parameters: K_ij ~ U[6, 12] (mean K = 9), m_i ~ U[0.5, 1.5], d_i = a_i m_i with a_i ~ U[0.05, 0.15];
draws whose operating point has a line beyond its stability limit are drawn again.
Operating conditions (homogeneous m = 1, d = 0.1 on 20-node test topologies):
       python3 het_dataset.py cont20 <start> <end>     continuous injections: magnitudes ~ U[0.5, 1.5] with the signs of the
                                                       benchmark, producers rescaled so that the injections sum to zero, K = 9
       python3 het_dataset.py load20 <start> <end>     benchmark injections with all couplings lowered to K = 6 (higher loading)"""
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, h5py
import mc_snbs
from features import DATA, SPLIT_DIR

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "het"); os.makedirs(OUT, exist_ok=True)
M_SAMPLES = {"validate": 500, "ds20": 500, "ds100": 300, "cont20": 500, "load20": 500}


def grids(ds, a, b):
    d = os.path.join(DATA, SPLIT_DIR[(ds, "test")])
    f = h5py.File(os.path.join(d, "input_data.h5"), "r")["grids"]; lab = h5py.File(os.path.join(d, "snbs.h5"), "r")
    keys = sorted(f.keys(), key=int)[a:b]
    for k in keys:
        P = np.array(f[k]["node_features"], float).ravel(); ei = np.array(f[k]["edge_index"], np.int64) - 1
        yield int(k), P, ei, np.array(lab[k], float)


if __name__ == "__main__":
    mode, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ds = "ds20" if mode in ("validate", "cont20", "load20") else mode
    out = []
    for k, P, ei, y in grids(ds, a, b):
        und = ei[ei[:, 0] < ei[:, 1]]; n = len(P); rng = np.random.default_rng(1000 + k)
        if mode == "validate":
            Kij, m, d = np.full(len(und), 9.0), np.ones(n), np.full(n, 0.1)
        elif mode == "cont20":
            Kij, m, d = np.full(len(und), 9.0), np.ones(n), np.full(n, 0.1)
            for _ in range(100):
                Pn = np.sign(P) * rng.uniform(0.5, 1.5, n); pos = Pn > 0
                Pn[pos] *= -Pn[~pos].sum() / Pn[pos].sum()
                th, ok = mc_snbs.operating_point(Pn, und, Kij)
                if ok: break
            P = Pn
        elif mode == "load20":
            Kij, m, d = np.full(len(und), 6.0), np.ones(n), np.full(n, 0.1)
            th, ok = mc_snbs.operating_point(P, und, Kij)
            if not ok:
                out.append(dict(grid=k, P=P, ei=ei, Kij=Kij, m=m, d=d, snbs=np.full(n, np.nan), ok=False, bench=y, seconds=0.0))
                print(mode, k, "no stable operating point", flush=True); continue
        else:
            for _ in range(100):
                Kij = rng.uniform(6.0, 12.0, len(und)); m = rng.uniform(0.5, 1.5, n); d = rng.uniform(0.05, 0.15, n) * m
                th, ok = mc_snbs.operating_point(P, und, Kij)
                if ok: break
        t0 = time.time()
        est, ok = mc_snbs.snbs(P, und, Kij, m, d, M=M_SAMPLES[mode], seed=k)
        out.append(dict(grid=k, P=P, ei=ei, Kij=Kij, m=m, d=d, snbs=est, ok=bool(ok), bench=y, seconds=time.time() - t0))
        print(mode, k, f"{time.time() - t0:.0f}s ok={ok}", (f"mean|diff|={np.abs(est - y).mean():.4f}" if mode == "validate" else ""), flush=True)
    np.save(os.path.join(OUT, f"{mode}_{a}_{b}.npy"), np.array(out, dtype=object), allow_pickle=True)
