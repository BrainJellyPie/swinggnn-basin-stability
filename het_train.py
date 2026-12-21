"""Monte Carlo SNBS labels with heterogeneous parameters on 20-node TRAINING topologies, for training and
validation of fine-tuned models. Same parameter distribution as het_dataset.py (ds20 mode):
K_ij ~ U[6, 12], m_i ~ U[0.5, 1.5], d_i = a_i m_i with a_i ~ U[0.05, 0.15]; 200 perturbations per node.
usage: python3 het_train.py <start> <end>      writes het/tr20_<start>_<end>.npy"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, h5py
import mc_snbs
from features import DATA, SPLIT_DIR

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "het"); os.makedirs(OUT, exist_ok=True)
M = 200


def train_grids(a, b):
    d = os.path.join(DATA, SPLIT_DIR[("ds20", "train")])
    f = h5py.File(os.path.join(d, "input_data.h5"), "r")["grids"]; lab = h5py.File(os.path.join(d, "snbs.h5"), "r")
    for k in sorted(f.keys(), key=int)[a:b]:
        P = np.array(f[k]["node_features"], float).ravel(); ei = np.array(f[k]["edge_index"], np.int64) - 1
        yield int(k), P, ei, np.array(lab[k], float)


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    out = []
    for k, P, ei, y in train_grids(a, b):
        und = ei[ei[:, 0] < ei[:, 1]]; n = len(P); rng = np.random.default_rng(1000 + k)
        for _ in range(100):
            Kij = rng.uniform(6.0, 12.0, len(und)); m = rng.uniform(0.5, 1.5, n); d = rng.uniform(0.05, 0.15, n) * m
            th, ok = mc_snbs.operating_point(P, und, Kij)
            if ok: break
        t0 = time.time()
        est, ok = mc_snbs.snbs(P, und, Kij, m, d, M=M, seed=k)
        out.append(dict(grid=k, P=P, ei=ei, Kij=Kij, m=m, d=d, snbs=est, ok=bool(ok), bench=y, seconds=time.time() - t0))
        print("tr20", k, f"{time.time() - t0:.0f}s ok={ok}", flush=True)
    np.save(os.path.join(OUT, f"tr20_{a}_{b}.npy"), np.array(out, dtype=object), allow_pickle=True)
