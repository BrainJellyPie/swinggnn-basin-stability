"""Failure modes of large perturbations on benchmark test grids: for every node, Monte Carlo perturbations with the
benchmark protocol; for each trajectory that does not return, the number of nodes whose mean frequency over the last 20
time units differs from the median frequency of the grid by more than 0.5. A failure is solitary when a single node is
desynchronized.
usage: python3 failure_modes.py <ds20|ds100> <start> <end> <M>
writes failures/<ds>_<start>_<end>.npz with grid ids, node SNBS estimates, share of solitary failures per node, and
failures/<ds>_<start>_<end>_wbar.npz with the mean frequencies of all nodes in every failed trajectory"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mc_snbs_sparse as MS
from het_dataset import grids

ROOT = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ds, a, b, M = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    out = {"grid": [], "node": [], "snbs_mc": [], "snbs_bench": [], "solitary": [], "n_fail": [], "mean_desync": []}
    wb = {"grid": [], "node": [], "wbar": []}
    t0 = time.time()
    for k, P, ei, y in grids(ds, a, b):
        und = ei[ei[:, 0] < ei[:, 1]]; n = len(P)
        est, nds, ok, wbar = MS.snbs_sparse(P, und[:, 0], und[:, 1], 9.0, np.arange(n), M, seed=7000 + k, return_wbar=True)
        fail = nds > 0
        for i in range(n):
            f = nds[i][fail[i]]
            out["grid"].append(k); out["node"].append(i); out["snbs_mc"].append(est[i]); out["snbs_bench"].append(y[i])
            out["n_fail"].append(int(fail[i].sum()))
            out["solitary"].append(float((f == 1).mean()) if len(f) else np.nan)
            out["mean_desync"].append(float(f.mean()) if len(f) else np.nan)
            for w in wbar[i][fail[i]]:
                wb["grid"].append(k); wb["node"].append(i); wb["wbar"].append(w)
        print(ds, k, f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.join(ROOT, "failures"), exist_ok=True)
    np.savez(os.path.join(ROOT, "failures", f"{ds}_{a}_{b}.npz"), **{k: np.array(v) for k, v in out.items()}, M=M)
    np.savez_compressed(os.path.join(ROOT, "failures", f"{ds}_{a}_{b}_wbar.npz"), **{k: np.array(v) for k, v in wb.items()})
