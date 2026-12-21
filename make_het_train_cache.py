"""Encodings for the heterogeneous training grids of het_train.py (het/tr20_*.npy), in the cache format of
features.py: cache/het20tr_train.npz (heterogeneous K_ij, m_i, d_i in the encodings, features_het.py)."""
import os, sys, glob, time
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import numpy as np
import features as FE, features_het as FH

recs = []
for f in sorted(glob.glob(os.path.join(ROOT, "het", "tr20_*.npy")), key=lambda p: int(p.split("_")[-2])):
    recs += [r for r in np.load(f, allow_pickle=True) if r["ok"]]
names = list(np.load(os.path.join(ROOT, "cache", "ds20_test.npz"))["names"])
out = {"node": [], "edge": [], "ei": [], "graph": [], "y": [], "csv": [], "gid": [], "nnodes": []}
t0 = time.time()
for r in recs:
    P, ei, n = r["P"], r["ei"], len(r["P"])
    A = np.zeros((n, n)); A[ei[:, 0], ei[:, 1]] = 1.0
    und = ei[ei[:, 0] < ei[:, 1]]
    Kmat = np.zeros((n, n)); Kmat[und[:, 0], und[:, 1]] = r["Kij"]; Kmat = Kmat + Kmat.T
    feats, ok, ef, _ = FH.grid_features_het(A, P, ei, Kmat, r["m"], r["d"])
    out["node"].append(np.stack([np.asarray(feats[c], float) for c in names], 1).astype(np.float32))
    out["edge"].append(ef.astype(np.float32)); out["ei"].append(ei)
    out["graph"].append([n, 0.0, 0.0, float(ok), A.sum() / n])
    out["y"].append(np.stack([r["snbs"], np.full(n, np.nan), np.full(n, np.nan)], 1).astype(np.float32))
    out["csv"].append(np.zeros((n, len(FE.CSV_COLS)), np.float32))
    out["gid"].append(r["grid"]); out["nnodes"].append(n)
ne = np.array([len(e) for e in out["ei"]])
np.savez_compressed(os.path.join(ROOT, "cache", "het20tr_train.npz"), node=np.concatenate(out["node"]),
                    edge=np.concatenate(out["edge"]), ei=np.concatenate(out["ei"]), graph=np.array(out["graph"]),
                    y=np.concatenate(out["y"]), csv=np.concatenate(out["csv"]), gid=np.array(out["gid"]),
                    nnodes=np.array(out["nnodes"]), nedges=ne, names=np.array(names))
print("het20tr", len(recs), "grids", f"{time.time() - t0:.1f}s", flush=True)
