"""Encodings for the grids with heterogeneous parameters (het/<mode>_*.npy from het_dataset.py).
usage: python3 make_het_cache.py ds20|ds100
Writes two caches in the format of features.py:
  cache/het20_test.npz       encodings from the heterogeneous K_ij, m_i, d_i (features_het.py)
  cache/het20blind_test.npz  encodings that assume K_ij = 9, m_i = 1, d_i = 0.1 (features.py), i.e. ignore the heterogeneity
(het100 likewise). Labels are the Monte Carlo SNBS of the heterogeneous dynamics."""
import os, sys, glob, time
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import numpy as np
import features as FE, features_het as FH

mode = sys.argv[1]
tag = {"ds20": "het20", "ds100": "het100", "cont20": "cont20", "load20": "load20"}[mode]
recs = []
for f in sorted(glob.glob(os.path.join(ROOT, "het", f"{mode}_*.npy")), key=lambda p: int(p.split("_")[-2])):
    recs += [r for r in np.load(f, allow_pickle=True) if r["ok"]]
names = list(np.load(os.path.join(ROOT, "cache", "ds20_test.npz"))["names"])
for variant in ["", "blind"]:
    out = {"node": [], "edge": [], "ei": [], "graph": [], "y": [], "csv": [], "gid": [], "nnodes": []}
    t0 = time.time()
    for r in recs:
        P, ei, n = r["P"], r["ei"], len(r["P"])
        A = np.zeros((n, n)); A[ei[:, 0], ei[:, 1]] = 1.0
        if variant == "blind":
            feats, gfeat, ef = FE.grid_features(A, P, ei); ok = gfeat["ok"]
        else:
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
    np.savez_compressed(os.path.join(ROOT, "cache", f"{tag}{variant}_test.npz"), node=np.concatenate(out["node"]),
                        edge=np.concatenate(out["edge"]), ei=np.concatenate(out["ei"]), graph=np.array(out["graph"]),
                        y=np.concatenate(out["y"]), csv=np.concatenate(out["csv"]), gid=np.array(out["gid"]),
                        nnodes=np.array(out["nnodes"]), nedges=ne, names=np.array(names))
    print(tag + variant, len(recs), "grids", f"{time.time() - t0:.1f}s", flush=True)
