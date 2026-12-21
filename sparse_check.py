"""Agreement of the sparse encodings with the exact (dense) ones on growth-model grids of 1,000 and 2,000 nodes,
and on the Texas grid for ball radii h = 4, 6, 8, 10. Writes results/sparse_check.json.
Per encoding: Pearson correlation after the input transform, median and 95th-percentile relative error."""
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import numpy as np
import features as FE, features_sparse as FS
from scaling import grid, slog

LINE = ["line_load", "line_cos", "line_R", "line_RJ", "line_signed_flow"]


def compare(Xd, Ed, fs, efs, names):
    out = {}
    for c in names:
        if c in FS.EXCLUDED: continue
        a, b = np.asarray(Xd[c], float), np.asarray(fs[c], float)
        if a.std() == 0: continue
        r = np.abs(a - b) / (np.abs(a) + 1e-12)
        out[c] = {"pearson_slog": float(np.corrcoef(slog(a), slog(b))[0, 1]), "rel_med": float(np.median(r)), "rel_q95": float(np.quantile(r, 0.95))}
    for j, c in enumerate(LINE):
        a, b = Ed[:, j], efs[:, j]; r = np.abs(a - b) / (np.abs(a) + 1e-12)
        out[c] = {"pearson_slog": float(np.corrcoef(slog(a), slog(b))[0, 1]), "rel_med": float(np.median(r)), "rel_q95": float(np.quantile(r, 0.95))}
    return out


res = {}
for n in (1000, 2000):
    E, P = grid(n); ei = np.concatenate([E, E[:, ::-1]], 0)
    A = np.zeros((n, n)); A[ei[:, 0], ei[:, 1]] = 1.0
    fd, _, ed = FE.grid_features(A, P, ei)
    fs, efs, info = FS.grid_features_sparse(P, ei, k=1024, h=6)
    res[f"grid{n}_h6"] = compare(fd, np.asarray(ed, float), fs, efs, list(fd.keys()))
    print(n, "min pearson", round(min(v["pearson_slog"] for v in res[f"grid{n}_h6"].values()), 4), flush=True)
d = np.load(os.path.join(ROOT, "cache", "texas_test.npz")); names = list(d["names"]); X = d["node"].astype(float)
Xd = {c: X[:, i] for i, c in enumerate(names)}; P = Xd["P"]
for h in (4, 6, 8, 10):
    fs, efs, info = FS.grid_features_sparse(P, d["ei"], k=1024, h=h)
    res[f"texas_h{h}"] = compare(Xd, d["edge"].astype(float), fs, efs, names)
    print("texas", h, "min pearson", round(min(v["pearson_slog"] for v in res[f"texas_h{h}"].values()), 4), flush=True)
json.dump(res, open(os.path.join(ROOT, "results", "sparse_check.json"), "w"), indent=1)
