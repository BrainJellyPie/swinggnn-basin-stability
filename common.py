"""Shared data loading and evaluation utilities."""
import os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import torch
from torch_geometric.data import Data

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "cache")

# Default reduced number of grids per split (exp.py and classic.py override it with the full splits)
BUDGET = {("ds20", "train"): 1000, ("ds20", "valid"): 300, ("ds20", "test"): 1500,
          ("ds100", "train"): 300, ("ds100", "valid"): 100, ("ds100", "test"): 1500,
          ("texas", "test"): 1}
BINARY = {"in_core", "is_leaf", "is_root", "is_bulk", "is_sprout", "is_prop_leaf", "is_inner_tree"}
TARGET_COL = {"snbs": 0, "mfd": 1, "tm": 2}
# size-extensive quantities (depend on n by construction): dropped in the "intensive" positional-encoding set
EXTENSIVE = ["Lp_ii_raw", "LJp_ii_raw", "lr_e_w", "fiedler", "low_part"]


def load_raw(ds, split, max_graphs=None):
    d = np.load(os.path.join(CACHE, f"{ds}_{split}{os.environ.get('CACHE_SUFFIX', '')}.npz"))
    nn_, ne = d["nnodes"], d["nedges"]
    G = len(nn_) if max_graphs is None else min(max_graphs, len(nn_))
    no, eo = np.concatenate([[0], np.cumsum(nn_)]), np.concatenate([[0], np.cumsum(ne)])
    return dict(node=d["node"][:no[G]], edge=d["edge"][:eo[G]], ei=d["ei"][:eo[G]], y=d["y"][:no[G]], csv=d["csv"][:no[G]],
                graph=d["graph"][:G], nnodes=nn_[:G], nedges=ne[:G], names=list(d["names"]), no=no[:G + 1], eo=eo[:G + 1])


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


class Scaler:
    """signed-log + standardisation for node and edge physics features; fit on the training split only."""
    def fit(self, raw):
        names = raw["names"]
        self.logmask = np.array([n not in BINARY for n in names])
        X = self._pre(raw["node"])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        E = slog(raw["edge"]); self.emu, self.esd = E.mean(0), E.std(0) + 1e-6
        C = raw["csv"]; self.cmu, self.csd = C.mean(0), C.std(0) + 1e-6
        return self

    def _pre(self, X):
        X = X.astype(np.float64).copy(); X[:, self.logmask] = slog(X[:, self.logmask]); return X

    def node(self, X):
        return ((self._pre(X) - self.mu) / self.sd).astype(np.float32)

    def edge(self, E):
        return ((slog(E) - self.emu) / self.esd).astype(np.float32)

    def csv(self, C):
        return ((C - self.cmu) / self.csd).astype(np.float32)


def to_graphs(raw, scaler, target="snbs"):
    Xn, Xe, Xc = scaler.node(raw["node"]), scaler.edge(raw["edge"]), scaler.csv(raw["csv"])
    P = raw["node"][:, 0:1].astype(np.float32)
    keep = np.array([n not in EXTENSIVE for n in raw["names"]])
    Xi = np.ascontiguousarray(Xn[:, keep])
    out = []
    for g in range(len(raw["nnodes"])):
        a, b = raw["no"][g], raw["no"][g + 1]; c, d = raw["eo"][g], raw["eo"][g + 1]
        out.append(Data(xp=torch.from_numpy(P[a:b]), xf=torch.from_numpy(Xn[a:b]), xc=torch.from_numpy(Xc[a:b]), xi=torch.from_numpy(Xi[a:b]),
                        edge_index=torch.from_numpy(raw["ei"][c:d].T.copy()), ea=torch.from_numpy(Xe[c:d]),
                        y=torch.from_numpy(raw["y"][a:b, TARGET_COL[target]].copy()), num_nodes=int(b - a)))
    return out


def r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def mae(y, p):
    return float(np.abs(np.asarray(y, float) - np.asarray(p, float)).mean())


SETTINGS = [("tr20ev20", "ds20", "ds20"), ("tr100ev100", "ds100", "ds100"), ("tr20ev100", "ds20", "ds100"),
            ("tr20evTexas", "ds20", "texas"), ("tr100evTexas", "ds100", "texas")]


def save_result(path, key, rec):
    res = {}
    if os.path.exists(path):
        with open(path) as f:
            res = json.load(f)
    res[key] = rec
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, path)
