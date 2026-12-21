"""Aggregation of the revision experiments: accuracy tables, paired bootstrap, ranking metrics, error decomposition.
All functions read results/*.json, preds/*.npz and the cached labels; nothing is trained here."""
import os, json, glob
import numpy as np
from scipy.stats import spearmanr, rankdata

ROOT = os.path.dirname(os.path.abspath(__file__))
RES, PRED, CACHE = (os.path.join(ROOT, d) for d in ("results", "preds", "cache"))
SETTINGS = ["tr20ev20", "tr100ev100", "tr20ev100", "tr20evTexas", "tr100evTexas"]
SET_DS = {"tr20ev20": "ds20", "tr100ev100": "ds100", "tr20ev100": "ds100", "tr20evTexas": "texas", "tr100evTexas": "texas"}
SET_TR = {s: ("ds20" if s.startswith("tr20") else "ds100") for s in SETTINGS}
_Y = {}


def labels(ds):
    """true SNBS and the grid index of every node of a test set"""
    if ds not in _Y:
        d = np.load(os.path.join(CACHE, f"{ds}_test.npz"))
        _Y[ds] = (d["y"][:, 0].astype(float), np.repeat(np.arange(len(d["nnodes"])), d["nnodes"]),
                  {n: d["node"][:, i] for i, n in enumerate(d["names"])})
    return _Y[ds]


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def mae(y, p):
    return float(np.abs(y - p).mean())


def vulnerable_metrics(y, p, frac=0.1):
    """vulnerable = lowest `frac` of the true SNBS; scores are -prediction (low prediction = vulnerable)"""
    thr = np.quantile(y, frac); v = y <= thr; s = -p
    k = int(v.sum())
    # average precision
    o = np.argsort(-s, kind="stable"); hits = v[o]; prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    ap = float((prec * hits).sum() / max(k, 1))
    # ROC AUC by ranks
    r = rankdata(s); auc = float((r[v].sum() - k * (k + 1) / 2) / (k * (len(y) - k)))
    patk = float(hits[:k].mean())
    return {"auc": auc, "ap": ap, "prec_at_k": patk, "spearman": float(spearmanr(y, p).correlation)}


def load_results(tag):
    f = os.path.join(RES, f"{tag}.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def preds(tag, key, seeds=None):
    out = {}
    for f in sorted(glob.glob(os.path.join(PRED, f"{tag}__{key}__s*.npz"))):
        s = f.rsplit("__s", 1)[1][:-4]
        if seeds is not None and s not in seeds: continue
        out[s] = dict(np.load(f))
    return out


def ensemble(tag, key, setting):
    P = preds(tag, key)
    arr = [P[s][setting] for s in sorted(P) if setting in P[s]]
    return np.mean(arr, 0) if arr else None, len(arr)


def summary(tag, key):
    """mean and sd over seeds of R2 and MAE per setting, plus epochs"""
    R = load_results(tag).get(key, {})
    out = {"seeds": len(R)}
    for s in SETTINGS:
        v = [R[k]["test"][s]["r2"] for k in R if s in R[k].get("test", {})]
        m = [R[k]["test"][s]["mae"] for k in R if s in R[k].get("test", {})]
        if v:
            out[s] = {"r2": float(np.mean(v)), "r2_sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "mae": float(np.mean(m)), "n": len(v)}
    if all(s in out for s in SETTINGS):
        out["mean_r2"] = float(np.mean([out[s]["r2"] for s in SETTINGS]))
    for trds in ("ds20", "ds100"):
        be = [R[k].get("best_epoch", {}).get(trds) for k in R]; er = [R[k].get("epochs_run", {}).get(trds) for k in R]
        ts = [R[k].get("train_s", {}).get(trds) for k in R]
        be = [x for x in be if x is not None]
        if be:
            out[f"best_epoch_{trds}"] = float(np.median(be)); out[f"epochs_run_{trds}"] = float(np.median([x for x in er if x]))
            out[f"train_s_{trds}"] = float(np.mean([x for x in ts if x]))
    if R: out["n_params"] = next(iter(R.values())).get("n_params")
    return out


def paired_bootstrap(y, pa, pb, groups=None, B=2000, seed=0):
    """R2(a) - R2(b) with a 95% percentile interval; resamples whole groups (grids) or single nodes.
    Uses per-group sums, so that R2 of a resample follows from the counts of the drawn groups."""
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(y))
    ug, inv = np.unique(groups, return_inverse=True); G = len(ug)
    st = np.stack([np.bincount(inv, minlength=G), np.bincount(inv, y, G), np.bincount(inv, y * y, G),
                   np.bincount(inv, (y - pa) ** 2, G), np.bincount(inv, (y - pb) ** 2, G)], 1)
    def r2s(S):
        sst = S[:, 2] - S[:, 1] ** 2 / S[:, 0]
        return 1 - S[:, 3] / sst, 1 - S[:, 4] / sst
    a0, b0 = r2s(st.sum(0, keepdims=True)); ds = []
    for b in range(0, B, 200):
        cnt = rng.multinomial(G, np.full(G, 1.0 / G), size=min(200, B - b)).astype(float)
        ra, rb = r2s(cnt @ st); ds.append(ra - rb)
    ds = np.concatenate(ds); lo, hi = np.quantile(ds, [0.025, 0.975])
    return {"diff": float(a0[0] - b0[0]), "lo": float(lo), "hi": float(hi)}


def paired_bootstrap_seeds(y, PA, PB, groups=None, B=2000, seed=0):
    """Like paired_bootstrap, but PA and PB hold one prediction vector per initialization (S, N). Every replicate
    resamples the grids (or nodes) and draws one initialization of each model, so that the interval contains the
    variation over initializations. The point estimate is the mean over initializations of R2(a) - R2(b)."""
    rng = np.random.default_rng(seed)
    PA, PB = np.atleast_2d(PA), np.atleast_2d(PB)
    if groups is None:
        groups = np.arange(len(y))
    ug, inv = np.unique(groups, return_inverse=True); G = len(ug)
    n_g, s1, s2 = np.bincount(inv, minlength=G), np.bincount(inv, y, G), np.bincount(inv, y * y, G)
    SA = np.stack([np.bincount(inv, (y - p) ** 2, G) for p in PA]); SB = np.stack([np.bincount(inv, (y - p) ** 2, G) for p in PB])
    def r2(cnt, sse):
        n, a, b = cnt @ n_g, cnt @ s1, cnt @ s2
        return 1 - (cnt * sse).sum(-1) / (b - a ** 2 / n)
    one = np.ones((1, G))
    point = float(np.mean([r2(one, SA[i:i + 1])[0] for i in range(len(SA))]) - np.mean([r2(one, SB[i:i + 1])[0] for i in range(len(SB))]))
    ds = []
    for b0 in range(0, B, 200):
        R = min(200, B - b0)
        cnt = rng.multinomial(G, np.full(G, 1.0 / G), size=R).astype(float)
        ia, ib = rng.integers(len(SA), size=R), rng.integers(len(SB), size=R)
        ds.append(r2(cnt, SA[ia]) - r2(cnt, SB[ib]))
    ds = np.concatenate(ds); lo, hi = np.quantile(ds, [0.025, 0.975])
    return {"diff": point, "lo": float(lo), "hi": float(hi), "n_a": len(SA), "n_b": len(SB)}


def setting_groups(setting):
    y, gid, _ = labels(SET_DS[setting])
    return y, (gid if SET_DS[setting] in ("ds20", "ds100") else None)


GROUPS = {
    "local": ['degree', 'AP', 'A2P', 'nb_deg_mean', 'nb_deg_min', 'nb_deg_max'],
    "resist": ['Lp_ii', 'R_nb_mean', 'R_nb_max', 'R_nb_min'],
    "stabres": ['LJp_ii', 'RJ_nb_max', 'RJ_nb_mean'],
    "flow": ['load_max', 'load_sum', 'margin_min'],
    "linresp": ['lr_e_th', 'lr_peak_th', 'lr_worst', 'lr_worst_own'],
    "tree": ['in_core', 'depth', 'branch', 'attached', 'tree_size', 'is_leaf', 'is_root', 'is_bulk', 'is_sprout',
             'is_prop_leaf', 'is_inner_tree']}
BINARY = {"in_core", "is_leaf", "is_root", "is_bulk", "is_sprout", "is_prop_leaf", "is_inner_tree"}
_RANGES = {}


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def outside_training_range(trds, feats, groups=("flow", "linresp"), q=(0.005, 0.995)):
    """boolean per node: some encoding of `groups` lies outside the q-range of the training grids of size trds"""
    if trds not in _RANGES:
        d = np.load(os.path.join(CACHE, f"{trds}_train.npz")); names = list(d["names"])
        _RANGES[trds] = {c: np.quantile((d["node"][:, names.index(c)] if c in BINARY else _slog(d["node"][:, names.index(c)].astype(float))), q)
                         for g in GROUPS.values() for c in g}
    out = np.zeros(len(next(iter(feats.values()))), bool)
    for g in groups:
        for c in GROUPS[g]:
            v = feats[c] if c in BINARY else _slog(feats[c].astype(float)); lo, hi = _RANGES[trds][c]
            out |= (v < lo - 1e-9) | (v > hi + 1e-9)
    return out


CLASSES = [("bulk", "is_bulk"), ("root", "is_root"), ("sprout", "is_sprout"), ("proper leaf", "is_prop_leaf"), ("inner tree", "is_inner_tree")]
BINS = [(0.0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.0001)]


def error_decomposition(setting, p):
    """MAE, bias and share of 1-R2 by SNBS range, node class and training-range coverage"""
    y, gid, feats = labels(SET_DS[setting]); e = p - y; sst = ((y - y.mean()) ** 2).sum()
    out = {"r2": r2(y, p), "mae": mae(y, p), "median_ae": float(np.median(np.abs(e)))}
    se = np.sort(e ** 2)[::-1]; out["top5_share_sse"] = float(se[:max(1, int(0.05 * len(se)))].sum() / se.sum())
    for lo, hi in BINS:
        m = (y >= lo) & (y < hi)
        out[f"snbs_{lo:.1f}-{min(hi, 1):.1f}"] = {"share": float(m.mean()), "mae": float(np.abs(e[m]).mean()), "bias": float(e[m].mean()),
                                                   "loss_share": float((e[m] ** 2).sum() / sst)}
    for name, c in CLASSES:
        m = feats[c] > 0.5
        out[f"class_{name}"] = {"share": float(m.mean()), "mae": float(np.abs(e[m]).mean()) if m.any() else None}
    o = outside_training_range(SET_TR[setting], feats)
    out["outside_flow_kick"] = {"share": float(o.mean()), "mae_out": float(np.abs(e[o]).mean()) if o.any() else None,
                                "mae_in": float(np.abs(e[~o]).mean()), "loss_share_out": float((e[o] ** 2).sum() / sst)}
    return out
