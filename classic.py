"""Non-GNN baselines at full scale (same splits, same selection rule, same result format as exp.py).
usage: python classic.py --tag main --methods LinReg-official,... --seeds 0,1,2 [--target snbs]"""
import os, sys, time, json, argparse, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import numpy as np
from common import load_raw, Scaler, r2, mae, SETTINGS, EXTENSIVE, TARGET_COL
from exp import FULL, RES, PRED, save_json
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb, xgboost as xgb
warnings.filterwarnings("ignore")


def feats(r, sc, kind):
    if kind == "official":
        return sc.csv(r["csv"])
    X = sc.node(r["node"])
    if kind == "int":
        X = X[:, [n not in EXTENSIVE for n in r["names"]]]
    return X


def fit(m, seed, Xtr, ytr, Xva, yva):
    if m.startswith("LinReg"): return LinearRegression().fit(Xtr, ytr)
    if m.startswith("Ridge"): return Ridge(alpha=1.0).fit(Xtr, ytr)
    if m.startswith("MLP1"):
        return MLPRegressor(hidden_layer_sizes=(35,), max_iter=300, early_stopping=True, random_state=seed).fit(Xtr, ytr)
    if m.startswith("MLP"):
        return MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=300, early_stopping=True, random_state=seed).fit(Xtr, ytr)
    if m.startswith("LGBM"):
        mdl = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.8, random_state=seed, n_jobs=1, verbose=-1)
        return mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
    if m.startswith("XGB"):
        mdl = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                               random_state=seed, n_jobs=1, early_stopping_rounds=100, tree_method="hist")
        return mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    raise ValueError(m)


def run(tag, methods, seeds, n20, n100, trainsets, target):
    sizes = dict(FULL); sizes[("ds20", "train")] = n20; sizes[("ds100", "train")] = n100
    raw = {k: load_raw(k[0], k[1], v) for k, v in sizes.items()}
    tc = TARGET_COL[target]; clip = (lambda p: np.clip(p, 0, 1)) if target == "snbs" else (lambda p: p)
    out = os.path.join(RES, f"{tag}.json")
    for m in methods:
        kind = "official" if m.endswith("official") else ("int" if m.endswith("int") else "phys")
        for seed in seeds:
            t0 = time.time(); rec = {"val": {}, "test": {}, "train_s": {}}; models = {}
            for trds in trainsets:
                t1 = time.time()
                sc = Scaler().fit(raw[(trds, "train")])
                Xtr, ytr = feats(raw[(trds, "train")], sc, kind), raw[(trds, "train")]["y"][:, tc]
                Xva, yva = feats(raw[(trds, "valid")], sc, kind), raw[(trds, "valid")]["y"][:, tc]
                mdl = fit(m, seed, Xtr, ytr, Xva, yva)
                rec["val"][trds] = r2(yva, clip(mdl.predict(Xva))); models[trds] = (mdl, sc); rec["train_s"][trds] = time.time() - t1
            if "ds20" in trainsets:
                mdl, sc = models["ds20"]; rv = raw[("ds100", "valid")]
                rec["val"]["shift"] = r2(rv["y"][:, tc], clip(mdl.predict(feats(rv, sc, kind))))
            preds = {}
            for sname, trds, teds in SETTINGS:
                if trds not in trainsets: continue
                mdl, sc = models[trds]; r = raw[(teds, "test")]
                p = clip(mdl.predict(feats(r, sc, kind)))
                rec["test"][sname] = {"r2": r2(r["y"][:, tc], p), "mae": mae(r["y"][:, tc], p)}
                preds[sname] = p.astype(np.float32)
            rec["time_s"] = time.time() - t0; rec["n20"], rec["n100"] = n20, n100; rec["family"] = "classic"
            np.savez_compressed(os.path.join(PRED, f"{tag}__{m}__s{seed}.npz"), **preds)
            save_json(out, lambda res: res.setdefault(m, {}).__setitem__(str(seed), rec))
            print(f"DONE {tag} {m} s{seed} {rec['time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--methods", required=True)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--n20", type=int, default=7000)
    ap.add_argument("--n100", type=int, default=7000); ap.add_argument("--trainsets", default="ds20,ds100")
    ap.add_argument("--target", default="snbs")
    a = ap.parse_args()
    run(a.tag, a.methods.split(","), [int(s) for s in a.seeds.split(",")], a.n20, a.n100, tuple(a.trainsets.split(",")), a.target)
