"""Evaluate saved models on additional test grids without further training.
usage: python3 eval_zeroshot.py <tag> [set1,set2,...]
  tag   : experiment tag whose checkpoints ckpt/<tag>__<method>__<trainset>__s<seed>.pt are evaluated
  sets  : cached test grids (cache/<set>_test.npz); default = Texas, the four real grids and the heterogeneous sets
Writes results/zeroshot_<tag>.json  {method: {trainset: {seed: {set: {r2, mae, n}}}}}
and preds/zeroshot_<tag>__<method>__<trainset>__s<seed>.npz with the node predictions."""
import os, sys, glob, json, re
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import numpy as np, torch
import exp as E
from common import load_raw, Scaler, to_graphs, r2, mae

DEFAULT_SETS = ["texas", "spain", "gb", "france", "germany", "het20", "het20blind", "het100", "het100blind",
                "cont20", "load20", "load20blind",
                "texas_sp256h6", "texas_sp256h8", "texas_sp1024h6", "texas_sp1024h8", "texas_sp1024h10"]


def main(tag, sets=None):
    sets = [s for s in (sets or DEFAULT_SETS) if os.path.exists(os.path.join(ROOT, "cache", f"{s}_test.npz"))]
    out_path = os.path.join(E.RES, f"zeroshot_{tag}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    scalers, train_graphs, test_raw = {}, {}, {s: load_raw(s, "test") for s in sets}
    for ck in sorted(glob.glob(os.path.join(E.CKPT, f"{tag}__*.pt"))):
        m = re.match(rf"{re.escape(tag)}__(.+)__(ds20|ds100)__s(\d+)\.pt$", os.path.basename(ck))
        if not m: continue
        key, trds, seed = m.group(1), m.group(2), m.group(3)
        done = res.get(key, {}).get(trds, {}).get(seed, {})
        todo = [s for s in sets if s not in done]
        if not todo: continue
        if trds not in scalers:
            scalers[trds] = Scaler().fit(load_raw(trds, "train"))
        name = key.replace("+onecycle", "")
        if "PNA" in name:
            if trds not in train_graphs:
                train_graphs[trds] = to_graphs(load_raw(trds, "train"), scalers[trds])
            E.set_pna_deg(train_graphs[trds])
        torch.manual_seed(0)
        model = E.build(name)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        preds = {}
        for s in todo:
            gl = to_graphs(test_raw[s], scalers[trds])
            y, p = E.predict(model, E.collate(gl, 64 if s.startswith("het") else 1))
            ok = np.isfinite(y)
            done[s] = {"r2": r2(y[ok], p[ok]), "mae": mae(y[ok], p[ok]), "n": int(ok.sum())}
            preds[s] = p.astype(np.float32)
        res.setdefault(key, {}).setdefault(trds, {})[seed] = done
        pf = os.path.join(E.PRED, f"zeroshot_{tag}__{key}__{trds}__s{seed}.npz")
        old = dict(np.load(pf)) if os.path.exists(pf) else {}
        old.update(preds); np.savez_compressed(pf, **old)
        E.save_json(out_path, lambda r: r.setdefault(key, {}).setdefault(trds, {}).__setitem__(seed, done))
        print(key, trds, seed, " ".join(f"{s}={done[s]['r2']:.3f}" for s in todo), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else None)
