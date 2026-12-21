"""Training on grids with heterogeneous parameters.
For one model trained on the 20-node benchmark grids (convergence protocol, checkpoint ckpt/conv__<key>__ds20__s<seed>.pt):
  zero-shot : the benchmark model applied to the heterogeneous test set (cache/het20_test.npz, 60 test topologies)
  finetune  : the benchmark model trained further on the first N_TR heterogeneous training grids
  scratch   : the same architecture trained only on these N_TR grids
Training grids: cache/het20tr_train.npz (training topologies of the benchmark, het_train.py); the last N_VAL grids
validate. Adam, at most 150 epochs, the learning rate halves after 10 epochs without improvement of the validation R2,
stop after 25 epochs without improvement, best validation epoch selected. Scaling of the inputs: that of the
20-node benchmark training grids, as for the zero-shot evaluation.
usage: python3 finetune_het.py <key> <seed>      (key e.g. Final, Final-noOP, DBGNN+onecycle)
writes results/finetune_het.json and preds/finetune_het__<key>__s<seed>.npz"""
import os, sys, copy, time, json
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import numpy as np, torch, torch.nn.functional as F
from torch_geometric.loader import DataLoader
import exp as E
from common import load_raw, Scaler, to_graphs, r2, mae

N_VAL = int(os.environ.get("N_VAL", "50"))


def fit(model, tr, va, lr, epochs=150, patience=25, seed=0):
    torch.manual_seed(seed)
    loader = DataLoader(tr, batch_size=32, shuffle=True)
    vb = E.collate(va, 64)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10, min_lr=1e-5)
    y, p = E.predict(model, vb); best, best_state, best_ep, hist = r2(y, p), copy.deepcopy(model.state_dict()), 0, []
    for ep in range(epochs):
        model.train()
        for b in loader:
            opt.zero_grad(); loss = F.mse_loss(model(b), b.y)
            if getattr(model, "aux", None) is not None:
                loss = loss + 0.5 * sum(F.mse_loss(a, b.y) for a in model.aux)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
        y, p = E.predict(model, vb); v = r2(y, p); hist.append(round(float(v), 5)); sched.step(v)
        if v > best: best, best_state, best_ep = v, copy.deepcopy(model.state_dict()), ep + 1
        if ep + 1 - best_ep >= patience: break
    model.load_state_dict(best_state)
    return model, float(best), best_ep, hist


if __name__ == "__main__":
    key, seed = sys.argv[1], int(sys.argv[2])
    name = key.replace("+onecycle", "")
    sc = Scaler().fit(load_raw("ds20", "train"))
    gtr = to_graphs(load_raw("het20tr", "train"), sc)
    tr, va = gtr[:-N_VAL], gtr[-N_VAL:]
    te = to_graphs(load_raw("het20", "test"), sc); tb = E.collate(te, 64)
    ck = os.path.join(E.CKPT, f"conv__{key}__ds20__s{seed}.pt")
    rec, preds = {"n_train": len(tr), "n_val": len(va)}, {}
    for mode in ["zeroshot", "finetune", "scratch"]:
        t0 = time.time(); torch.manual_seed(0)
        model = E.build(name)
        if mode != "scratch":
            model.load_state_dict(torch.load(ck, map_location="cpu"))
        if mode == "finetune":
            model, v, bep, hist = fit(model, tr, va, lr=1e-3, seed=seed)
        elif mode == "scratch":
            model, v, bep, hist = fit(model, tr, va, lr=3e-3, epochs=300, patience=40, seed=seed)
        else:
            y, p = E.predict(model, E.collate(va, 64)); v, bep, hist = float(r2(y, p)), 0, []
        y, p = E.predict(model, tb); ok = np.isfinite(y)
        rec[mode] = {"val_r2": v, "best_epoch": bep, "epochs_run": len(hist), "test_r2": float(r2(y[ok], p[ok])),
                     "test_mae": float(mae(y[ok], p[ok])), "seconds": time.time() - t0}
        preds[mode] = p.astype(np.float32)
        print(key, seed, mode, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in rec[mode].items()}, flush=True)
    np.savez_compressed(os.path.join(E.PRED, f"finetune_het__{key}__s{seed}.npz"), **preds)
    E.save_json(os.path.join(E.RES, "finetune_het.json"), lambda r: r.setdefault(key, {}).__setitem__(str(seed), rec))
