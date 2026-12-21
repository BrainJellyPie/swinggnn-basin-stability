"""Experiment library for SwingGNN and the GNN baselines.

Protocol:
  * training grids: ds20 train (up to all 7000), ds100 train (up to all 7000)
  * model selection: best epoch by in-distribution validation R2 on the FULL validation split (1500 grids)
  * size-shift validation (ds20 model on ds100-valid) is recorded but not used for selection
  * test: full ds20 test (1500), full ds100 test (1500), Texas (1 grid, 1910 nodes); never used for selection
  * 40 epochs, Adam 3e-3 + cosine, batch 64 / 16 graphs, grad-clip 10 (official Nauck baselines: SGD lr 3, momentum .9)
"""
import os, sys, time, copy, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch
from torch_geometric.utils import degree
from common import load_raw, Scaler, to_graphs, r2, mae, SETTINGS, EXTENSIVE, BINARY
import models as M
import swing_variants as M3
import revision_models as RV
from models import INT_DIM
import fastswing; fastswing.enable()

torch.set_num_threads(1)
RES = os.path.join(ROOT, "results"); PRED = os.path.join(ROOT, "preds"); CKPT = os.path.join(ROOT, "ckpt")
for d in (RES, PRED, CKPT, os.path.join(ROOT, "logs")): os.makedirs(d, exist_ok=True)
BS = {"ds20": 64, "ds100": 16}
FULL = {("ds20", "train"): 7000, ("ds20", "valid"): 1500, ("ds20", "test"): 1500,
        ("ds100", "train"): 7000, ("ds100", "valid"): 1500, ("ds100", "test"): 1500, ("texas", "test"): 1}

# encoding groups of the 32 size-intensive node encodings (column names after dropping EXTENSIVE)
NAMES37 = ['P', 'degree', 'AP', 'A2P', 'nb_deg_mean', 'nb_deg_min', 'nb_deg_max', 'Lp_ii', 'Lp_ii_raw', 'R_nb_mean',
           'R_nb_max', 'R_nb_min', 'LJp_ii', 'LJp_ii_raw', 'RJ_nb_max', 'RJ_nb_mean', 'load_max', 'load_sum', 'margin_min',
           'fiedler', 'low_part', 'lr_e_w', 'lr_e_th', 'lr_peak_th', 'lr_worst', 'lr_worst_own', 'in_core', 'depth', 'branch',
           'attached', 'tree_size', 'is_leaf', 'is_root', 'is_bulk', 'is_sprout', 'is_prop_leaf', 'is_inner_tree']
INT_NAMES = [n for n in NAMES37 if n not in EXTENSIVE]
GROUPS = {
    "local": ['degree', 'AP', 'A2P', 'nb_deg_mean', 'nb_deg_min', 'nb_deg_max'],
    "resist": ['Lp_ii', 'R_nb_mean', 'R_nb_max', 'R_nb_min'],
    "stabres": ['LJp_ii', 'RJ_nb_max', 'RJ_nb_mean'],
    "flow": ['load_max', 'load_sum', 'margin_min'],
    "linresp": ['lr_e_th', 'lr_peak_th', 'lr_worst', 'lr_worst_own'],
    "tree": ['in_core', 'depth', 'branch', 'attached', 'tree_size', 'is_leaf', 'is_root', 'is_bulk', 'is_sprout',
             'is_prop_leaf', 'is_inner_tree'],
}
assert len(INT_NAMES) == 32 and sum(len(v) for v in GROUPS.values()) == 31


class Masked(M3.Single):
    """SwingGNN with selected encoding groups removed (columns set to the training mean, i.e. 0
    after standardisation) and/or edge encodings removed (constant). Parameter count identical to the final model."""
    def __init__(self, drop_groups=(), no_edge=False, pd=0.3, hidden=64, layers=4):
        super().__init__("int", hidden=hidden, layers=layers, pd=pd)
        keep = torch.ones(32)
        for g in drop_groups:
            for c in GROUPS[g]: keep[INT_NAMES.index(c)] = 0.0
        self.register_buffer("keep", keep); self.no_edge = no_edge

    def forward(self, data):
        x = enc_dropout_keep(data.xi * self.keep, self.pd, self.training)
        ea = torch.zeros_like(data.ea) if self.no_edge else data.ea
        return torch.sigmoid(self.head(self.trunk(x, data.edge_index, ea))).squeeze(-1)


def enc_dropout_keep(x, p, training):
    return M3.enc_dropout(x, p, training)


class ZooW(M.ZooGNN):
    """generic GNN at a given width; enc='int-pd' feeds our intensive encodings with encoding dropout p=0.3."""
    def __init__(self, conv, hidden, enc="P"):
        super().__init__(conv, in_dim=INT_DIM if enc != "P" else 1, hidden=hidden, use_phys="int" if enc != "P" else False)
        self.pd = 0.3 if enc == "int-pd" else 0.0

    def forward(self, data):
        if not self.use_phys:
            return super().forward(data)
        x = F.relu(self.enc(M3.enc_dropout(data.xi, self.pd, self.training)))
        for i, conv in enumerate(self.convs):
            x = x + F.relu(self.norms[i](conv(x, data.edge_index)))
        return torch.sigmoid(self.head(x)).squeeze(-1)


def build(name):
    """method names: model names of models.py / swing_variants.py plus
       Final                      = SwingGNN (32 size-intensive encodings, encoding dropout 0.3)
       Final-pd{p}                = encoding-dropout sensitivity
       Final-drop-{g1+g2}         = encoding-group ablation;  Final-noEdge = constant edge encodings
       Final-L{k}                 = depth sensitivity"""
    rv = RV.build(name, INT_NAMES, GROUPS)
    if rv is not None: return rv
    if name.startswith("DBGNN-w"): return M.DBGNN(hidden=int(name[7:]))   # DBGNN widened to about the size of SwingGNN
    if name == "Final": return M3.build("SwingGNN-int-pd")
    if name.startswith("Final-pd"): return M3.Single("int", pd=float(name[8:]))
    if name.startswith("Final-drop-"): return Masked(drop_groups=name[11:].split("+"))
    if name == "Final-noEdge": return Masked(no_edge=True)
    if name.startswith("Final-L"): return M3.Single("int", pd=0.3, layers=int(name[7:]))
    if name.startswith("Final-full"): return M3.Single("full", pd=0.3)   # size-extensive (37) encodings
    if name.endswith("@Final"): return M3.build(name.replace("@Final", "@SwingGNN-int-pd"))
    if name.endswith("-wide"):   # capacity-matched baseline (>= 0.9 x parameters of the final model)
        base = name[:-5]; enc = "int-pd" if base.endswith("+int-pd") else "P"; conv = base.replace("+int-pd", "")
        m, h = M3.matched(lambda h: ZooW(conv, h, enc), M3.nparams(M3.build("SwingGNN-int-pd")), lo=32, hi=512)
        m.matched_hidden = h
        return m
    return M3.build(name)


class Data_:
    """Loads cached physics features once and builds PyG graph lists for a given training-set scale."""
    def __init__(self, target="snbs", n20=7000, n100=7000, nval=1500):
        self.target = target
        sizes = dict(FULL); sizes[("ds20", "train")] = n20; sizes[("ds100", "train")] = n100
        sizes[("ds20", "valid")] = nval; sizes[("ds100", "valid")] = nval
        self.raw = {k: load_raw(k[0], k[1], v) for k, v in sizes.items()}
        self.scalers = {ds: Scaler().fit(self.raw[(ds, "train")]) for ds in ["ds20", "ds100"]}
        self.g = {}
        self.yscale = 1.0

    def graphs(self, trds, ds, sp):
        key = (trds, ds, sp)
        if key not in self.g:
            gl = to_graphs(self.raw[(ds, sp)], self.scalers[trds], self.target)
            if self.target == "mfd":
                for g in gl: g.y = (g.y - 5.0) / 25.0
            self.g[key] = gl
        return self.g[key]


def collate(gl, bs):
    return [Batch.from_data_list(gl[i:i + bs]) for i in range(0, len(gl), bs)]


def predict(model, batches):
    model.eval(); ps, ys = [], []
    with torch.no_grad():
        for b in batches:
            ps.append(model(b).numpy()); ys.append(b.y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def set_pna_deg(tr):
    mx = max(int(degree(g.edge_index[1], g.num_nodes).max()) for g in tr)
    h = torch.zeros(mx + 1, dtype=torch.long)
    for g in tr: h += torch.bincount(degree(g.edge_index[1], g.num_nodes).long(), minlength=h.numel())
    M.PNA_DEG = h


def train(name, D, trds, seed, epochs=40, onecycle=False, log=None, val_batches=None, patience=0):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = D.graphs(trds, trds, "train")
    if "PNA" in name: set_pna_deg(tr)
    model = build(name)
    loader = DataLoader(tr, batch_size=BS[trds], shuffle=True)
    if name.endswith("official"):
        opt = torch.optim.SGD(model.parameters(), lr=3.0, momentum=0.9, weight_decay=1e-9); sched, step_sched = None, False
    elif onecycle:
        mlr, d0, d1 = (6.1e-4, 32, 5.8e5) if trds == "ds20" else (2.6e-3, 75, 1.7e6)
        opt = torch.optim.Adam(model.parameters(), lr=mlr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=mlr, epochs=epochs, steps_per_epoch=len(loader),
                                                    div_factor=d0, final_div_factor=d1); step_sched = True
    elif patience:
        # convergence protocol: halve the learning rate when the validation R2 has not improved for 10 epochs
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10, min_lr=1e-5)
        step_sched = "plateau"
    else:
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        sched, step_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs), False
    vb = val_batches if val_batches is not None else collate(D.graphs(trds, trds, "valid"), 256)
    best, best_state, hist, tl = -1e9, None, [], []
    bce = getattr(model, "loss", "mse") == "bce"
    # early stopping: stop after `patience` epochs without a new best validation R2; with a one-cycle schedule the
    # counter starts after the warm-up (30% of the epochs)
    min_ep = int(0.3 * epochs) if onecycle else 0
    best_ep = 0
    t0 = time.time()
    for ep in range(epochs):
        model.train(); s, c = 0.0, 0
        for b in loader:
            opt.zero_grad()
            out = model(b)
            loss = F.binary_cross_entropy(out.clamp(1e-6, 1 - 1e-6), b.y) if bce else F.mse_loss(out, b.y)
            if getattr(model, "aux", None) is not None:
                loss = loss + 0.5 * sum(F.mse_loss(a, b.y) for a in model.aux)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
            if step_sched is True: sched.step()
            s += float(loss) * b.num_graphs; c += b.num_graphs
        if sched is not None and step_sched is False: sched.step()
        y, p = predict(model, vb)
        v = r2(y, p); hist.append(round(v, 5)); tl.append(round(s / c, 6))
        if not np.isfinite(v): v = -1e9
        if step_sched == "plateau": sched.step(v)
        if v > best:
            best, best_state, best_ep = v, copy.deepcopy(model.state_dict()), ep + 1
        if log: print(f"  [{name} {trds} s{seed}] ep{ep + 1:02d} loss={s / c:.5f} val={v:.4f} t={time.time() - t0:.0f}s", file=log, flush=True)
        if patience and ep + 1 >= min_ep and ep + 1 - max(best_ep, min_ep) >= patience:
            break
    model.load_state_dict(best_state)
    model.best_epoch, model.epochs_run = best_ep, len(hist)
    return model, best, hist, tl, time.time() - t0


def save_json(path, fn):
    """atomic read-modify-write with a lock file (several workers write to the same results file)."""
    import fcntl
    with open(path + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.load(open(path)) if os.path.exists(path) else {}
        fn(res)
        tmp = path + ".tmp"; json.dump(res, open(tmp, "w")); os.replace(tmp, path)
        fcntl.flock(lk, fcntl.LOCK_UN)


def run(tag, methods, seeds, n20=7000, n100=7000, trainsets=("ds20", "ds100"), epochs=40, target="snbs",
        onecycle=False, save_preds=True, save_ckpt=False, nval=1500, patience=0):
    D = Data_(target, n20, n100, nval)
    out = os.path.join(RES, f"{tag}.json")
    logf = open(os.path.join(ROOT, "logs", f"train_{tag}.log"), "a")
    vb = {trds: collate(D.graphs(trds, trds, "valid"), 256) for trds in trainsets}
    shift_vb = collate(D.graphs("ds20", "ds100", "valid"), 256) if "ds20" in trainsets else None
    for name in methods:
        key = name + ("+onecycle" if onecycle else "")
        for seed in seeds:
            t0 = time.time(); rec = {"val": {}, "hist": {}, "loss": {}, "train_s": {}, "test": {}}
            mods = {}
            for trds in trainsets:
                m, v, hist, tl, ts = train(name, D, trds, seed, epochs, onecycle, logf, vb[trds], patience)
                mods[trds] = m; rec["val"][trds] = v; rec["hist"][trds] = hist; rec["loss"][trds] = tl; rec["train_s"][trds] = ts
                rec.setdefault("best_epoch", {})[trds] = m.best_epoch; rec.setdefault("epochs_run", {})[trds] = m.epochs_run
                if save_ckpt:
                    torch.save(m.state_dict(), os.path.join(CKPT, f"{tag}__{key}__{trds}__s{seed}.pt"))
            if shift_vb is not None:
                y, p = predict(mods["ds20"], shift_vb); rec["val"]["shift"] = r2(y, p)
            preds = {}
            for sname, trds, teds in SETTINGS:
                if trds not in trainsets: continue
                y, p = predict(mods[trds], collate(D.graphs(trds, teds, "test"), 256 if teds != "texas" else 1))
                rec["test"][sname] = {"r2": r2(y, p), "mae": mae(y, p) * (25.0 if target == "mfd" else 1.0)}
                preds[sname] = p.astype(np.float32)
            rec["n_params"] = sum(q.numel() for q in mods[trainsets[0]].parameters())
            rec["time_s"] = time.time() - t0; rec["n20"], rec["n100"], rec["epochs"] = n20, n100, epochs
            if save_preds:
                pf = os.path.join(PRED, f"{tag}__{key}__s{seed}.npz")
                if os.path.exists(pf):   # jobs for the two training sizes run separately: keep the other size
                    old = dict(np.load(pf)); old.update(preds); preds = old
                np.savez_compressed(pf, **preds)
            def merge(res):
                cur = res.setdefault(key, {}).get(str(seed))
                if cur is None:
                    res[key][str(seed)] = rec; return
                for f, v in rec.items():
                    if isinstance(v, dict) and isinstance(cur.get(f), dict): cur[f].update(v)
                    elif f == "time_s": cur[f] = cur.get(f, 0.0) + v
                    else: cur[f] = v
            save_json(out, merge)
            print(f"DONE {tag} {key} s{seed} {rec['time_s']:.0f}s val=" +
                  " ".join(f"{k}={v:.4f}" for k, v in rec['val'].items()), file=logf, flush=True)
            print(f"DONE {tag} {key} s{seed} {rec['time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--methods", required=True)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--n20", type=int, default=7000)
    ap.add_argument("--n100", type=int, default=7000); ap.add_argument("--trainsets", default="ds20,ds100")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--target", default="snbs")
    ap.add_argument("--onecycle", action="store_true"); ap.add_argument("--nopreds", action="store_true")
    ap.add_argument("--ckpt", action="store_true"); ap.add_argument("--nval", type=int, default=1500)
    ap.add_argument("--patience", type=int, default=0)
    a = ap.parse_args()
    run(a.tag, a.methods.split(","), [int(s) for s in a.seeds.split(",")], a.n20, a.n100, tuple(a.trainsets.split(",")),
        a.epochs, a.target, a.onecycle, not a.nopreds, a.ckpt, a.nval, a.patience)
