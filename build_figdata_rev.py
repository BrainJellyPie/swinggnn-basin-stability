"""Collects all revision results into results/figdata_rev.json (tables, figures, letter).
Run after any batch of jobs; missing pieces are skipped."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import analysis_rev as A

OUT = os.path.join(A.RES, "figdata_rev.json")
CONV_MODELS = ["Final", "Final-noOP", "DBGNN+onecycle", "TAGNet-official", "PNA", "ResGatedGCN", "TAG+int", "GraphConv+int-pd"]
REF = {"SwingGNN": "Final", "SwingGNN-T": "Final-noOP"}


def ens_all(tag, key):
    out = {}
    for s in A.SETTINGS:
        p, n = A.ensemble(tag, key, s)
        if p is not None: out[s] = p
    return out


def main():
    fd = {}
    # summaries per tag
    for tag in ["conv", "abl2", "abl2_100", "design", "design20", "design20_T60", "design20_T120"]:
        R = A.load_results(tag)
        if R: fd[tag] = {k: A.summary(tag, k) for k in R}
    # converged ensembles: bootstrap and ranking metrics
    E = {k: ens_all("conv", k) for k in CONV_MODELS}
    boot, rank, decomp = {}, {}, {}
    for s in A.SETTINGS:
        y, groups = A.setting_groups(s)
        for k, P in E.items():
            if s not in P: continue
            rank.setdefault(s, {})[k] = {"r2": A.r2(y, P[s]), "mae": A.mae(y, P[s]), **A.vulnerable_metrics(y, P[s])}
            if s in ("tr20ev100", "tr20evTexas", "tr100evTexas"):
                decomp.setdefault(s, {})[k] = A.error_decomposition(s, P[s])
        for name, ref in REF.items():
            if s not in E.get(ref, {}): continue
            PR = np.stack([v[s] for v in A.preds("conv", ref).values() if s in v])
            for k, P in E.items():
                if k == ref or s not in P: continue
                PK = np.stack([v[s] for v in A.preds("conv", k).values() if s in v])
                boot.setdefault(name, {}).setdefault(s, {})[k] = A.paired_bootstrap_seeds(y, PR, PK, groups)
    fd["conv_boot"], fd["conv_rank"], fd["conv_decomp"] = boot, rank, decomp
    # zero-shot sets
    for tag in ["conv", "abl2", "abl2_100", "design"]:
        f = os.path.join(A.RES, f"zeroshot_{tag}.json")
        if not os.path.exists(f): continue
        Z = json.load(open(f)); agg = {}
        for key, by_tr in Z.items():
            for trds, by_seed in by_tr.items():
                sets = sorted({s for v in by_seed.values() for s in v})
                for st in sets:
                    v = [by_seed[sd][st]["r2"] for sd in by_seed if st in by_seed[sd]]
                    m = [by_seed[sd][st]["mae"] for sd in by_seed if st in by_seed[sd]]
                    agg.setdefault(key, {}).setdefault(trds, {})[st] = {"r2": float(np.mean(v)), "r2_sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                                                       "mae": float(np.mean(m)), "n": len(v)}
        fd[f"zeroshot_{tag}"] = agg
    # share of target nodes outside the training range
    share = {}
    for tr in ("ds20", "ds100"):
        for tgt in ("ds20", "ds100", "texas", "spain", "gb", "france", "germany"):
            if tr == "ds100" and tgt == "ds20": continue
            if not os.path.exists(os.path.join(A.CACHE, f"{tgt}_test.npz")): continue
            _, _, feats = A.labels(tgt)
            share[f"{tr}->{tgt}"] = {"op": float(A.outside_training_range(tr, feats, ("stabres", "flow", "linresp")).mean()),
                                     "topo": float(A.outside_training_range(tr, feats, ("local", "resist", "tree")).mean())}
    fd["share_outside"] = share
    # timing
    for name in ["profile_texas", "profile_ds20", "profile_ds100", "scaling_texas", "scaling_curve"]:
        f = os.path.join(A.RES, f"{name}.json")
        if os.path.exists(f): fd[name] = json.load(open(f))
    json.dump(fd, open(OUT, "w"), indent=1)
    print("wrote", OUT, sorted(fd))


if __name__ == "__main__":
    main()
