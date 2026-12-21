# SwingGNN: swing-informed graph neural networks for size-transferable SNBS prediction

Code for all experiments of the paper *Swing-Informed Graph Neural Networks for Size-Transferable Basin Stability
Prediction in Power Grids*, including the experiments of the revision. The repository contains code only; data,
cached encodings, checkpoints, predictions and results are produced by the scripts below.

## Data

- Benchmark of Nauck et al. (Zenodo, doi:10.5281/zenodo.8204334): unpack `ds20.zip`, `ds100.zip` and `texas.zip` into
  `data/`, which gives `data/ds20/ds20/{train,valid,test}/`, `data/ds100/ds100/{train,valid,test}/` and `data/texas/texas/`.
- European grids (companion data of Nauck et al., Zenodo, doi:10.5281/zenodo.10686691): unpack `datasets.zip` into
  `data/europe/`, which gives `data/europe/datasets/{osf_spain,osf_gb,osf_france,elmod}/`.
- The grids with heterogeneous parameters, continuous injections and higher loading, the heterogeneous training grids
  and the failure-mode statistics are generated here by Monte Carlo simulation (`het_dataset.py`, `het_train.py`,
  `failure_modes.py`); they are written to `het/` and `failures/`.

## Installation

```
pip install -r requirements.txt
```

All computations run on a single CPU core; no GPU is needed.

## Files

| file | content |
|---|---|
| `features.py` | operating point (Newton iteration), stability Laplacian, the 32 node and 5 line encodings; writes `cache/<set>_<split>.npz` |
| `features_het.py` | the same encodings for heterogeneous couplings, inertias and damping coefficients |
| `features_sparse.py` | sparse computation of the encodings for large grids (random projections for the resistances, local kick responses in balls of radius `h`) |
| `common.py` | data loading, standardization, graph construction |
| `models.py`, `swing_variants.py`, `fastswing.py` | swing layer, SwingGNN and its variants, generic GNN layers, TAGNet, ArmaNet and DBGNN |
| `revision_models.py` | variants of the revision: nested encoding sets, design variants, other layers with the encodings of SwingGNN, widths |
| `exp.py` | training and evaluation in the five train-test settings, under the fixed-length protocol (`--epochs 40`) or the convergence protocol (`--epochs 300 --patience 30`) |
| `classic.py` | regression baselines (XGBoost, LightGBM, linear and ridge regression, MLP) |
| `eval_zeroshot.py` | evaluation of trained models on the European grids, the new test sets and the sparse Texas encodings |
| `mc_snbs.py`, `mc_snbs_sparse.py` | batched Monte Carlo estimation of SNBS for the swing equation with heterogeneous parameters |
| `het_dataset.py`, `het_train.py` | Monte Carlo labels: check against the benchmark labels, test sets with heterogeneous parameters, continuous injections and higher loading, and heterogeneous training grids |
| `make_het_cache.py`, `make_het_train_cache.py` | encodings of the new grids |
| `finetune_het.py` | training on grids with heterogeneous parameters (no further training, fine-tuning and training from scratch) |
| `failure_modes.py` | number of desynchronized nodes in every trajectory that does not return, relative to the median frequency of the grid |
| `gen_growth.py`, `scaling.py`, `sparse_check.py`, `profile_encodings.py` | growth-model grids up to 100,000 nodes, computing time and memory, agreement of the sparse encodings with the exact ones, stage-wise timing |
| `analysis_rev.py`, `revision_analyses.py` | aggregation over initializations, bootstrap, vulnerable-node metrics, error decomposition, clipping, failure modes, neighbor spread, label changes, accuracy on the new test sets |
| `analyze.py` | aggregation of the original submission (`analysis/figdata.json`) |
| `build_figdata_rev.py`, `bridge_figdata.py`, `make_tables.py`, `figs/` | collected results, LaTeX table bodies and the figures of the paper |
| `jobs_original.txt`, `jobs_revision.txt` | every training, evaluation and analysis job, in the order of execution |
| `worker.sh`, `qpop.py` | parallel execution of a job list with several workers |

## Running

The job lists contain every command of the study. They can be run one after another, or in parallel:

```
grep -v '^#' jobs_revision.txt | grep . > queue.txt
bash worker.sh 1 &
bash worker.sh 2 &
```

Examples of single steps:

```
# encodings
python features.py ds20:train:0:7000 ds20:valid:0:1500 ds20:test:0:1500 texas:test:0:1

# SwingGNN under the convergence protocol, three initializations, 20-node training
python exp.py --tag conv --methods Final --seeds 0,1,2 --epochs 300 --patience 30 --ckpt --trainsets ds20

# DBGNN with the learning-rate schedule of its authors, compressed to 300 epochs
python exp.py --tag conv --methods DBGNN --onecycle --seeds 0 --epochs 300 --patience 0 --ckpt --trainsets ds20

# evaluation on the European grids and the new test sets
python eval_zeroshot.py conv

# Monte Carlo labels with heterogeneous parameters for 10 grids of the 20-node test set
python het_dataset.py ds20 0 10

# analyses, collected results, tables and figures
python revision_analyses.py
python build_figdata_rev.py
python bridge_figdata.py analysis/figdata.json
python make_tables.py
FIGDATA=results/figdata_bridge.json python figs/fig_main.py
```

Results are written to `results/<tag>.json`, test predictions to `preds/`, checkpoints to `ckpt/` and logs to `logs/`.

## Method names

| name | method |
|---|---|
| `Final` | SwingGNN (32 node encodings, 5 line encodings, encoding dropout 0.3, 4 swing layers, width 64) |
| `Final-noOP` | SwingGNN-T (topological encodings only) |
| `Final-topotree`, `noPhys@Final` | power, local topology and tree; power only (same layer and number of parameters) |
| `Final-sym`, `Final-noJK`, `Final-bce`, `Final-pd0`, `Final-h16`, `Final-h32` | symmetric line weights, readout from the last layer, cross-entropy loss, no encoding dropout, widths 16 and 32 |
| `Final-reg-<x>` | alternatives to encoding dropout: learned vector (`token`), extra input (`indicator`), DropNode, DropEdge, dropout of single entries (`feat`) |
| `Final-drop-<group>`, `Final-noOPnode`, `Final-noOPline`, `Final-noEdge` | one encoding group set to its training mean; operating point removed from the nodes or the lines; constant line encodings |
| `X+enc+line`, `X+topo`, `X+enc` | layer `X` with the complete input of SwingGNN, with the input of SwingGNN-T, or with the node encodings |
| `X+int`, `X+int-pd` | generic GNN `X` with the encodings, without and with encoding dropout |
| `DBGNN-w128`, `TAG-wide` | DBGNN and TAG widened to about the size of SwingGNN |
| `TAGNet-official` | TAGNet as defined in the public code of its authors, with their optimizer |
| tags | `conv` convergence protocol; `fixed`, `abl2`, `abl2_100`, `design`, `design20`, `wide` fixed-length protocol; `long` DBGNN with 2,000 epochs |

## Credits

The datasets and the Monte Carlo SNBS labels of the benchmark and of the European grids are those of Nauck et al.:
C. Nauck, M. Lindner, K. Schürholt and F. Hellmann, "Toward dynamic stability assessment of power grid topologies
using graph neural networks," *Chaos*, vol. 33, 103103, 2023, and the accompanying Zenodo records
(doi:10.5281/zenodo.8204334, doi:10.5281/zenodo.10686691). The TAGNet, ArmaNet and Dirac-Bianconi GNN baselines are
re-implementations that follow the published models of Nauck et al. The generic GNN layers are those of PyTorch
Geometric.
