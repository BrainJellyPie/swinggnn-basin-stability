# SwingGNN: swing-informed graph neural networks for size-transferable SNBS prediction

Code for the experiments of the paper *Swing-Informed Graph Neural Networks for Size-Transferable Basin Stability
Prediction in Power Grids*. The repository contains code only; data, cached encodings, checkpoints, predictions and
results are produced by the scripts below.

## Data

The experiments use the public single-node basin stability (SNBS) datasets of Nauck et al.
(Zenodo, doi:10.5281/zenodo.8204334). Download `ds20.zip`, `ds100.zip` and `texas.zip` and unpack them into `data/`:

```
data/ds20/ds20/{train,valid,test}/
data/ds100/ds100/{train,valid,test}/
data/texas/texas/
```

## Installation

```
pip install -r requirements.txt
```

## Files

| file | content |
|---|---|
| `features.py` | operating point of the swing equation (Newton iteration), stability Laplacian, size-intensive node and line encodings (resistance, stability resistance, flow and margin, kick response, tree structure); writes `cache/*.npz` |
| `common.py` | data loading, standardization, graph construction, R² and MAE |
| `models.py` | swing layer, generic GNN baselines, re-implementations of TAGNet, ArmaNet and DBGNN |
| `swing_variants.py` | SwingGNN (encoding dropout, swing layers, jumping-knowledge readout), its variants and the parameter-matched ablations |
| `fastswing.py` | algebraically identical, faster evaluation of the edge gate of the swing layer |
| `exp.py` | training and evaluation of all GNNs (five train-test settings) |
| `classic.py` | regression baselines (XGBoost, LightGBM, linear regression, ridge regression, MLP) |
| `analyze.py` | aggregation over initializations, paired bootstrap, node-class errors, learned line weights, timing; writes `analysis/figdata.json` |
| `queue_all.txt` | the list of all training and evaluation jobs of the study |
| `run_all_gridstab_experiments.py` | runs encodings, all jobs and the analysis in one process |
| `worker.sh`, `qpop.py` | optional parallel execution of the job list with several workers |

## Running

All experiments, in one process:

```
python run_all_gridstab_experiments.py
```

Step by step:

```
# 1) physics encodings
python features.py ds20:train:0:7000 ds20:valid:0:1500 ds20:test:0:1500 texas:test:0:1
python features.py ds100:train:0:7000 ds100:valid:0:1500 ds100:test:0:1500

# 2) training and evaluation (examples; the full list is in queue_all.txt)
python exp.py --tag main --methods Final --seeds 0,1,2,3,4 --ckpt
python exp.py --tag main --methods DBGNN --seeds 0,1,2 --onecycle
python classic.py --tag main --methods XGB-int,LGBM-int --seeds 0,1,2

# 3) aggregation and statistics
python analyze.py --weights --timing
```

Parallel execution of the job list with two workers:

```
cp queue_all.txt queue.txt
bash worker.sh 1 &
bash worker.sh 2 &
```

Results are written to `results/<tag>.json`, test predictions to `preds/`, checkpoints to `ckpt/` and training logs
to `logs/`.

## Method names

| name | method |
|---|---|
| `Final` | SwingGNN (32 size-intensive node encodings, 5 line encodings, encoding dropout 0.3, 4 swing layers, width 64) |
| `X+int`, `X+int-pd` | generic GNN `X` with the encodings of SwingGNN, without and with encoding dropout |
| `X-wide` | baseline widened to at least 90% of the parameters of SwingGNN |
| `noMP@Final`, `GCNlayer@Final`, `noPhys@Final` | ablations with matched parameter count (no message passing, GCN layer, power-only node input) |
| `Final-noEdge`, `Final-full` | constant line encodings; encodings plus the five quantities whose scale grows with the grid size |
| `Final-drop-<group>` | one encoding group set to its training mean |
| `Final-pd<p>` | encoding dropout rate `p` |
| tags `lc<n>` | runs with `n` training grids of 20 nodes |

## Credits

The datasets and the Monte Carlo SNBS labels are those of Nauck et al.: C. Nauck, M. Lindner, K. Schürholt and
F. Hellmann, "Toward dynamic stability assessment of power grid topologies using graph neural networks," *Chaos*,
vol. 33, 103103, 2023, and the accompanying Zenodo record (doi:10.5281/zenodo.8204334). The TAGNet, ArmaNet and
Dirac-Bianconi GNN baselines in `models.py` are re-implementations that follow the layer settings of the published
models of Nauck et al. (*New Journal of Physics*, 2022; *Chaos*, 2023; GRaM Workshop, PMLR vol. 251, 2024). The
generic GNN layers are those of PyTorch Geometric.
