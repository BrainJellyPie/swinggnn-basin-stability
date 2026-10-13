"""Runs every experiment of the study in order (single process), then aggregates the results with analyze.py.
The same job list can be processed by several parallel workers with worker.sh."""
import subprocess, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
# 1) physics encodings of all grids (cached in cache/*.npz)
JOBS = ["ds20:train:0:7000", "ds20:valid:0:1500", "ds20:test:0:1500", "texas:test:0:1",
        "ds100:train:0:7000", "ds100:valid:0:1500", "ds100:test:0:1500"]
todo = [j for j in JOBS if not os.path.exists(os.path.join(ROOT, "cache", "{}_{}.npz".format(*j.split(":")[:2])))]
if todo:
    subprocess.run([sys.executable, "features.py"] + todo, cwd=ROOT, check=True)
# 2) all training and evaluation jobs
cmds = [l.strip() for l in open(os.path.join(ROOT, "queue_all.txt")) if l.strip()]
for c in cmds:
    print(">>", c, flush=True)
    subprocess.run(c, shell=True, cwd=ROOT, check=True)
# 3) aggregation, paired bootstrap, learned weights and timing
subprocess.run([sys.executable, "analyze.py", "--weights", "--timing"], cwd=ROOT, check=True)
