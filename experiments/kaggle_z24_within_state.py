# Kaggle cell: q1410 Stage B pilot (one seed), Z24 with fixed score direction and a within-state healthy split.
# Protocol: docs/protocol_z24_fixed_direction.md (written before this run). Settings: batch 60, 50 epochs, patience 10.
# Accelerator: GPU (T4 x1). Attach the Z24 dataset (no HellBridge data needed). Internet on.
# Pilot: SEEDS = (20270906,). For the ten-seed confirmation set SEEDS to the full list of the protocol (20270906-20270915).
from pathlib import Path
import os
import subprocess
import sys

import pandas as pd
import torch
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
COMMIT = "a961f7980a2652d80b8fe2085a0e30b0ebaf0be5"
BASELINES = "09d81a4466668aa995d76446ae14c1d8e0c216bd"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
SEEDS = (20270906,)
OUT = WORK / "z24_within_state_stageB"

if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU in Kaggle Settings.")
if not (Z24 / "metadata/records_manifest.csv").is_file():
    raise FileNotFoundError(Z24)


def checkout(commit):
    dest = WORK / f"tsp_{commit[:12]}"
    if not (dest / ".git").is_dir():
        subprocess.run(["git", "init", "--quiet", str(dest)], check=True)
    git = ["git", "-C", str(dest)]
    if subprocess.run([*git, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode:
        subprocess.run([*git, "fetch", "--quiet", "--depth", "1", URL, commit], check=True)
    subprocess.run([*git, "switch", "--quiet", "--detach", commit], check=True)
    return dest


repo = checkout(COMMIT)
baseline_dir = checkout(BASELINES) / "research/mdr_shm_kaggle"
try:
    from torch_geometric.nn import GATConv  # noqa: F401  (ScatterAD)
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--retries", "1", "torch-geometric==2.7.0"], check=True)

env = dict(os.environ, PYTHONPATH=f"{repo / 'scripts'}{os.pathsep}{repo / 'src'}", PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
subprocess.run(
    [sys.executable, "-u", str(repo / "scripts/run_z24_within_state.py"),
     "--z24-root", str(Z24), "--baseline-dir", str(baseline_dir), "--output-dir", str(OUT),
     "--seeds", *map(str, SEEDS), "--epochs", "50", "--adapter-epochs", "50", "--patience", "10",
     "--train-batch-size", "60"],
    cwd=WORK, env=env, check=True,
)

display(pd.read_csv(OUT / "summary.csv").round(4))
for name in ("summary.csv", "metrics_by_seed.csv", "auc_by_damage_state.csv", "paired_vs_clmm_paper.csv", "records_all.csv"):
    display(FileLink(str((OUT / name).relative_to(WORK))))
