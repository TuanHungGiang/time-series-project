from pathlib import Path
import os
import shutil
import subprocess
import sys

import pandas as pd
import torch
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
REPO = WORK / "tsp_band_whitening_remote"
OUT = WORK / "clmm_band_whitening"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
CODE_BASE = "b7084ba5517b7ac56b0e4f3235cf066ba3959c2a"
RUN_SEEDS = [20270905]  # Set [20270905, 20270913, 20270929] for the paired 3-seed follow-up.

if not torch.cuda.is_available():
    raise RuntimeError("Kaggle → Settings → Accelerator → GPU")
for path in (Z24 / "metadata/records_manifest.csv", HELL):
    if not path.is_file():
        raise FileNotFoundError(path)

if not (REPO / ".git").is_dir():
    subprocess.run(["git", "init", "-q", str(REPO)], check=True)
git = ["git", "-C", str(REPO)]
exists = subprocess.run([*git, "cat-file", "-e", f"{CODE_BASE}^{{commit}}"], capture_output=True)
if exists.returncode != 0:
    subprocess.run([*git, "fetch", "--depth", "1", URL, CODE_BASE], check=True)
subprocess.run([*git, "switch", "--detach", CODE_BASE], check=True)
print("Experiment commit:", subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip())

env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
command = [sys.executable, "-u", "-m", "clmm_timesnet.clmm_band_whitening"]
subprocess.run([*command, "--smoke-test"], cwd=WORK, env=env, check=True)
subprocess.run([*command, "--z24-root", str(Z24), "--hell-h5", str(HELL), "--out", str(OUT),
                "--seeds", *map(str, RUN_SEEDS)], cwd=WORK, env=env, check=True)

table = pd.read_csv(OUT / "summary_mean_sd.csv")
table["ROC-AUC"] = [f"{m:.4f} ± {sd:.4f}" if pd.notna(sd) else f"{m:.4f}"
                    for m, sd in zip(table.auc_mean, table.auc_std, strict=True)]
display(table.pivot(index=["dataset", "method"], columns="condition", values="ROC-AUC")
             .reindex(columns=["clean", "sensor_0.10", "sensor_0.30", "sensor_0.50"]))
print("Context: the comparison column is the manuscript's 3-seed mean.")
display(pd.read_csv(OUT / "paper_table_context.csv").round(4))
archive = shutil.make_archive(str(OUT), "zip", root_dir=OUT)
display(FileLink(str(Path(archive).relative_to(WORK))))
