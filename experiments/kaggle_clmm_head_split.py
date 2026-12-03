# Kaggle cell: clean-input whitening control and scoring-head decomposition for CLMM-Net
# (protocol docs/en/protocol_clmm_head_split.md). Settings: GPU on, Internet on.
# Long run (10 seeds x 2 bridges): use "Save Version -> Save & Run All" so it keeps running in the background.
# Finished (seed, bridge) parts are skipped when the cell is re-run in the same session. To split the work over
# several notebooks, set SEEDS to a subset in each and merge the zips later (report with --report-only).
from pathlib import Path
import os, shutil, subprocess, sys

import pandas as pd
import torch
from IPython.display import FileLink, display

SEEDS = [20270905, 20270913, 20270929, 20271011, 20271027,
         20271109, 20271123, 20271207, 20271219, 20280103]
WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
CODE = "c9cf71ed5257130502f9f8182a0fe887659e60dd"
OUT = WORK / "clmm_head_split_c9cf71e"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")

for path in (Z24 / "metadata" / "records_manifest.csv", HELL):
    if not path.is_file():
        raise FileNotFoundError(path)
if not torch.cuda.is_available():
    raise RuntimeError("Settings -> Accelerator -> GPU")

repo = WORK / "tsp_code_c9cf71e"
if not (repo / ".git").is_dir():
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
git = ["git", "-C", str(repo)]
if subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() != CODE:
    subprocess.run([*git, "fetch", "--depth", "1", URL, CODE], check=True)
    subprocess.run([*git, "switch", "--detach", CODE], check=True)

env = dict(os.environ, PYTHONPATH=str(repo / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.clmm_head_split", "--smoke-test", str(WORK)],
               cwd=repo, env=env, check=True)
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.clmm_head_split",
                "--z24-root", str(Z24), "--hell-h5", str(HELL), "--out", str(OUT), "--seeds", *map(str, SEEDS)],
               cwd=repo, env=env, check=True)

for name in ("reproduction.csv", "r1_loss_specificity.csv", "r2_components.csv", "summary.csv"):
    if (OUT / name).is_file():
        print(name)
        display(pd.read_csv(OUT / name).round(4))
display(FileLink(os.path.relpath(shutil.make_archive(str(OUT), "zip", root_dir=OUT))))
