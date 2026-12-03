# Kaggle cell: spectral-shape scoring head for TimesNet on the EADP partition, one seed
# (protocol docs/en/protocol_timesnet_spectral_head.md). Settings: GPU on, Internet on.
# Re-running the cell in the same session skips finished bridges.
from pathlib import Path
import os, shutil, subprocess, sys

import pandas as pd
import torch
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
CODE = "8e47c37baa292f196d00389988083a4c35bf8483"
SOURCE = "09d81a4466668aa995d76446ae14c1d8e0c216bd"
OUT = WORK / "timesnet_spectral_head_8e47c37"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")

for path in (Z24 / "metadata" / "records_manifest.csv", HELL):
    if not path.is_file():
        raise FileNotFoundError(path)
if not torch.cuda.is_available():
    raise RuntimeError("Settings -> Accelerator -> GPU")


def checkout(name, commit):
    path = WORK / name
    if not (path / ".git").is_dir():
        subprocess.run(["git", "init", "-q", str(path)], check=True)
    git = ["git", "-C", str(path)]
    if subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() != commit:
        subprocess.run([*git, "fetch", "--depth", "1", URL, commit], check=True)
        subprocess.run([*git, "switch", "--detach", commit], check=True)
    return path


repo = checkout("tsp_code_8e47c37", CODE)
source = checkout("tsp_source_09d81a4", SOURCE) / "research" / "mdr_shm_kaggle"
env = dict(os.environ, PYTHONPATH=str(repo / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.timesnet_spectral_head", "--smoke-test", str(WORK),
                "--baseline-dir", str(source)], cwd=repo, env=env, check=True)
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.timesnet_spectral_head",
                "--z24-root", str(Z24), "--hell-h5", str(HELL), "--baseline-dir", str(source), "--out", str(OUT)],
               cwd=repo, env=env, check=True)

display(pd.read_csv(OUT / "runs.csv").round(4))
if (OUT / "rule.csv").is_file():
    display(pd.read_csv(OUT / "rule.csv").round(4))
display(pd.read_csv(OUT / "auroc_by_state.csv"))
display(FileLink(os.path.relpath(shutil.make_archive(str(OUT), "zip", root_dir=OUT))))
