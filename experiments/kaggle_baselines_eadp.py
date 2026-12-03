# Kaggle cell: seven baselines, one common preprocessing, EADP partition
# (protocol docs/en/protocol_baselines_eadp.md). Settings: GPU on, Internet on.
# Re-running the cell in the same session skips finished (bridge, model, seed) runs.
# To split the work over two notebooks, set MODELS differently in each and merge the zips later.
from pathlib import Path
import os, shutil, subprocess, sys

import pandas as pd
import torch
from IPython.display import FileLink, display

MODELS = ["pca_spe", "cnn_ae_1d", "lstm_ae", "tranad", "timesnet", "moderntcn", "scatterad"]
WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
CODE = "553dec4f03d0af3569431506fa1e4bc47515cea9"
SOURCE = "09d81a4466668aa995d76446ae14c1d8e0c216bd"
OUT = WORK / "baselines_eadp_553dec4"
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


repo = checkout("tsp_code_553dec4", CODE)
source = checkout("tsp_source_09d81a4", SOURCE) / "research" / "mdr_shm_kaggle"
if "scatterad" in MODELS:
    try:
        import torch_geometric  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "torch-geometric==2.7.0"], check=True)

env = dict(os.environ, PYTHONPATH=str(repo / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.baselines_eadp", "--smoke-test", str(WORK),
                "--baseline-dir", str(source)], cwd=repo, env=env, check=True)
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.baselines_eadp",
                "--z24-root", str(Z24), "--hell-h5", str(HELL), "--baseline-dir", str(source),
                "--out", str(OUT), "--models", *MODELS],
               cwd=repo, env=env, check=True)

subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.plot_baselines_eadp", str(OUT)],
               cwd=repo, env=env, check=True)

from IPython.display import Image
display(pd.read_csv(OUT / "summary.csv").round(4))
if (OUT / "ranking.csv").is_file():
    display(pd.read_csv(OUT / "ranking.csv").round(4))
for png in sorted((OUT / "figures").glob("*.png")):
    print(png.name)
    display(Image(filename=str(png), width=900))
display(FileLink(os.path.relpath(shutil.make_archive(str(OUT), "zip", root_dir=OUT))))
