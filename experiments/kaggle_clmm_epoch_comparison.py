# Kaggle: enable GPU and Internet, then run this single cell.
from pathlib import Path
import os
import shutil
import subprocess
import sys

import pandas as pd
import torch
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
CODE = "1b3e71d0190438821c1c04079abad3fbf4875a49"
BASELINES = "09d81a4466668aa995d76446ae14c1d8e0c216bd"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")
SEEDS = [20270905]  # For 3 seeds: [20270905, 20270913, 20270929]
MAX_EPOCHS = 50
EXPORT_LOSSES_ONLY = False  # True exports saved losses without fitting any model.
OUT = WORK / f"clmm_epoch05_vs_{MAX_EPOCHS}"
METHODS = ("pca_spe", "lstm_ae", "tranad", "timesnet_native", "moderntcn", "scatterad", "cnn_ae_1d")

def checkout(tag, commit):
    dest = WORK / f"{tag}_{commit[:8]}"
    if not (dest / ".git").is_dir():
        subprocess.run(["git", "init", "-q", str(dest)], check=True)
    git = ["git", "-C", str(dest)]
    if subprocess.run([*git, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode:
        subprocess.run([*git, "fetch", "--depth", "1", URL, commit], check=True)
    subprocess.run([*git, "switch", "-q", "--detach", commit], check=True)
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != commit:
        raise RuntimeError(f"Unexpected commit in {dest}.")
    return dest

repo = checkout("clmm_epoch_code", CODE)
env = dict(os.environ, PYTHONPATH=str(repo / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
if EXPORT_LOSSES_ONLY:
    subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.clmm_epoch_comparison",
                    "--out", str(OUT), "--export-losses-only"], env=env, cwd=WORK, check=True)
else:
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU in Kaggle Settings.")
    for path in (Z24 / "metadata/records_manifest.csv", HELL):
        if not path.is_file():
            raise FileNotFoundError(path)


    baseline_dir = checkout("clmm_epoch_baselines", BASELINES) / "research/mdr_shm_kaggle"
    if "scatterad" in METHODS:
        try:
            from torch_geometric.nn import GATConv
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--retries", "1",
                            "torch-geometric==2.7.0"], check=True)


    command = [
        sys.executable, "-u", "-m", "clmm_timesnet.clmm_epoch_comparison",
        "--z24-root", str(Z24), "--hell-h5", str(HELL), "--baseline-dir", str(baseline_dir),
        "--out", str(OUT), "--max-epochs", str(MAX_EPOCHS), "--seeds", *map(str, SEEDS),
        "--models", *METHODS,
    ]
    subprocess.run(command, env=env, cwd=WORK, check=True)


    s = pd.read_csv(OUT / "summary_mean_sd.csv")
    s["ROC-AUC"] = [
        f"{mean:.4f} ± {sd:.4f}" if pd.notna(sd) else f"{mean:.4f}"
        for mean, sd in zip(s.auc_mean, s.auc_std, strict=True)
    ]
    order = ["clean", "sensor_0.10", "sensor_0.30", "sensor_0.50"]
    for bridge, table in s.groupby("dataset"):
        print(bridge, flush=True)
        display(table.pivot(index=["method", "budget", "seeds"], columns="condition",
                            values="ROC-AUC").reindex(columns=order))
    delta = OUT / "paired_long_minus_5.csv"
    if delta.is_file():
        print("Best healthy-validation checkpoint minus epoch 5", flush=True)
        display(pd.read_csv(delta).round(4))
    archive = shutil.make_archive(str(OUT), "zip", root_dir=OUT)
    display(FileLink(str(Path(archive).relative_to(WORK))))

loss_dir = OUT / "loss_reports"
if loss_dir.is_dir():
    loss_zip = shutil.make_archive(str(OUT) + "_losses", "zip", loss_dir)
    print("Training, healthy-reference and adapter losses")
    display(FileLink(str(Path(loss_zip).relative_to(WORK))))
