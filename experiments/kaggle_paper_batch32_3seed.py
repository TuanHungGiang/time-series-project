# Run this single cell in Kaggle after attaching both datasets and enabling GPU and Internet.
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
RUNNER = "811c0735b6c6ae6f335bfbb537972ff2b03626d1"
BASELINES = "09d81a4466668aa995d76446ae14c1d8e0c216bd"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")
MAX_EPOCHS = 50
ADAPTER_MAX_EPOCHS = 50
PATIENCE = 10
TRAIN_BATCH_SIZE = globals().get("TRAIN_BATCH_SIZE", 32)
OUT = WORK / f"clmm_paper_1024_3seed_e{MAX_EPOCHS}_a{ADAPTER_MAX_EPOCHS}_p{PATIENCE}_b{TRAIN_BATCH_SIZE}"

if not torch.cuda.is_available():
    raise RuntimeError("Bật GPU trong Kaggle Settings.")
for path in (Z24 / "metadata/records_manifest.csv", HELL):
    if not path.is_file():
        raise FileNotFoundError(path)


def checkout(commit):
    dest = WORK / f"tsp_{commit[:12]}"
    if not (dest / ".git").is_dir():
        subprocess.run(["git", "init", "--quiet", str(dest)], check=True)
    git = ["git", "-C", str(dest)]
    if subprocess.run([*git, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode:
        subprocess.run([*git, "fetch", "--depth", "1", URL, commit], check=True)
    subprocess.run([*git, "switch", "--quiet", "--detach", commit], check=True)
    print("Git commit:", subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip())
    return dest


runner = checkout(RUNNER)
baseline_dir = checkout(BASELINES) / "research/mdr_shm_kaggle"
try:
    from torch_geometric.nn import GATConv
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--retries", "1",
                    "torch-geometric==2.7.0"], check=True)

env = dict(os.environ, PYTHONPATH=str(runner / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.paper_matched_benchmark",
                "--z24-root", str(Z24), "--hell-h5", str(HELL), "--baseline-dir", str(baseline_dir),
                "--max-epochs", str(MAX_EPOCHS), "--adapter-max-epochs", str(ADAPTER_MAX_EPOCHS),
                "--patience", str(PATIENCE), "--train-batch-size", str(TRAIN_BATCH_SIZE),
                "--out", str(OUT)], cwd=WORK, env=env, check=True)

summary = pd.read_csv(OUT / "summary_mean_sd.csv")
names = {
    "pca_spe": "PCA-SPE", "tranad": "TranAD",
    "timesnet_native": "TimesNet", "moderntcn": "ModernTCN", "scatterad": "ScatterAD",
    "cnn_ae_1d": "CNN-AE 1D", "clmm_paper": "CLMM-Net bản thảo",
}
conditions = {"clean": "0%", "sensor_0.10": "10%", "sensor_0.30": "30%", "sensor_0.50": "50%"}
summary["method"] = summary.method.map(names)
summary["condition"] = summary.condition.map(conditions)
metrics = {
    "auc": "ROC-AUC", "ap": "AP", "ba": "BA", "recall": "Recall", "fpr": "FPR",
    "precision": "Precision", "f1": "F1", "recall_low_fpr": "Diagnostic recall",
}
for metric, label in metrics.items():
    summary[label] = [
        f"{mean:.4f} ± {sd:.4f}" if pd.notna(sd) else f"{mean:.4f}"
        for mean, sd in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"], strict=True)
    ]
for bridge, table in summary.groupby("dataset", sort=False):
    print(bridge, "ROC-AUC")
    auc = table.pivot(index=["method", "seeds"], columns="condition", values="ROC-AUC")
    display(auc.reindex(columns=list(conditions.values())))
    display(table[["method", "condition", "seeds", *metrics.values()]])

comparison = pd.read_csv(OUT / "best_baseline_comparison.csv")
comparison["best_baseline"] = comparison.best_baseline.map(names)
comparison["condition"] = comparison.condition.map(conditions)
display(comparison[["dataset", "condition", "auc_mean", "auc_std",
                    "best_baseline", "best_baseline_auc", "delta_vs_best_baseline"]].round(4))

loss_path = OUT / "epoch_losses_all.csv"
losses = pd.read_csv(loss_path)
print("Train / healthy-validation loss · TimesNet và CLMM dùng chung backbone")
display(losses.head(12))
adapter_path = OUT / "adapter_losses_all.csv"
print("CLMM adapter · train / healthy-validation loss theo mức mất sensor")
display(pd.read_csv(adapter_path).head(12))
checkpoint_path = OUT / "checkpoints_all.csv"
checkpoints = pd.read_csv(checkpoint_path)
print("Epoch dừng và epoch tốt nhất theo mô hình")
display(checkpoints.groupby(["dataset", "model", "stage"])[["epochs_run", "best_epoch"]]
                   .agg(["min", "median", "max"]))
for path in (loss_path, adapter_path, checkpoint_path, OUT / "per_seed_metrics.csv",
             OUT / "summary_mean_sd.csv", OUT / "best_baseline_comparison.csv"):
    display(FileLink(str(path.relative_to(WORK))))
archive = Path(shutil.make_archive(str(OUT), "zip", root_dir=OUT))
display(FileLink(str(archive.relative_to(WORK))))
