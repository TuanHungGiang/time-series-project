from pathlib import Path
import os
import shutil
import subprocess
import sys

import pandas as pd
import torch
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
COMMIT = "353e98e31a746417c674c1ea77a06f0b3dcf3bb3"
URL = "https://github.com/TuanHungGiang/time-series-project.git"
REPO = WORK / f"tsp_{COMMIT[:12]}"
OUT = WORK / "clmm_shrinkage_1024_3seed"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")

if not torch.cuda.is_available():
    raise RuntimeError("Bật GPU trong Kaggle Settings.")
for path in (Z24 / "metadata/records_manifest.csv", HELL):
    if not path.is_file():
        raise FileNotFoundError(path)

if not (REPO / ".git").is_dir():
    subprocess.run(["git", "init", "--quiet", str(REPO)], check=True)
git = ["git", "-C", str(REPO)]
if subprocess.run([*git, "cat-file", "-e", f"{COMMIT}^{{commit}}"], capture_output=True).returncode:
    subprocess.run([*git, "fetch", "--depth", "1", URL, COMMIT], check=True)
subprocess.run([*git, "switch", "--quiet", "--detach", COMMIT], check=True)

env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.band_prediction_shrinkage",
                "--z24-root", str(Z24), "--hell-h5", str(HELL), "--out", str(OUT)],
               env=env, cwd=WORK, check=True)

summary = pd.read_csv(OUT / "summary_mean_sd.csv")
summary["ROC-AUC"] = [
    f"{mean:.4f} ± {sd:.4f}" for mean, sd in zip(summary.auc_mean, summary.auc_std, strict=True)
]
display(summary.pivot(index=["dataset", "method"], columns="condition", values="ROC-AUC")
               .reindex(columns=["clean", "sensor_0.10", "sensor_0.30", "sensor_0.50"]))
comparison = pd.read_csv(OUT / "target_comparison.csv")
display(comparison[["dataset", "condition", "best_baseline", "baseline_auc",
                    "auc_mean__clmm_shrinkage", "delta_vs_baseline", "delta_vs_old_clmm",
                    "delta_diagnostic_recall_vs_old_clmm", "above_all_auc_refs"]].round(4))
for name in ("paired_auc_by_seed.csv", "epoch_losses_all.csv", "summary_mean_sd.csv"):
    display(FileLink(str((OUT / name).relative_to(WORK))))
archive = Path(shutil.make_archive(str(OUT), "zip", root_dir=OUT))
display(FileLink(str(archive.relative_to(WORK))))
