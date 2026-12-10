from pathlib import Path
import subprocess
import sys

import pandas as pd
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
COMMIT = "65051149c3247609e33479383bc5fc6ac0d05f5e"
URL = "https://github.com/TuanHungGiang/time-series-project.git"
REPO = WORK / f"tsp_clmm_fused_{COMMIT[:8]}"
N_SEEDS = 1
MASKS = 5
OUT = WORK / f"clmm_fused_Z24_HellBridge_all_{N_SEEDS}seed_{MASKS}masks"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")

if not (REPO / ".git").is_dir():
    subprocess.run(["git", "init", "--quiet", str(REPO)], check=True)
git = ["git", "-C", str(REPO)]
head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
if head.returncode or head.stdout.strip() != COMMIT:
    subprocess.run([*git, "fetch", "--depth", "1", URL, COMMIT], check=True)
    subprocess.run([*git, "switch", "--detach", COMMIT], check=True)

subprocess.run([
    sys.executable, "-u", str(REPO / "experiments/kaggle_z24_hellbridge_welch_t4x2.py"),
    "--z24", str(Z24), "--hell", str(HELL), "--z24-excitation", "both",
    "--spectrum", "modal", "--band-head", "--trainer-set", "all",
    "--out", str(OUT), "--seeds", str(N_SEEDS), "--masks-per-level", str(MASKS),
    "--epochs", "50", "--patience", "10", "--gpus", "2", "--zip",
], cwd=WORK, check=True)

summary = pd.read_csv(OUT / "summary_mean_sd.csv")
baseline_names = {"pca_spe", "timesnet_native", "tranad", "moderntcn", "scatterad", "cnn_ae_1d"}
baseline = summary[summary.method.isin(baseline_names)]
keys = ["dataset", "loss_percent"]
metrics = ["auc_mean", "recall_low_fpr_mean", "pauc_mean", "fpr_mean"]
if len(baseline) != 48 or not baseline.groupby(keys).method.nunique().eq(len(baseline_names)).all():
    raise ValueError("Expected six baselines for both datasets and all four mask levels.")

variants = {"clmm_local_scan", "clmm_fused", "clmm_band_shift", "signed_peak_shift"}
comparison = summary.loc[summary.method.isin(variants), keys + ["method", *metrics]].copy()
for metric in ("auc_mean", "recall_low_fpr_mean"):
    leader = baseline.sort_values([metric, "method"], ascending=[False, True]).drop_duplicates(keys)
    comparison = comparison.merge(
        leader[keys + ["method", metric]].rename(columns={
            "method": f"best_baseline_for_{metric}",
            metric: f"best_baseline_{metric}",
        }), on=keys, validate="many_to_one",
    )
    comparison[f"delta_to_best_baseline_{metric}"] = comparison[metric] - comparison[f"best_baseline_{metric}"]

report = WORK / f"{OUT.name}_comparison.csv"
comparison.sort_values(keys + ["method"]).to_csv(report, index=False)
display(pd.read_csv(OUT / "display_mean_sd.csv"))
display(comparison.sort_values(keys + ["method"]).round(4))
display(FileLink(report.name))
display(FileLink(f"{OUT.name}.zip"))
