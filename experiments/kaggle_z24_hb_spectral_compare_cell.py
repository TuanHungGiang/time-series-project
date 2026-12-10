"""Kaggle cell for the paired log-Welch, centered and modal-weighted trials."""

from pathlib import Path
import json
import subprocess
import sys

import pandas as pd
from IPython.display import FileLink, display
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
COMMIT = "d5e6eb03493859ef11c2ebf1fa6832138aba22ef"
REPO = WORK / f"tsp_spectral_{COMMIT[:8]}"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")
ARMS = ("log_welch", "centered", "modal")
N_SEEDS = 1
MASKS_PER_LEVEL = 5
EPOCHS = 50
PATIENCE = 10
ADD_TWO_TAIL_DIAGNOSTIC = True


def two_tail_diagnostics(out, spectrum):
    """Evaluate ranking around the healthy median using already saved scores."""
    rows = []
    groups = ["seed", "method", "condition", "replicate", "loss_percent"]

    def read_groups(scores, dataset):
        for key, frame in scores.groupby(groups, sort=False):
            cal = frame.loc[frame.split.eq("val")]
            test = frame.loc[frame.split.eq("test")]
            if cal.empty or not cal.label.eq(0).all() or set(test.label) != {0, 1}:
                raise ValueError(f"Incomplete healthy reference or test scores: {dataset}, {key}")
            distance = (test.score - cal.score.median()).abs()
            fpr, tpr, _ = roc_curve(test.label, distance, drop_intermediate=False)
            rows.append(dict(dataset=dataset, spectrum=spectrum, **dict(zip(groups, key)),
                             auc=roc_auc_score(test.label, distance),
                             ap=average_precision_score(test.label, distance),
                             pauc=roc_auc_score(test.label, distance, max_fpr=.05),
                             recall_low_fpr=tpr[fpr <= .05 + 1e-12].max()))

    read_groups(pd.read_csv(out / "z24_record_scores_by_mask.csv.gz"), "Z24")
    id_vars = ["split", "label", "condition", "replicate", "loss_percent"]
    for file in sorted((out / "jobs" / "HellBridge").glob("*/*/*/scores.csv.gz")):
        method = file.parent.name
        methods = ["timesnet_native", "clmm_local_scan"] if method == "timesnet_native" else [method]
        scores = pd.read_csv(file, usecols=id_vars + methods)
        scores = scores.melt(id_vars=id_vars, value_vars=methods, var_name="method", value_name="score")
        read_groups(scores.assign(seed=int(file.parent.parent.name)), "HellBridge")
    return pd.DataFrame(rows)

if not (REPO / ".git").is_dir():
    subprocess.run(["git", "init", "--quiet", str(REPO)], check=True)
git = ["git", "-C", str(REPO)]
head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
if head.returncode or head.stdout.strip() != COMMIT:
    subprocess.run([*git, "fetch", "--depth", "1", URL, COMMIT], check=True)
    subprocess.run([*git, "switch", "--detach", COMMIT], check=True)

runner = REPO / "experiments/kaggle_z24_hellbridge_welch_t4x2.py"
old = WORK / "welch_Z24_HellBridge_both_1seed_5masks"
keys = ["dataset", "method", "loss_percent"]
metrics = ["auc", "ap", "ba", "precision", "recall", "f1", "recall_low_fpr", "fpr", "pauc"]
tables = []
diagnostics = []
for arm in ARMS:
    out = WORK / f"z24_hb_{arm}_{N_SEEDS}seed_{MASKS_PER_LEVEL}mask_{EPOCHS}ep"
    if arm == "log_welch" and (old / "summary_mean_sd.csv").is_file():
        previous = json.loads((old / "protocol.json").read_text(encoding="utf-8"))
        settings = {
            "seeds": [20270905], "masks_per_level": MASKS_PER_LEVEL,
            "epochs": EPOCHS, "patience": PATIENCE, "z24_excitation": "both",
            "z24_windows": 8, "z24": str(Z24), "hell": str(HELL),
        }
        if N_SEEDS == 1 and all(previous.get(k) == v for k, v in settings.items()):
            out = old
            print(f"Reusing {old}", flush=True)
    if out != old:
        subprocess.run([
            sys.executable, "-u", str(runner),
            "--z24", str(Z24), "--hell", str(HELL),
            "--z24-excitation", "both", "--spectrum", arm,
            "--out", str(out), "--seeds", str(N_SEEDS),
            "--masks-per-level", str(MASKS_PER_LEVEL),
            "--epochs", str(EPOCHS), "--patience", str(PATIENCE), "--gpus", "2", "--zip",
        ], cwd=WORK, check=True)
    tables.append(pd.read_csv(out / "summary_mean_sd.csv").assign(spectrum=arm))
    if ADD_TWO_TAIL_DIAGNOSTIC:
        diagnostics.append(two_tail_diagnostics(out, arm))

summary = pd.concat(tables, ignore_index=True)
reference = summary.loc[summary.spectrum.eq("log_welch"), keys + [m + "_mean" for m in metrics]]
comparison = summary.merge(reference, on=keys, how="left", suffixes=("", "_reference"), validate="many_to_one")
for metric in metrics:
    column = metric + "_mean"
    comparison["delta_" + metric] = comparison[column] - comparison[column + "_reference"]
report = WORK / f"z24_hb_spectral_comparison_{N_SEEDS}seed_{MASKS_PER_LEVEL}mask_{EPOCHS}ep.csv"
comparison.to_csv(report, index=False)
display(comparison.loc[comparison.method.eq("clmm_local_scan"), [
    *keys, "spectrum", "auc_mean", "delta_auc", "recall_low_fpr_mean", "fpr_mean",
]].sort_values(["dataset", "loss_percent", "spectrum"]).round(4))
display(FileLink(report.name))
if diagnostics:
    raw = pd.concat(diagnostics, ignore_index=True)
    fields = ["dataset", "spectrum", "method", "loss_percent"]
    ranking = raw.groupby(fields + ["seed"], as_index=False)[["auc", "ap", "pauc", "recall_low_fpr"]].mean()
    diagnostic_report = report.with_name(report.stem + "_two_tail_by_seed.csv")
    ranking.to_csv(diagnostic_report, index=False)
    display(FileLink(diagnostic_report.name))
