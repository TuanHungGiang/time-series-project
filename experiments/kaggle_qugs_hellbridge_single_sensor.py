"""Kaggle entry point for the QUGS A and HellBridge single-sensor sweep."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import torch
from IPython.display import FileLink, Image, display


WORK = Path("/kaggle/working")
QUGS_A = Path("/kaggle/input/datasets/giangtuanhung/quatar-a/Dataset A")
HELL_H5 = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")
N_SEEDS = globals().get("N_SEEDS", 10)
SEEDS = (20270905, 20270913, 20270929, 20271011, 20271027,
         20271109, 20271123, 20271207, 20271219, 20280103)
REPO = Path(__file__).resolve().parents[1]

if not 1 <= N_SEEDS <= len(SEEDS):
    raise ValueError("N_SEEDS must be between 1 and 10")
if not QUGS_A.is_dir() or not HELL_H5.is_file():
    raise FileNotFoundError(f"Attach both datasets or set the paths in the launcher: {QUGS_A} | {HELL_H5}")
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU in Kaggle Settings")

OUT = WORK / f"qugs_hb_single_sensor_{N_SEEDS}seed_e50_p10_b48"
OUT.mkdir(parents=True, exist_ok=True)
commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
environment = dict(git_commit=commit, python=sys.version, torch=str(torch.__version__),
                   torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
(OUT / "run_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
print(f"Git {commit} | {environment['gpu']} | seeds={list(SEEDS[:N_SEEDS])}\nOutput: {OUT}", flush=True)

env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
command = [sys.executable, "-u", "-m", "clmm_timesnet.qugs_hellbridge_single_sensor",
           "--qugs-a", str(QUGS_A), "--hell-h5", str(HELL_H5), "--out", str(OUT),
           "--seeds", *map(str, SEEDS[:N_SEEDS])]
with (OUT / "run.log").open("a", encoding="utf-8", buffering=1) as log:
    with subprocess.Popen(command, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
        status = process.wait()
    if status:
        raise RuntimeError(f"Runner exited with status {status}. See {OUT / 'run.log'}")

def formatted(frame, column):
    return [f"{mean:.4f} ± {sd:.4f}" if pd.notna(sd) else f"{mean:.4f}"
            for mean, sd in zip(frame[f"{column}_mean"], frame[f"{column}_std"], strict=True)]


summary = pd.read_csv(OUT / "sensor_summary_mean_sd.csv")
if not summary.seeds.eq(N_SEEDS).all():
    raise RuntimeError("Unexpected seed coverage in the summary")
pair = pd.read_csv(OUT / "paired_vs_timesnet_mean_sd.csv")
for table, metrics in ((summary, ("auc", "auc_drop", "recall_low_fpr", "fpr")),
                       (pair, ("auc_loss_avoided",))):
    for metric in metrics:
        table[metric] = formatted(table, metric)

for dataset in ("QUGS", "HellBridge"):
    mask_scope = summary.dataset.eq(dataset) & summary.policy.eq("same_mask")
    baseline = summary.loc[mask_scope & summary.condition.eq("drop_one") & summary.method.eq("timesnet_native")]
    worst = baseline.nlargest(5, "auc_drop_mean").removed_sensor.tolist()
    show = summary.loc[mask_scope & (summary.condition.eq("clean") | summary.removed_sensor.isin(worst))]
    print(f"{dataset} | clean and five largest TimesNet drops (all sensors in CSV)")
    display(show[["condition", "removed_sensor", "method", "auc", "auc_drop", "recall_low_fpr", "fpr", "seeds"]])
    rows = pair.loc[pair.dataset.eq(dataset) & pair.policy.eq("same_mask") & pair.removed_sensor.isin(worst)]
    display(rows[["removed_sensor", "method", "auc_loss_avoided", "seeds"]])
    for path in sorted((OUT / "figures" / dataset).glob("0*.png")):
        display(Image(filename=str(path), width=1050))

archive = Path(shutil.make_archive(str(OUT), "zip", root_dir=OUT))
print(f"ZIP: {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)")
display(FileLink(str(archive.relative_to(WORK))))
