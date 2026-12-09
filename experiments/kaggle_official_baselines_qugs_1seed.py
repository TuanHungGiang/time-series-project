"""Kaggle launcher: official-recipe baselines, AR(5)-MSD and CLMM-Net, one seed, QUGS A only (protocol q1370).

Paste this whole file into one Kaggle notebook cell (GPU on, Internet on), or run
``exec(open("experiments/kaggle_official_baselines_1seed.py").read())`` from a clone.
It clones the ``codex/official-baselines`` branch itself.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd
import torch
from IPython.display import FileLink, display

# ---- settings -------------------------------------------------------------
TRAIN_BATCH = 60            # shared training batch size (the official scripts use 128)
SEED = 20270905             # first seed of the 10-seed list
DATASETS = ("QUGS",)
MODELS = ("timesnet", "moderntcn", "tranad", "scatterad", "cnn_ae_1d",
          "pca_spe", "ar5_msd", "clmm")
MAX_EPOCHS, PATIENCE = 50, 10   # every deep model: at most 50 epochs, early stop, best epoch restored
CLMM_EPOCHS, CLMM_PATIENCE = MAX_EPOCHS, PATIENCE
LOCAL_SCAN = True
BRANCH = "codex/official-baselines"
URL = "https://github.com/TuanHungGiang/time-series-project.git"

WORK = Path("/kaggle/working")
QUGS_A = Path("/kaggle/input/datasets/giangtuanhung/quatar-a/Dataset A")
HELL_DIR = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset")
HELL_H5 = HELL_DIR / "data_100Hz.h5"
if not HELL_H5.is_file():
    found = sorted(HELL_DIR.rglob("*.h5"))
    print("h5 files in dataset:", [str(f) for f in found])
    if len(found) == 1:
        HELL_H5 = found[0]
if "QUGS" in DATASETS and not QUGS_A.is_dir():
    raise FileNotFoundError(QUGS_A)
if "HellBridge" in DATASETS and not HELL_H5.is_file():
    raise FileNotFoundError(HELL_H5)
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU in Kaggle Settings")

# ---- code ----------------------------------------------------------------
REPO = WORK / "tsp_official_baselines"
if not (REPO / ".git").is_dir():
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", BRANCH, URL, str(REPO)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO), "pull", "--quiet", "--ff-only"], check=True)
commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()

pyg_import = [sys.executable, "-c", "from torch_geometric.nn import GATConv"]
if subprocess.run(pyg_import, capture_output=True).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--retries", "1", "--timeout", "20",
                    "torch-geometric==2.7.0"], check=True)
    subprocess.run(pyg_import, check=True)

OUT = WORK / f"official_baselines_seed{SEED}_b{TRAIN_BATCH}_e{MAX_EPOCHS}_p{PATIENCE}"
OUT.mkdir(parents=True, exist_ok=True)
environment = dict(git_commit=commit, branch=BRANCH, python=sys.version, torch=str(torch.__version__),
                   torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
(OUT / "run_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
print(f"Git {commit[:12]} | {environment['gpu']} | {DATASETS} | seed {SEED} | batch {TRAIN_BATCH}\nOutput: {OUT}",
      flush=True)

command = [sys.executable, "-u", "-m", "clmm_timesnet.official_benchmark",
           "--out", str(OUT), "--seeds", str(SEED), "--batch-size", str(TRAIN_BATCH),
           "--max-epochs", str(MAX_EPOCHS), "--patience", str(PATIENCE),
           "--datasets", *DATASETS, "--models", *MODELS,
           "--clmm-epochs", str(CLMM_EPOCHS), "--clmm-patience", str(CLMM_PATIENCE)]
if "QUGS" in DATASETS:
    command += ["--qugs-a", str(QUGS_A)]
if "HellBridge" in DATASETS:
    command += ["--hell-h5", str(HELL_H5)]
if LOCAL_SCAN:
    command += ["--local-scan"]
env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
# Two T4 GPUs: one runner process per GPU, each with its own model subset, sharing OUT.
# Results are identical to a single process (same seeds, same code); only the wall time changes.
# A final pass over all models only reuses the finished folders and writes the merged tables.
GPU_GROUPS = [m for m in (
    [x for x in ("timesnet", "tranad", "scatterad", "pca_spe") if x in MODELS],
    [x for x in ("clmm", "moderntcn", "cnn_ae_1d", "ar5_msd") if x in MODELS],
) if m]
n_gpu = min(torch.cuda.device_count(), len(GPU_GROUPS))
if n_gpu < 2:
    GPU_GROUPS = [list(MODELS)]


def runner(models, gpu, log_path):
    cmd = list(command)
    cmd[cmd.index("--models") + 1: cmd.index("--models") + 1 + len(MODELS)] = models
    return subprocess.Popen(cmd, cwd=WORK, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)),
                            stdout=log_path.open("a", encoding="utf-8", buffering=1), stderr=subprocess.STDOUT)


if len(GPU_GROUPS) > 1:
    print(f"Running {len(GPU_GROUPS)} processes on {n_gpu} GPUs: {GPU_GROUPS}", flush=True)
    procs = [runner(GPU_GROUPS[0], 0, OUT / "run_gpu0.log")]
    # Start the next process only after the first has prepared the shared dataset files (they write into OUT).
    for _ in range(180):
        if "RUN " in (OUT / "run_gpu0.log").read_text(encoding="utf-8", errors="replace") or procs[0].poll() is not None:
            break
        time.sleep(5)
    procs += [runner(models, i, OUT / f"run_gpu{i}.log") for i, models in enumerate(GPU_GROUPS) if i]
    while any(p.poll() is None for p in procs):
        time.sleep(30)
        for i in range(len(procs)):
            tail = (OUT / f"run_gpu{i}.log").read_text(encoding="utf-8", errors="replace").splitlines()[-1:]
            print(f"[gpu{i}] {tail[0] if tail else ''}", flush=True)
    if any(p.returncode for p in procs):
        raise RuntimeError(f"A runner failed: {[p.returncode for p in procs]}. See {OUT}/run_gpu*.log")
    print("Merging results (reuses the finished folders)", flush=True)

with (OUT / "run.log").open("a", encoding="utf-8", buffering=1) as log:
    with subprocess.Popen(command, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
        status = process.wait()
if status:
    raise RuntimeError(f"Runner exited with status {status}. See {OUT / 'run.log'}")

# ---- results --------------------------------------------------------------
display(pd.read_csv(OUT / "auc_table.csv"))
summary = pd.read_csv(OUT / "summary.csv")
display(summary.loc[summary.policy.eq("same_mask"),
                    ["dataset", "display", "condition", "auc_mean", "pauc_mean", "ba_mean", "recall_mean", "fpr_mean"]].round(4))
losses = sorted(OUT.glob("seed_*/*/*/epoch_losses.csv"))
if losses:
    display(pd.concat([pd.read_csv(p) for p in losses], ignore_index=True).round(6))
if (OUT / "cost.csv").is_file():
    display(pd.read_csv(OUT / "cost.csv").round(1))
archive = Path(shutil.make_archive(str(OUT), "zip", root_dir=OUT))
print(f"ZIP: {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)")
display(FileLink(str(archive.relative_to(WORK))))
