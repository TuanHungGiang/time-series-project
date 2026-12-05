# Run this entire cell in a new Kaggle notebook with GPU and Internet enabled.
from pathlib import Path
import os
import shutil
import subprocess
import sys

import pandas as pd
import torch
from IPython.display import FileLink, Image, display

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
QUGS_A = None  # Auto-discover zzzAU.TXT. Or set Path("/kaggle/input/.../Dataset A").
HELL_H5 = None  # Auto-discover data_100Hz.h5. Or set the complete Kaggle path.
QUGS_B = None  # Set Path("/kaggle/input/.../Dataset B") only for A development -> B test.
DATA_ONLY = False  # True renders the data analysis without training.
RUN_CLMM = True
RUN_LOCAL_SCAN = True  # The head uses the same fitted CLMM/TimesNet, with no extra training.
TRAIN_BATCH = 32
MAX_EPOCHS = 50
PATIENCE = 10
SEEDS = [20270905, 20270913, 20270929]
BASELINES = ["pca_spe", "timesnet_native", "tranad", "moderntcn", "scatterad", "cnn_ae_1d", "relative_energy"]

URL = "https://github.com/TuanHungGiang/time-series-project.git"
RUNNER = "e4f2422e2ac03918a8248d703e9074d091701e20"
SOURCE = "09d81a4466668aa995d76446ae14c1d8e0c216bd"


def find_exact(patterns, specified):
    if specified is not None:
        return Path(specified)
    found = sorted({p for pattern in patterns for p in INPUT.rglob(pattern) if p.is_file()})
    if len(found) != 1:
        raise ValueError(f"Expected one match for {patterns}; found {found}. Set the corresponding path above.")
    return found[0]


def checkout(commit):
    if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit):
        raise ValueError(f"Invalid Git commit {commit!r}")
    folder = WORK / f"tsp_qugs_hb_{commit[:12]}"
    if not (folder / ".git").is_dir():
        subprocess.run(["git", "init", "--quiet", str(folder)], check=True)
    git = ["git", "-C", str(folder)]
    probe = subprocess.run([*git, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
    if probe.returncode:
        subprocess.run([*git, "fetch", "--no-tags", "--depth", "1", URL, commit], check=True)
    subprocess.run([*git, "switch", "--quiet", "--detach", commit], check=True)
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise RuntimeError(f"Unexpected checkout {head}")
    print(f"Git: {head}", flush=True)
    return folder


def show_figures(directory, prefixes):
    for name in ("QUGS", "HellBridge"):
        for prefix in prefixes:
            for picture in sorted((directory / "figures" / name).glob(f"{prefix}_*.png")):
                display(Image(filename=str(picture), width=1050))


if not INPUT.is_dir():
    raise RuntimeError("This cell uses the Kaggle paths /kaggle/input and /kaggle/working.")
WORK.mkdir(parents=True, exist_ok=True)
QUGS_A = Path(QUGS_A) if QUGS_A else find_exact(("zzzAU.TXT", "zzzAU.txt", "zzzau.txt"), None).parent
HELL_H5 = find_exact(("data_100Hz.h5", "data_100hz.h5"), HELL_H5)
if not QUGS_A.is_dir() or not HELL_H5.is_file():
    raise FileNotFoundError(f"QUGS_A={QUGS_A}; HELL_H5={HELL_H5}")
if QUGS_B is not None and not Path(QUGS_B).is_dir():
    raise FileNotFoundError(QUGS_B)
if not DATA_ONLY and not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU in Kaggle Settings before training.")
if RUN_LOCAL_SCAN and not RUN_CLMM:
    raise ValueError("RUN_LOCAL_SCAN requires RUN_CLMM. Set both to False for baselines only.")

MODE = "A_to_B" if QUGS_B else "A_time_blocks"
OUT = WORK / f"qugs_hb_{MODE}_{len(SEEDS)}seed_e{MAX_EPOCHS}_p{PATIENCE}_b{TRAIN_BATCH}_clmm{int(RUN_CLMM)}scan{int(RUN_LOCAL_SCAN)}"
OUT.mkdir(parents=True, exist_ok=True)
print(f"QUGS A: {QUGS_A}\nQUGS B: {QUGS_B}\nHellBridge: {HELL_H5}\nOutput: {OUT}", flush=True)
runner = checkout(RUNNER)
source = None
if not DATA_ONLY:
    source = checkout(SOURCE) / "research/mdr_shm_kaggle"
    if not (source / "run_hellbridge_source_baselines.py").is_file():
        raise FileNotFoundError(source)
    probe = subprocess.run([sys.executable, "-c", "from torch_geometric.nn import GATConv"], capture_output=True)
    if probe.returncode and "scatterad" in BASELINES:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--retries", "1", "--timeout", "20",
                        "torch-geometric==2.7.0"], check=True)
        subprocess.run([sys.executable, "-c", "from torch_geometric.nn import GATConv"], check=True)

command = [sys.executable, "-u", "-m", "clmm_timesnet.qugs_hellbridge_benchmark",
           "--qugs-a", str(QUGS_A), "--hell-h5", str(HELL_H5), "--out", str(OUT),
           "--epochs", str(MAX_EPOCHS), "--patience", str(PATIENCE), "--batch-size", str(TRAIN_BATCH),
           "--seeds", *map(str, SEEDS), "--models", *BASELINES]
if source:
    command += ["--baseline-dir", str(source)]
if QUGS_B:
    command += ["--qugs-b", str(QUGS_B)]
if not RUN_CLMM:
    command += ["--no-clmm"]
if RUN_LOCAL_SCAN:
    command += ["--local-scan"]
if DATA_ONLY:
    command += ["--data-only"]

env = dict(os.environ, PYTHONPATH=str(runner / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
with (OUT / "run.log").open("a", encoding="utf-8", buffering=1) as log:
    with subprocess.Popen(command, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace", bufsize=1) as process:
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
            if line.strip() == "DATA_FIGURES_READY":
                show_figures(OUT, ("01", "02", "03"))
        code = process.wait()
    if code:
        raise RuntimeError(f"Benchmark exited with status {code}. Full trace: {OUT / 'run.log'}")

if not DATA_ONLY:
    names = {"pca_spe": "PCA-SPE", "timesnet_native": "TimesNet", "tranad": "TranAD",
             "moderntcn": "ModernTCN", "scatterad": "ScatterAD", "cnn_ae_1d": "CNN-AE 1D",
             "clmm_paper": "CLMM-Net", "clmm_local_scan": "CLMM-Net + local scan", "relative_energy": "Relative energy"}
    levels = {"clean": "0%", "sensor_0.10": "10%", "sensor_0.30": "30%", "sensor_0.50": "50%"}
    summary = pd.read_csv(OUT / "display_mean_sd.csv").replace({"condition": levels, "method": names})
    for dataset, part in summary.groupby("dataset", sort=False):
        print(f"{dataset} | ROC-AUC (mean ± SD across seeds, mask means within seed)")
        display(part.pivot(index=["method", "seeds"], columns="condition", values="auc").reindex(columns=levels.values()))
        display(part.drop(columns="dataset"))
    print("Epoch chạy và epoch tốt nhất theo validation healthy")
    checkpoints = OUT / "checkpoints_all.csv"
    if checkpoints.exists():
        display(pd.read_csv(checkpoints)[["dataset", "model", "stage", "seed", "epochs_run", "best_epoch"]])
    show_figures(OUT, ("04", "05", "06", "07"))

archive = Path(shutil.make_archive(str(OUT), "zip", root_dir=OUT))
display(FileLink(str(archive.relative_to(WORK))))
