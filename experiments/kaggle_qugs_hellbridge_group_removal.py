"""Kaggle launcher for whole-group sensor removal (protocol q1360-group-removal-v1)."""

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
HELL_DIR = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset")
HELL_H5 = HELL_DIR / "data_100Hz.h5"
if not HELL_H5.is_file():
    found = sorted(HELL_DIR.rglob("*.h5"))
    print("h5 files in dataset:", [str(f) for f in found])
    if len(found) == 1:
        HELL_H5 = found[0]
N_SEEDS = globals().get("N_SEEDS", 10)
DATASETS = tuple(globals().get("DATASETS", ("QUGS", "HellBridge")))
SEEDS = (20270905, 20270913, 20270929, 20271011, 20271027,
         20271109, 20271123, 20271207, 20271219, 20280103)
REPO = Path(globals().get("__file__", "/kaggle/working/repo/experiments/x.py")).resolve().parents[1]
URL = "https://github.com/TuanHungGiang/time-series-project.git"
SOURCE = "09d81a4466668aa995d76446ae14c1d8e0c216bd"

if not 1 <= N_SEEDS <= len(SEEDS):
    raise ValueError("N_SEEDS must be between 1 and 10")
if not DATASETS or len(DATASETS) != len(set(DATASETS)) or set(DATASETS) - {"QUGS", "HellBridge"}:
    raise ValueError("DATASETS must contain QUGS, HellBridge, or both")
if "QUGS" in DATASETS and not QUGS_A.is_dir():
    raise FileNotFoundError(QUGS_A)
if "HellBridge" in DATASETS and not HELL_H5.is_file():
    raise FileNotFoundError(HELL_H5)
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU in Kaggle Settings")

source_checkout = WORK / f"tsp_qugs_hb_{SOURCE[:12]}"
if not (source_checkout / ".git").is_dir():
    subprocess.run(["git", "init", "--quiet", str(source_checkout)], check=True)
source_git = ["git", "-C", str(source_checkout)]
if subprocess.run([*source_git, "cat-file", "-e", f"{SOURCE}^{{commit}}"], capture_output=True).returncode:
    subprocess.run([*source_git, "fetch", "--no-tags", "--depth", "1", URL, SOURCE], check=True)
subprocess.run([*source_git, "switch", "--quiet", "--detach", SOURCE], check=True)
baseline_dir = source_checkout / "research/mdr_shm_kaggle"
if not (baseline_dir / "run_hellbridge_source_baselines.py").is_file():
    raise FileNotFoundError(baseline_dir)

pyg_import = [sys.executable, "-c", "from torch_geometric.nn import GATConv"]
if subprocess.run(pyg_import, capture_output=True).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--retries", "1", "--timeout", "20",
                    "torch-geometric==2.7.0"], check=True)
    subprocess.run(pyg_import, check=True)

tag = "_".join(sorted(DATASETS))
OUT = WORK / f"qugs_hb_group_removal_{tag}_{N_SEEDS}seed_e50_p10_b48"
OUT.mkdir(parents=True, exist_ok=True)
commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
environment = dict(git_commit=commit, baseline_source_commit=SOURCE, python=sys.version,
                   torch=str(torch.__version__), torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
(OUT / "run_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
print(f"Git {commit} | {environment['gpu']} | {DATASETS} | {list(SEEDS[:N_SEEDS])}\nOutput: {OUT}", flush=True)

env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
command = [sys.executable, "-u", "-m", "clmm_timesnet.qugs_hellbridge_group_removal",
           "--qugs-a", str(QUGS_A), "--hell-h5", str(HELL_H5), "--out", str(OUT),
           "--baseline-dir", str(baseline_dir), "--seeds", *map(str, SEEDS[:N_SEEDS]), "--datasets", *DATASETS]
with (OUT / "run.log").open("a", encoding="utf-8", buffering=1) as log:
    with subprocess.Popen(command, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
        status = process.wait()
    if status:
        raise RuntimeError(f"Runner exited with status {status}. See {OUT / 'run.log'}")

e1 = pd.read_csv(OUT / "E1_excess_drop.csv")
e2 = pd.read_csv(OUT / "E2_top_group.csv")
e3 = pd.read_csv(OUT / "E3_retention_clmm_vs_timesnet.csv")
checks = pd.read_csv(OUT / "E5_prestated_checks.csv")
primary = e1.loc[e1.policy.eq("two_tail") & e1.mask_family.eq("group")]
for dataset in DATASETS:
    print(f"{dataset} | excess AUC drop of whole-group removal (two-tail)")
    display(primary.loc[primary.dataset.eq(dataset)].pivot_table(
        index="method", columns=["grouping", "group"], values="excess_mean").round(4))
    display(e2.loc[e2.dataset.eq(dataset) & e2.policy.eq("two_tail")])
    display(e3.loc[e3.dataset.eq(dataset) & e3.policy.eq("two_tail")])
    for picture in sorted((OUT / "figures").glob(f"{dataset}_*.png")):
        display(Image(filename=str(picture), width=1050))
display(checks)

archive = Path(shutil.make_archive(str(OUT), "zip", root_dir=OUT))
print(f"ZIP: {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)")
display(FileLink(str(archive.relative_to(WORK))))
