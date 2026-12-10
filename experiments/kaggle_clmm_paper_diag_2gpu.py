# Kaggle cell: CLMM-Net one-sensor-loss diagnostic that stores the clmm_paper column, seeds 20271027 and 20280103, one seed per GPU.
# Purpose: check whether the CLMM-Net AUC rise under one-sensor loss (q1350) comes from the whitened-residual path or from Local Scan.
# Settings as in q1350 (batch 48, 50 epochs, patience 10); script: scripts/diagnose_clmm_paper_column.py. Nothing is tuned.
# Settings: Accelerator GPU T4 x2, Internet on. HellBridge dataset attached as in the other launchers.
import json, os, shutil, subprocess, sys, time
from pathlib import Path

import pandas as pd
import torch
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
HELL_DIR = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset")
HELL_H5 = HELL_DIR / "data_100Hz.h5"
if not HELL_H5.is_file():
    found = sorted(HELL_DIR.rglob("*.h5"))
    if len(found) == 1:
        HELL_H5 = found[0]
if not HELL_H5.is_file():
    raise FileNotFoundError(HELL_H5)
SEEDS = (20271027, 20280103)
BRANCH = "codex/official-baselines"
URL = "https://github.com/TuanHungGiang/time-series-project.git"
SOURCE = "09d81a4466668aa995d76446ae14c1d8e0c216bd"
if torch.cuda.device_count() < 2:
    print("WARNING: fewer than two GPUs; both processes will share GPU 0", flush=True)

REPO = WORK / "tsp_clmm_paper_diag"
if not (REPO / ".git").is_dir():
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", BRANCH, URL, str(REPO)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO), "pull", "--quiet", "--ff-only"], check=True)
commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
script = REPO / "scripts" / "diagnose_clmm_paper_column.py"
if not script.is_file():
    raise FileNotFoundError(f"{script} is missing: push the branch that contains it")

src = WORK / f"tsp_qugs_hb_{SOURCE[:12]}"
if not (src / ".git").is_dir():
    subprocess.run(["git", "init", "--quiet", str(src)], check=True)
subprocess.run(["git", "-C", str(src), "fetch", "--no-tags", "--depth", "1", URL, SOURCE], check=True)
subprocess.run(["git", "-C", str(src), "switch", "--quiet", "--detach", SOURCE], check=True)
baseline_dir = src / "research/mdr_shm_kaggle"
try:
    from torch_geometric.nn import GATConv  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "torch-geometric==2.7.0"], check=True)

OUT = WORK / "clmm_paper_diag_HellBridge_seeds_20271027_20280103"
env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
jobs = []
for k, seed in enumerate(SEEDS):
    out = OUT / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    gpu = str(min(k, max(torch.cuda.device_count() - 1, 0)))
    log = open(out / "run.log", "a", encoding="utf-8", buffering=1)
    cmd = [sys.executable, "-u", str(script), "--hell-h5", str(HELL_H5), "--baseline-dir", str(baseline_dir),
           "--out", str(out), "--seed", str(seed)]
    jobs.append((out, subprocess.Popen(cmd, cwd=WORK, env=dict(env, CUDA_VISIBLE_DEVICES=gpu), stdout=log,
                                       stderr=subprocess.STDOUT)))
    time.sleep(60)
while any(p.poll() is None for _, p in jobs):
    time.sleep(120)
    for out, p in jobs:
        tail = (out / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-1:]
        print(f"[{out.name}] {'running' if p.poll() is None else 'exit ' + str(p.returncode)}: {tail}", flush=True)
for out, p in jobs:
    if p.returncode:
        raise RuntimeError(f"{out.name} exited with {p.returncode}; see {out / 'run.log'}")

(OUT / "run_environment.json").write_text(json.dumps(dict(git_commit=commit, baseline_source_commit=SOURCE, seeds=SEEDS,
                                                         torch=str(torch.__version__)), indent=2), encoding="utf-8")
for out, _ in jobs:
    table = pd.read_csv(out / "auc_by_condition.csv")
    cols = [c for c in table.columns if c.startswith("auc_")]
    clean = table.loc[table.condition.eq("clean"), cols].iloc[0]
    dropped = table.loc[table.condition.eq("drop_one"), cols].mean()
    print(out.name)
    display(pd.DataFrame(dict(clean=clean, drop_one_mean=dropped, change=dropped - clean)).round(4))
archive = Path(shutil.make_archive(str(OUT), "zip", root_dir=OUT))
print(f"ZIP: {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)")
display(FileLink(str(archive.relative_to(WORK))))
