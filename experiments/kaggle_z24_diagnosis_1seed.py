# Kaggle cell: q1390 Z24 diagnosis, seven baselines x rungs R0-R3, one seed, 50 epochs, patience 10, batch 60,
# two processes (one per GPU, Kaggle T4 x2). Development part only (no --confirm).
# Settings: Accelerator GPU T4 x2, Internet on. Protocol: docs/protocol_z24_diagnosis.md.
from pathlib import Path
import os, shutil, subprocess, sys, time

import pandas as pd
import torch
from IPython.display import FileLink, display

SEED, BATCH, MAX_EPOCHS, PATIENCE = 20270905, 60, 50, 10
RUNGS = ["R0", "R1", "R2", "R3"]
GROUPS = [["timesnet", "tranad", "scatterad", "pca_spe"],      # GPU 0 (also runs D5)
          ["moderntcn", "cnn_ae_1d", "lstm_ae"]]                # GPU 1
WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
BRANCH = "codex/official-baselines"
SOURCE = "09d81a4466668aa995d76446ae14c1d8e0c216bd"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
OUT = WORK / f"z24_diagnosis_seed{SEED}_b{BATCH}_e{MAX_EPOCHS}_p{PATIENCE}"

if not (Z24 / "metadata" / "records_manifest.csv").is_file():
    raise FileNotFoundError(Z24)
if torch.cuda.device_count() < 2:
    print("WARNING: fewer than two GPUs, the second group will share GPU 0", flush=True)

repo = WORK / "tsp_z24_diagnosis"
if not (repo / ".git").is_dir():
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", BRANCH, URL, str(repo)], check=True)
else:
    subprocess.run(["git", "-C", str(repo), "pull", "--quiet", "--ff-only"], check=True)
commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

src_repo = WORK / "tsp_source"
if not (src_repo / ".git").is_dir():
    subprocess.run(["git", "init", "-q", str(src_repo)], check=True)
subprocess.run(["git", "-C", str(src_repo), "fetch", "--depth", "1", URL, SOURCE], check=True)
subprocess.run(["git", "-C", str(src_repo), "switch", "--detach", SOURCE], check=True)
source = src_repo / "research" / "mdr_shm_kaggle"

try:
    import torch_geometric  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "torch-geometric==2.7.0"], check=True)

env = dict(os.environ, PYTHONPATH=str(repo / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.z24_diagnosis", "--smoke-test"],
               cwd=repo, env=env, check=True)
print(f"Git {commit[:12]} | seed {SEED} | batch {BATCH} | epochs {MAX_EPOCHS}/{PATIENCE}", flush=True)

procs = []
for k, models in enumerate(GROUPS):
    out = OUT / f"gpu{k}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", "-m", "clmm_timesnet.z24_diagnosis", "--z24-root", str(Z24),
           "--baseline-dir", str(source), "--out", str(out), "--rungs", *RUNGS, "--models", *models,
           "--seeds", str(SEED), "--batch", str(BATCH), "--max-epochs", str(MAX_EPOCHS),
           "--patience", str(PATIENCE)]
    if k:
        cmd.append("--skip-d5")
    log = open(out / "run.log", "w", encoding="utf-8")
    procs.append((k, out, subprocess.Popen(cmd, cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=str(min(k, max(torch.cuda.device_count() - 1, 0)))),
                                           stdout=log, stderr=subprocess.STDOUT)))
    time.sleep(60)          # let the first process load Z24 before the second starts

while any(p.poll() is None for _, _, p in procs):
    time.sleep(120)
    for k, out, p in procs:
        tail = (out / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-2:]
        print(f"[gpu{k}] {'running' if p.poll() is None else 'exit ' + str(p.returncode)}: {' | '.join(tail)[:200]}", flush=True)

for k, out, p in procs:
    if p.returncode:
        print(f"gpu{k} failed, see {out / 'run.log'}", flush=True)

parts = [pd.read_csv(out / "d1_metrics.csv") for _, out, _ in procs if (out / "d1_metrics.csv").is_file()]
if parts:
    runs = pd.concat(parts, ignore_index=True)
    runs.to_csv(OUT / "d1_metrics_all.csv", index=False)
    ok = runs[runs.part.ne("-")]
    cols = ["auroc", "pauc05", "recall_fpr05", "recall_thr", "fpr_thr", "ba"]
    table = ok.pivot_table(index="model", columns="rung", values="auroc").round(4)
    display(table)
    display(ok.pivot_table(index="model", columns="rung", values="ba").round(4))
    if "failed" in runs:
        display(runs[runs.failed.notna()][["rung", "model", "failed"]])
for name in ("d2_auroc_by_state.csv", "d3_d4_separation_energy.csv"):
    frames = [pd.read_csv(out / name) for _, out, _ in procs if (out / name).is_file()]
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(OUT / name, index=False)
d5 = procs[0][1] / "d5_leave_one_out_pca.csv"
if d5.is_file():
    shutil.copy(d5, OUT / d5.name)
display(FileLink(os.path.relpath(shutil.make_archive(str(OUT), "zip", root_dir=OUT))))
