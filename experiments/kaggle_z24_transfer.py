# Kaggle cell: q1390 Amendment 2-3, CLMM-Net (Local Scan) with R0 vs R2 input on Z24, ten paired seeds,
# 50 epochs, patience 10, batch 60, two processes (one per GPU, T4 x2). Scores the development and the
# confirmation part (the code was committed first, as the protocol requires). Internet on.
from pathlib import Path
import os, shutil, subprocess, sys, time

import pandas as pd
import torch
from IPython.display import FileLink, display

SEEDS = [20270905, 20270913, 20270929, 20271011, 20271027, 20271109, 20271123, 20271207, 20271219, 20280103]
BATCH, MAX_EPOCHS, PATIENCE = 60, 50, 10
WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
BRANCH = "codex/official-baselines"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
OUT = WORK / f"z24_transfer_b{BATCH}_e{MAX_EPOCHS}_p{PATIENCE}"
if not (Z24 / "metadata" / "records_manifest.csv").is_file():
    raise FileNotFoundError(Z24)

repo = WORK / "tsp_z24_transfer"
if not (repo / ".git").is_dir():
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", BRANCH, URL, str(repo)], check=True)
else:
    subprocess.run(["git", "-C", str(repo), "pull", "--quiet", "--ff-only"], check=True)
commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
env = dict(os.environ, PYTHONPATH=str(repo / "src"), PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="4")
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.z24_transfer", "--smoke-test"], cwd=repo, env=env, check=True)
print(f"Git {commit[:12]}", flush=True)

procs = []
for k, seeds in enumerate((SEEDS[:5], SEEDS[5:])):
    out = OUT / f"gpu{k}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", "-m", "clmm_timesnet.z24_transfer", "--z24-root", str(Z24), "--out", str(out),
           "--seeds", *map(str, seeds), "--batch", str(BATCH), "--max-epochs", str(MAX_EPOCHS),
           "--patience", str(PATIENCE), "--confirm"]
    log = open(out / "run.log", "w", encoding="utf-8")
    gpu = str(min(k, max(torch.cuda.device_count() - 1, 0)))
    procs.append((k, out, subprocess.Popen(cmd, cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=gpu),
                                           stdout=log, stderr=subprocess.STDOUT)))
    time.sleep(60)

while any(p.poll() is None for _, _, p in procs):
    time.sleep(120)
    for k, out, p in procs:
        tail = (out / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-2:]
        print(f"[gpu{k}] {'running' if p.poll() is None else 'exit ' + str(p.returncode)}: {' | '.join(tail)[:200]}", flush=True)

frames = [pd.read_csv(o / "transfer_metrics.csv") for _, o, _ in procs if (o / "transfer_metrics.csv").is_file()]
if frames:
    allruns = pd.concat(frames, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    allruns.to_csv(OUT / "transfer_metrics.csv", index=False)
    subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.z24_transfer", "--out", str(OUT), "--decide-only"],
                   cwd=repo, env=env, check=True)
    ok = allruns[allruns.get("part", "-").ne("-")] if "part" in allruns else allruns
    display(ok.pivot_table(index=["part", "score"], columns="arm", values=["auroc", "ba"]).round(4))
    if (OUT / "transfer_decision.csv").is_file():
        display(pd.read_csv(OUT / "transfer_decision.csv").round(4))
    if "failed" in allruns:
        display(allruns[allruns.failed.notna()][["arm", "seed", "failed"]])
display(FileLink(os.path.relpath(shutil.make_archive(str(OUT), "zip", root_dir=OUT))))
