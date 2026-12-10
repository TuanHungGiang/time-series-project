# Kaggle cell: q1360 whole-group sensor removal, ten seeds, two processes (one per GPU, T4 x2), then one merge pass.
# Protocol: docs/protocol_qugs_hellbridge_group_removal.md (settings unchanged: batch 48, 50 epochs, patience 10).
# Settings: Accelerator GPU T4 x2, Internet on. Datasets attached as in the single-GPU launcher.
import json, os, shutil, subprocess, sys, time
from pathlib import Path

import pandas as pd
import torch
from IPython.display import FileLink, Image, display

WORK = Path("/kaggle/working")
QUGS_A = Path("/kaggle/input/datasets/giangtuanhung/quatar-a/Dataset A")
HELL_DIR = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset")
HELL_H5 = HELL_DIR / "data_100Hz.h5"
if not HELL_H5.is_file():
    found = sorted(HELL_DIR.rglob("*.h5"))
    if len(found) == 1:
        HELL_H5 = found[0]
SEEDS = (20270905, 20270913, 20270929, 20271011, 20271027, 20271109, 20271123, 20271207, 20271219, 20280103)
DATASETS = ("QUGS", "HellBridge")
BRANCH = "codex/official-baselines"
URL = "https://github.com/TuanHungGiang/time-series-project.git"
SOURCE = "09d81a4466668aa995d76446ae14c1d8e0c216bd"
for path in (QUGS_A, HELL_H5):
    if not path.exists():
        raise FileNotFoundError(path)
if torch.cuda.device_count() < 2:
    print("WARNING: fewer than two GPUs; both processes will share GPU 0", flush=True)

REPO = WORK / "tsp_group_removal"
if not (REPO / ".git").is_dir():
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", BRANCH, URL, str(REPO)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO), "pull", "--quiet", "--ff-only"], check=True)
commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()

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

OUT = WORK / "qugs_hb_group_removal_QUGS_HellBridge_10seed_e50_p10_b48"
env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")


def command(out, seeds):
    return [sys.executable, "-u", "-m", "clmm_timesnet.qugs_hellbridge_group_removal", "--qugs-a", str(QUGS_A),
            "--hell-h5", str(HELL_H5), "--out", str(out), "--baseline-dir", str(baseline_dir),
            "--seeds", *map(str, seeds), "--datasets", *DATASETS]


# Phase 1: five seeds per GPU, each process in its own output folder (the runner fixes its settings per folder).
parts = []
for k, seeds in enumerate((SEEDS[:5], SEEDS[5:])):
    out = WORK / f"group_removal_part{k}"
    out.mkdir(parents=True, exist_ok=True)
    gpu = str(min(k, max(torch.cuda.device_count() - 1, 0)))
    log = open(out / "run.log", "a", encoding="utf-8", buffering=1)
    parts.append((out, subprocess.Popen(command(out, seeds), cwd=WORK, env=dict(env, CUDA_VISIBLE_DEVICES=gpu),
                                        stdout=log, stderr=subprocess.STDOUT)))
    time.sleep(90)
while any(p.poll() is None for _, p in parts):
    time.sleep(180)
    for out, p in parts:
        tail = (out / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-1:]
        print(f"[{out.name}] {'running' if p.poll() is None else 'exit ' + str(p.returncode)}: {tail}", flush=True)
for out, p in parts:
    if p.returncode:
        raise RuntimeError(f"{out.name} exited with {p.returncode}; see {out / 'run.log'}")

# Phase 2: gather the finished model folders and run the runner once with all seeds. It reuses finished folders,
# so nothing is retrained; it only writes the endpoint tables and figures.
OUT.mkdir(parents=True, exist_ok=True)
for out, _ in parts:
    for folder in out.glob("seed_*"):
        shutil.copytree(folder, OUT / folder.name, dirs_exist_ok=True)
with (OUT / "run.log").open("a", encoding="utf-8", buffering=1) as log:
    status = subprocess.run(command(OUT, SEEDS), cwd=WORK, env=dict(env, CUDA_VISIBLE_DEVICES="0"),
                            stdout=log, stderr=subprocess.STDOUT).returncode
if status:
    raise RuntimeError(f"Merge pass failed; see {OUT / 'run.log'}")
(OUT / "run_environment.json").write_text(json.dumps(dict(git_commit=commit, baseline_source_commit=SOURCE,
                                                         torch=str(torch.__version__)), indent=2), encoding="utf-8")

e1, e2 = pd.read_csv(OUT / "E1_excess_drop.csv"), pd.read_csv(OUT / "E2_top_group.csv")
e3, checks = pd.read_csv(OUT / "E3_retention_clmm_vs_timesnet.csv"), pd.read_csv(OUT / "E5_prestated_checks.csv")
primary = e1.loc[e1.policy.eq("two_tail") & e1.mask_family.eq("group")]
for dataset in DATASETS:
    print(f"{dataset} | excess AUC drop of whole-group removal (two-tail)")
    display(primary.loc[primary.dataset.eq(dataset)].pivot_table(index="method", columns=["grouping", "group"],
                                                                  values="excess_mean").round(4))
    display(e2.loc[e2.dataset.eq(dataset) & e2.policy.eq("two_tail")])
    display(e3.loc[e3.dataset.eq(dataset) & e3.policy.eq("two_tail")])
    for picture in sorted((OUT / "figures").glob(f"{dataset}_*.png")):
        display(Image(filename=str(picture), width=1050))
display(checks)
archive = Path(shutil.make_archive(str(OUT), "zip", root_dir=OUT))
print(f"ZIP: {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)")
display(FileLink(str(archive.relative_to(WORK))))
