# Kaggle cell: q1400 pilot (one seed, Z24 + HellBridge), CLMM-Net with one healthy-only score head.
# Protocol: docs/protocol_two_tail_head.md (written before this run). Settings: batch 60, 50 epochs, patience 10, seed 20270905.
# Accelerator: GPU (T4 x1 is enough). Datasets attached as in the 2026-12-10 run. Internet on.
from pathlib import Path
import subprocess
import sys

import pandas as pd
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")
OUT = WORK / "clmm_two_tail_head_seed20270905_e50_b60_p10"
URL = "https://github.com/TuanHungGiang/time-series-project.git"
COMMIT = "f1e37bb4a138cf3503710d142aad0fea784512d8"
REPO = WORK / f"tsp_two_tail_{COMMIT[:8]}"

for path in (Z24 / "metadata/records_manifest.csv", HELL):
    if not path.is_file():
        raise FileNotFoundError(f"Check the attached data: {path}")

if not (REPO / ".git").is_dir():
    subprocess.run(["git", "init", "--quiet", str(REPO)], check=True)
git = ["git", "-C", str(REPO)]
if subprocess.run([*git, "cat-file", "-e", f"{COMMIT}^{{commit}}"], capture_output=True).returncode:
    subprocess.run([*git, "fetch", "--quiet", "--depth", "1", URL, COMMIT], check=True)
subprocess.run([*git, "switch", "--quiet", "--detach", COMMIT], check=True)

subprocess.run(
    [sys.executable, "-u", str(REPO / "scripts/run_clmm_two_tail_head.py"),
     "--z24-root", str(Z24), "--hell-h5", str(HELL), "--output-dir", str(OUT),
     "--epochs", "50", "--adapter-epochs", "50", "--patience", "10",
     "--train-batch-size", "60", "--seed", "20270905"],
    cwd=WORK, check=True, env={**__import__("os").environ, "PYTHONPATH": str(REPO / "src")},
)

display(pd.read_csv(OUT / "summary.csv").round(4))
display(pd.read_csv(OUT / "pilot_judgement.csv").round(4))
for name in ("summary.csv", "pilot_judgement.csv", "selection.json", "training_losses.csv", "checkpoints.csv"):
    display(FileLink(str((OUT / name).relative_to(WORK))))
display(FileLink(str(OUT.with_suffix(".zip").relative_to(WORK))))
