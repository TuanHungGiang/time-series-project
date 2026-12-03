# Kaggle cell: band-wise deflection shape check (protocol docs/en/protocol_fdd_shape.md, commit cdfeebb).
# CPU is enough; enable Internet. Expected: 108 Z24 and 30 HellBridge metrics files.
from pathlib import Path
import os, shutil, subprocess, sys

import pandas as pd
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
COMMIT = "cdfeebb2e991ec5cca7f47c18471f77741121a72"
REPO = WORK / "tsp_fdd_shape_cdfeebb"
OUT = WORK / "fdd_shape_cdfeebb"
Z24 = Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split")
HELL = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")

for path in (Z24 / "metadata" / "records_manifest.csv", HELL):
    if not path.is_file():
        raise FileNotFoundError(path)
if not (REPO / ".git").is_dir():
    subprocess.run(["git", "init", "-q", str(REPO)], check=True)
git = ["git", "-C", str(REPO)]
head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
if head.returncode != 0 or head.stdout.strip() != COMMIT:
    subprocess.run([*git, "fetch", "--depth", "1", URL, COMMIT], check=True)
    subprocess.run([*git, "switch", "--detach", COMMIT], check=True)
assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == COMMIT

env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.fdd_shape", "--smoke-test",
                str(WORK / "fdd_smoke")], cwd=REPO, env=env, check=True)
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.fdd_shape",
                "--z24-root", str(Z24), "--hell-h5", str(HELL), "--out", str(OUT)],
               cwd=REPO, env=env, check=True)

for dataset, expected in {"z24": 108, "hellbridge": 30}.items():
    count = len(list((OUT / dataset).glob("*/*/metrics.csv")))
    if count != expected:
        raise RuntimeError(f"{dataset}: {count}/{expected}")
display(pd.read_csv(OUT / "summary.csv").round(4))
display(pd.read_csv(OUT / "hellbridge_by_position.csv").round(4))
display(pd.read_csv(OUT / "paired_comparisons.csv").round(4))
display(FileLink(os.path.relpath(shutil.make_archive(str(OUT), "zip", root_dir=OUT))))
