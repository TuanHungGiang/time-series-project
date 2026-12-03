# Kaggle cell: spectral detectors on the EADP data partition (protocol docs/en/protocol_eadp_split.md).
# GPU optional (the autoencoder is small); enable Internet. Set COMMIT to the pushed commit below.
from pathlib import Path
import os, shutil, subprocess, sys

import pandas as pd
from IPython.display import FileLink, display

WORK = Path("/kaggle/working")
URL = "https://github.com/TuanHungGiang/time-series-project.git"
COMMIT = "4602ebf44248ef103dc4a095c4ebe9838c18400d"
REPO = WORK / f"tsp_eadp_{COMMIT[:7]}"
OUT = WORK / f"eadp_split_{COMMIT[:7]}"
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
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.eadp_split", "--smoke-test", str(WORK)],
               cwd=REPO, env=env, check=True)
subprocess.run([sys.executable, "-u", "-m", "clmm_timesnet.eadp_split",
                "--z24-root", str(Z24), "--hell-h5", str(HELL), "--out", str(OUT)],
               cwd=REPO, env=env, check=True)

display(pd.read_csv(OUT / "summary.csv").round(4))
display(pd.read_csv(OUT / "paired.csv").round(4))
for bridge in ("z24", "hellbridge"):
    display(pd.read_csv(OUT / bridge / "auroc_by_state.csv").pivot(index="state", columns="arm", values="auroc").round(4))
display(FileLink(os.path.relpath(shutil.make_archive(str(OUT), "zip", root_dir=OUT))))
