"""Kaggle launcher for observed-channel scoring and sensor-loss evaluation."""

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
HELL_H5 = Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5")
N_SEEDS = globals().get("N_SEEDS", 10)
DATASETS = tuple(globals().get("DATASETS", ("QUGS", "HellBridge")))
GROUPED_MASKS = globals().get("GROUPED_MASKS", True)
SEEDS = (20270905, 20270913, 20270929, 20271011, 20271027,
         20271109, 20271123, 20271207, 20271219, 20280103)
REPO = Path(__file__).resolve().parents[1]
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
OUT = WORK / f"qugs_hb_observed_{tag}_{N_SEEDS}seed_e50_p10_b48_groups{int(GROUPED_MASKS)}"
OUT.mkdir(parents=True, exist_ok=True)
commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
environment = dict(git_commit=commit, baseline_source_commit=SOURCE, python=sys.version,
                   torch=str(torch.__version__), torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
(OUT / "run_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
print(f"Git {commit} | {environment['gpu']} | {DATASETS} | {list(SEEDS[:N_SEEDS])}\nOutput: {OUT}", flush=True)

env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
command = [sys.executable, "-u", "-m", "clmm_timesnet.qugs_hellbridge_observed_sensors",
           "--qugs-a", str(QUGS_A), "--hell-h5", str(HELL_H5), "--out", str(OUT),
           "--baseline-dir", str(baseline_dir), "--seeds", *map(str, SEEDS[:N_SEEDS]), "--datasets", *DATASETS]
if not GROUPED_MASKS:
    command.append("--singles-only")
with (OUT / "run.log").open("a", encoding="utf-8", buffering=1) as log:
    with subprocess.Popen(command, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
        status = process.wait()
    if status:
        raise RuntimeError(f"Runner exited with status {status}. See {OUT / 'run.log'}")


def formatted(frame, column):
    return [f"{avg:.4f} ± {sd:.4f}" if pd.notna(sd) else f"{avg:.4f}"
            for avg, sd in zip(frame[f"{column}_mean"], frame[f"{column}_std"], strict=True)]


summary = pd.read_csv(OUT / "sensor_summary_mean_sd.csv")
expected = summary.method.map({"pca_spe": 1, "relative_energy": 1}).fillna(N_SEEDS)
if not summary.seeds.eq(expected).all():
    raise RuntimeError("Unexpected seed coverage in the summary")
pair = pd.read_csv(OUT / "clmm_vs_baselines_mean_sd.csv")
group_summary = pd.read_csv(OUT / "group_loss_mean_sd.csv")
for table, fields in ((summary, ("auc", "auc_drop", "recall_low_fpr", "fpr")),
                      (group_summary, ("auc", "auc_drop", "recall_low_fpr", "fpr")),
                      (pair, ("auc_gain", "auc_loss_avoided"))):
    for field in fields:
        table[field] = formatted(table, field)

for dataset in DATASETS:
    scope = summary.dataset.eq(dataset) & summary.policy.eq("same_mask")
    reference = summary.loc[scope & summary.condition.eq("drop_one") & summary.method.eq("timesnet_native")]
    sensors = reference.nlargest(5, "auc_drop_mean").removed_sensor.tolist()
    show = summary.loc[summary.dataset.eq(dataset) & summary.policy.isin(("same_mask", "two_tail"))
                       & (summary.condition.eq("clean") | summary.removed_sensor.isin(sensors))]
    print(f"{dataset} | clean and five largest TimesNet drops")
    display(show[["policy", "removed_sensor", "method", "auc", "auc_drop", "recall_low_fpr", "fpr", "seeds"]])
    print(f"{dataset} | grouped masks and common evaluation policies")
    grouped = group_summary.loc[group_summary.dataset.eq(dataset) & group_summary.policy.isin(("same_mask", "two_tail"))]
    display(grouped[["mask_family", "nominal_loss_percent", "policy", "method", "auc", "auc_drop", "recall_low_fpr", "fpr"]])
    compare = pair.loc[pair.dataset.eq(dataset) & pair.policy.isin(("same_mask", "two_tail"))
                       & pair.removed_sensor.isin(sensors)]
    display(compare[["policy", "removed_sensor", "baseline", "auc_gain", "auc_loss_avoided", "seeds"]])
    for picture in sorted((OUT / "figures" / dataset).glob("0*.png")):
        display(Image(filename=str(picture), width=1050))

archive = Path(shutil.make_archive(str(OUT), "zip", root_dir=OUT))
print(f"ZIP: {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)")
display(FileLink(str(archive.relative_to(WORK))))
