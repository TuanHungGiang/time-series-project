"""Split audit and preprocessing x baseline benchmark on Z24 and HellBridge.

``audit`` (CPU, no training) checks each bridge's standard split for leakage:
record and window overlap between training and test, the time gap between test and
training windows from the same recording, whether healthy test data share a session
(recording or measurement day) with the training data, which data fit normalisation and
thresholds, and where labels are used.

``run`` trains baselines on the standard splits used by the earlier benchmark (HellBridge
svendsen2022 P2_NM_Z, Z24 locked record split; clean input) for several preprocessing
variants, with a fixed number of optimizer updates instead of five epochs:

* ``zscore``        linear detrend (loader) and healthy per-sensor z-score (current input)
* ``bandpass``      plus a zero-phase 4th-order Butterworth band-pass, 0.5-30 Hz
* ``window_rms``    each window divided by its RMS over all sensors (removes excitation level)
* ``bandpass_rms``  band-pass, then window RMS

Every variant is applied identically to fit, reference, calibration and test windows
before the model's own healthy z-score. Thresholds and the Z24 score-direction rule are
those of ``matched_baselines_kaggle.run_dataset``.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .step0_sanity import git_commit, hellbridge_development, write_provenance

PREPROCESSING = ("zscore", "bandpass", "window_rms", "bandpass_rms")
MODELS = ("pca_spe", "cnn_ae_1d", "timesnet_native", "tranad")
FS = 100.0


# ------------------------------------------------------------------ preprocessing

def preprocess(raw, kind):
    x = np.asarray(raw, dtype=np.float32)
    if kind in ("bandpass", "bandpass_rms"):
        from scipy.signal import butter, sosfiltfilt

        sos = butter(4, [0.5, 30.0], btype="bandpass", fs=FS, output="sos")
        x = sosfiltfilt(sos, x, axis=-1).astype(np.float32)
    if kind in ("window_rms", "bandpass_rms"):
        rms = np.sqrt(np.mean(np.square(x), axis=(1, 2), keepdims=True))
        x = (x / np.maximum(rms, 1e-12)).astype(np.float32)
    return x


# ------------------------------------------------------------------ audit

def audit_hellbridge(h5, out):
    manifest, _, fit, ref, cal, test = hellbridge_development(h5, out)
    train = np.r_[fit, ref, cal]
    tr, te = manifest.loc[train], manifest.loc[test]
    healthy_test = te.loc[te.label.eq(0)]
    rows = [dict(bridge="HellBridge", check="test windows that are also training windows",
                 value=int(len(set(tr.sample_id) & set(te.sample_id))))]
    overlap = 0
    gaps = []
    for record, part in healthy_test.groupby("record_id"):
        spans = tr.loc[tr.record_id.eq(record), ["start", "stop"]].to_numpy()
        for row in part.itertuples():
            overlap += int(((spans[:, 0] < row.stop) & (spans[:, 1] > row.start)).any())
            distance = np.minimum(np.abs(spans[:, 0] - row.stop), np.abs(row.start - spans[:, 1])).min()
            gaps.append(distance / 1024)
    gaps = np.asarray(gaps)
    rows += [
        dict(bridge="HellBridge", check="healthy test recordings also used for training",
             value=f"{healthy_test.record_id.nunique()} of {healthy_test.record_id.nunique()} "
                   f"({', '.join(sorted(healthy_test.record_id.unique()))})"),
        dict(bridge="HellBridge", check="healthy test windows overlapping a training window in time", value=overlap),
        dict(bridge="HellBridge", check="healthy test windows directly adjacent to a training window",
             value=f"{int((gaps == 0).sum())} of {len(gaps)}"),
        dict(bridge="HellBridge", check="median gap to nearest training window (windows of 10.24 s)",
             value=float(np.median(gaps))),
        dict(bridge="HellBridge", check="damaged recordings also used for training",
             value=int(len(set(te.loc[te.label.eq(1), "record_id"]) & set(tr.record_id)))),
        dict(bridge="HellBridge", check="normalisation and threshold fitted on",
             value="healthy fit windows (normalisation); 20 healthy calibration windows (threshold)"),
        dict(bridge="HellBridge", check="labels used before test", value="none (score direction fixed upper)"),
    ]
    return rows


def audit_z24(root):
    from .data.z24 import load_manifest

    m = load_manifest(root)
    rows = []
    split_sets = {s: set(m.loc[m.split.eq(s), "record_id"]) for s in ("train", "val", "test")}
    rows.append(dict(bridge="Z24", check="records shared between train/val/test",
                     value=int(len((split_sets["train"] & split_sets["test"]) | (split_sets["train"] & split_sets["val"])
                                   | (split_sets["val"] & split_sets["test"])))))
    same_day = []
    for (setup, excitation), part in m.groupby(["setup", "excitation"]):
        train_states = set(part.loc[part.split.eq("train") & part.label.eq(0), "state"].astype(str))
        for row in part.loc[part.split.eq("test") & part.label.eq(0)].itertuples():
            same_day.append(str(row.state) in train_states)
    rows += [
        dict(bridge="Z24", check="healthy test records whose state/day is in the same group's training records",
             value=f"{int(np.sum(same_day))} of {len(same_day)}"),
        dict(bridge="Z24", check="healthy records per split (train/val/test)",
             value="/".join(str(int(((m.split == s) & (m.label == 0)).sum())) for s in ("train", "val", "test"))),
        dict(bridge="Z24", check="fit vs internal reference windows inside a training record",
             value="first 75% minus one guard window / last 25%"),
        dict(bridge="Z24", check="labels used before test",
             value="score direction of each model chosen from labelled validation records (val damage states differ from test)"),
        dict(bridge="Z24", check="threshold fitted on", value="6 healthy validation records (Q90)"),
    ]
    return rows


def audit_main(cli):
    out = cli.out
    write_provenance(out, step="split audit")
    rows = []
    if cli.hell_h5:
        rows += audit_hellbridge(cli.hell_h5, out)
    if cli.z24_root:
        rows += audit_z24(cli.z24_root)
    table = pd.DataFrame(rows)
    table.to_csv(out / "split_audit.csv", index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 120)
    print(table.to_string(index=False))
    print(f"AUDIT_COMPLETE {out}", flush=True)


# ------------------------------------------------------------------ benchmark

class PreprocessedBlock:
    """Apply one preprocessing variant, then the matched BaselineBlock with an update budget."""

    def __init__(self, fit, reference, seed, args, device, group, source, kind):
        from .matched_baselines_kaggle import BaselineBlock

        self.kind = kind
        model = args.active_models[0]
        per_epoch = len(fit) if model == "scatterad" else math.ceil(len(fit) / args.batch_size)
        options = argparse.Namespace(**vars(args))
        options.epochs = 5 if args.steps <= 0 else max(1, math.ceil(args.steps / per_epoch))
        print(f"  {group} {model} {kind} fit={len(fit)} epochs={options.epochs}", flush=True)
        self.inner = BaselineBlock(preprocess(fit, kind), preprocess(reference, kind), seed, options, device, group, source)
        self.columns = self.inner.columns

    def prepare(self, raw):
        return self.inner.prepare(preprocess(raw, self.kind))

    def scores(self, *inputs, kept):
        return self.inner.scores(*inputs, kept=kept)


def run_one(dataset, model, kind, args, device, source, out):
    from .hellbridge_spectral_kaggle import calibration_report
    from .mask_pair_block import evaluate, native_score_direction, run_hellbridge, run_z24

    args.active_models = (model,)
    args.dataset = dataset

    def make_block(fit, ref, group_seed, options, accelerator, group):
        return PreprocessedBlock(fit, ref, group_seed, options, accelerator, group, source, kind)

    if dataset == "Z24":
        rows, masks, fits = run_z24(args, device, make_block)
        sign = native_score_direction(dataset, pd.DataFrame(rows), baseline_method=model)
        metrics = evaluate(dataset, rows, masks, fits, out, methods=(model,), baseline_method=model)
        metrics = metrics.loc[metrics.policy.eq("clean_q90")].assign(score_sign=sign)
        metrics = metrics.rename(columns={"recall_low_fpr": "diagnostic_recall"})
    else:
        rows, masks, fits = run_hellbridge(args, device, out, make_block)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "scores.csv.gz"
        pd.DataFrame(rows).to_csv(path, index=False)
        (out / "fit_groups.json").write_text(json.dumps(fits, indent=2), encoding="utf-8")
        metrics, _ = calibration_report(path, methods=(model,))
        metrics = metrics.loc[metrics.alpha.eq(0.05) & metrics.policy.eq("clean_calibration")].copy()
        metrics = metrics.rename(columns={"recall_at_fpr_05": "diagnostic_recall"}).assign(score_sign=1)
    return metrics.assign(dataset=dataset, model=model, preprocessing=kind, seed=args.seed, steps=args.steps)


def run_main(cli):
    import importlib
    import sys

    import torch

    from .hellbridge_spectral_kaggle import INPUT
    from .whitening_two_bridges_kaggle import Z24_INPUT

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not cli.allow_cpu:
        raise RuntimeError("Enable a GPU accelerator, or pass --allow-cpu")
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    args = argparse.Namespace(z24_root=cli.z24_root or Z24_INPUT, hell_h5=cli.hell_h5 or INPUT, seed=cli.seed,
                              batch_size=8, z24_windows=8, replicates=(), layer_probe=False, steps=cli.steps)
    out = cli.out
    write_provenance(out, step="preprocessing x baseline benchmark", models=cli.models,
                     preprocessing=cli.preprocessing, datasets=cli.datasets, steps=cli.steps, seed=cli.seed,
                     protocol="standard splits (HellBridge svendsen2022 P2_NM_Z, Z24 locked record split), clean input",
                     baseline_dir=str(cli.baseline_dir))
    tables = []
    for dataset in cli.datasets:
        for kind in cli.preprocessing:
            for model in cli.models:
                target = out / dataset / kind / model
                path = target / "metrics.csv"
                if path.is_file():
                    tables.append(pd.read_csv(path))
                    continue
                print(f"=== {dataset} {kind} {model} steps={cli.steps} ===", flush=True)
                table = run_one(dataset, model, kind, args, device, source, target)
                target.mkdir(parents=True, exist_ok=True)
                table.to_csv(path, index=False)
                tables.append(table)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(out / "benchmark_v2.csv", index=False)
    pd.set_option("display.width", 220)
    for dataset, part in result.groupby("dataset"):
        print(f"===== {dataset}: AUC (rows model, columns preprocessing) =====")
        print(part.pivot_table(index="model", columns="preprocessing", values="auc").round(4).to_string())
        print(f"===== {dataset}: recall / FPR at the healthy threshold =====")
        print(part.pivot_table(index="model", columns="preprocessing", values=["recall", "fpr"]).round(3).to_string())
    print(f"BENCHMARK_V2_COMPLETE {out} commit={git_commit()}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="Leakage audit of both standard splits (CPU)")
    audit.add_argument("--hell-h5", type=Path, default=None)
    audit.add_argument("--z24-root", type=Path, default=None)
    audit.add_argument("--out", type=Path, default=Path("/kaggle/working/split_audit"))
    run = sub.add_parser("run", help="Train baselines for each preprocessing variant (GPU)")
    run.add_argument("--hell-h5", type=Path, default=None)
    run.add_argument("--z24-root", type=Path, default=None)
    run.add_argument("--baseline-dir", type=Path, required=True)
    run.add_argument("--out", type=Path, default=Path("/kaggle/working/benchmark_v2"))
    run.add_argument("--datasets", nargs="+", choices=("HellBridge", "Z24"), default=["HellBridge", "Z24"])
    run.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    run.add_argument("--preprocessing", nargs="+", choices=PREPROCESSING, default=list(PREPROCESSING))
    run.add_argument("--steps", type=int, default=1000, help="optimizer updates per model; 0 = five epochs")
    run.add_argument("--seed", type=int, default=20270905)
    run.add_argument("--allow-cpu", action="store_true")
    cli = parser.parse_args(argv)
    (audit_main if cli.command == "audit" else run_main)(cli)


if __name__ == "__main__":
    main()
