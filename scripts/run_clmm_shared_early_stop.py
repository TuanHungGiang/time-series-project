"""Train the same CLMM whitening architecture on Z24 and HellBridge."""

import argparse
from functools import partial
import json
from pathlib import Path
import shutil
import sys

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clmm_timesnet.band_baseline_benchmark import LossRows, run_job
from clmm_timesnet.early_stop_baselines import BestEpoch, EarlyStopBaselineBlock
from clmm_timesnet.matched_baselines_kaggle import BATCH_SIZE, NATIVE, Z24_WINDOWS
from clmm_timesnet.paper_matched_benchmark import (
    LOWER, PAPER, PAPER_SCORE, Z24PaperAudit, adapter_monitor, choose_paper_tail,
)
from clmm_timesnet.whitening_two_bridges_kaggle import MASKS

DATASETS = ("Z24", "HellBridge")
SEED = 20270905
METRICS = ("auc", "ap", "ba", "precision", "recall", "f1", "fpr", "recall_low_fpr")


class SameCLMM(EarlyStopBaselineBlock):
    """Use one backbone, adapter and whitening implementation on both datasets."""

    def __init__(self, fit, ref, seed, args, device, group, source, *, patience,
                 adapter_epochs, backbone_checkpoints, adapter_log, adapter_checkpoints):
        super().__init__(fit, ref, seed, args, device, group, source,
                         patience=patience, checkpoint_log=backbone_checkpoints)
        best = BestEpoch(patience)
        self.detector.model.eval().requires_grad_(False)
        config = argparse.Namespace(
            **vars(args), adapter_epochs=adapter_epochs, strength=.50, gain_weight=.25,
            train_log=[], reference_log=[], residual_whitening=True, segment_consensus=False,
            adapter_best=best, checkpoint_log=adapter_checkpoints,
            adapter_epoch_callback=adapter_monitor(self.scaler.transform(ref), args, group, device, adapter_log, best),
        )
        # This class adds a lower-tail score option. Both datasets fit the same
        # adapter and whitening; only Z24 chooses a lower-tail orientation.
        self.audit = Z24PaperAudit(fit, ref, seed, config, device, group, detector=self.detector)
        self.columns = (NATIVE, PAPER, LOWER)
        self.indices = [self.audit.columns.index(name) for name in (NATIVE, PAPER_SCORE, LOWER)]

    def scores(self, data, kept):
        return self.audit.scores(data, kept)[:, self.indices]


def run_dataset(cli, dataset, root, device):
    root.mkdir(parents=True, exist_ok=True)
    per_mask = root / "completed_metrics.csv"
    if per_mask.is_file():
        print(f"Reusing completed {dataset} metrics", flush=True)
        return pd.read_csv(per_mask)
    factory = partial(
        SameCLMM, patience=cli.patience, adapter_epochs=cli.adapter_epochs,
        backbone_checkpoints=LossRows(root / "backbone_checkpoints.csv"),
        adapter_log=LossRows(root / "adapter_losses.csv"),
        adapter_checkpoints=LossRows(root / "adapter_checkpoints.csv"),
    )
    metrics = run_job(
        cli, dataset, NATIVE, cli.seed, root, None, device,
        timesnet_factory=factory, timesnet_methods=(NATIVE, PAPER),
        orient_rows=choose_paper_tail, epochs=cli.epochs, train_batch_size=BATCH_SIZE,
    )
    checkpoint_logs = [pd.read_csv(root / f"{stage}_checkpoints.csv") for stage in ("backbone", "adapter")]
    groups = 18 if dataset == "Z24" else 1
    if not all(len(frame) == groups for frame in checkpoint_logs):
        raise ValueError(f"Incomplete checkpoint histories for {dataset}")
    temporary = per_mask.with_suffix(".tmp")
    metrics.to_csv(temporary, index=False)
    temporary.replace(per_mask)
    return metrics


def summarize(out, rows):
    data = pd.concat(rows, ignore_index=True)
    keys = ["dataset", "condition", "method"]
    report = data.groupby(keys, as_index=False)[list(METRICS)].mean()
    report.insert(1, "loss_percent", report.condition.map(
        {"clean": 0, "sensor_0.10": 10, "sensor_0.30": 30, "sensor_0.50": 50}
    ))
    report["diagnostic_fpr_limit"] = report.dataset.map({"Z24": 0.0, "HellBridge": 0.05})
    report = report.sort_values(["dataset", "loss_percent", "method"])
    report.to_csv(out / "summary.csv", index=False)
    data.to_csv(out / "metrics_by_mask.csv", index=False)
    pairs = data.pivot(index=["dataset", "condition", "replicate"], columns="method", values=list(METRICS))
    deltas = pairs.xs(PAPER, level="method", axis=1) - pairs.xs(NATIVE, level="method", axis=1)
    deltas.add_prefix("delta_").reset_index().to_csv(out / "clmm_vs_timesnet_by_mask.csv", index=False)
    for final, names in (
        ("training_losses.csv", ("epoch_losses.csv", "adapter_losses.csv")),
        ("checkpoints.csv", ("backbone_checkpoints.csv", "adapter_checkpoints.csv")),
    ):
        tables = [pd.read_csv(out / dataset / name) for dataset in DATASETS for name in names]
        pd.concat(tables, ignore_index=True).to_csv(out / final, index=False)
    print(report.drop(columns="condition").round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--hell-h5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--adapter-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    cli = parser.parse_args()
    if min(cli.epochs, cli.adapter_epochs, cli.patience) < 1:
        parser.error("Epoch budgets and patience must be positive.")
    for path in (cli.z24_root / "metadata/records_manifest.csv", cli.hell_h5):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU accelerator.")
    torch.set_num_threads(2)
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        datasets=list(DATASETS), seed=cli.seed, points=1024, backbone_epochs=cli.epochs,
        adapter_epochs=cli.adapter_epochs, patience=cli.patience, batch_size=BATCH_SIZE,
        z24_windows=Z24_WINDOWS, timesblocks=2, d_model=64, d_ff=64, top_k=3, inception_kernels=4,
        adapter_hidden=32, adapter_strength=0.5, whitening_shrinkage=0.5, error_change_weight=0.25,
        spectral_consensus=False, masks=list(MASKS),
        z24=str(cli.z24_root), hellbridge=str(cli.hell_h5),
        backbone_monitor="healthy reference complete-channel MSE",
        adapter_monitor="healthy reference observed-channel MSE averaged over fixed 10/30/50% loss masks",
        checkpoint_rule="restore minimum reference loss independently for backbone and adapter",
        weighting="same architecture and hyperparameters; separate fits by bridge and acquisition group",
        z24_score_orientation="labeled clean validation records, fixed before test",
        alarm_calibration="healthy mask-matched; Z24 Q90, HellBridge nominal FPR 5%",
    )
    config = out / "protocol.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"Existing output uses a different protocol: {out}")
    config.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    device = torch.device("cuda")
    metrics = [run_dataset(cli, dataset, out / dataset, device) for dataset in DATASETS]
    summarize(out, metrics)
    print(shutil.make_archive(str(out), "zip", root_dir=out), flush=True)


if __name__ == "__main__":
    main()
