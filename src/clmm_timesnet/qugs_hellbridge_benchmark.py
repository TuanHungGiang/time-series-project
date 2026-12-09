"""Run matched healthy-only baselines and sensor-loss diagnostics on QUGS and HellBridge."""

import argparse
from dataclasses import dataclass
import gc
import importlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import detrend, welch
import torch

from clmm_timesnet.band_baseline_benchmark import LossRows, report
from clmm_timesnet.clmm_head_split import SEEDS
from clmm_timesnet.data.hellbridge import Normalizer, development_split
from clmm_timesnet.data.prepare_hellbridge import main as prepare_hellbridge
from clmm_timesnet.early_stop_baselines import EarlyStopBaselineBlock
from clmm_timesnet.hellbridge_spectral_kaggle import calibration_cutoff, healthy_scale
from clmm_timesnet.mask_pair_block import cases
from clmm_timesnet.metrics import publication_metrics, recall_at_fpr
from clmm_timesnet.score_views import pauc
from clmm_timesnet.paper_matched_benchmark import PaperTimesNet
from clmm_timesnet.timesnet_native_1024 import LENGTH, load_hellbridge


NAMES = {"pca_spe": "PCA-SPE", "timesnet_native": "TimesNet", "tranad": "TranAD",
         "moderntcn": "ModernTCN", "scatterad": "ScatterAD", "cnn_ae_1d": "CNN-AE 1D",
         "clmm_paper": "CLMM-Net", "relative_energy": "Relative energy", "clmm_local_scan": "CLMM-Net + local scan"}
BASELINES = tuple(NAMES)[:6]
CONDITIONS = {"clean": 0, "sensor_0.10": 10, "sensor_0.30": 30, "sensor_0.50": 50}
MASK_REPLICATES = tuple(range(300, 305))
METRICS = ("auc", "ap", "ba", "recall", "fpr", "precision", "f1", "recall_low_fpr")
ALPHA = .05


@dataclass
class Dataset:
    name: str
    group: str
    fs: int
    channels: list
    raw: np.ndarray
    manifest: pd.DataFrame

    def part(self, role):
        return np.flatnonzero(self.manifest.split.eq(role))

    def masks(self):
        return list(cases(len(self.channels), self.group, MASK_REPLICATES))


def evenly(start, stop, count):
    return np.linspace(start, stop - 1, count, dtype=int)


def qugs_files(root, campaign):
    paths = {p.name.lower():p for p in root.iterdir() if p.is_file()}
    undamaged = paths.get(f"zzz{campaign.lower()}u.txt")
    if undamaged is None:
        raise FileNotFoundError(f"Expected zzz{campaign}U.TXT in {root}")
    damaged = sorted((int(m.group(1)), p) for name, p in paths.items()
                     if (m := re.fullmatch(rf"zzz{campaign.lower()}d(\d+)\.txt", name)))
    return undamaged, damaged


def qugs_windows(path, indices):
    with path.open(encoding="utf-8-sig") as stream:
        header = [next(stream) for _ in range(11)]
        dofs = [x.strip().strip('"') for x in header[7].split("\t")[1:]]
        values = np.loadtxt(stream, dtype=np.float32, delimiter="\t")
    expected = np.arange(262144, dtype=np.float64) / 1024
    if (dofs != list(map(str, range(1, 31))) or values.shape != (262144, 31) or
            not np.isfinite(values).all() or not np.allclose(values[:, 0], expected, atol=6e-5, rtol=0)):
        raise ValueError(f"Unexpected QUGS ME'scope export layout: {path}")
    raw = values[:, 1:].reshape(256, LENGTH, 30)[indices].transpose(0, 2, 1)
    return detrend(raw, axis=-1, type="linear").astype(np.float32)


def load_qugs(root_a, root_b=None):
    healthy_a, damage_a = qugs_files(root_a, "A")
    healthy_test, damage = qugs_files(root_b, "B") if root_b else (healthy_a, damage_a)
    if not damage:
        raise ValueError("QUGS test campaign has no damage TXT files")
    rows, arrays = [], []

    def register(path, split, state, label, indices, windows):
        arrays.append(windows)
        rows.extend(dict(sample_id=f"{path.stem}:{i}", record_id=path.stem, split=split,
                         state=state, label=label, start=int(i) * LENGTH, stop=(int(i) + 1) * LENGTH)
                    for i in indices)

    roles = {"fit": evenly(0, 96, 32), "reference": evenly(104, 144, 32),
             "val": evenly(152, 192, 32)}
    if not root_b:
        roles["test"] = evenly(200, 256, 48)
    all_indices = np.concatenate(list(roles.values()))
    pool = qugs_windows(healthy_a, all_indices)
    offset = 0
    for role, indices in roles.items():
        register(healthy_a, role, "healthy", 0, indices, pool[offset:offset + len(indices)])
        offset += len(indices)
    if root_b:
        indices = evenly(0, 256, 48)
        register(healthy_test, "test", "healthy", 0, indices, qugs_windows(healthy_test, indices))
    indices = evenly(0, 256, 16)
    for joint, path in damage:
        print(f"QUGS reading {path.name}", flush=True)
        register(path, "test", f"Joint {joint:02d}", 1, indices, qugs_windows(path, indices))
    return Dataset("QUGS", "QUGS_A_to_B" if root_b else "QUGS_A_time_blocks", 1024,
                   [f"DOF {i:02d}" for i in range(1, 31)], np.concatenate(arrays), pd.DataFrame(rows))


def load_hb(h5, out):
    split = out / "hellbridge_paper_split"
    prepare_hellbridge(["--h5", str(h5), "--output-dir", str(split), "--profile", "svendsen2022",
                        "--regime", "P2_NM_Z", "--seed", "20261113", "--strict-paper-counts"])
    manifest = pd.read_csv(split / "sample_manifest.csv").sort_values(["record_id", "start"]).reset_index(drop=True)
    fit, cal, test = development_split(manifest)
    six = fit.reshape(-1, 6)
    manifest["split"] = ""
    for role, ids in zip(("fit", "reference", "val", "test"), (six[:, :-1].ravel(), six[:, -1], cal, test), strict=True):
        manifest.loc[ids, "split"] = role
    if manifest.split.eq("").any():
        raise ValueError("Unassigned HellBridge manifest windows")
    return Dataset("HellBridge", "P2_NM_Z", 100, [f"AL{i:02d}/z" for i in range(1, 41)],
                   load_hellbridge(h5, manifest), manifest)


def validate(dataset):
    m = dataset.manifest
    if dataset.raw.shape != (len(m), len(dataset.channels), LENGTH) or not np.isfinite(dataset.raw).all():
        raise ValueError(f"Invalid nonfinite or incorrectly shaped input: {dataset.name}")
    if not m.sample_id.is_unique or not m.loc[m.split.ne("test"), "label"].eq(0).all():
        raise ValueError(f"Duplicate windows or unhealthy development windows: {dataset.name}")
    if set(m.loc[m.split.eq("test"), "label"]) != {0, 1}:
        raise ValueError(f"Both test classes are required: {dataset.name}")
    for _, part in m.groupby("record_id"):
        part = part.sort_values("start")
        if (part.start.to_numpy()[1:] < part.stop.to_numpy()[:-1]).any():
            raise ValueError(f"Overlapping windows in {dataset.name}/{part.record_id.iloc[0]}")


def save_figure(fig, output):
    fig.savefig(output, dpi=170, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def data_diagnostics(dataset, out):
    test = dataset.part("test")
    labels = dataset.manifest.loc[test, "label"].to_numpy()
    raw = dataset.raw[test]
    energy = np.mean(raw.astype(np.float64) ** 2, axis=-1)
    by_mask = []
    for condition, replicate, mask in dataset.masks():
        retained = energy[:, mask].sum(axis=1) / np.maximum(energy.sum(axis=1), 1e-12)
        by_mask += [dict(condition=condition, replicate=replicate, sample_id=sample, label=int(label),
                         total_channels=len(mask), observed_channels=int(mask.sum()), retained_energy_fraction=value)
                    for sample, label, value in zip(dataset.manifest.loc[test, "sample_id"], labels, retained, strict=True)]
    energy_table = pd.DataFrame(by_mask)
    energy_table.to_csv(out / "data_signal_energy_by_mask.csv.gz", index=False)
    survivors = next(mask for condition, rep, mask in dataset.masks()
                     if condition == "sensor_0.50" and rep == MASK_REPLICATES[0])
    chosen = np.r_[np.flatnonzero(survivors)[:3], np.flatnonzero(~survivors)[:3]]
    t = np.arange(LENGTH) / dataset.fs
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True, layout="constrained")
    for label, class_name in ((0, "Healthy"), (1, "Damage")):
        local = np.flatnonzero(labels == label)[0]
        sample = raw[local, chosen]
        gap = max(np.max(np.abs(sample)) * 2.1, 1e-9)
        for j, (channel, trace) in enumerate(zip(chosen, sample, strict=True)):
            color = "#196b99" if survivors[channel] else "#c96a2f"
            axes[label, 0].plot(t, trace + j * gap, color=color, lw=.65)
            if survivors[channel]:
                axes[label, 1].plot(t, trace + j * gap, color=color, lw=.65)
            else:
                axes[label, 1].text(t[-1] / 2, j * gap, "channel unavailable", ha="center", color=color, fontsize=9)
        for ax in axes[label]:
            ax.set_yticks(np.arange(len(chosen)) * gap, [dataset.channels[c] for c in chosen])
            ax.set_ylim(-gap, len(chosen) * gap)
        axes[label, 0].set_ylabel(f"{class_name}\nID {dataset.manifest.loc[test[local], 'record_id']}")
    axes[0, 0].set_title("Complete measurement")
    axes[0, 1].set_title("Same window after 50% channel loss")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(f"{dataset.name} | acceleration traces with vertical offsets")
    save_figure(fig, out / "01_before_after_waveforms.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for label, ax in enumerate(axes):
        f, psd = welch(raw[labels == label], fs=dataset.fs, nperseg=256, axis=-1)
        for j, keep in enumerate((np.ones(len(survivors), bool), survivors, ~survivors)):
            color, name = (("#242a32", "All channels"), ("#196b99", "Remaining channels"),
                           ("#c96a2f", "Dropped channels"))[j]
            ax.plot(f, 10 * np.log10(np.maximum(psd[:, keep].sum(axis=1).mean(axis=0), 1e-20)),
                    label=name, color=color)
        ax.set(title="Healthy" if label == 0 else "Damage", xlabel="Frequency (Hz)", ylabel="Summed PSD (dB)")
        ax.legend(frameon=False)
    fig.suptitle(f"{dataset.name} | where the measured spectral energy goes at 50% loss")
    save_figure(fig, out / "02_before_after_spectra.png")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for label, color, name in ((0, "#196b99", "Healthy"), (1, "#c96a2f", "Damage")):
        grouped = energy_table.loc[energy_table.label.eq(label)].groupby("condition")["retained_energy_fraction"]
        med = grouped.median().reindex(CONDITIONS).to_numpy() * 100
        lo = grouped.quantile(.1).reindex(CONDITIONS).to_numpy() * 100
        hi = grouped.quantile(.9).reindex(CONDITIONS).to_numpy() * 100
        ax.plot(list(CONDITIONS.values()), med, marker="o", color=color, label=name)
        ax.fill_between(list(CONDITIONS.values()), lo, hi, color=color, alpha=.14)
    ax.set(xlabel="Channels removed (%)", ylabel="Original signal energy retained (%)", title=dataset.name)
    ax.legend(frameon=False)
    save_figure(fig, out / "03_retained_signal_energy.png")


class RelativeEnergy:
    """Training-free comparator from the QUGS pilot, calibrated on healthy reference windows."""

    def __init__(self, fit, reference):
        self.scaler = Normalizer.fit(fit)
        self.reference = self.scaler.transform(reference)
        self.columns = ("relative_energy",)

    def prepare(self, raw):
        return (self.scaler.transform(raw),)

    @staticmethod
    def feature(windows, kept):
        levels = np.log(np.mean(windows[:, kept] ** 2, axis=-1, dtype=np.float64) + 1e-8)
        return levels - np.median(levels, axis=1, keepdims=True)

    def scores(self, visible, kept):
        ref = self.feature(self.reference, kept)
        center, scale = robust_columns(ref)
        return np.abs((self.feature(visible, kept) - center) / scale).max(axis=1, keepdims=True)


def robust_columns(values):
    center = np.median(values, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(values - center), axis=0), np.maximum(.25 * values.std(0), .05))
    return center, scale


class LocalScanTimesNet(PaperTimesNet):
    """Add the QUGS pilot head to the same fitted TimesNet and adapter."""

    def __init__(self, fit, ref, *args, **kwargs):
        super().__init__(fit, ref, *args, **kwargs)
        self.columns = (*self.columns, "clmm_local_scan")
        self.scan_refs = {}
        self.scan_reference = self.scaler.transform(ref)
        normalized = self.scaler.transform(fit)
        flattened = normalized.transpose(0, 2, 1).reshape(-1, fit.shape[1])
        association = np.abs(np.nan_to_num(np.corrcoef(flattened, rowvar=False)))
        np.fill_diagonal(association, -1)
        self.neighborhoods = np.column_stack((np.arange(fit.shape[1]), np.argsort(-association, axis=1, kind="stable")[:, :4]))

    @torch.inference_mode()
    def features(self, inputs, kept):
        detector = self.detector
        mask = torch.as_tensor(kept, device=detector.device)
        pieces = []
        for values in torch.as_tensor(inputs, device=detector.device).split(detector.batch_size):
            prediction, _ = self.audit.predict_observed(values, mask, enabled=False)
            error = (values[:, mask] - prediction).square().mean(-1).cpu().numpy().astype(np.float64)
            levels = np.log(error + 1e-8)
            pieces.append(levels - np.median(levels, axis=1, keepdims=True))
        return np.concatenate(pieces)

    @staticmethod
    def group_scores(values, groups):
        return np.column_stack([values[:, group].mean(axis=1) for group in groups])

    def scan_score(self, values, kept):
        key = tuple(kept)
        if key not in self.scan_refs:
            ref = self.features(self.scan_reference, kept)
            center, scale = robust_columns(ref)
            visible = {channel: index for index, channel in enumerate(np.flatnonzero(kept))}
            groups = {tuple(sorted(visible[c] for c in group if c in visible)) for group in self.neighborhoods}
            groups = sorted(group for group in groups if len(group) >= 2)
            if not groups:
                groups = [(index,) for index in visible.values()]
            group_ref = self.group_scores((ref - center) / scale, groups)
            group_center, group_scale = robust_columns(group_ref)
            ref_scan = np.abs((group_ref - group_center) / group_scale).max(axis=1)
            self.scan_refs[key] = center, scale, groups, group_center, group_scale, healthy_scale(ref_scan)
        center, scale, groups, group_center, group_scale, (offset, spread) = self.scan_refs[key]
        means = self.group_scores((self.features(values, kept) - center) / scale, groups)
        score = np.abs((means - group_center) / group_scale).max(axis=1)
        return (score - offset) / spread

    def scores(self, data, kept):
        original = super().scores(data, kept)
        scan = self.scan_score(data, kept)
        return np.column_stack((original, original[:, 1] + .5 * scan))


def rank_changes(y, clean, masked):
    a = clean[y == 1, None] - clean[y == 0][None, :]
    b = masked[y == 1, None] - masked[y == 0][None, :]
    correct = a > 0
    incorrect = a < 0
    return dict(correct_to_wrong=float((correct & (b < 0)).sum() / max(1, correct.sum())),
                correct_to_tie=float((correct & (b == 0)).sum() / max(1, correct.sum())),
                wrong_to_correct=float((incorrect & (b > 0)).sum() / max(1, incorrect.sum())))


def evaluate(block, dataset, seed, folder, extend=None):
    manifest = dataset.manifest
    val, test = dataset.part("val"), dataset.part("test")
    clean_test, clean_cal = None, None
    y = manifest.loc[test, "label"].to_numpy()
    val_input, test_input = (block.prepare(dataset.raw[index]) for index in (val, test))
    score_frames, metric_rows, state_rows = [], [], []
    for condition, replicate, kept in dataset.masks():
        cal, scores = block.scores(*val_input, kept=kept), block.scores(*test_input, kept=kept)
        columns = tuple(block.columns)
        if extend is not None:
            if scores.shape != (len(test), len(columns)) or cal.shape != (len(val), len(columns)):
                raise ValueError(f"Invalid base scores in {dataset.name}/{condition}/{replicate}")
            columns, cal, scores = extend(columns, cal, scores, kept, condition, replicate)
            columns = tuple(columns)
        if (scores.shape != (len(test), len(columns)) or cal.shape != (len(val), len(columns)) or
                not np.isfinite(scores).all() or not np.isfinite(cal).all()):
            raise ValueError(f"Invalid scores in {dataset.name}/{condition}/{replicate}")
        if condition == "clean":
            clean_test, clean_cal = scores.copy(), cal.copy()
            clean_auc = [publication_metrics(y, column, np.inf)["auc"] for column in scores.T]
        for i, method in enumerate(columns):
            metrics = dict(dataset=dataset.name, seed=seed, method=method, condition=condition, replicate=replicate)
            values = scores[:, i]
            ranks = rank_changes(y, clean_test[:, i], values)
            for policy, reference in (("same_mask", cal), ("clean_frozen", clean_cal)):
                threshold = calibration_cutoff(reference[:, i], ALPHA)
                stats = publication_metrics(y, values, threshold)
                metric_rows.append(dict(**metrics, policy=policy, threshold=threshold, **{m:stats[m] for m in METRICS[:-1]},
                                        recall_low_fpr=recall_at_fpr(y, values, ALPHA), pauc=pauc(y, values), delta_auc=stats["auc"] - clean_auc[i],
                                        **ranks))
                for state, indices in manifest.loc[test].groupby("state", sort=True).indices.items():
                    state_rows.append(dict(**metrics, policy=policy, state=state, windows=len(indices),
                                           alarm_rate=float((values[indices] >= threshold).mean())))
        for index, values in ((val, cal), (test, scores)):
            frame = manifest.loc[index, ["sample_id", "record_id", "split", "state", "label", "start", "stop"]].copy()
            frame[list(columns)] = values
            score_frames.append(frame.assign(condition=condition, replicate=replicate))
    pd.concat(score_frames, ignore_index=True).to_csv(folder / "scores.csv.gz", index=False)
    pd.DataFrame(state_rows).to_csv(folder / "alarms_by_state.csv", index=False)
    return pd.DataFrame(metric_rows)


def start_model(dataset, seed, model, cli, source, folder):
    device = torch.device(cli.device)
    fit, ref = (dataset.raw[dataset.part(role)] for role in ("fit", "reference"))
    options = argparse.Namespace(active_models=(model,), dataset=dataset.name, seed=seed, epochs=cli.epochs,
                                 batch_size=8, train_batch_size=cli.batch_size, layer_probe=False,
                                 epoch_losses=LossRows(folder / "epoch_losses.csv"))
    checkpoints = LossRows(folder / "checkpoints.csv")
    if model == "relative_energy":
        return RelativeEnergy(fit, ref)
    if model == "timesnet_native" and cli.clmm:
        # PaperTimesNet enables a HellBridge-only spectral diagnostic. It does not use it
        # for the CLMM score, but keep it active as in the saved HellBridge protocol.
        factory = LocalScanTimesNet if cli.local_scan else PaperTimesNet
        return factory(fit, ref, seed, options, device, dataset.group, source,
                       adapter_log=LossRows(folder / "adapter_losses.csv"), patience=cli.patience,
                       adapter_epochs=cli.epochs, checkpoint_log=checkpoints)
    return EarlyStopBaselineBlock(fit, ref, seed, options, device, dataset.group, source,
                                  patience=cli.patience, checkpoint_log=checkpoints)


def model_plots(dataset, summary, scores_paths, losses, impact, out):
    part = summary.loc[summary.dataset.eq(dataset)]
    figure, panels = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    labels = {"auc":"ROC-AUC", "recall":"Recall at calibrated threshold", "fpr":"Observed FPR",
              "recall_low_fpr":"ROC recall at FPR ≤ 5%"}
    for ax, (metric, label) in zip(panels.flat, labels.items(), strict=True):
        for name, rows in part.groupby("method", sort=False):
            y = rows.set_index("condition").reindex(CONDITIONS)
            ax.errorbar(list(CONDITIONS.values()), y[f"{metric}_mean"], yerr=y[f"{metric}_std"].fillna(0),
                        label=NAMES[name], marker="o", ms=3, lw=1.1, capsize=2)
        ax.set(xlabel="Channels removed (%)", ylabel=label, xticks=list(CONDITIONS.values()))
        ax.grid(alpha=.18)
    panels[0, 0].legend(ncol=2, fontsize=7, frameon=False)
    figure.suptitle(f"{dataset} | detection by sensor-loss level")
    save_figure(figure, out / "04_model_metrics.png")

    first = [p for p in scores_paths if p.parent.parent.name == dataset]
    if first:
        seen = set()
        score_sources = []
        for path in first:
            if path.parent.name in seen:
                continue
            seen.add(path.parent.name)
            table = pd.read_csv(path)
            for model in NAMES:
                if model in table:
                    score_sources.append((model, table))
        figure, panels = plt.subplots(len(score_sources), 2, figsize=(10, 2.2 * len(score_sources)), squeeze=False,
                                     layout="constrained")
        for (model, table), row in zip(score_sources, panels, strict=True):
            for ax, condition in zip(row, ("clean", "sensor_0.50"), strict=True):
                replicate = 0 if condition == "clean" else MASK_REPLICATES[0]
                selected = table.loc[table.condition.eq(condition) & table.replicate.eq(replicate)]
                for label, color, display_name in ((0, "#196b99", "Healthy"), (1, "#c96a2f", "Damage")):
                    values = np.sort(selected.loc[selected.split.eq("test") & selected.label.eq(label), model])
                    ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", color=color, label=display_name)
                threshold = calibration_cutoff(selected.loc[selected.split.eq("val"), model], ALPHA)
                ax.axvline(threshold, color="#47515f", linestyle="--", lw=1)
                ax.set(title=f"{NAMES[model]} | {CONDITIONS[condition]}% loss", xlabel="Anomaly score", ylabel="ECDF")
            row[0].legend(frameon=False, fontsize=7, loc="lower right")
        figure.suptitle(f"{dataset} | score distributions for the same test windows and first mask")
        save_figure(figure, out / "05_before_after_model_scores.png")

    figure, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    selection = impact.loc[impact.dataset.eq(dataset) & impact.policy.eq("same_mask")]
    for method, rows in selection.groupby("method"):
        per_seed = rows.groupby(["condition", "seed"]).correct_to_wrong.mean()
        means = per_seed.groupby("condition").mean().reindex(CONDITIONS)
        ax.plot(list(CONDITIONS.values()), means.to_numpy() * 100, label=NAMES[method], marker="o")
    ax.set(xlabel="Channels removed (%)", ylabel="Initially correct pairs now reversed (%)", title=dataset)
    ax.legend(ncol=2, fontsize=8, frameon=False)
    save_figure(figure, out / "07_healthy_damage_rank_reversals.png")

    if not losses.empty:
        subset = losses.loc[losses.dataset.eq(dataset) & losses.epoch.gt(0)]
        if not subset.empty:
            models = list(subset.model.unique())
            figure, axes = plt.subplots((len(models) + 1) // 2, 2, figsize=(11, 3 * ((len(models) + 1) // 2)),
                                        squeeze=False, layout="constrained")
            for ax, model in zip(axes.flat, models):
                for i, (seed, rows) in enumerate(subset.loc[subset.model.eq(model)].groupby("seed")):
                    rows = rows.sort_values("epoch")
                    color = f"C{i}"
                    ax.plot(rows.epoch, rows.train_loss, color=color, lw=1.2, label=str(seed))
                    ax.plot(rows.epoch, rows.val_loss, color=color, ls="--", lw=1.2)
                    best = rows.loc[rows.val_loss.idxmin()]
                    ax.scatter(best.epoch, best.val_loss, color=color, s=16)
                ax.set(title=NAMES[model], xlabel="Epoch", ylabel="Native objective")
                ax.legend(frameon=False, fontsize=7)
            for ax in list(axes.flat)[len(models):]:
                ax.axis("off")
            figure.suptitle(f"{dataset} | train (solid) and healthy validation (dashed)")
            save_figure(figure, out / "06_train_validation_loss.png")


def model_jobs(cli):
    return [(model, seed) for seed in cli.seeds for model in cli.models
            if model not in ("pca_spe", "relative_energy") or seed == cli.seeds[0]]


def collect_results(cli, datasets, source):
    results, all_policies, losses, paths, checkpoints, adapter = [], [], [], [], [], []
    for model, seed in model_jobs(cli):
        for data in datasets:
            folder = cli.out / f"seed_{seed}" / data.name / model
            folder.mkdir(parents=True, exist_ok=True)
            done = folder / "complete.csv"
            if not done.exists():
                print(f"RUN {data.name} {model} {seed}", flush=True)
                block = start_model(data, seed, model, cli, source, folder)
                frame = evaluate(block, data, seed, folder)
                pending = done.with_suffix(".tmp")
                frame.to_csv(pending, index=False)
                pending.replace(done)
                del block
                gc.collect()
                if cli.device == "cuda":
                    torch.cuda.empty_cache()
            else:
                print(f"REUSE {data.name} {model} {seed}", flush=True)
                frame = pd.read_csv(done)
            paths.append(folder / "scores.csv.gz")
            all_policies.append(frame)
            results.append(frame.loc[frame.policy.eq("same_mask"), ["dataset", "method", "condition", "replicate", "seed", *METRICS]])
            for filename, parts in (("epoch_losses.csv", losses), ("checkpoints.csv", checkpoints), ("adapter_losses.csv", adapter)):
                if (folder / filename).is_file():
                    parts.append(pd.read_csv(folder / filename))
            report(results, losses or [pd.DataFrame(columns=["dataset", "model", "epoch", "train_loss", "val_loss"])], cli.out)
    impact = pd.concat(all_policies, ignore_index=True)
    impact.to_csv(cli.out / "impact_all_policies.csv", index=False)
    for frames, name in ((checkpoints, "checkpoints_all.csv"), (adapter, "adapter_losses_all.csv")):
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(cli.out / name, index=False)
    summary = pd.read_csv(cli.out / "summary_mean_sd.csv")
    display_rows = summary[["dataset", "method", "condition", "seeds"]].copy()
    for metric in METRICS:
        display_rows[metric] = [f"{avg:.4f} ± {sd:.4f}" if np.isfinite(sd) else f"{avg:.4f}"
                                for avg, sd in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"], strict=True)]
    display_rows.to_csv(cli.out / "display_mean_sd.csv", index=False)
    all_losses = pd.read_csv(cli.out / "epoch_losses_all.csv")
    for data in datasets:
        model_plots(data.name, summary, paths, all_losses, impact, cli.out / "figures" / data.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qugs-a", type=Path, required=True)
    parser.add_argument("--qugs-b", type=Path)
    parser.add_argument("--hell-h5", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS[:3]))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--models", nargs="+", choices=(*BASELINES, "relative_energy"), default=[*BASELINES, "relative_energy"])
    parser.add_argument("--no-clmm", dest="clmm", action="store_false")
    parser.add_argument("--local-scan", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--paper-exports", action="store_true")
    cli = parser.parse_args()
    if (min(cli.epochs, cli.patience, cli.batch_size) < 1 or len(set(cli.seeds)) != len(cli.seeds)
            or len(set(cli.models)) != len(cli.models)):
        parser.error("Positive training values, distinct seeds, and distinct models are required")
    if cli.local_scan and (not cli.clmm or "timesnet_native" not in cli.models):
        parser.error("--local-scan requires CLMM-Net with the timesnet_native baseline")
    torch.set_num_threads(2)
    cli.out.mkdir(parents=True, exist_ok=True)
    config = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(cli).items()
              if key not in ("out", "data_only", "baseline_dir", "paper_exports")}
    config.update(window=LENGTH, mask_replicates=MASK_REPLICATES, conditions=CONDITIONS, calibration_alpha=ALPHA,
                  eval_batch=8, score_direction="upper", protocol="q1350-v1",
                  hellbridge_split="svendsen2022 P2_NM_Z (healthy recordings shared across partitions)",
                  qugs_split="A development, B test" if cli.qugs_b else "QUGS A non-overlapping time blocks",
                  mask_scope="same mask for every window at a dataset, rate, and replicate; identical across models and seeds",
                  source_commit="09d81a4466668aa995d76446ae14c1d8e0c216bd")
    path = cli.out / "protocol.json"
    rendered = json.dumps(config, indent=2, sort_keys=True)
    if path.exists() and path.read_text(encoding="utf-8") != rendered:
        raise ValueError(f"Different settings already exist in {cli.out}; choose a distinct output directory")
    path.write_text(rendered, encoding="utf-8")
    datasets = (load_qugs(cli.qugs_a, cli.qugs_b), load_hb(cli.hell_h5, cli.out))
    for data in datasets:
        validate(data)
        figure_dir = cli.out / "figures" / data.name
        figure_dir.mkdir(parents=True, exist_ok=True)
        data.manifest.to_csv(figure_dir / "window_manifest.csv", index=False)
        mask_rows = [dict(condition=condition, replicate=rep, channels_observed=int(kept.sum()),
                          dropped_channels="|".join(np.asarray(data.channels)[~kept]))
                     for condition, rep, kept in data.masks()]
        pd.DataFrame(mask_rows).to_csv(figure_dir / "sensor_masks.csv", index=False)
        data_diagnostics(data, figure_dir)
        if cli.paper_exports:
            from .qugs_hellbridge_paper_exports import export_inputs

            export_inputs(data, figure_dir, Normalizer.fit(data.raw[data.part("fit")]))
        print(f"{data.name} | {data.group} | input={data.raw.shape} | {data.fs} Hz", flush=True)
        print(data.manifest.groupby(["split", "label"]).size().to_string(), flush=True)
    print("DATA_FIGURES_READY", flush=True)
    if cli.data_only:
        return
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    source = None
    if set(cli.models) - {"timesnet_native", "relative_energy", "pca_spe", "cnn_ae_1d"}:
        script = cli.baseline_dir / "run_hellbridge_source_baselines.py" if cli.baseline_dir else None
        if script is None or not script.is_file():
            raise FileNotFoundError(f"Baseline source file: {script}")
        sys.path.insert(0, str(cli.baseline_dir.resolve()))
        source = importlib.import_module("run_hellbridge_source_baselines")
    collect_results(cli, datasets, source)
    if cli.paper_exports:
        from .qugs_hellbridge_paper_exports import export_curves, save_paired_tables

        print("Exporting paper-ready numerical curves and paired differences", flush=True)
        save_paired_tables(cli.out, METRICS)
        export_curves(cli.out, NAMES)
    print(f"QUGS_HELLBRIDGE_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
