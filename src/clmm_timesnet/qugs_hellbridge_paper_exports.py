"""Export numerical inputs for QUGS–HellBridge manuscript figures."""

import csv
import gzip

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve


def export_inputs(dataset, output, normalizer):
    test = dataset.manifest.loc[dataset.manifest.split.eq("test")].reset_index(drop=True)
    values = dataset.raw[dataset.part("test")]
    normalized = normalizer.transform(values)
    names = np.asarray(dataset.channels)
    points = values.shape[-1]
    index = np.arange(points)
    exemplar_rows = []
    for label in (0, 1):
        row = np.flatnonzero(test.label.to_numpy() == label)[0]
        record = test.iloc[row]
        exemplar_rows.append(pd.DataFrame(dict(
            sample_id=record.sample_id, record_id=record.record_id, state=record.state, label=label,
            channel=np.repeat(names, points), point=np.tile(index, len(names)),
            time_from_window_start_s=np.tile(index / dataset.fs, len(names)),
            detrended_acceleration=values[row].ravel(), standardized_input=normalized[row].ravel(),
        )))
    pd.concat(exemplar_rows, ignore_index=True).to_csv(output / "waveform_examples.csv.gz", index=False)
    pd.DataFrame(dict(channel=names, fit_mean=normalizer.mean.ravel(), fit_scale=normalizer.scale.ravel())).to_csv(
        output / "healthy_fit_normalization.csv", index=False)

    energy = test.loc[test.index.repeat(len(names)), ["sample_id", "record_id", "state", "label"]].reset_index(drop=True)
    energy["channel"] = np.tile(names, len(values))
    energy["detrended_mean_square"] = np.mean(values.astype(np.float64) ** 2, axis=-1).ravel()
    energy["standardized_mean_square"] = np.mean(normalized.astype(np.float64) ** 2, axis=-1).ravel()
    energy.to_csv(output / "energy_by_window_and_channel.csv.gz", index=False)

    frequencies, spectra = welch(values, fs=dataset.fs, nperseg=256, axis=-1)
    psd_rows = []
    groups = [("class", str(label), np.flatnonzero(test.label.to_numpy() == label)) for label in (0, 1)]
    groups += [("state", state, ids) for state, ids in test.groupby("state").indices.items()]
    for kind, group, ids in groups:
        psd_rows.append(pd.DataFrame(dict(
            group_type=kind, group=group, windows=len(ids), channel=np.repeat(names, len(frequencies)),
            frequency_hz=np.tile(frequencies, len(names)), mean_psd=spectra[ids].mean(axis=0).ravel(),
        )))
    pd.concat(psd_rows, ignore_index=True).to_csv(output / "welch_psd_by_channel.csv.gz", index=False)


def save_paired_tables(root, metrics):
    table = pd.read_csv(root / "impact_all_policies.csv")
    mask_keys = ["dataset", "seed", "method", "policy", "condition", "replicate"]
    if table.duplicated(mask_keys).any():
        raise ValueError("Duplicate model/seed/mask rows in benchmark result")
    table = table.groupby(mask_keys[:-1], as_index=False)[list(metrics)].mean()
    join_keys = ["dataset", "seed", "method", "policy"]
    clean = table.loc[table.condition.eq("clean"), join_keys + list(metrics)]
    deltas = table.merge(clean, on=join_keys, suffixes=("", "_clean"), validate="many_to_one")
    keep = [*join_keys, "condition"]
    for metric in metrics:
        deltas[f"delta_{metric}"] = deltas[metric] - deltas[f"{metric}_clean"]
        keep.append(f"delta_{metric}")
    deltas[keep].to_csv(root / "performance_delta_from_clean_by_seed.csv", index=False)

    join_keys = ["dataset", "seed", "policy", "condition"]
    baseline = table.loc[table.method.eq("timesnet_native"), join_keys + list(metrics)]
    if not baseline.empty:
        paired = table.loc[table.method.ne("timesnet_native")].merge(
            baseline, on=join_keys, suffixes=("", "_timesnet"), validate="many_to_one")
        keep = [*join_keys, "method"]
        for metric in metrics:
            paired[f"delta_{metric}"] = paired[metric] - paired[f"{metric}_timesnet"]
            keep.append(f"delta_{metric}")
        paired[keep].to_csv(root / "paired_delta_vs_timesnet_by_seed.csv", index=False)


def export_curves(root, model_names):
    paths = sorted(root.glob("seed_*/*/*/scores.csv.gz"))
    if not paths:
        raise FileNotFoundError("No per-window scores to export")
    state_rows = []
    curve_keys = ["dataset", "seed", "method", "condition", "replicate"]
    with gzip.open(root / "roc_points_native.csv.gz", "wt", newline="", encoding="utf-8") as roc_stream, \
         gzip.open(root / "pr_points_native.csv.gz", "wt", newline="", encoding="utf-8") as pr_stream:
        roc, pr = csv.writer(roc_stream), csv.writer(pr_stream)
        roc.writerow(curve_keys + ["point_index", "fpr", "tpr", "threshold"])
        pr.writerow(curve_keys + ["point_index", "precision", "recall", "threshold"])
        for path in paths:
            dataset = path.parents[1].name
            seed = int(path.parents[2].name.removeprefix("seed_"))
            frame = pd.read_csv(path)
            methods = [name for name in model_names if name in frame]
            for (condition, replicate), windows in frame.loc[frame.split.eq("test")].groupby(["condition", "replicate"]):
                labels = windows.label.to_numpy()
                healthy = labels == 0
                groups = windows.loc[windows.label.eq(1), "state"].unique()
                for method in methods:
                    prefix = (dataset, seed, method, condition, replicate)
                    scores = windows[method].to_numpy()
                    fpr, tpr, threshold = roc_curve(labels, scores, drop_intermediate=False)
                    roc.writerows((*prefix, i, x, y, t) for i, (x, y, t) in enumerate(zip(fpr, tpr, threshold, strict=True)))
                    precision, recall, threshold = precision_recall_curve(labels, scores)
                    threshold = [*threshold, ""]
                    pr.writerows((*prefix, i, p, r, t) for i, (p, r, t) in enumerate(zip(precision, recall, threshold, strict=True)))
                    for state in groups:
                        cases = windows.state.eq(state).to_numpy() & ~healthy
                        subset = healthy | cases
                        state_rows.append((*prefix, state, int(healthy.sum()), int(cases.sum()),
                                           roc_auc_score(labels[subset], scores[subset])))
    pd.DataFrame(state_rows, columns=curve_keys + ["damage_state", "n_healthy", "n_damage", "auc"]).to_csv(
        root / "native_auc_by_damage_state.csv", index=False)
