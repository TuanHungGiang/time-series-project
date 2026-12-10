"""Compare archived Z24 LSTM scores with zero-reconstruction energy on identical masks."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clmm_timesnet.data.hellbridge import Normalizer
from clmm_timesnet.mask_pair_block import cases
from clmm_timesnet.data.z24 import load_manifest, split_training_windows, stable_sensor_map
from clmm_timesnet.metrics import recall_at_fpr
from clmm_timesnet.timesnet_native_1024 import load_z24, subset

RATES = ("sensor_0.30", "sensor_0.50")
REPLICATES = set(range(300, 305))
KEY = ["split", "record_id", "condition", "replicate"]
MASK_KEY = ["split", "mask_key", "condition", "replicate"]
OLD = "lstm_ae"
NEW = "lstm_ae_observed_control"
ENERGY = ("energy_observed", "energy_zero_filled")
METHODS = (OLD, NEW, *ENERGY)


def read_run(path, model, score_names):
    """Read one Z24 scores file and its companion masks.csv from a run or ZIP."""
    if path.is_dir():
        def search(name):
            return sorted(path.rglob(name))

        def load(member):
            return pd.read_csv(member, dtype={"record_id": str, "mask_key": str})

        def companion(member):
            return member.parent / "masks.csv"

        return find_pair(search, load, companion, model, score_names)
    if path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as zip_file:
            names = zip_file.namelist()

            def search(name):
                return sorted(Path(item) for item in names if Path(item).name == name)

            def load(member):
                return pd.read_csv(BytesIO(zip_file.read(member.as_posix())),
                                   compression="gzip" if member.suffix == ".gz" else None,
                                   dtype={"record_id": str, "mask_key": str})

            return find_pair(search, load, lambda member: member.parent / "masks.csv", model, score_names)
    raise FileNotFoundError(f"Give the result directory or ZIP, found {path}")


def find_pair(search, load, companion, model, names):
    candidates = []
    for name in names:
        for entry in search(name):
            scores = load(entry)
            if model not in scores or not set(KEY + ["group", "label"]).issubset(scores.columns):
                continue
            scores = scores.loc[scores.group.astype(str).str.fullmatch(r"\d{2}/(?:AVT|FVT)")]
            if scores.empty:
                continue
            masks = load(companion(entry))
            candidates.append((entry, scores.copy(), masks))
        if candidates:
            break
    if len(candidates) != 1:
        raise ValueError(f"Expected one archived Z24 score table for {model}; found {[str(x[0]) for x in candidates]}")
    entry, scores, masks = candidates[0]
    print(f"{model}: {entry}", flush=True)
    return scores, masks


def pair_test(old, new, old_masks, new_masks):
    def scores_at_test(frame, value):
        selected = frame.loc[frame.split.eq("test") & frame.condition.isin(RATES), KEY + ["label", "group", value]]
        if selected.duplicated(KEY).any() or not np.isfinite(selected[value]).all():
            raise ValueError(f"Invalid archived test scores for {value}")
        return selected.set_index(KEY).sort_index()

    a, b = scores_at_test(old, OLD), scores_at_test(new, NEW)
    if not a.index.equals(b.index) or not a[["label", "group"]].equals(b[["label", "group"]]):
        raise ValueError("Archived runs differ in records or labels")
    for loss, group in a.reset_index().groupby("condition"):
        if set(group.replicate) != REPLICATES or len(group) != 5 * 132:
            raise ValueError(f"Incomplete 5-mask test set at {loss}")
        counts = group.groupby(["replicate", "label"]).size().unstack(fill_value=0)
        if not (counts[0].eq(6) & counts[1].eq(126)).all():
            raise ValueError(f"Unexpected class counts at {loss}")
    if set(a.index.get_level_values("condition")) != set(RATES):
        raise ValueError("Missing 30% or 50% loss")
    joined = a.join(b[[NEW]]).reset_index()
    cols = ["group", "channels", "kept_indices"]

    def masks_at_test(frame):
        rows = frame.loc[frame.split.eq("test") & frame.condition.isin(RATES), MASK_KEY + cols].copy()
        rows["kept_indices"] = rows.kept_indices.astype(str).map(lambda x: " ".join(x.split()))
        if rows.duplicated(MASK_KEY).any():
            raise ValueError("Duplicate mask keys")
        return rows.set_index(MASK_KEY).sort_index()

    ma, mb = masks_at_test(old_masks), masks_at_test(new_masks)
    if not ma.equals(mb):
        raise ValueError("Kept channels differ between archived runs (matching replicate IDs alone is not enough)")
    masks = ma.reset_index().rename(columns={"mask_key": "record_id", "group": "mask_group"})
    joined = joined.merge(masks, on=KEY, validate="one_to_one")
    if len(joined) != len(a) or not joined.group.eq(joined.mask_group).all():
        raise ValueError("Saved masks do not cover every paired record")
    return joined.drop(columns="mask_group")


def energy_scores(manifest, paired):
    channels = stable_sensor_map(manifest)
    records = manifest.set_index("record_id", verify_integrity=True)

    def windows(row, names):
        return load_z24(Path(row.path), names)

    cache, reference = {}, {}
    for key, names in channels.items():
        group = manifest.loc[manifest.setup.eq(key[0]) & manifest.excitation.eq(key[1])]
        train = group.loc[group.split.eq("train")]
        fit, ref = split_training_windows([windows(r, names) for r in train.itertuples()])
        scaler = Normalizer.fit(subset(fit, 8))
        healthy = np.log1p(np.square(scaler.transform(subset(ref, 8)).astype(np.float64)).mean(axis=(1, 2)))
        median = np.median(healthy)
        scale = max(1.4826 * np.median(np.abs(healthy - median)), .25 * healthy.std(), 1e-4)
        reference[f"{key[0]:02d}/{key[1].upper()}"] = (median, scale)
        needed = set(paired.record_id)
        selected = group.loc[group.record_id.isin(needed) | group.split.eq("val")]
        for row in selected.itertuples():
            x = scaler.transform(subset(windows(row, names), 8)).astype(np.float64)
            cache[row.record_id] = np.square(x).mean(axis=-1)
    validation = manifest.loc[manifest.split.eq("val")]
    if set(validation.label) != {0, 1}:
        raise ValueError("Cannot orient energy from clean validation")
    # Fit only the score direction on clean validation, then lock it for both loss levels.
    def record_energy(power, divisor, group):
        median, scale = reference[group]
        return np.median((np.log1p(power / divisor) - median) / scale)

    val_energy = np.array([
        record_energy(cache[r.record_id].sum(axis=1), cache[r.record_id].shape[1],
                      f"{r.setup:02d}/{r.excitation.upper()}")
        for r in validation.itertuples()
    ])
    direction = -1 if roc_auc_score(validation.label, val_energy) < .5 else 1

    values = []
    for row in paired.itertuples():
        rec = records.loc[row.record_id]
        if (row.split not in ("val", "test") or rec.split != row.split or rec.label != row.label
                or f"{rec.setup:02d}/{rec.excitation.upper()}" != row.group):
            raise ValueError(f"Raw manifest disagrees with saved record {row.record_id}")
        full = cache[row.record_id]
        kept = np.array([int(i) for i in row.kept_indices.split()], dtype=int)
        # In the native score exporter, channels is the size of the boolean mask,
        # i.e. all inputs. Only kept_indices encodes the surviving sensors.
        expected = next(mask for condition, rep, mask in cases(full.shape[1], row.record_id, (row.replicate,))
                        if condition == row.condition and rep == row.replicate)
        if row.channels != full.shape[1] or not np.array_equal(kept, np.flatnonzero(expected)):
            raise ValueError(f"Invalid saved mask for {row.record_id}/{row.condition}/{row.replicate}: "
                             f"channels={row.channels}, kept={kept.tolist()}, "
                             f"expected={np.flatnonzero(expected).tolist()}")
        sums = full[:, kept].sum(axis=1)
        values.append((direction * record_energy(sums, len(kept), row.group),
                       direction * record_energy(sums, full.shape[1], row.group)))
    paired[list(ENERGY)] = np.asarray(values)
    return paired, direction


def diagnose(frame, out):
    metric_rows, pair_rows = [], []

    def credit(y, x):
        gap = x[y == 1, None] - x[y == 0][None, :]
        return np.where(gap > 0, 1.0, np.where(gap == 0, .5, 0.0))

    for (condition, replicate), group in frame.groupby(["condition", "replicate"]):
        y = group.label.to_numpy()
        scores = {name: group[name].to_numpy() for name in METHODS}
        correct = {name: credit(y, x) for name, x in scores.items()}
        for name, x in scores.items():
            metric_rows.append(dict(condition=condition, replicate=replicate, method=name,
                                    auc=roc_auc_score(y, x), recall_fpr_zero=recall_at_fpr(y, x, 0.0)))
        for model in (OLD, NEW):
            for energy in ENERGY:
                a, b = correct[model], correct[energy]
                pair_rows.append(dict(condition=condition, replicate=replicate, model=model, energy=energy,
                                      spearman=spearmanr(scores[model], scores[energy]).statistic,
                                      auc_gain_vs_energy=float((a - b).mean()), pairs=a.size,
                                      model_correct_energy_wrong=int(((a == 1) & (b == 0)).sum()),
                                      energy_correct_model_wrong=int(((a == 0) & (b == 1)).sum()),
                                      tie_in_either=int(((a == .5) | (b == .5)).sum())))
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "paired_record_scores.csv.gz", index=False)
    metrics = pd.DataFrame(metric_rows)
    pairs = pd.DataFrame(pair_rows)
    metrics.to_csv(out / "metrics_by_mask.csv", index=False)
    pairs.to_csv(out / "ranking_pairs_by_mask.csv", index=False)
    metrics.groupby(["condition", "method"], as_index=False)[["auc", "recall_fpr_zero"]].mean().to_csv(
        out / "summary_30_50.csv", index=False
    )
    pairs.groupby(["condition", "model", "energy"], as_index=False)[list(pairs.columns[4:])].mean().to_csv(
        out / "ranking_pairs_mean_30_50.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("z24-root", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("old-run", "new-run", "regenerated-run"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.regenerated_run is not None:
        if args.old_run is not None or args.new_run is not None:
            parser.error("Use either --regenerated-run or both archived run arguments")
        old, ma = read_run(args.regenerated_run, OLD, ("regenerated_lstm_scores.csv.gz",))
        new, mb = old, ma
    elif args.old_run is not None and args.new_run is not None:
        old, ma = read_run(args.old_run, OLD, ("scores.csv.gz",))
        new, mb = read_run(args.new_run, NEW, ("scores.csv.gz", "z24_record_scores.csv.gz"))
    else:
        parser.error("Provide --regenerated-run or both --old-run and --new-run")

    paired = pair_test(old, new, ma, mb)
    if args.regenerated_run is None:
        # Check identifier coverage and score polarity against the archived 1-seed baseline.
        for loss, expected in zip(RATES, (.865079, .882540), strict=True):
            raw = paired.loc[paired.condition.eq(loss)]
            auc = np.mean([roc_auc_score(g.label, g[OLD]) for _, g in raw.groupby("replicate")])
            if abs(auc - expected) > 1e-5:
                raise ValueError(f"Old LSTM-AE does not reproduce archived seed 20270905 AUROC at {loss}: {auc:.6f}")
    manifest = load_manifest(args.z24_root).assign(record_id=lambda data: data.record_id.astype(str))
    scored, direction = energy_scores(manifest, paired)
    diagnose(scored, args.output_dir)
    print(f"Energy direction from clean validation: {'upper' if direction > 0 else 'lower'}", flush=True)


if __name__ == "__main__":
    main()
