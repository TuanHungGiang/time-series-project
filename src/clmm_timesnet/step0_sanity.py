"""Step 0 sanity checks before the mask-robust scoring protocol.

0a  (``whitening``, GPU): score the CLMM diagonal and whitened residual heads with an
    empty mask. The existing head returns the adapter-MSE score whenever no sensor is
    missing, so its clean AUC was never a whitening AUC. This runner fits the residual
    metric for the full mask too and leaves every masked condition unchanged.
0b  (``pca``, CPU): audit the HellBridge PCA-SPE recall drop. Per mask it reports the
    healthy score level, the fill value, the share of residual energy carried by the
    removed axes, and an observed-axes-only SPE variant under both threshold policies.
0c  (``retrain``, GPU): retrain the HellBridge CLMM on the sensors a mask retains and
    compare it, mask by mask, with the all-sensor model scored under that mask. The
    retrained model is a reference for this model class, not a bound on information.

Both subcommands only read the healthy development split for thresholds. No
detector, threshold or variant is chosen from test windows.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WHITENED_HEADS = ("clmm_diagonal_residual", "clmm_whitened_residual")
REPORT_METHODS = ("timesnet_native", "adapter_mse", "clmm_gain_old", *WHITENED_HEADS)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_provenance(out, **protocol):
    out.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    (out / "git_commit.txt").write_text(commit + "\n", encoding="utf-8")
    (out / "protocol.json").write_text(json.dumps(dict(git_commit=commit, **protocol), indent=2), encoding="utf-8")


# ---------------------------------------------------------------- 0a: empty-mask whitening

def whitening_classes():
    """Build the audit classes lazily so the CPU-only PCA check does not import torch."""
    import torch

    from .hellbridge_spectral_kaggle import SpectralGainAudit, residual_energies, scoring_methods
    from .whitening_two_bridges_kaggle import Z24WhiteningAudit

    class FullMaskWhitening(SpectralGainAudit):
        """Fit and apply the residual metric for the empty mask as well.

        Masked conditions are untouched. With no missing sensor the gain bonus is zero,
        so the clean score is the calibrated energy alone, which is the masked formula
        evaluated at an empty mask.
        """

        def components(self, values, mask):
            parts = super().components(values, mask)
            if self.residual_whitening and parts[6] is None:
                predicted, _ = self.predict_observed(values, mask, enabled=False)
                parts = (*parts[:6], values[:, mask] - predicted)
            return parts

        def matched_reference(self, kept, mask):
            reference = super().matched_reference(kept, mask)
            key = tuple(bool(k) for k in kept)
            if self.residual_whitening and all(key) and key not in self.residual_references:
                traces = [self.components(chunk, mask) for chunk in self.healthy.split(self.detector.batch_size)]
                self.matched_residual_reference(key, mask, traces)
            return reference

        @torch.no_grad()
        def scores(self, data, kept):
            result = super().scores(data, kept)
            kept = np.asarray(kept, dtype=bool)
            if not self.residual_whitening or not kept.all():
                return result
            whitening, ref_center, ref_scale = self.residual_references[tuple(bool(k) for k in kept)]
            device = self.detector.device
            values = torch.as_tensor(data, device=device)
            mask = torch.as_tensor(kept, device=device)
            energies = []
            for chunk in values.split(self.detector.batch_size):
                predicted, _ = self.predict_observed(chunk, mask, enabled=False)
                energies.append(residual_energies(chunk[:, mask] - predicted, whitening).cpu().numpy())
            calibrated = (np.concatenate(energies) - ref_center) / ref_scale
            columns = list(scoring_methods(self.segment_consensus, self.residual_whitening))
            result = result.copy()
            # residual_energies returns (diagonal, whitened) in this order.
            for position, method in enumerate(WHITENED_HEADS):
                result[:, columns.index(method)] = calibrated[:, position]
            return result

    class Z24FullMaskWhitening(Z24WhiteningAudit, FullMaskWhitening):
        pass

    return FullMaskWhitening, Z24FullMaskWhitening


def run_whitening_hellbridge(h5, out, device, seed):
    from .hellbridge_spectral_kaggle import MASKS, scoring_methods, write_calibration_reports
    from .mask_pair_block import evaluate, run_hellbridge

    audit, _ = whitening_classes()
    args = argparse.Namespace(hell_h5=h5, seed=seed, epochs=5, adapter_epochs=8, batch_size=8, strength=.50,
                              gain_weight=.25, replicates=MASKS, layer_probe=False, train_log=[], reference_log=[],
                              segment_consensus=True, residual_whitening=True)
    methods = scoring_methods(True, True)
    rows, masks, fits = run_hellbridge(args, device, out, make_block=audit)
    metrics = evaluate("HellBridge", rows, masks, fits, out, methods=methods)
    write_calibration_reports(out / "scores.csv.gz", out, methods, WHITENED_HEADS[-1])
    return metrics


def run_whitening_z24(root, out, device, seed):
    from .mask_pair_block import evaluate, run_z24
    from .whitening_two_bridges_kaggle import MASKS, METHODS, orient_z24

    _, audit = whitening_classes()
    args = argparse.Namespace(
        z24_root=root, seed=seed, epochs=5, adapter_epochs=8, batch_size=8, z24_windows=8,
        strength=.50, gain_weight=.25, replicates=MASKS, layer_probe=False, train_log=[], reference_log=[],
        segment_consensus=False, residual_whitening=True,
    )
    rows, masks, fits = run_z24(args, device, make_block=audit)
    sign = orient_z24(rows)
    metrics = evaluate("Z24", rows, masks, fits, out, methods=METHODS, share_native_direction=True)
    (out / "score_tail.txt").write_text("upper\n" if sign == 1 else "lower\n", encoding="utf-8")
    return metrics


def summarize_whitening(metrics, dataset, seed, reference_auc):
    """AUC by condition and head; AUC does not depend on the threshold policy."""
    table = metrics.loc[metrics.policy.eq(metrics.policy.iloc[0]) & metrics.method.isin(REPORT_METHODS)]
    summary = table.groupby(["condition", "method"]).auc.agg(["mean", "std", "count"]).reset_index()
    summary.insert(0, "dataset", dataset)
    summary.insert(1, "seed", seed)
    auc = summary.set_index(["condition", "method"])["mean"]
    clean = {m: auc.get(("clean", m), np.nan) for m in REPORT_METHODS}
    checks = dict(
        dataset=dataset, seed=seed,
        # The old clean whitening value is the adapter-MSE clean value by construction.
        legacy_clean_auc=clean["adapter_mse"],
        diagonal_clean_auc=clean[WHITENED_HEADS[0]], whitened_clean_auc=clean[WHITENED_HEADS[1]],
        whitened_10_auc=auc.get(("sensor_0.10", WHITENED_HEADS[1]), np.nan),
        reference_clean_auc=reference_auc,
    )
    checks["delta_10_vs_legacy_clean"] = checks["whitened_10_auc"] - checks["legacy_clean_auc"]
    checks["delta_10_vs_whitened_clean"] = checks["whitened_10_auc"] - checks["whitened_clean_auc"]
    if reference_auc is not None:
        checks["pass_whitened_clean_ge_reference"] = bool(checks["whitened_clean_auc"] >= reference_auc - 1e-12)
    return summary, checks


def whitening_main(cli):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not cli.allow_cpu:
        raise RuntimeError("Enable a GPU accelerator, or pass --allow-cpu for a slow run")
    torch.set_num_threads(2)
    out = cli.out
    write_provenance(out, step="0a", seeds=cli.seeds, datasets=cli.datasets, device=str(device),
                     z24_reference_clean_auc=cli.z24_reference_auc,
                     change="whitened and diagonal residual heads also fitted for the empty mask; masked conditions unchanged",
                     masks="unchanged from whitening_two_bridges_kaggle (replicates 300-304; Z24 keyed by record)")
    summaries, checks = [], []
    for seed in cli.seeds:
        for dataset in cli.datasets:
            target = out / f"seed_{seed}" / dataset
            if (target / "metrics_by_mask.csv").is_file():
                print(f"Reusing {target}", flush=True)
                metrics = pd.read_csv(target / "metrics_by_mask.csv")
            else:
                target.mkdir(parents=True, exist_ok=True)
                print(f"=== 0a {dataset} seed={seed} device={device} ===", flush=True)
                metrics = (run_whitening_z24(cli.z24_root, target, device, seed) if dataset == "Z24"
                           else run_whitening_hellbridge(cli.hell_h5, target, device, seed))
            reference = cli.z24_reference_auc if dataset == "Z24" else None
            summary, check = summarize_whitening(metrics, dataset, seed, reference)
            summaries.append(summary)
            checks.append(check)
            pd.concat(summaries).to_csv(out / "auc_by_condition.csv", index=False)
            pd.DataFrame(checks).to_csv(out / "empty_mask_checks.csv", index=False)
    print(pd.DataFrame(checks).round(4).to_string(index=False), flush=True)
    print(f"STEP0A_COMPLETE {out}", flush=True)


# ---------------------------------------------------------------- 0c: retrain on the retained sensors

HELL_GROUP = "P2_NM_Z"
RETRAIN_METHODS = ("timesnet_native", "adapter_mse", *WHITENED_HEADS)
# Fixed before the run. share = (retrained - masked) / (clean - masked), mean over masks.
RETRAIN_RULE = dict(primary_method=WHITENED_HEADS[1], primary_rate=0.50,
                    method_direction_if_share_ge=0.50, limits_direction_if_share_le=0.20)


def hellbridge_development(h5, out, regime=HELL_GROUP):
    """The windows and healthy development split of mask_pair_block.run_hellbridge.

    Other regimes reuse the same profile, split seed and 40 vertical AL channels.
    """
    from .data.hellbridge import development_split
    from .data.prepare_hellbridge import main as prepare_hellbridge
    from .timesnet_native_1024 import load_hellbridge

    split = out / ("split" if regime == HELL_GROUP else f"split_{regime}")
    prepare_hellbridge(["--h5", str(h5), "--output-dir", str(split), "--profile", "svendsen2022",
                        "--regime", regime, "--seed", "20261113", "--strict-paper-counts"])
    manifest = pd.read_csv(split / "sample_manifest.csv").sort_values(["record_id", "start"]).reset_index(drop=True)
    fit, cal, test = development_split(manifest)
    fit_blocks = fit.reshape(-1, 6)
    ref, fit = fit_blocks[:, -1], fit_blocks[:, :-1].ravel()
    return manifest, load_hellbridge(h5, manifest), fit, ref, cal, test


def retained_mask(channels, rate, rep):
    from .mask_pair_block import cases

    condition = f"sensor_{rate:.2f}"
    for name, replicate, kept in cases(channels, HELL_GROUP, [rep]):
        if name == condition and replicate == rep:
            return kept
    raise ValueError(f"No mask for rate={rate} replicate={rep}")


def run_retrained(data, kept, out, device, seed):
    """Train every CLMM part on the retained sensors only, then score with no missing sensor."""
    from .hellbridge_spectral_kaggle import scoring_methods
    from .mask_pair_block import evaluate, save_cases

    manifest, raw, fit, ref, cal, test = data
    audit, _ = whitening_classes()
    sub = np.flatnonzero(kept)
    args = argparse.Namespace(hell_h5=None, seed=seed, epochs=5, adapter_epochs=8, batch_size=8, strength=.50,
                              gain_weight=.25, replicates=(), layer_probe=False, train_log=[], reference_log=[],
                              segment_consensus=True, residual_whitening=True)
    fits = [dict(group=HELL_GROUP, seed=seed, channels=[f"AL{i + 1:02d}/z" for i in sub],
                 fit_windows=len(fit), reference_windows=len(ref),
                 fit_ids=manifest.loc[fit].sample_id.to_list(), reference_ids=manifest.loc[ref].sample_id.to_list())]
    block = audit(raw[fit][:, sub], raw[ref][:, sub], seed, args, device, HELL_GROUP)
    rows, masks = [], []
    for role, ids in (("val", cal), ("test", test)):
        save_cases(block, raw[ids][:, sub], manifest.loc[ids].assign(split=role), HELL_GROUP, args, rows, masks,
                   HELL_GROUP, clean_only=True)
    return evaluate("HellBridge", rows, masks, fits, out, methods=scoring_methods(True, True))


def check_full_run(full_dir, data, rates, reps):
    """The comparator must use the same development windows and masks as the retrained models."""
    manifest, raw, fit, ref, _, _ = data
    groups = json.loads((full_dir / "fit_groups.json").read_text(encoding="utf-8"))[0]
    if groups["fit_ids"] != manifest.loc[fit].sample_id.to_list() or \
            groups["reference_ids"] != manifest.loc[ref].sample_id.to_list():
        raise RuntimeError("Full-sensor run used different development windows")
    saved = pd.read_csv(full_dir / "masks.csv")
    for rate in rates:
        for rep in reps:
            kept = retained_mask(raw.shape[1], rate, rep)
            listed = set(saved.loc[saved.condition.eq(f"sensor_{rate:.2f}") & saved.replicate.eq(rep)].kept_indices)
            if listed != {" ".join(map(str, np.flatnonzero(kept)))}:
                raise RuntimeError(f"Mask mismatch for rate={rate} replicate={rep}")


def retrain_tables(full, retrained, seed):
    """Pair each retrained model with the full-sensor model under the same mask."""
    keep = ["method", "auc", "recall_low_fpr", "recall", "fpr"]
    policy = full.policy.eq("masked_q90") & full.method.isin(RETRAIN_METHODS)
    clean = full.loc[policy & full.condition.eq("clean")].set_index("method")
    rows = []
    for (rate, rep), table in retrained.items():
        new = table.loc[table.policy.eq("masked_q90") & table.method.isin(RETRAIN_METHODS), keep].set_index("method")
        old = full.loc[policy & full.condition.eq(f"sensor_{rate:.2f}") & full.replicate.eq(rep), keep].set_index("method")
        for method in RETRAIN_METHODS:
            row = dict(seed=seed, rate=rate, replicate=rep, method=method)
            for field in keep[1:]:
                row[f"{field}_clean"] = clean.loc[method, field]
                row[f"{field}_masked"] = old.loc[method, field]
                row[f"{field}_retrained"] = new.loc[method, field]
            row["delta_auc_retrained_minus_masked"] = row["auc_retrained"] - row["auc_masked"]
            lost = row["auc_clean"] - row["auc_masked"]
            row["recovered_share"] = row["delta_auc_retrained_minus_masked"] / lost if abs(lost) > 1e-9 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def verdict(share):
    return ("method" if share >= RETRAIN_RULE["method_direction_if_share_ge"] else
            "limits" if share <= RETRAIN_RULE["limits_direction_if_share_le"] else "ambiguous")


def retrain_summary(paired, out):
    """Summaries over seeds and masks.

    ``recovered_share`` in the by-mask table is a per-mask ratio and was averaged in the
    pre-registered rule. A mask whose loss is near zero or negative makes that mean
    meaningless, so the pre-registered verdict is printed but labelled invalid. The post-hoc
    statistic, added after the first results were seen, is the ratio of mean recovered AUC to
    mean lost AUC. Both are kept in the output.
    """
    out.mkdir(parents=True, exist_ok=True)
    keys = ["rate", "method"]
    fields = ["auc_clean", "auc_masked", "auc_retrained", "delta_auc_retrained_minus_masked",
              "recall_masked", "recall_retrained", "fpr_masked", "fpr_retrained"]
    group = paired.groupby(keys)
    summary = group[fields].mean()
    summary["preregistered_mean_of_ratios"] = group.recovered_share.mean()
    summary["posthoc_ratio_of_means"] = summary.delta_auc_retrained_minus_masked / (summary.auc_clean - summary.auc_masked)
    summary["delta_min"] = group.delta_auc_retrained_minus_masked.min()
    summary["delta_max"] = group.delta_auc_retrained_minus_masked.max()
    summary["positive_pairs"] = group.delta_auc_retrained_minus_masked.apply(lambda d: int((d > 0).sum()))
    summary["pairs"] = group.size()
    summary["seeds"] = group.seed.nunique()
    summary = summary.reset_index()
    summary.to_csv(out / "retrain_summary.csv", index=False)
    # Seed-averaged view per mask separates subset effects from training noise.
    by_mask = paired.groupby([*keys, "replicate"])[["auc_clean", "auc_masked", "auc_retrained",
                                                    "delta_auc_retrained_minus_masked"]].agg(["mean", "min", "max"])
    by_mask.columns = ["_".join(c) for c in by_mask.columns]
    by_mask["seeds"] = paired.groupby([*keys, "replicate"]).seed.nunique()
    by_mask = by_mask.reset_index()
    by_mask.to_csv(out / "retrain_by_mask_over_seeds.csv", index=False)
    show = ["rate", "method", "auc_clean", "auc_masked", "auc_retrained", "delta_auc_retrained_minus_masked",
            "posthoc_ratio_of_means", "delta_min", "delta_max", "positive_pairs", "pairs", "seeds"]
    print(summary[show].round(4).to_string(index=False), flush=True)
    primary = by_mask.method.eq(RETRAIN_RULE["primary_method"]) & by_mask.rate.eq(RETRAIN_RULE["primary_rate"])
    print(by_mask.loc[primary].round(4).to_string(index=False), flush=True)
    row = summary.loc[summary.rate.eq(RETRAIN_RULE["primary_rate"]) & summary.method.eq(RETRAIN_RULE["primary_method"])]
    if len(row):
        old, new = float(row.preregistered_mean_of_ratios.iloc[0]), float(row.posthoc_ratio_of_means.iloc[0])
        print(f"Pre-registered rule (INVALID statistic, mean of per-mask ratios): {old:.3f} -> {verdict(old)}")
        print(f"Post-hoc ratio of means: {new:.3f} -> {verdict(new)}")
    return summary


def retrain_report_main(cli):
    files = sorted({f.resolve() for root in cli.inputs for f in root.rglob("retrain_vs_masked_by_mask.csv")
                    if cli.out.resolve() not in f.resolve().parents})
    if not files:
        raise FileNotFoundError("No retrain_vs_masked_by_mask.csv under the inputs")
    paired = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    key = ["seed", "rate", "replicate", "method"]
    if paired.duplicated(key).any():
        paired = paired.drop_duplicates(key)
        print("Dropped duplicate seed/rate/mask rows found in several inputs.")
    print("Inputs:", *files, sep="\n  ")
    cli.out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(cli.out / "retrain_vs_masked_by_mask.csv", index=False)
    (cli.out / "git_commit.txt").write_text(git_commit() + "\n", encoding="utf-8")
    retrain_summary(paired, cli.out)
    print(f"STEP0C_REPORT_COMPLETE {cli.out}", flush=True)


def retrain_main(cli):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not cli.allow_cpu:
        raise RuntimeError("Enable a GPU accelerator, or pass --allow-cpu for a slow run")
    torch.set_num_threads(2)
    out = cli.out
    write_provenance(
        out, step="0c", seeds=cli.seeds, rates=cli.rates, replicates=cli.replicates, device=str(device),
        question="How much AUC lost under sensor loss returns when CLMM is retrained on the retained sensors?",
        comparator="model trained on all 40 sensors, scored under the same mask (0a code, masked heads unchanged)",
        candidate="detector, adapter, references and whitening refitted on the retained sensors, scored with no missing sensor",
        split="unchanged: 50 healthy fit, 10 reference, 20 healthy calibration, 80 healthy and 640 damaged test windows",
        thresholds="masked_q90 on the 20 healthy calibration windows of the same mask; recall_low_fpr is a test-ROC diagnostic",
        decision_rule=RETRAIN_RULE,
    )
    pairs = []
    data = None
    for seed in cli.seeds:
        full_dir = out / f"seed_{seed}" / "full"
        if (full_dir / "metrics_by_mask.csv").is_file():
            print(f"Reusing {full_dir}", flush=True)
            full = pd.read_csv(full_dir / "metrics_by_mask.csv")
        else:
            full_dir.mkdir(parents=True, exist_ok=True)
            print(f"=== 0c full-sensor HellBridge seed={seed} ===", flush=True)
            full = run_whitening_hellbridge(cli.hell_h5, full_dir, device, seed)
        if data is None:
            data = hellbridge_development(cli.hell_h5, out)
        check_full_run(full_dir, data, cli.rates, cli.replicates)
        retrained = {}
        for rate in cli.rates:
            for rep in cli.replicates:
                target = out / f"seed_{seed}" / f"retrained_{rate:.2f}_r{rep}"
                if (target / "metrics_by_mask.csv").is_file():
                    print(f"Reusing {target}", flush=True)
                    retrained[rate, rep] = pd.read_csv(target / "metrics_by_mask.csv")
                    continue
                kept = retained_mask(data[1].shape[1], rate, rep)
                print(f"=== 0c retrain seed={seed} rate={rate:.2f} replicate={rep} sensors={int(kept.sum())} ===",
                      flush=True)
                target.mkdir(parents=True, exist_ok=True)
                retrained[rate, rep] = run_retrained(data, kept, target, device, seed)
                torch.cuda.empty_cache()
        pairs.append(retrain_tables(full, retrained, seed))
        paired = pd.concat(pairs, ignore_index=True)
        paired.to_csv(out / "retrain_vs_masked_by_mask.csv", index=False)
    retrain_summary(paired, out)
    print(f"STEP0C_COMPLETE {out}", flush=True)


# ---------------------------------------------------------------- 0b: PCA-SPE fill audit

def load_hellbridge_pca(h5_path, out):
    """Same split, roster and preprocessing as ``pca_sensor_loss_1024.hell_scores``."""
    import h5py
    from scipy.signal import detrend

    from .data.hellbridge import development_split
    from .data.prepare_hellbridge import main as prepare_hellbridge
    from .pca_sensor_loss_1024 import POINTS, hell_axes

    split = out / "hellbridge_split"
    prepare_hellbridge([
        "--h5", str(h5_path), "--output-dir", str(split), "--profile", "svendsen2022",
        "--regime", "P2_NM_Z", "--seed", "20261113", "--strict-paper-counts",
    ])
    manifest = pd.read_csv(split / "sample_manifest.csv").sort_values(["record_id", "start"]).reset_index(drop=True)
    fit, calibration, test = development_split(manifest)
    fit_blocks = fit.reshape(-1, 6)
    fit, reference = fit_blocks[:, :-1].ravel(), fit_blocks[:, -1]
    with h5py.File(h5_path, "r") as source:
        healthy = manifest.loc[fit, "record_id"].unique()
        axes = hell_axes(source[healthy[0]])
        if len(axes) != 90 or any(hell_axes(source[name]) != axes for name in manifest.record_id.unique()):
            raise ValueError("Unexpected or inconsistent HellBridge structural response channels")
        raw = np.empty((len(manifest), len(axes), POINTS), dtype=np.float32)
        for record, rows in manifest.groupby("record_id"):
            group = source[record]
            if int(group.attrs["sample_rate"]) != 100:
                raise ValueError(f"Unexpected sample rate {group.attrs['sample_rate']!r}")
            sample_idx = rows.start.to_numpy()[:, None] + np.arange(POINTS)
            for j, (field, sensor, axis) in enumerate(axes):
                full = np.asarray(group[field][sensor][axis], dtype=np.float32)
                raw[rows.index, j] = detrend(full[sample_idx], axis=-1, type="linear")
    idx = np.r_[calibration, test]
    meta = manifest.loc[idx, ["sample_id", "record_id", "state", "label"]].reset_index(drop=True)
    meta["split"] = np.where(np.arange(len(idx)) < len(calibration), "val", "test")
    return raw[fit], raw[reference], raw[idx], meta, axes


def residual_by_axis(detector, x, keep, chunk=64):
    """Mean squared PCA reconstruction residual per axis for zero-filled standardized windows."""
    out = np.empty((len(x), x.shape[1]), dtype=np.float64)
    for start in range(0, len(x), chunk):
        part = x[start:start + chunk].copy()
        part[:, ~keep] = 0.0
        flat = part.reshape(len(part), -1)
        reconstruction = detector.model.inverse_transform(detector.model.transform(flat))
        error = (flat - reconstruction).reshape(part.shape)
        out[start:start + chunk] = np.einsum("nct,nct->nc", error, error, dtype=np.float64) / x.shape[2]
    return out


def mask_trials(sites, present, rates, replicates):
    from .pca_sensor_loss_1024 import nested_keep

    for rate in rates:
        for replicate in (0,) if rate == 0 else range(1, replicates + 1):
            yield rate, replicate, nested_keep(sites, present, "HellBridge/P2_NM_Z", rate, replicate)


def policy_metrics(y, score, healthy_val, prefix):
    from sklearn.metrics import roc_auc_score

    from .metrics import threshold_from_healthy

    threshold = threshold_from_healthy(healthy_val, .95)
    pred = score >= threshold
    return {f"{prefix}_threshold": threshold,
            f"{prefix}_recall": float(pred[y == 1].mean()), f"{prefix}_fpr": float(pred[y == 0].mean()),
            "auc": float(roc_auc_score(y, score))}


def pca_fill_audit(detector, x, meta, axes, rates, replicates, verify=None):
    """Return per-mask, per-axis and dominance tables for one fitted PCA-SPE detector."""
    names = tuple(dict.fromkeys(sensor for _, sensor, _ in axes))
    sites = np.array([names.index(sensor) for _, sensor, _ in axes])
    fields = np.array([field for field, _, _ in axes])
    present = np.ones(len(axes), dtype=bool)
    is_val = meta.split.eq("val").to_numpy()
    is_test = ~is_val
    y = meta.label.to_numpy()[is_test]
    if (meta.label.to_numpy()[is_val] != 0).any():
        raise ValueError("Calibration windows must be healthy")

    clean_axis = residual_by_axis(detector, x, present)
    healthy_val_axis = clean_axis[is_val].mean(0)
    axis_share = healthy_val_axis / healthy_val_axis.sum()
    sensor_share = pd.Series(axis_share).groupby(sites).sum()
    dominant = int(sensor_share.idxmax())
    standardized_test_healthy = x[is_test][y == 0]
    axis_table = pd.DataFrame(dict(
        field=fields, sensor=[s for _, s, _ in axes], axis=[a for _, _, a in axes],
        fill_value_raw=detector.normalizer.mean.reshape(-1), fit_scale_raw=detector.normalizer.scale.reshape(-1),
        fill_value_standardized=0.0,
        test_healthy_mean_standardized=standardized_test_healthy.mean(axis=(0, 2)),
        test_healthy_std_standardized=standardized_test_healthy.std(axis=(0, 2)),
        clean_healthy_val_residual=healthy_val_axis, clean_residual_share=axis_share,
    ))
    sensor_table = pd.DataFrame(dict(sensor=[names[i] for i in sensor_share.index],
                                     field=[fields[sites == i][0] for i in sensor_share.index],
                                     axes=[int((sites == i).sum()) for i in sensor_share.index],
                                     clean_residual_share=sensor_share.to_numpy()))
    sensor_table = sensor_table.sort_values("clean_residual_share", ascending=False).reset_index(drop=True)

    clean_full = clean_obs = None
    rows = []
    for rate, replicate, keep in mask_trials(sites, present, rates, replicates):
        axis_residual = clean_axis if rate == 0 else residual_by_axis(detector, x, keep)
        full = detector.orient_neutral(axis_residual.sum(1) / len(axes))
        observed = detector.orient_neutral(axis_residual[:, keep].mean(1))
        if verify is not None:
            np.testing.assert_allclose(full, verify(keep), atol=.006, rtol=.001)
        if rate == 0:
            clean_full, clean_obs = full, observed
        dropped = sorted(set(sites) - set(sites[keep]))
        row = dict(loss=rate, replicate=replicate, dropped_sensors=len(dropped),
                   dropped_sensor_ids="|".join(names[i] for i in dropped),
                   dropped_acceleration_axes=int(((~keep) & (fields == "acceleration")).sum()),
                   dropped_strain_axes=int(((~keep) & (fields == "strain")).sum()),
                   dropped_clean_residual_share=float(axis_share[~keep].sum()),
                   dominant_sensor_dropped=bool(dominant in dropped),
                   masked_axis_residual_share_healthy=float(
                       (axis_residual[:, ~keep].sum(1) / axis_residual.sum(1))[is_val].mean()))
        for variant, score, clean in (("full_width", full, clean_full), ("observed_only", observed, clean_obs)):
            row[f"{variant}_healthy_val_mean"] = float(score[is_val].mean())
            row[f"{variant}_healthy_test_mean"] = float(score[is_test][y == 0].mean())
            row[f"{variant}_damage_test_mean"] = float(score[is_test][y == 1].mean())
            matched = policy_metrics(y, score[is_test], score[is_val], "mask_matched")
            frozen = policy_metrics(y, score[is_test], clean[is_val], "clean_frozen")
            row[f"{variant}_auc"] = matched.pop("auc")
            frozen.pop("auc")
            row.update({f"{variant}_{k}": v for k, v in {**matched, **frozen}.items()})
        rows.append(row)
    return pd.DataFrame(rows), axis_table, sensor_table, names[dominant]


def pca_main(cli):
    from threadpoolctl import threadpool_limits

    from .pca_sensor_loss_1024 import PCASPE, RATES, REPLICATES

    out = cli.out
    write_provenance(out, step="0b", input=str(cli.hell), detector="PCA-SPE, pca_sensor_loss_1024.PCASPE",
                     masks="pca_sensor_loss_1024.nested_keep, key HellBridge/P2_NM_Z, common to all windows",
                     rates=list(RATES), replicates=REPLICATES, threshold="healthy validation Q95 (higher), 20 windows",
                     variants=dict(full_width="existing score: zero fill, mean over all 90 axes",
                                   observed_only="same zero-filled reconstruction, residual averaged over kept axes"))
    with threadpool_limits(limits=cli.threads):
        fit, reference, evaluation, meta, axes = load_hellbridge_pca(cli.hell, out)
        detector = PCASPE(fit, reference)
        verify = detector.terms(evaluation)
        x = detector.normalizer.transform(evaluation)
        del fit, reference, evaluation
        masks, axis_table, sensor_table, dominant = pca_fill_audit(detector, x, meta, axes, RATES, REPLICATES, verify)
    masks.to_csv(out / "pca_hell_masks_audit.csv", index=False)
    axis_table.to_csv(out / "pca_hell_axis_fill_and_residual.csv", index=False)
    sensor_table.to_csv(out / "pca_hell_sensor_dominance.csv", index=False)
    columns = [c for c in masks if c.endswith(("_recall", "_fpr", "_auc", "_mean"))
               or c in ("dropped_clean_residual_share", "masked_axis_residual_share_healthy")]
    by_loss = masks.groupby("loss")[columns].mean()
    by_loss.to_csv(out / "pca_hell_by_loss.csv")
    by_dominant = masks.loc[masks.loss.gt(0)].groupby(["loss", "dominant_sensor_dropped"])[
        ["full_width_mask_matched_recall", "full_width_auc", "observed_only_mask_matched_recall"]
    ].agg(["mean", "count"])
    by_dominant.to_csv(out / "pca_hell_by_dominant_sensor.csv")
    print("Top sensors by clean healthy residual share:")
    print(sensor_table.head(10).round(4).to_string(index=False))
    print(f"Dominant sensor: {dominant}")
    show = ["full_width_auc", "full_width_mask_matched_recall", "full_width_clean_frozen_recall",
            "full_width_healthy_val_mean", "observed_only_auc", "observed_only_mask_matched_recall",
            "dropped_clean_residual_share"]
    print(by_loss[show].round(4).to_string())
    print(by_dominant.round(4).to_string())
    print(f"STEP0B_COMPLETE {out}", flush=True)


# ---------------------------------------------------------------- 0a follow-up: robustness report

def robustness_tables(auc):
    """Separate a general head advantage from robustness to sensor loss.

    ``auc`` is the long ``auc_by_condition.csv`` table. For each dataset, seed and
    condition it returns every head's AUC change from its own clean AUC, and the
    whitened-minus-diagonal gap with its change from the clean gap. A gap that stays
    constant under loss is a general scoring advantage, not loss robustness.
    """
    wide = auc.pivot_table(index=["dataset", "seed", "condition"], columns="method", values="mean")
    clean = wide.xs("clean", level="condition")
    delta = wide - clean.reindex(wide.index.droplevel("condition")).to_numpy()
    diagonal, whitened = WHITENED_HEADS
    by_seed = pd.concat([wide.add_prefix("auc_"), delta.add_prefix("delta_vs_clean_")], axis=1)
    by_seed["gap_whitened_minus_diagonal"] = wide[whitened] - wide[diagonal]
    by_seed["gap_change_vs_clean"] = delta[whitened] - delta[diagonal]
    by_seed = by_seed.reset_index()
    numeric = [c for c in by_seed if c not in ("dataset", "seed", "condition")]
    summary = by_seed.groupby(["dataset", "condition"])[numeric].agg(["mean", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "seeds", by_seed.groupby(["dataset", "condition"]).seed.nunique())
    return by_seed, summary.reset_index()


def report_main(cli):
    files = [path for root in cli.inputs for path in sorted(Path(root).rglob("auc_by_condition.csv"))]
    if not files:
        raise FileNotFoundError(f"No auc_by_condition.csv under {cli.inputs}")
    auc = pd.concat([pd.read_csv(path) for path in files]).drop_duplicates(["dataset", "seed", "condition", "method"])
    by_seed, summary = robustness_tables(auc)
    cli.out.mkdir(parents=True, exist_ok=True)
    by_seed.to_csv(cli.out / "robustness_by_seed.csv", index=False)
    summary.to_csv(cli.out / "robustness_summary.csv", index=False)
    (cli.out / "git_commit.txt").write_text(git_commit() + "\n", encoding="utf-8")
    show = ["dataset", "condition", "seeds", f"auc_{WHITENED_HEADS[1]}_mean", f"auc_{WHITENED_HEADS[0]}_mean",
            "gap_whitened_minus_diagonal_mean", "gap_whitened_minus_diagonal_min", "gap_whitened_minus_diagonal_max",
            "gap_change_vs_clean_mean", "gap_change_vs_clean_min", "gap_change_vs_clean_max"]
    print("Inputs:", *files, sep="\n  ")
    print(summary[show].round(4).to_string(index=False))
    print("gap_change_vs_clean > 0 means whitening loses less AUC than the diagonal head under that loss.")
    print(f"STEP0_REPORT_COMPLETE {cli.out}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    white = commands.add_parser("whitening", help="0a: CLMM whitening with an empty mask (GPU)")
    white.add_argument("--z24-root", type=Path, default=Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split"))
    white.add_argument("--hell-h5", type=Path,
                       default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    white.add_argument("--out", type=Path, default=Path("/kaggle/working/step0_sanity/whitening"))
    white.add_argument("--seeds", type=int, nargs="+", default=[20270905])
    white.add_argument("--datasets", nargs="+", choices=("Z24", "HellBridge"), default=["Z24", "HellBridge"])
    white.add_argument("--z24-reference-auc", type=float, default=.8204,
                       help="Previously reported clean AUC (assumed to be Z24)")
    white.add_argument("--allow-cpu", action="store_true")
    pca = commands.add_parser("pca", help="0b: PCA-SPE HellBridge fill and dominance audit (CPU)")
    pca.add_argument("--hell", type=Path,
                     default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    pca.add_argument("--out", type=Path, default=Path("/kaggle/working/step0_sanity/pca_hellbridge"))
    pca.add_argument("--threads", type=int, default=4)
    report = commands.add_parser("report", help="Whitened vs diagonal gap by loss level, from 0a outputs")
    report.add_argument("inputs", type=Path, nargs="+", help="Folders searched for auc_by_condition.csv")
    report.add_argument("--out", type=Path, default=Path("/kaggle/working/step0_sanity/robustness_report"))
    retrain = commands.add_parser("retrain", help="0c: HellBridge CLMM retrained on the retained sensors (GPU)")
    retrain.add_argument("--hell-h5", type=Path,
                         default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    retrain.add_argument("--out", type=Path, default=Path("/kaggle/working/step0_sanity/retrain_hell"))
    retrain.add_argument("--seeds", type=int, nargs="+", default=[20270905])
    retrain.add_argument("--rates", type=float, nargs="+", default=[0.50, 0.30])
    retrain.add_argument("--replicates", type=int, nargs="+", default=[300, 301, 302, 303, 304])
    retrain.add_argument("--allow-cpu", action="store_true")
    retrain_report = commands.add_parser("retrain-report", help="Pool 0c outputs over seeds and masks")
    retrain_report.add_argument("inputs", type=Path, nargs="+", help="Folders searched for retrain_vs_masked_by_mask.csv")
    retrain_report.add_argument("--out", type=Path, default=Path("/kaggle/working/step0_sanity/retrain_report"))
    cli = parser.parse_args(argv)
    {"whitening": whitening_main, "pca": pca_main, "report": report_main,
     "retrain": retrain_main, "retrain-report": retrain_report_main}[cli.command](cli)


if __name__ == "__main__":
    main()
