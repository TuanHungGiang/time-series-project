"""Signal-energy floor for the matched baseline benchmark on Z24 and HellBridge.

Two scores need no training. Both use the healthy fit z-score of each sensor, the same
input as the matched baselines, and only the sensors a mask keeps:

* ``energy_mean``      log of the mean squared normalized signal over kept sensors.
* ``energy_sensor_z``  mean absolute robust z-score of per-sensor log energy, scaled by
                       the healthy reference windows of the same group.

An untrained reconstruction model returns roughly the input energy as its error, so these
scores show how much of a baseline AUC can come from signal level alone. The split, masks,
Z24 score-direction rule, record medians and HellBridge calibration repeat
``matched_baselines_kaggle.run_dataset``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data.hellbridge import Normalizer
from .step0_sanity import git_commit, write_provenance

METHODS = ("energy_mean", "energy_sensor_z")
SEED = 20270905


class EnergyBlock:
    columns = METHODS

    def __init__(self, fit, reference, seed, args, device, group):
        self.scaler = Normalizer.fit(fit)
        log_energy = np.log(np.square(self.scaler.transform(reference)).mean(-1) + 1e-12)
        self.center = np.median(log_energy, axis=0)
        mad = 1.4826 * np.median(np.abs(log_energy - self.center), axis=0)
        self.scale = np.maximum(np.maximum(mad, 0.25 * log_energy.std(axis=0)), 1e-3)

    def prepare(self, raw):
        return (self.scaler.transform(raw),)

    def scores(self, data, kept):
        kept = np.asarray(kept, dtype=bool)
        energy = np.square(data[:, kept]).mean(-1)
        z = (np.log(energy + 1e-12) - self.center[kept]) / self.scale[kept]
        return np.column_stack((np.log(energy.mean(1) + 1e-12), np.abs(z).mean(1)))


def run_dataset(dataset, args, out):
    from .hellbridge_spectral_kaggle import calibration_report
    from .mask_pair_block import evaluate, native_score_direction, run_hellbridge, run_z24

    def make_block(fit, ref, group_seed, options, device, group):
        return EnergyBlock(fit, ref, group_seed, options, device, group)

    print(f"=== {dataset} ===", flush=True)
    signs = dict.fromkeys(METHODS, 1)
    if dataset == "Z24":
        rows, masks, fits = run_z24(args, None, make_block)
        scores = pd.DataFrame(rows)
        for method in METHODS:
            signs[method] = native_score_direction(dataset, scores, baseline_method=method)
        # evaluate() orients the first method itself from its unmodified column.
        for row in rows:
            for method in METHODS[1:]:
                row[method] *= signs[method]
        metrics = evaluate(dataset, rows, masks, fits, out, methods=METHODS, baseline_method=METHODS[0])
        metrics["policy"] = metrics.policy.map({"clean_q90": "clean_frozen", "masked_q90": "mask_matched"})
        metrics = metrics.rename(columns={"recall_low_fpr": "diagnostic_recall"})
    else:
        rows, masks, fits = run_hellbridge(args, None, out, make_block)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "scores.csv.gz"
        pd.DataFrame(rows).to_csv(path, index=False)
        pd.DataFrame(masks).to_csv(out / "masks.csv", index=False)
        (out / "fit_groups.json").write_text(json.dumps(fits, indent=2), encoding="utf-8")
        metrics, by_state = calibration_report(path, methods=METHODS)
        by_state.to_csv(out / "alarms_by_damage_state.csv", index=False)
        metrics = metrics.loc[metrics.alpha.eq(0.05)].assign(dataset=dataset).copy()
        metrics["policy"] = metrics.policy.map({"clean_calibration": "clean_frozen",
                                                "same_mask_calibration": "mask_matched"})
        metrics = metrics.rename(columns={"recall_at_fpr_05": "diagnostic_recall"})
    return metrics.assign(seed=args.seed, score_sign=metrics.method.map(signs))


def main(argv=None):
    from .hellbridge_spectral_kaggle import INPUT, MASKS
    from .whitening_two_bridges_kaggle import Z24_INPUT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--z24-root", type=Path, default=Z24_INPUT)
    parser.add_argument("--hell-h5", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/energy_floor"))
    parser.add_argument("--datasets", nargs="+", choices=("Z24", "HellBridge"), default=["Z24", "HellBridge"])
    args = parser.parse_args(argv)
    args.seed, args.z24_windows, args.replicates, args.layer_probe = SEED, 8, MASKS, False
    out = args.out
    write_provenance(out, methods=METHODS, seed=SEED, z24_windows=8, masks=list(MASKS),
                     protocol="same split, masks, score direction rule and thresholds as matched_baselines_kaggle")
    tables = []
    for dataset in args.datasets:
        path = out / dataset / "complete_metrics.csv"
        if path.is_file():
            table = pd.read_csv(path)
        else:
            table = run_dataset(dataset, args, out / dataset)
            table.to_csv(path, index=False)
        tables.append(table)
    metrics = pd.concat(tables, ignore_index=True)
    group = ["dataset", "method", "condition", "policy"]
    fields = ["auc", "ap", "recall", "fpr", "f1", "diagnostic_recall"]
    summary = metrics.groupby(group, as_index=False)[fields].mean()
    summary.to_csv(out / "summary_1seed.csv", index=False)
    view = summary.loc[summary.policy.eq("mask_matched")]
    for dataset, part in view.groupby("dataset"):
        print(f"===== {dataset}: AUC =====")
        print(part.pivot_table(index="method", columns="condition", values="auc").round(4).to_string())
        print(f"===== {dataset}: clean, at threshold =====")
        print(part.loc[part.condition.eq("clean"), ["method", *fields]].round(4).to_string(index=False))
    signs = metrics.groupby(["dataset", "method"]).score_sign.first()
    print("Score direction (Z24 chosen on labelled validation, HellBridge fixed upper):")
    print(signs.to_string())
    print(f"ENERGY_FLOOR_COMPLETE {out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
