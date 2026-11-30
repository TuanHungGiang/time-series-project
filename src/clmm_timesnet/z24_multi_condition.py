"""Z24 replication of the HellBridge multi-session check, across excitation conditions.

Each Z24 sensor layout was measured under ambient (AVT) and shaker (FVT) excitation (AVT setup k
and FVT setup 10 - k share positions; pairs are found from channel labels), with the
same sensor positions, in the undamaged states 01 and 08. These four healthy records per
setup are the sessions. Each record uses its first 60 consecutive 1,024-point windows on
the vertical channels shared by the setup's AVT and FVT records, split in five time
blocks of 12: 5 fit, 1 reference, 2 calibration, 4 same-session test.

For every held-out healthy record H (nine setups x four records) three training pools
from H's setup are compared:

* single      the other healthy record with H's excitation (a different day)
* multi       the other three healthy records of the setup
* cross_only  the two healthy records with the other excitation

Test groups: all 60 windows of H (new session), the same-session test windows of the
training records, and all windows of the setup's damaged records with H's excitation.
Thresholds are the Q90 of the training pool's calibration windows. The locked record
split of the earlier benchmark is not used here; damage labels only enter the metrics.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import threshold_from_healthy
from .recording_leakage import FITTERS, auc
from .step0_sanity import git_commit, write_provenance

WINDOWS = 60
POOLS = ("single", "multi", "cross_only")
ROLES = ("fit", "fit", "fit", "fit", "fit", "ref", "cal", "cal", "same", "same", "same", "same")
# Fixed before the run, from the HellBridge result: the check replicates for a method when,
# pooled over folds, multi beats single on damage AUC against the new session by at least
# 0.03 with a lower new-session FPR, and cross_only is not below single.
PRIMARY = ("transmissibility_pca", "msd_bandpower")
RULE = dict(primary_methods=PRIMARY, min_auc_gain=0.03, fpr_must_fall=True, cross_only_not_below_single=True)
DEFAULT_DETECTORS = ["energy", "msd_bandpower", "pca_spe", "repr_psd_abs", "repr_transmissibility"]


def location_groups(channel_map, minimum=10):
    """Pair each AVT setup with the FVT setup that measured the same sensor positions.

    The two Z24 campaigns number their setups differently (AVT k matches FVT 10 - k), so
    pairs are found from the channel labels, not from the setup number.
    """
    groups = []
    for setup in sorted(s for s, e in channel_map if e == "avt"):
        avt = channel_map[(setup, "avt")]
        overlap = {f: [c for c in avt if c in set(channel_map[(f, "fvt")])]
                   for f in sorted(s for s, e in channel_map if e == "fvt")}
        partner = max(overlap, key=lambda f: len(overlap[f]))
        if len(overlap[partner]) >= minimum:
            groups.append((setup, partner, overlap[partner]))
        else:
            print(f"AVT setup {setup}: no FVT setup shares {minimum} channels", flush=True)
    return groups


def load_setup(frame, channels):
    from scipy.signal import detrend

    from .data.z24 import read_stable_vertical

    rows, windows = [], []
    for record in frame.itertuples():
        signal = read_stable_vertical(Path(record.path), channels)
        count = signal.shape[1] // 1024
        if count < WINDOWS:
            raise RuntimeError(f"{record.record_id}: {count} windows, need {WINDOWS}")
        for index in range(WINDOWS):
            window = detrend(signal[:, index * 1024:(index + 1) * 1024], axis=1, type="linear")
            windows.append(window.astype(np.float32))
            rows.append(dict(record_id=record.record_id, state=record.state, excitation=record.excitation,
                             label=int(record.label), window_index=index,
                             role=ROLES[index % 12] if record.label == 0 else "damage"))
    return pd.DataFrame(rows), np.stack(windows)


def pools(healthy, held):
    excitation = healthy.loc[healthy.record_id.eq(held), "excitation"].iloc[0]
    others = healthy.loc[~healthy.record_id.eq(held)]
    return {"single": others.loc[others.excitation.eq(excitation)].record_id.tolist(),
            "multi": others.record_id.tolist(),
            "cross_only": others.loc[~others.excitation.eq(excitation)].record_id.tolist()}, excitation


def run(cli):
    import torch

    from .data.z24 import load_manifest, stable_sensor_map

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = cli.out
    write_provenance(out, check="Z24 multi-condition training", detectors=cli.detectors, seed=cli.seed,
                     pools=POOLS, windows_per_record=WINDOWS, decision_rule=RULE, device=str(device),
                     threshold="Q90 of the training pool's calibration windows",
                     healthy_states="01 and 08 as labelled in the manifest")
    manifest = load_manifest(cli.z24_root)
    channel_map = stable_sensor_map(manifest)
    rows = []
    for setup, fvt_setup, channels in location_groups(channel_map):
        frame = manifest.loc[(manifest.excitation.eq("avt") & manifest.setup.eq(setup))
                             | (manifest.excitation.eq("fvt") & manifest.setup.eq(fvt_setup))].sort_values("record_id")
        healthy = frame.loc[frame.label.eq(0)]
        if len(healthy) != 4 or set(healthy.excitation) != {"avt", "fvt"}:
            print(f"Skipping AVT setup {setup}: healthy records {healthy.record_id.tolist()}", flush=True)
            continue
        meta, raw = None, None
        for held in healthy.record_id:
            plan, excitation = pools(healthy, held)
            for detector in cli.detectors:
                for pool in POOLS:
                    target = out / detector.replace("@", "__") / held / pool
                    if (target / "summary.csv").is_file():
                        rows += pd.read_csv(target / "summary.csv").to_dict("records")
                        continue
                    if meta is None:
                        print(f"=== AVT setup {setup} + FVT setup {fvt_setup}: {len(frame)} records, {len(channels)} shared channels ===",
                              flush=True)
                        meta, raw = load_setup(frame, channels)
                    train = meta.record_id.isin(plan[pool])
                    pick = lambda role: meta.index[train & meta.role.eq(role)].to_numpy()
                    fit, ref, cal, same = pick("fit"), pick("ref"), pick("cal"), pick("same")
                    new = meta.index[meta.record_id.eq(held)].to_numpy()
                    damage = meta.index[meta.label.eq(1) & meta.excitation.eq(excitation)].to_numpy()
                    print(f"  {detector} held={held} pool={pool} records={len(plan[pool])} fit={len(fit)}",
                          flush=True)
                    score = FITTERS[detector](raw[fit], raw[ref], cli, device, cli.seed)
                    groups = {k: score(raw[v]) for k, v in
                              (("cal", cal), ("same", same), ("new", new), ("damage", damage))}
                    result = []
                    for method in groups["damage"]:
                        s = {k: v[method] for k, v in groups.items()}
                        threshold = threshold_from_healthy(s["cal"], 0.90)
                        result.append(dict(
                            detector=detector, method=method, setup=int(setup), held_out=held,
                            excitation=excitation, pool=pool, records=len(plan[pool]), channels=len(channels),
                            auc_damage_vs_new=auc(s["damage"], s["new"]),
                            auc_damage_vs_same=auc(s["damage"], s["same"]),
                            auc_new_vs_same=auc(s["new"], s["same"]),
                            fpr_new=float((s["new"] >= threshold).mean()),
                            fpr_same=float((s["same"] >= threshold).mean()),
                            recall=float((s["damage"] >= threshold).mean())))
                    target.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(result).to_csv(target / "summary.csv", index=False)
                    rows += result
    table = pd.DataFrame(rows)
    table.to_csv(out / "z24_multi_condition_by_fold.csv", index=False)
    report(table)
    print(f"Z24_MULTI_CONDITION_COMPLETE {out} commit={git_commit()}", flush=True)


def report(table):
    pd.set_option("display.width", 220)
    cols = ["auc_damage_vs_new", "auc_new_vs_same", "fpr_new", "auc_damage_vs_same", "recall"]
    group = table.groupby(["method", "pool"])
    mean = group[cols].mean()
    mean["worst_fold_vs_new"] = group.auc_damage_vs_new.min()
    mean["folds"] = group.size()
    print("Pooled over held-out healthy records:")
    print(mean.round(3).to_string())
    print("\nDamage AUC against the new session, by held-out excitation:")
    print(table.pivot_table(index=["method", "pool"], columns="excitation",
                            values="auc_damage_vs_new").round(3).to_string())
    print("\nPre-registered replication rule:")
    for method in PRIMARY:
        if method not in mean.index.get_level_values("method"):
            continue
        part = mean.loc[method]
        gain = part.loc["multi", "auc_damage_vs_new"] - part.loc["single", "auc_damage_vs_new"]
        fpr_down = part.loc["multi", "fpr_new"] < part.loc["single", "fpr_new"]
        cross_ok = part.loc["cross_only", "auc_damage_vs_new"] >= part.loc["single", "auc_damage_vs_new"]
        verdict = "replicates" if gain >= RULE["min_auc_gain"] and fpr_down and cross_ok else "does not replicate"
        print(f"  {method}: multi-single {gain:+.3f}, FPR new {part.loc['single', 'fpr_new']:.3f} -> "
              f"{part.loc['multi', 'fpr_new']:.3f}, cross_only-single "
              f"{part.loc['cross_only', 'auc_damage_vs_new'] - part.loc['single', 'auc_damage_vs_new']:+.3f}: {verdict}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--z24-root", type=Path,
                        default=Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/z24_multi_condition"))
    parser.add_argument("--detectors", nargs="+", choices=tuple(FITTERS), default=DEFAULT_DETECTORS)
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20270905)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
