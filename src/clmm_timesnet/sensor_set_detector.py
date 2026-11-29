"""Sensor-set detector for HellBridge: a missing sensor is left out, not filled with zeros.

Each sensor's native 1,024-point window is split into patches. Every (sensor, patch) pair is
a token carrying a learned sensor identity and patch position. Self-attention only uses the
tokens of sensors that are present, so a missing sensor never enters any computation. The
score predicts every present sensor from the other present sensors (four folds of hidden
sensors per window) and averages the per-sensor errors.

The run keeps the 0a/0c protocol: P2_NM_Z development split (50 fit, 10 reference, 20
calibration, 720 test windows) and the nested masks of ``mask_pair_block.cases`` for
replicates 300-304. Thresholds use healthy calibration windows only. Three comparisons:

* ``set_drop``  one model trained with random sensor subsets, missing sensors left out.
* ``set_zero``  the same trained model, but missing sensors are fed as zeros (ablation).
* retrained     the same recipe trained on the retained sensors only, as in 0c.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .step0_sanity import HELL_GROUP, git_commit, hellbridge_development, write_provenance

PATCH = 64
FOLDS = 4
METHODS = ("set_drop_raw", "set_drop_ref", "set_zero_raw", "set_zero_ref")


class SensorSetModel(nn.Module):
    def __init__(self, sensors, length, width=64, heads=4, layers=3, patch=PATCH):
        super().__init__()
        if length % patch:
            raise ValueError("Window length must be a multiple of the patch size")
        self.patch, self.patches = patch, length // patch
        self.embed = nn.Linear(patch, width)
        self.sensor = nn.Parameter(torch.randn(sensors, width) * .02)
        self.position = nn.Parameter(torch.randn(self.patches, width) * .02)
        self.query = nn.Parameter(torch.zeros(width))
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        # Nested tensors would zero padded outputs; keep the dense path for exact masking.
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(width, patch)

    def forward(self, x, sensor_ids, visible):
        """x (B, S, L) for the listed sensors; visible (B, S) marks the tokens used as keys.

        A token that is not visible carries only the query embedding plus its identity and
        position. It never serves as a key, so it cannot influence any other token.
        """
        batch, sensors, _ = x.shape
        content = self.embed(x.reshape(batch, sensors, self.patches, self.patch))
        content = torch.where(visible[..., None, None], content, self.query.expand_as(content))
        tokens = content + self.sensor[sensor_ids][None, :, None] + self.position[None, None]
        pad = (~visible)[..., None].expand(batch, sensors, self.patches).reshape(batch, -1)
        out = self.encoder(tokens.reshape(batch, sensors * self.patches, -1), src_key_padding_mask=pad)
        return self.head(out).reshape(batch, sensors, -1)


def training_masks(rng, batch, sensors, max_drop, hide_share):
    """Random missing sensors, then hidden sensors to predict among those that remain."""
    visible = np.ones((batch, sensors), dtype=bool)
    hidden = np.zeros((batch, sensors), dtype=bool)
    for row in range(batch):
        order = rng.permutation(sensors)
        missing = min(sensors - 2, int(round(sensors * rng.uniform(0, max_drop))))
        present = order[missing:]
        count = max(1, int(round(len(present) * hide_share)))
        visible[row, order[:missing]] = False
        visible[row, present[:count]] = False
        hidden[row, present[:count]] = True
    return visible, hidden


def train_model(x, sensor_ids, args, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SensorSetModel(args.total_sensors, x.shape[-1], args.width, args.heads, args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    data = torch.as_tensor(x, device=device)
    ids = torch.as_tensor(sensor_ids, device=device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in np.array_split(rng.permutation(len(data)), max(1, len(data) // args.batch_size)):
            visible, hidden = (torch.as_tensor(m, device=device) for m in
                               training_masks(rng, len(batch), len(sensor_ids), args.max_drop, args.hide_share))
            target = data[batch]
            error = (model(target, ids, visible) - target).square().mean(-1)
            loss = (error * hidden).sum() / hidden.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            print(f"  epoch={epoch}/{args.epochs} loss={np.mean(losses):.5f} sensors={len(sensor_ids)}", flush=True)
    return model.eval()


@torch.no_grad()
def sensor_errors(model, x, sensor_ids, present, mode, device, batch_size):
    """Log mean-squared error of each present sensor, predicted with its fold hidden.

    ``drop`` leaves missing sensors out. ``zero`` feeds them as zero-valued visible sensors.
    Folds follow the rank of the original sensor index among present sensors, so a
    retrained model and a masked model with the same retained set use the same folds.
    """
    present = np.asarray(present, dtype=bool)
    rank = np.full(len(present), -1)
    rank[np.flatnonzero(present)] = np.arange(present.sum())
    ids = torch.as_tensor(sensor_ids, device=device)
    out = np.full((len(x), len(present)), np.nan)
    for fold in range(FOLDS):
        hide = present & (rank % FOLDS == fold)
        if not hide.any():
            continue
        keys = (present if mode == "drop" else np.ones_like(present)) & ~hide
        for start in range(0, len(x), batch_size):
            values = torch.as_tensor(x[start:start + batch_size], device=device)
            if mode == "zero":
                values[:, ~torch.as_tensor(present, device=device)] = 0.0
            visible = torch.as_tensor(keys, device=device).expand(len(values), -1)
            error = (model(values, ids, visible) - values).square().mean(-1).cpu().numpy()
            out[start:start + batch_size, hide] = np.log(error[:, hide] + 1e-8)
    return out[:, present]


def head_scores(errors, reference):
    """Raw mean log error, and the mean after per-sensor healthy reference scaling."""
    center = np.median(reference, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(reference - center), axis=0), 1e-3)
    return errors.mean(1), ((errors - center) / scale).mean(1)


def score_condition(model, data, x, sensor_ids, present, condition, rep, modes, args, device, rows, masks):
    manifest, _, _, ref, cal, test = data
    result = {}
    for mode in modes:
        reference = sensor_errors(model, x[ref], sensor_ids, present, mode, device, args.score_batch)
        for role, ids in (("val", cal), ("test", test)):
            raw, scaled = head_scores(sensor_errors(model, x[ids], sensor_ids, present, mode, device,
                                                    args.score_batch), reference)
            result[mode, role] = (raw, scaled)
    for role, ids in (("val", cal), ("test", test)):
        meta = manifest.loc[ids]
        for i, row in enumerate(meta.itertuples()):
            values = {}
            for mode in ("drop", "zero"):
                # With no missing sensor, or in a retrained model, both modes are identical.
                raw, scaled = result.get((mode, role), result["drop", role])
                values[f"set_{mode}_raw"], values[f"set_{mode}_ref"] = raw[i], scaled[i]
            rows.append(dict(sample_id=row.sample_id, record_id=row.record_id, group=HELL_GROUP, split=role,
                             state=row.state, label=row.label, condition=condition, replicate=rep, **values))
        masks.append(dict(group=HELL_GROUP, mask_key=HELL_GROUP, split=role, condition=condition, replicate=rep,
                          channels=int(np.sum(present)), kept_indices=" ".join(map(str, np.flatnonzero(present)))))


def fit_record(manifest, fit, ref, seed, sensor_ids):
    return [dict(group=HELL_GROUP, seed=seed, channels=[f"AL{i + 1:02d}/z" for i in sensor_ids],
                 fit_windows=len(fit), reference_windows=len(ref),
                 fit_ids=manifest.loc[fit].sample_id.to_list(), reference_ids=manifest.loc[ref].sample_id.to_list())]


def run_seed(data, x, args, device, seed, out):
    from .mask_pair_block import cases, evaluate

    manifest, raw, fit, ref, _, _ = data
    channels = raw.shape[1]
    full_dir = out / "full"
    if (full_dir / "metrics_by_mask.csv").is_file():
        print(f"Reusing {full_dir}", flush=True)
        full = pd.read_csv(full_dir / "metrics_by_mask.csv")
    else:
        print(f"=== sensor-set model, all {channels} sensors, seed={seed} ===", flush=True)
        sensor_ids = np.arange(channels)
        model = train_model(x[fit], sensor_ids, args, device, seed)
        rows, masks = [], []
        for condition, rep, kept in cases(channels, HELL_GROUP, args.replicates):
            modes = ("drop",) if kept.all() else ("drop", "zero")
            score_condition(model, data, x, sensor_ids, kept, condition, rep, modes, args, device, rows, masks)
            print(f"  scored {condition} replicate={rep}", flush=True)
        full = evaluate("HellBridge", rows, masks, fit_record(manifest, fit, ref, seed, sensor_ids), full_dir,
                        methods=METHODS, baseline_method="set_drop_raw")
        del model
    retrained = {}
    for rate in args.retrain_rates:
        for rep in args.replicates:
            target = out / f"retrained_{rate:.2f}_r{rep}"
            if (target / "metrics_by_mask.csv").is_file():
                retrained[rate, rep] = pd.read_csv(target / "metrics_by_mask.csv")
                continue
            kept = next(k for c, r, k in cases(channels, HELL_GROUP, [rep]) if c == f"sensor_{rate:.2f}")
            sub = np.flatnonzero(kept)
            print(f"=== retrain seed={seed} rate={rate:.2f} replicate={rep} sensors={len(sub)} ===", flush=True)
            model = train_model(x[fit][:, sub], sub, args, device, seed)
            rows, masks = [], []
            score_condition(model, data, x[:, sub], sub, np.ones(len(sub), dtype=bool), "clean", 0, ("drop",),
                            args, device, rows, masks)
            retrained[rate, rep] = evaluate("HellBridge", rows, masks, fit_record(manifest, fit, ref, seed, sub),
                                            target, methods=METHODS,
                                            baseline_method="set_drop_raw")
            del model
    return full, retrained


def summaries(full, retrained, seed, out):
    pick = full.policy.eq("masked_q90")
    auc = (full.loc[pick].groupby(["condition", "method"])[["auc", "recall", "fpr", "recall_low_fpr"]]
           .mean().reset_index().assign(seed=seed))
    clean = auc.loc[auc.condition.eq("clean")].set_index("method").auc
    auc["auc_drop_vs_clean"] = auc.auc - auc.method.map(clean)
    pairs = []
    for (rate, rep), table in retrained.items():
        new = table.loc[table.policy.eq("masked_q90") & table.condition.eq("clean")].set_index("method").auc
        old = full.loc[pick & full.condition.eq(f"sensor_{rate:.2f}") & full.replicate.eq(rep)].set_index("method").auc
        for method in ("set_drop_raw", "set_drop_ref"):
            zero = method.replace("drop", "zero")
            pairs.append(dict(seed=seed, rate=rate, replicate=rep, method=method, auc_clean=clean[method],
                              auc_masked_drop=old[method], auc_masked_zero=old[zero], auc_retrained=new[method]))
    pairs = pd.DataFrame(pairs)
    if len(pairs):
        pairs["delta_retrained_minus_drop"] = pairs.auc_retrained - pairs.auc_masked_drop
        pairs["delta_drop_minus_zero"] = pairs.auc_masked_drop - pairs.auc_masked_zero
    return auc, pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/sensor_set_hell"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[20270905])
    parser.add_argument("--replicates", type=int, nargs="+", default=[300, 301, 302, 303, 304])
    parser.add_argument("--retrain-rates", type=float, nargs="*", default=[0.50])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--score-batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--max-drop", type=float, default=0.6)
    parser.add_argument("--hide-share", type=float, default=0.25)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("Enable a GPU accelerator, or pass --allow-cpu for a slow run")
    out = args.out
    write_provenance(out, model="sensor-set detector, missing sensors left out of attention",
                     **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "out"},
                     device=str(device), patch=PATCH, folds=FOLDS,
                     score="mean over present sensors of log MSE when predicted from the other present sensors",
                     thresholds="masked_q90 from the 20 healthy calibration windows of the same mask",
                     comparator="0a and 0c CLMM/TimesNet results for the same seeds and masks")
    data = hellbridge_development(args.hell_h5, out)
    manifest, raw, fit = data[:3]
    from .data.hellbridge import Normalizer
    x = Normalizer.fit(raw[fit]).transform(raw)
    args.total_sensors = raw.shape[1]
    tables, pairs = [], []
    for seed in args.seeds:
        full, retrained = run_seed(data, x, args, device, seed, out / f"seed_{seed}")
        auc, pair = summaries(full, retrained, seed, out)
        tables.append(auc)
        pairs.append(pair)
        pd.concat(tables).to_csv(out / "auc_by_condition.csv", index=False)
        pd.concat(pairs).to_csv(out / "retrain_vs_masked_by_mask.csv", index=False)
    auc, pair = pd.concat(tables), pd.concat(pairs)
    view = auc.pivot_table(index="condition", columns="method", values="auc")
    print("AUC by condition (mean over masks and seeds):")
    print(view.round(4).to_string())
    print("AUC change from clean:")
    print((view - view.loc["clean"]).round(4).to_string())
    if len(pair):
        print("Retrained on retained sensors vs one model with sensors left out (per mask):")
        print(pair.round(4).to_string(index=False))
        print(pair.groupby(["rate", "method"])[["auc_clean", "auc_masked_drop", "auc_masked_zero", "auc_retrained",
                                               "delta_retrained_minus_drop", "delta_drop_minus_zero"]]
              .mean().round(4).to_string())
    print(f"SENSOR_SET_COMPLETE {out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
