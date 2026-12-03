"""Cross-spectral detectors on the locked Z24 v3.1 and HellBridge folds."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

ARMS = ("pca_relative", "pca_complex_only", "pca_relative_magnitude",
        "pca_relative_complex", "band_transformer")
BANDS, BINS_PER_BAND, MASK_GROUPS = 15, 5, 3
SEED, EPOCHS, BATCH, WIDTH = 20270905, 30, 32, 32
MARGIN, MAX_DRIFT_GAIN = 0.03, 0.05


def channel_pairs(channels):
    if channels is None:
        return list(combinations(range(5), 2))
    index = {key: i for i, key in enumerate(channels)}
    return [(index[sensor, "z"], index[sensor, "y"])
            for sensor, axis in channels if axis == "y" and (sensor, "z") in index]


def band_coherency(raw, log_power, pairs, chunk=96):
    from scipy.signal import csd

    left, right = np.asarray(pairs).T
    output = []
    for first in range(0, len(raw), chunk):
        block = raw[first:first + chunk]
        freq, cross = csd(block[:, left], block[:, right], fs=100., nperseg=256,
                          noverlap=128, detrend=False, axis=-1)
        selected = (freq >= 0.5) & (freq <= 30.)
        p = log_power[first:first + chunk]
        denom = np.exp((p[:, left] + p[:, right]) * 0.5)
        value = cross[..., selected] / np.maximum(denom, 1e-20)
        value = value / np.maximum(np.abs(value), 1.)
        value = value.reshape(len(block), len(pairs), BANDS, BINS_PER_BAND).mean(-1)
        output.append(value.transpose(0, 2, 1).astype(np.complex64))
    return np.concatenate(output)


def extract(raw, pairs):
    from .axis_compare import log_power

    lp = log_power(raw)
    coh = band_coherency(raw, lp, pairs)
    relative = lp - lp.mean(axis=1, keepdims=True)
    power = relative.reshape(len(raw), raw.shape[1], BANDS, BINS_PER_BAND)
    power = power.transpose(0, 2, 1, 3).reshape(len(raw), BANDS, -1)
    phase = np.stack((coh.real, coh.imag), axis=-1).reshape(len(raw), BANDS, -1)
    return power, np.abs(coh), phase


def scale_block(array, fit):
    train = array[fit]
    return (array - train.mean(axis=0)) / np.maximum(train.std(axis=0), 1e-6)


def join_blocks(left, right):
    left_dims = left.shape[1] * left.shape[2]
    right_dims = right.shape[1] * right.shape[2]
    return np.concatenate((left / np.float32(np.sqrt(left_dims)),
                           right / np.float32(np.sqrt(right_dims))), axis=-1)


def fit_transformer(array, fit, ref, device, epochs=EPOCHS):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    x = torch.as_tensor(np.ascontiguousarray(array), device=device)
    bands = torch.arange(BANDS, device=device)
    groups = bands % MASK_GROUPS

    class Model(nn.Module):
        def __init__(self, features):
            super().__init__()
            self.embed = nn.Linear(features, WIDTH)
            self.position = nn.Parameter(torch.empty(BANDS, WIDTH))
            self.mask = nn.Parameter(torch.zeros(WIDTH))
            nn.init.normal_(self.position, std=0.02)
            self.encoder = nn.TransformerEncoderLayer(
                d_model=WIDTH, nhead=4, dim_feedforward=64, dropout=0.10,
                activation="gelu", batch_first=True, norm_first=True)
            self.output = nn.Linear(WIDTH, features)

        def forward(self, value, missing):
            safe = value.masked_fill(missing[None, :, None], 0)
            tokens = self.embed(safe)
            tokens = torch.where(missing[None, :, None], self.mask, tokens)
            return self.output(self.encoder(tokens + self.position))

    model = Model(array.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    @torch.no_grad()
    def score(ids):
        model.eval()
        scores = []
        for first in range(0, len(ids), 128):
            batch = x[ids[first:first + 128]]
            total = torch.zeros(len(batch), device=device)
            for group in range(MASK_GROUPS):
                hidden = groups == group
                residual = model(batch, hidden)[:, hidden] - batch[:, hidden]
                total += residual.square().sum(dim=(1, 2))
            scores.append((total / (BANDS * array.shape[-1])).cpu().numpy())
        return np.concatenate(scores)

    best, best_epoch, weights = float("inf"), 0, None
    curve = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for i, batch_ids in enumerate(np.array_split(rng.permutation(fit),
                                                      int(np.ceil(len(fit) / BATCH)))):
            hidden = groups == (epoch + i) % MASK_GROUPS
            batch = x[batch_ids]
            reconstruction = model(batch, hidden)[:, hidden]
            loss = (reconstruction - batch[:, hidden]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        ref_loss = float(score(ref).mean())
        if not np.isfinite(ref_loss):
            raise RuntimeError("Non-finite validation loss")
        curve.append(dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), ref_loss=ref_loss))
        if ref_loss < best:
            best, best_epoch = ref_loss, epoch + 1
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    extra = dict(best_epoch=best_epoch, ref_loss=best,
                 params=sum(p.numel() for p in model.parameters()))
    return score, extra, curve


def fold_inputs(dataset, meta):
    if dataset == "z24":
        from .z24_v31 import z24_folds

        for held, excitation, plan, role, damage in z24_folds(meta):
            pool = plan["pooled"]
            groups = dict(cal=role(pool, "cal"), same=role(pool, "same"),
                          new=meta.index[meta.record_id.eq(held)].to_numpy(), damage=damage)
            yield held, dict(excitation=excitation), role(pool, "fit"), role(pool, "ref"), groups
    else:
        from .axis_compare import folds

        for held, regime, plan, role, groups in folds(meta):
            pool = plan["multi"]
            yield held, dict(regime=regime), role(pool, "fit"), role(pool, "ref"), groups


def run_dataset(cli, dataset, device):
    import pandas as pd
    from .spectral_ladder import fit_pca, pca_score
    from .z24_v31 import save

    out = cli.out / dataset
    if dataset == "z24":
        from .z24_v31 import load_z24

        meta, raw = load_z24(cli.z24_root)
        pairs = channel_pairs(None)
        assert raw.shape[1] == 5 and len(pairs) == 10
    else:
        from .axis_compare import CHANNELS, load

        meta, raw = load(cli.hell_h5)
        pairs = channel_pairs(CHANNELS)
        assert raw.shape[1] == 75 and len(pairs) == 17
    power, magnitude, phase = extract(raw, pairs)
    del raw
    print(f"{dataset}: {len(meta)} windows, {len(pairs)} pairs, {BANDS} bands", flush=True)
    for held, tags, fit, ref, groups in fold_inputs(dataset, meta):
        need = [arm for arm in cli.arms if not (out / held / arm / "metrics.csv").is_file()]
        if not need:
            continue
        if not (len(fit) and len(ref) and all(len(ids) for ids in groups.values())):
            raise RuntimeError(f"Incomplete fold {held}")
        if np.isin(fit, np.concatenate((groups["new"], groups["damage"]))).any():
            raise RuntimeError(f"Fit and test overlap for {held}")
        p, m, c = (scale_block(block, fit) for block in (power, magnitude, phase))
        for arm in need:
            if arm == "pca_relative":
                features = p
            elif arm == "pca_complex_only":
                features = c
            elif arm == "pca_relative_magnitude":
                features = join_blocks(p, m)
            else:
                features = join_blocks(p, c)
            extra = dict(tags, fit_windows=len(fit), channels=power.shape[-1] // BINS_PER_BAND,
                         pairs=len(pairs), features=features.shape[1] * features.shape[2])
            if arm == "band_transformer":
                score, stats, curve = fit_transformer(features, fit, ref, device)
                extra.update(stats)
                target = out / held / arm
                target.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(curve).to_csv(target / "curve.csv", index=False)
                s = {g: np.log1p(score(ids)) for g, ids in groups.items()}
            else:
                flat = features.reshape(len(features), -1)
                pca = fit_pca(flat[fit])
                extra["components"] = pca.n_components_
                s = {g: pca_score(pca, flat[ids]) for g, ids in groups.items()}
            save(out, held, extra, arm, s, groups, meta)
            del features


def report(out):
    import pandas as pd

    rows, checks = [], []
    metrics = ["auc_new", "record_auc", "recall_fpr10", "recall_fpr05", "sep2",
               "recall_thr", "fpr_new_thr"]
    for dataset in ("z24", "hellbridge"):
        root = out / dataset
        paths = sorted(root.glob("*/*/metrics.csv"))
        if not paths:
            continue
        table = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
        states = pd.concat([pd.read_csv(path.with_name("states.csv")) for path in paths],
                           ignore_index=True)
        table.to_csv(root / "metrics_by_fold.csv", index=False)
        states.to_csv(root / "auc_by_state_and_fold.csv", index=False)
        key = "excitation" if dataset == "z24" else "regime"
        table.groupby([key, "arm"])[metrics].mean().to_csv(root / "summary_by_group.csv")
        states.groupby(["arm", "state"]).auc.mean().unstack().to_csv(root / "summary_by_state.csv")
        scopes = {"all": table}
        if dataset == "z24":
            scopes.update({label: table[table.excitation.eq(label)] for label in ("avt", "fvt")})
        for scope, part in scopes.items():
            for arm, group in part.groupby("arm"):
                rows.append(dict(dataset=dataset, scope=scope, arm=arm, folds=len(group),
                                 **group[metrics].mean().to_dict()))
            if not (dataset == "z24" and scope == "avt" or dataset == "hellbridge"):
                continue
            expected = 18 if dataset == "z24" else 10
            for name, base in [("pca_relative_complex", "pca_relative"),
                               ("pca_relative_complex", "pca_relative_magnitude"),
                               ("band_transformer", "pca_relative"),
                               ("band_transformer", "pca_relative_complex")]:
                left = part[part.arm.eq(name)].set_index("held")[metrics]
                right = part[part.arm.eq(base)].set_index("held")[metrics]
                delta = left.subtract(right).dropna()
                if len(delta) != expected:
                    continue
                a, r, d = delta[["auc_new", "recall_fpr10", "sep2"]].mean()
                ok = a >= MARGIN and r >= 0 and d <= MAX_DRIFT_GAIN if base == "pca_relative" else None
                checks.append(dict(dataset=dataset, scope=scope, arm=name, baseline=base,
                                   folds=len(delta), delta_auc=a, delta_recall_fpr10=r,
                                   delta_sep2=d, wins=int((delta.auc_new > 0).sum()), passes_screen=ok))
    if rows:
        summary = pd.DataFrame(rows)
        summary.to_csv(out / "summary.csv", index=False)
        print(summary.round(4).to_string(index=False), flush=True)
    if checks:
        differences = pd.DataFrame(checks)
        differences.to_csv(out / "paired_comparisons.csv", index=False)
        print(differences.round(4).to_string(index=False), flush=True)


def smoke_test():
    import torch
    from scipy.signal import welch

    rng = np.random.default_rng(SEED)
    raw = rng.standard_normal((32, 3, 1024), dtype=np.float32)
    raw[:, 1] = -raw[:, 0]
    f, p = welch(raw, fs=100., nperseg=256, noverlap=128, detrend=False, axis=-1)
    lp = np.log(p[..., (f >= .5) & (f <= 30.)] + 1e-20)
    c = band_coherency(raw, lp, [(0, 1), (0, 2)])
    assert c.shape == (32, 15, 2)
    np.testing.assert_allclose(c[..., 0], -1, atol=1e-5)
    assert np.abs(c[..., 1]).mean() < .3
    a = rng.standard_normal((32, 15, 8), dtype=np.float32)
    b = rng.standard_normal((32, 15, 4), dtype=np.float32)
    fit, ref, test = np.arange(22), np.arange(22, 27), np.arange(27, 32)
    a, b = scale_block(a, fit), scale_block(b, fit)
    features = join_blocks(a, b)
    np.testing.assert_allclose(features[fit, :, :8].var(0).sum(), 1, atol=1e-5)
    np.testing.assert_allclose(features[fit, :, 8:].var(0).sum(), 1, atol=1e-5)
    torch.set_num_threads(1)
    score, stats, curve = fit_transformer(features, fit, ref, torch.device("cpu"), epochs=2)
    assert score(test).shape == (5,) and np.isfinite(score(test)).all() and len(curve) == 2
    print(f"CROSS_SPECTRAL_SMOKE_PASS params={stats['params']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=("z24", "hellbridge"), default=("z24", "hellbridge"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke_test()
        return
    if cli.out is None:
        parser.error("--out is required")
    if not cli.report_only:
        if "z24" in cli.datasets and (cli.z24_root is None or
                                         not (cli.z24_root / "metadata" / "records_manifest.csv").is_file()):
            parser.error("--z24-root must contain metadata/records_manifest.csv")
        if "hellbridge" in cli.datasets and (cli.hell_h5 is None or not cli.hell_h5.is_file()):
            parser.error("--hell-h5 must be an existing HDF5 file")
        import torch
        device = torch.device("cuda" if cli.device == "auto" and torch.cuda.is_available() else "cpu")
        print(f"Device {device}, arms {cli.arms}, output {cli.out}", flush=True)
        for dataset in cli.datasets:
            run_dataset(cli, dataset, device)
    report(cli.out)


if __name__ == "__main__":
    main()
