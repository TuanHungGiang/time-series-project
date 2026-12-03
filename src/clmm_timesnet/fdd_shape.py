"""Band-wise deflection shapes (FDD) next to the relative spectrum (docs/en/protocol_fdd_shape.md)."""

import argparse
from pathlib import Path

import numpy as np

from . import cross_spectral as cs

ARMS = ("pca_relative", "pca_relative_complex", "pca_relative_shape")
SEED, MARGIN, MAX_SEP2 = 20270905, 0.03, 0.05
NPERSEG, HOP, FS = 256, 128, 100.0
EXPECTED_BASELINE = {"z24": 0.8161, "hellbridge": 0.7351}
MIN_WINS = {"z24": 12, "hellbridge": 6}
METRICS = ["auc_new", "record_auc", "recall_fpr10", "recall_fpr05", "sep2", "recall_thr", "fpr_new_thr"]


def band_shapes(raw, chunk=64):
    """Dominant eigenvector u (N, B, C), rotated to be as real as possible, and its share (N, B)."""
    from scipy.signal import get_window

    n, _, length = raw.shape
    starts = list(range(0, length - NPERSEG + 1, HOP))
    window = get_window("hann", NPERSEG)
    freq = np.fft.rfftfreq(NPERSEG, 1.0 / FS)
    keep = (freq >= 0.5) & (freq <= 30.0)
    assert keep.sum() == cs.BANDS * cs.BINS_PER_BAND
    shapes, shares = [], []
    for first in range(0, n, chunk):
        x = raw[first:first + chunk].astype(np.float64)
        seg = np.stack([x[..., s:s + NPERSEG] for s in starts], axis=2) * window
        spec = np.fft.rfft(seg, axis=-1)[..., keep]
        spec = spec.reshape(*spec.shape[:3], cs.BANDS, cs.BINS_PER_BAND)
        spec = spec.transpose(0, 3, 1, 2, 4).reshape(len(x), cs.BANDS, raw.shape[1], -1)
        cross = spec @ spec.conj().swapaxes(-1, -2)
        values, vectors = np.linalg.eigh(cross)
        u = vectors[..., -1]
        share = values[..., -1] / np.maximum(values.clip(min=0).sum(-1), 1e-30)
        u = u * np.exp(-0.5j * np.angle((u ** 2).sum(-1)))[..., None]
        shapes.append(u.astype(np.complex64))
        shares.append(share.astype(np.float32))
    return np.concatenate(shapes), np.concatenate(shares)


def shape_features(u, share, fit):
    """Sign-aligned shape features (N, B, 2C + 1); the sign reference uses fit windows only."""
    u = u.copy()
    for band in range(u.shape[1]):
        real = u[:, band].real.astype(np.float64)
        _, vectors = np.linalg.eigh(real[fit].T @ real[fit])
        flip = real @ vectors[:, -1] < 0
        u[flip, band] *= -1
    s = np.clip(share, 1e-6, 1 - 1e-6)
    logit = np.log(s / (1 - s))[..., None]
    return np.concatenate((u.real, u.imag, logit), axis=-1).astype(np.float32)


def run_dataset(cli, dataset):
    from .spectral_ladder import fit_pca, pca_score
    from .z24_v31 import save

    out = cli.out / dataset
    if dataset == "z24":
        from .z24_v31 import load_z24
        meta, raw = load_z24(cli.z24_root)
        pairs = cs.channel_pairs(None)
        assert raw.shape[1] == 5 and len(pairs) == 10
    else:
        from .axis_compare import CHANNELS, load
        meta, raw = load(cli.hell_h5)
        pairs = cs.channel_pairs(CHANNELS)
        assert raw.shape[1] == 75 and len(pairs) == 17
    power, _, phase = cs.extract(raw, pairs)
    u, share = band_shapes(raw)
    del raw
    print(f"{dataset}: {len(meta)} windows, shape block {u.shape}", flush=True)
    for held, tags, fit, ref, groups in cs.fold_inputs(dataset, meta):
        need = [arm for arm in ARMS if not (out / held / arm / "metrics.csv").is_file()]
        if not need:
            continue
        if np.isin(np.r_[fit, ref], np.concatenate((groups["new"], groups["damage"]))).any():
            raise RuntimeError(f"Fit/ref and test overlap for {held}")
        p = cs.scale_block(power, fit)
        for arm in need:
            if arm == "pca_relative":
                features = p
            elif arm == "pca_relative_complex":
                features = cs.join_blocks(p, cs.scale_block(phase, fit))
            else:
                features = cs.join_blocks(p, cs.scale_block(shape_features(u, share, fit), fit))
            flat = features.reshape(len(features), -1)
            pca = fit_pca(flat[fit])
            extra = dict(tags, fit_windows=len(fit), features=flat.shape[1], components=pca.n_components_)
            scores = {g: pca_score(pca, flat[ids]) for g, ids in groups.items()}
            save(out, held, extra, arm, scores, groups, meta)


def bootstrap(delta, n=10_000):
    rng = np.random.default_rng(SEED)
    means = delta[rng.integers(0, len(delta), (n, len(delta)))].mean(1)
    return np.quantile(means, [0.025, 0.975])


def report(out):
    import pandas as pd

    rows, paired, regimes, verdict = [], [], [], {}
    for dataset in ("z24", "hellbridge"):
        root = out / dataset
        paths = sorted(root.glob("*/*/metrics.csv"))
        if not paths:
            continue
        table = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        states = pd.concat([pd.read_csv(p.with_name("states.csv")) for p in paths], ignore_index=True)
        table.to_csv(root / "metrics_by_fold.csv", index=False)
        states.groupby(["arm", "state"]).auc.mean().unstack().to_csv(root / "summary_by_state.csv")
        scopes = {"all": table}
        if dataset == "z24":
            scopes.update({s: table[table.excitation.eq(s)] for s in ("avt", "fvt")})
        else:
            part = table.assign(position=table.regime.str[:2])
            regimes.append(part.groupby(["position", "arm"])[["auc_new", "recall_fpr10", "sep2"]].mean()
                           .reset_index().assign(dataset=dataset))
        primary = "avt" if dataset == "z24" else "all"
        for scope, part in scopes.items():
            for arm, group in part.groupby("arm"):
                rows.append(dict(dataset=dataset, scope=scope, arm=arm, folds=len(group),
                                 **group[METRICS].mean().to_dict()))
            if scope != primary:
                continue
            expected = 18 if dataset == "z24" else 10
            base_auc = part[part.arm.eq("pca_relative")].auc_new.mean()
            reproduced = abs(base_auc - EXPECTED_BASELINE[dataset]) <= 0.005
            for base in ("pca_relative", "pca_relative_complex"):
                left = part[part.arm.eq("pca_relative_shape")].set_index("held")[METRICS]
                right = part[part.arm.eq(base)].set_index("held")[METRICS]
                delta = left.subtract(right).dropna()
                if len(delta) != expected:
                    continue
                a, r, d = delta[["auc_new", "recall_fpr10", "sep2"]].mean()
                wins = int((delta.auc_new > 0).sum())
                low, high = bootstrap(delta.auc_new.to_numpy())
                ok = None
                if base == "pca_relative":
                    ok = bool(a >= MARGIN and r >= 0 and wins >= MIN_WINS[dataset] and d <= MAX_SEP2)
                    verdict[dataset] = dict(passes=ok, baseline_auc=base_auc, reproduced=reproduced)
                paired.append(dict(dataset=dataset, scope=scope, arm="pca_relative_shape", baseline=base,
                                   folds=len(delta), wins=wins, delta_auc=a, ci_low=low, ci_high=high,
                                   delta_recall_fpr10=r, delta_sep2=d, passes_rule=ok))
    if rows:
        tab = pd.DataFrame(rows)
        tab.to_csv(out / "summary.csv", index=False)
        print(tab.round(4).to_string(index=False), flush=True)
    if regimes:
        tab = pd.concat(regimes, ignore_index=True)
        tab.to_csv(out / "hellbridge_by_position.csv", index=False)
        print(tab.round(4).to_string(index=False), flush=True)
    if paired:
        tab = pd.DataFrame(paired)
        tab.to_csv(out / "paired_comparisons.csv", index=False)
        print(tab.round(4).to_string(index=False), flush=True)
    for dataset, v in verdict.items():
        print(f"{dataset}: baseline AUC {v['baseline_auc']:.4f} reproduced={v['reproduced']} "
              f"passes={v['passes']}", flush=True)
    if len(verdict) == 2:
        valid = all(v["reproduced"] for v in verdict.values())
        print("RUN_VALID", valid, "CANDIDATE", valid and all(v["passes"] for v in verdict.values()), flush=True)


def smoke_test(tmp):
    import pandas as pd

    rng = np.random.default_rng(SEED)
    # One dominant mode at 5 Hz with shape (1, -0.5, 0.8, 0.2, -1) plus weak sensor noise.
    t = np.arange(1024) / FS
    shape = np.array([1, -0.5, 0.8, 0.2, -1.0])
    phase = rng.uniform(0, 2 * np.pi, 40)
    drive = np.sin(2 * np.pi * 5.0 * t[None] + phase[:, None])
    raw = drive[:, None] * shape[None, :, None] + 0.01 * rng.standard_normal((40, 5, 1024))
    u, share = band_shapes(raw.astype(np.float32))
    band = int(np.argmax(share.mean(0)))
    assert share[:, band].min() > 0.99, share[:, band].min()
    feats = shape_features(u, share, np.arange(30))
    real = feats[:, band, :5]
    target = shape / np.linalg.norm(shape)
    np.testing.assert_allclose(np.abs(real @ target), 1, atol=1e-3)
    assert np.all(np.sign(real @ target) == np.sign(real[0] @ target)), "sign not aligned"
    assert np.abs(feats[:, band, 5:10]).max() < 1e-2, "imaginary part should vanish"
    # A sign flip of the whole record must give the same features.
    u2, s2 = band_shapes(-raw.astype(np.float32))
    np.testing.assert_allclose(shape_features(u2, s2, np.arange(30))[:, band], feats[:, band], atol=1e-4)
    # Report on synthetic metrics.
    for dataset, folds in (("z24", 36), ("hellbridge", 10)):
        for i in range(folds):
            for k, arm in enumerate(ARMS):
                target = tmp / dataset / f"h{i:02d}" / arm
                target.mkdir(parents=True, exist_ok=True)
                tag = (dict(excitation="avt" if i < 18 else "fvt") if dataset == "z24"
                       else dict(regime=("P1" if i < 4 else "P2") + "_SM_Z"))
                base = EXPECTED_BASELINE[dataset] if i < 18 or dataset == "hellbridge" else 0.99
                row = dict(held=f"h{i:02d}", arm=arm, **tag,
                           **{m: base + 0.04 * (k == 2) + 0.001 * rng.standard_normal() for m in METRICS})
                pd.DataFrame([row]).to_csv(target / "metrics.csv", index=False)
                pd.DataFrame([dict(held=row["held"], arm=arm, state="03", auc=0.8)]).to_csv(
                    target / "states.csv", index=False)
    report(tmp)
    paired = pd.read_csv(tmp / "paired_comparisons.csv")
    assert len(paired) == 4
    print("FDD_SHAPE_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=("z24", "hellbridge"), default=("z24", "hellbridge"))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-test", type=Path, metavar="TMPDIR")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke_test(cli.smoke_test)
        return
    if cli.out is None:
        parser.error("--out is required")
    if not cli.report_only:
        if "z24" in cli.datasets and (cli.z24_root is None
                                      or not (cli.z24_root / "metadata" / "records_manifest.csv").is_file()):
            parser.error("--z24-root must contain metadata/records_manifest.csv")
        if "hellbridge" in cli.datasets and (cli.hell_h5 is None or not cli.hell_h5.is_file()):
            parser.error("--hell-h5 must be an existing HDF5 file")
        for dataset in cli.datasets:
            run_dataset(cli, dataset)
    report(cli.out)


if __name__ == "__main__":
    main()
