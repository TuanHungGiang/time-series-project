"""Compare frequency-band residual whitening with matched native TimesNet scores."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .baseline_validation import validation_callback
from .clmm_head_split import CONDITIONS, DATASETS, SEEDS
from .data.hellbridge import Normalizer
from .hellbridge_spectral_kaggle import (
    CORRELATION_SHRINKAGE,
    INPUT as HELL_INPUT,
    calibration_report,
    fit_residual_whitening,
    healthy_scale,
    residual_energies,
)
from .mask_pair_block import evaluate, run_hellbridge, run_z24
from .models.backbone import reconstruct
from .timesnet_native_1024 import Detector, LENGTH
from .whitening_two_bridges_kaggle import Z24_INPUT

HEADS = ("timesnet_native", "e_native", "band_diagonal", "band_whitened")
BANDS = ((0.5, 6), (6, 12), (12, 20), (20, 30), (30, 50.1))
SAMPLE_RATE, SEGMENT, STRIDE = 100, 256, 128
MASKS = tuple(range(300, 305))
METRICS = ("auc", "ap", "ba", "recall", "fpr", "precision", "f1", "recall_low_fpr")
PAPER_TARGETS = {
    "Z24": (("TranAD", 0.897), ("TranAD", 0.890), ("LSTM-AE", 0.865), ("LSTM-AE", 0.8825)),
    "HellBridge": (("TimesNet", 0.819), ("CLMM-Net", 0.865), ("CLMM-Net", 0.850), ("CLMM-Net", 0.797)),
}


class ResidualBands:
    """A separate healthy sensor metric for each fixed band."""

    def __init__(self, device):
        self.window = torch.hann_window(SEGMENT, device=device)
        frequencies = np.fft.rfftfreq(SEGMENT, d=1 / SAMPLE_RATE)
        self.bins = []
        for lower, upper in BANDS:
            indices = np.flatnonzero((frequencies >= lower) & (frequencies < upper))
            self.bins.append(slice(int(indices[0]), int(indices[-1]) + 1))

    def coefficients(self, residual):
        segments = residual.unfold(-1, SEGMENT, STRIDE)
        detrended = segments - segments.mean(dim=-1, keepdim=True)
        spectra = torch.fft.rfft(detrended * self.window).permute(0, 2, 3, 1)
        return [spectra[:, :, bins, :] for bins in self.bins]

    def fit(self, residual):
        return self.fit_coefficients(self.coefficients(residual))

    def fit_coefficients(self, coefficients):
        metrics = []
        for values in coefficients:
            real = values.real.reshape(-1, values.shape[-1])
            imag = values.imag.reshape_as(real)
            power = (real.square() + imag.square()).mean(0)
            scale = power.clamp_min(1e-8).sqrt()
            real, imag = real / scale, imag / scale
            corr = (real.T @ real + imag.T @ imag) / len(real)
            eye = torch.eye(len(scale), dtype=scale.dtype, device=scale.device)
            factor = torch.linalg.cholesky((1 - CORRELATION_SHRINKAGE) * corr + CORRELATION_SHRINKAGE * eye)
            metrics.append((scale, factor))
        return metrics

    def energy(self, residual, metrics):
        return self.coefficient_energy(self.coefficients(residual), metrics)

    def coefficient_energy(self, coefficients, metrics):
        per_band = []
        for values, (scale, factor) in zip(coefficients, metrics, strict=True):
            scaled = values / scale
            real, imag = scaled.real, scaled.imag
            flat = torch.cat((real.reshape(-1, len(scale)), imag.reshape(-1, len(scale))), dim=0)
            white = torch.linalg.solve_triangular(factor, flat.T.contiguous(), upper=False).T
            white_real, white_imag = (half.reshape_as(real) for half in white.chunk(2, dim=0))
            diagonal = (real.square() + imag.square()).mean((1, 2, 3))
            whitened = (white_real.square() + white_imag.square()).mean((1, 2, 3))
            per_band.append(torch.stack((diagonal.log1p(), whitened.log1p()), dim=1))
        return torch.stack(per_band).mean(0)


class BandWhiteningBlock:
    columns = HEADS

    def __init__(self, fit, reference, seed, args, device, _group, detector=None):
        self.detector = detector if detector is not None else Detector(fit, reference, seed, args, device)
        self.device = device
        self.fit = torch.as_tensor(self.prepare(fit)[0], device=device)
        self.reference = torch.as_tensor(self.prepare(reference)[0], device=device)
        self.bands = ResidualBands(device)
        self.references = {}

    def prepare(self, raw):
        return (self.detector.scaler.transform(raw),)

    def residuals(self, values, mask):
        residual = []
        for batch in values.split(self.detector.batch_size):
            observed = torch.where(mask[None, :, None], batch, 0.0)
            prediction = reconstruct(self.detector.model, observed)
            residual.append(batch[:, mask] - prediction[:, mask])
        return torch.cat(residual)

    def energy(self, residual, broad, bands):
        values = torch.column_stack((residual_energies(residual, broad)[:, 1],
                                     self.bands.energy(residual, bands)))
        return values.cpu().numpy()

    def reference_for_mask(self, kept, mask):
        key = tuple(kept)
        if key not in self.references:
            fit_residual = self.residuals(self.fit, mask)
            broad = fit_residual_whitening(fit_residual)
            band = self.bands.fit(fit_residual)
            ref = self.energy(self.residuals(self.reference, mask), broad, band)
            center, scale = np.array([healthy_scale(column) for column in ref.T]).T
            self.references[key] = broad, band, center, scale
        return self.references[key]

    @torch.no_grad()
    def scores(self, data, kept):
        mask = torch.as_tensor(kept, device=self.device, dtype=torch.bool)
        broad, bands, center, scale = self.reference_for_mask(kept, mask)
        residual = self.residuals(torch.as_tensor(data, device=self.device), mask)
        native = np.log1p(residual.square().mean((1, 2)).cpu().numpy().astype(np.float64))
        normalized = (native - self.detector.reference_center) / self.detector.reference_scale
        return np.column_stack((normalized, (self.energy(residual, broad, bands) - center) / scale))


def fit_logged_block(fit, reference, group_seed, args, device, group, dataset, losses, loss_path):
    xref = Normalizer.fit(fit).transform(reference)
    record = validation_callback(losses, dataset, group, args.seed, HEADS[0], xref,
                                 args.batch_size, device, source=None)

    def log(epoch, train_loss, model):
        record(epoch, train_loss, model)
        write_table(pd.DataFrame(losses), loss_path)

    detector = Detector(fit, reference, group_seed, args, device, epoch_callback=log)
    return BandWhiteningBlock(fit, reference, group_seed, args, device, group, detector=detector)


def run_bridge(cli, dataset, seed, out, device):
    args = argparse.Namespace(seed=seed, epochs=5, batch_size=8, z24_windows=8, layer_probe=False,
                              replicates=MASKS, z24_root=cli.z24_root, hell_h5=cli.hell_h5)
    losses = []
    loss_path = out / "epoch_losses.csv"

    def make_block(fit, reference, group_seed, opts, accelerator, group):
        return fit_logged_block(fit, reference, group_seed, opts, accelerator, group, dataset, losses, loss_path)

    if dataset == "Z24":
        rows, masks, fits = run_z24(args, device, make_block=make_block)
    else:
        rows, masks, fits = run_hellbridge(args, device, out, make_block=make_block)

    trial = evaluate(dataset, rows, masks, fits, out, methods=HEADS, share_native_direction=True)
    sign = int(trial.score_sign.iloc[0])
    if dataset == "Z24":
        matched = trial.loc[trial.policy.eq("masked_q90")]
    else:
        alerts, states = calibration_report(out / "scores.csv.gz", HEADS)
        alerts.to_csv(out / "calibration_by_mask.csv", index=False)
        states.to_csv(out / "alarms_by_damage_state.csv", index=False)
        matched = alerts.loc[alerts.policy.eq("same_mask_calibration") & alerts.alpha.eq(.05)]
        matched = matched.rename(columns={"recall_at_fpr_05": "recall_low_fpr"})

    summary = matched.groupby(["condition", "method"], as_index=False)[list(METRICS)].mean()
    return summary.assign(dataset=dataset, seed=seed, score_sign=sign)


def write_table(table, path):
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def report(results, out):
    per_seed = pd.concat(results, ignore_index=True)
    write_table(per_seed, out / "by_seed.csv")
    group = per_seed.groupby(["dataset", "condition", "method"])
    summary = group[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.join(group.seed.nunique().rename("seeds")).reset_index()
    write_table(summary, out / "summary_mean_sd.csv")
    paired = per_seed.pivot(index=["dataset", "condition", "seed"], columns="method", values="auc").reset_index()
    for baseline in HEADS[:-1]:
        paired[f"delta_vs_{baseline}"] = paired.band_whitened - paired[baseline]
    write_table(paired, out / "paired_auc_by_seed.csv")
    targets = pd.DataFrame(
        (dict(dataset=dataset, condition=c, paper_comparator=name, paper_auc=auc)
         for dataset, values in PAPER_TARGETS.items()
         for c, (name, auc) in zip(CONDITIONS, values, strict=True))
    )
    candidate = summary.loc[summary.method.eq("band_whitened")]
    context = candidate[["dataset", "condition", "seeds", "auc_mean", "auc_std"]].merge(
        targets, on=["dataset", "condition"], validate="one_to_one")
    context["delta_vs_paper_3seed_mean"] = context.auc_mean - context.paper_auc
    write_table(context, out / "paper_table_context.csv")
    print(summary[["dataset", "condition", "method", "seeds", "auc_mean", "auc_std",
                   "recall_low_fpr_mean", "ba_mean", "fpr_mean"]].round(4).to_string(index=False), flush=True)


def smoke():
    from types import SimpleNamespace

    torch.set_num_threads(2)
    fit = np.random.default_rng(7).standard_normal((6, 5, LENGTH)).astype("float32")
    ref = np.random.default_rng(8).standard_normal((4, 5, LENGTH)).astype("float32")
    raw = np.random.default_rng(9).standard_normal((3, 5, LENGTH)).astype("float32")
    args = SimpleNamespace(batch_size=4, epochs=1, layer_probe=False)
    block = BandWhiteningBlock(fit, ref, SEEDS[0], args, torch.device("cpu"), "synthetic")
    for mask in (np.ones(5, bool), np.array([True, False, True, True, False]),
                 np.array([False, False, True, False, False])):
        x = block.prepare(raw)[0]
        result = block.scores(x, mask)
        assert result.shape == (3, len(HEADS)) and np.isfinite(result).all()
        np.testing.assert_allclose(result[:, 0], block.detector.score(x, mask)[0], atol=1e-6)
        altered = x.copy()
        altered[:, ~mask] += 100
        np.testing.assert_allclose(result, block.scores(altered, mask), atol=1e-6)
        if mask.sum() == 1:
            np.testing.assert_allclose(result[:, 2], result[:, 3], atol=1e-5)
    sine = torch.sin(2 * torch.pi * 8 * torch.arange(LENGTH) / SAMPLE_RATE)[None, None]
    powers = [band.abs().square().sum().item() for band in block.bands.coefficients(sine)]
    assert int(np.argmax(powers)) == 1, powers
    print("CLMM_BAND_WHITENING_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, default=Z24_INPUT)
    parser.add_argument("--hell-h5", type=Path, default=HELL_INPUT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEEDS[0]])
    parser.add_argument("--smoke-test", action="store_true")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke()
        return
    if cli.out is None:
        parser.error("--out is required")
    if len(set(cli.seeds)) != len(cli.seeds) or any(seed not in SEEDS[:3] for seed in cli.seeds):
        parser.error(f"Choose unique seeds from {SEEDS[:3]}")
    for path in (cli.z24_root / "metadata/records_manifest.csv", cli.hell_h5):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU for the real data.")
    torch.set_num_threads(2)
    cli.out.mkdir(parents=True, exist_ok=True)
    provenance = dict(window_points=LENGTH, sample_rate=SAMPLE_RATE, segment=SEGMENT, stride=STRIDE,
                      bands=BANDS, shrinkage=CORRELATION_SHRINKAGE, masks=MASKS, heads=HEADS,
                      train_epochs=5, batch_size=8, z24_windows=8, loss_logging="train and healthy-reference MSE",
                      z24_root=str(cli.z24_root),
                      hell_h5=str(cli.hell_h5), protocol="docs/en/protocol_clmm_band_whitening.md")
    path = cli.out / "protocol.json"
    config = json.dumps(provenance, indent=2)
    if path.is_file() and path.read_text(encoding="utf-8") != config:
        raise ValueError(f"Conflicting protocol in {cli.out}")
    path.write_text(config, encoding="utf-8")
    results, losses = [], []
    for seed in cli.seeds:
        for dataset in DATASETS:
            folder = cli.out / f"seed_{seed}" / dataset
            saved = folder / "seed_table.csv"
            if saved.is_file():
                print(f"REUSE {dataset} {seed}", flush=True)
                table = pd.read_csv(saved)
            else:
                start = time.perf_counter()
                print(f"RUN {dataset} seed={seed}", flush=True)
                folder.mkdir(parents=True, exist_ok=True)
                table = run_bridge(cli, dataset, seed, folder, torch.device("cuda"))
                write_table(table, saved)
                print(f"SEED_DONE {dataset} {seed} elapsed_s={time.perf_counter()-start:.1f}", flush=True)
            keys = set(table[["condition", "method"]].itertuples(index=False, name=None))
            expected = {(condition, method) for condition in CONDITIONS for method in HEADS}
            if keys != expected or len(table) != len(expected) or not np.isfinite(table[list(METRICS)]).all().all():
                raise ValueError(f"Invalid seed metrics for {dataset}/{seed}")
            results.append(table)
            losses.append(pd.read_csv(folder / "epoch_losses.csv"))
            write_table(pd.concat(losses, ignore_index=True), cli.out / "epoch_losses_all.csv")
            report(results, cli.out)
    print(f"CLMM_BAND_WHITENING_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
