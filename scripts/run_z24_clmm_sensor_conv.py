"""Z24-only CLMM + shared per-sensor Conv1D on the native 1,024-point protocol."""

import argparse
from io import StringIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clmm_timesnet.mask_pair_block import evaluate, native_score_direction, run_z24
from clmm_timesnet.whitening_two_bridges_kaggle import CANDIDATE, MASKS, Z24WhiteningAudit
from clmm_timesnet.models.backbone import seed_everything

SEED = 20270905
POINTS = 1024
CONV_EPOCHS = 8
PATCH = 32
WEIGHT = 0.25
NATIVE = "timesnet_native"
PROPOSED = "clmm_sensor_conv1d"
LOWER = PROPOSED + "_lower_raw"
TARGET = {"sensor_0.30": 30, "sensor_0.50": 50}
METRICS = ["auc", "recall_low_fpr", "recall", "fpr"]

# Archived seed 20270905, time-sere-45451a (18), Z24 mask_matched.
# These are stored observations (rounded to six decimals), not new fits.
BASELINE_CSV = """method,loss_percent,auc,recall,fpr,recall_low_fpr
cnn_ae_1d,30,0.842328,0.095238,0.000000,0.523810
cnn_ae_1d,50,0.752381,0.103175,0.000000,0.230159
lstm_ae,30,0.865079,0.431746,0.000000,0.636508
lstm_ae,50,0.882540,0.339683,0.000000,0.663492
moderntcn,30,0.861640,0.434921,0.000000,0.634921
moderntcn,50,0.877778,0.339683,0.000000,0.660317
pca_spe,30,0.860053,0.436508,0.000000,0.639683
pca_spe,50,0.875397,0.339683,0.000000,0.668254
scatterad,30,0.852116,0.361905,0.000000,0.626984
scatterad,50,0.874868,0.277778,0.000000,0.661905
timesnet_native,30,0.823545,0.404762,0.033333,0.588889
timesnet_native,50,0.838624,0.304762,0.033333,0.598413
tranad,30,0.805556,0.079365,0.000000,0.192063
tranad,50,0.804497,0.101587,0.000000,0.136508
"""


class SensorConv(nn.Module):
    """Shared weights across sensors, with no cross-sensor operation."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(2, 8, 15, stride=4, padding=7), nn.GELU(),
            nn.Conv1d(8, 8, 9, stride=4, padding=4), nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(8, 8, 8, stride=4, padding=2), nn.GELU(),
            nn.ConvTranspose1d(8, 1, 8, stride=4, padding=2),
        )
        phase = torch.arange(POINTS).div(PATCH, rounding_mode="floor").remainder(2).bool()
        self.register_buffer("phase", phase.view(1, 1, -1))

    def masked_error(self, x, hidden):
        hidden = hidden.expand_as(x)
        inp = torch.cat((x.masked_fill(hidden, 0.0), (~hidden).to(x.dtype)), dim=1)
        squared = (self.decoder(self.encoder(inp)) - x).square()
        return squared.masked_fill(~hidden, 0.0).mean(dim=(1, 2)) * 2

    @torch.inference_mode()
    def score(self, x):
        return (self.masked_error(x, self.phase) + self.masked_error(x, ~self.phase)) / 2


class WithSensorConv:
    columns = (NATIVE, PROPOSED, LOWER)

    def __init__(self, fit, reference, seed, args, device, group):
        self.audit = Z24WhiteningAudit(fit, reference, seed, args, device, group)
        self.device = device
        seed_everything(seed + 19001)
        self.conv = SensorConv().to(device)
        fit_array = self.prepare(fit)[0]
        reference_array = self.prepare(reference)[0]
        samples = torch.as_tensor(fit_array.reshape(-1, 1, POINTS))
        loader = DataLoader(TensorDataset(samples), batch_size=32, shuffle=True,
                            generator=torch.Generator().manual_seed(seed + 19001))
        optimizer = torch.optim.AdamW(self.conv.parameters(), lr=1e-3)
        for epoch in range(1, CONV_EPOCHS + 1):
            self.conv.train()
            total = 0.0
            for (batch,) in loader:
                batch = batch.to(device)
                offset = torch.randint(PATCH, (), device="cpu").item()
                hidden = self.conv.phase.roll(offset, dims=-1)
                loss = (self.conv.masked_error(batch, hidden) + self.conv.masked_error(batch, ~hidden)).mean() / 2
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            self.conv.eval()
            validation = float(np.expm1(self.sensor_log_error(reference_array)).mean())
            args.conv_log.append(dict(group=group, seed=seed, epoch=epoch,
                                      train_loss=total / len(samples), val_loss=validation))
        ref = self.sensor_log_error(reference_array)
        self.center = np.median(ref, axis=0)
        mad = 1.4826 * np.median(np.abs(ref - self.center), axis=0)
        self.scale = np.maximum.reduce((mad, .25 * ref.std(axis=0), np.full_like(mad, .02)))

    def prepare(self, raw):
        return self.audit.prepare(raw)

    def sensor_log_error(self, data):
        shape = data.shape[:2]
        x = torch.as_tensor(data.reshape(-1, 1, POINTS), device=self.device, dtype=torch.float32)
        values = torch.cat([self.conv.score(part) for part in x.split(64)])
        return np.log1p(values.cpu().numpy().reshape(shape))

    def scores(self, data, kept):
        old = self.audit.scores(data, kept)
        channel_error = self.sensor_log_error(data[:, kept, :])
        deviations = np.abs((channel_error - self.center[kept]) / self.scale[kept])
        extra = np.minimum(deviations, 6).mean(axis=1)
        native = old[:, self.audit.columns.index(NATIVE)]
        upper = old[:, self.audit.columns.index(CANDIDATE)]
        lower = old[:, self.audit.columns.index(CANDIDATE + "_lower_raw")]
        return np.column_stack((native, upper + WEIGHT * extra, lower - WEIGHT * extra))


def compare(metrics, out):
    selected = metrics.loc[metrics.policy.eq("masked_q90") & metrics.condition.isin(TARGET)].copy()
    selected["loss_percent"] = selected.condition.map(TARGET)
    if selected.groupby("loss_percent").size().to_dict() != {30: len(MASKS), 50: len(MASKS)}:
        raise ValueError("Missing proposed mask results")
    result = selected.groupby("loss_percent", as_index=False)[METRICS].mean()
    result["method"] = PROPOSED
    baseline = pd.read_csv(StringIO(BASELINE_CSV))
    comparison = pd.concat([result, baseline], ignore_index=True)
    comparison = comparison[["loss_percent", "method", *METRICS]]
    comparison = comparison.sort_values(["loss_percent", "auc"], ascending=[True, False])
    comparison.to_csv(out / "z24_comparison_30_50.csv", index=False)
    for metric in METRICS[:3]:
        reference = baseline.groupby("loss_percent")[metric].max()
        result[f"gap_to_best_baseline_{metric}_pp"] = 100 * (result[metric] - result.loss_percent.map(reference))
    result.to_csv(out / "z24_proposed_30_50.csv", index=False)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    cli = parser.parse_args()
    manifest = cli.z24_root / "metadata/records_manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU.")
    torch.set_num_threads(2)
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    config = argparse.Namespace(
        z24_root=cli.z24_root, seed=SEED, epochs=5, adapter_epochs=8, batch_size=8,
        z24_windows=8, strength=.50, gain_weight=.25, replicates=MASKS,
        layer_probe=False, segment_consensus=False, residual_whitening=True,
        train_log=[], reference_log=[], conv_log=[],
    )
    rows, masks, fits = run_z24(config, torch.device("cuda"), make_block=WithSensorConv)
    direction = native_score_direction("Z24", pd.DataFrame(rows))
    for row in rows:
        lower = row.pop(LOWER)
        if direction < 0:
            row[PROPOSED] = lower
    metrics = evaluate("Z24", rows, masks, fits, out, methods=(PROPOSED,), share_native_direction=True)
    pd.DataFrame(config.conv_log).to_csv(out / "conv1d_losses.csv", index=False)
    pd.DataFrame(config.train_log).to_csv(out / "adapter_losses.csv", index=False)
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=SEED, points=POINTS, masks=list(MASKS), backbone_epochs=config.epochs,
        adapter_epochs=config.adapter_epochs, conv_epochs=CONV_EPOCHS, patch=PATCH,
        conv_weight=WEIGHT, baseline_source="time-sere-45451a (18), seed 20270905, mask_matched",
        tail=direction, primary_recall_fpr=0.0,
    ), indent=2), encoding="utf-8")
    print(compare(metrics, out).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
