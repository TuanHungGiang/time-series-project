"""Pair CLMM with a healthy-only LSTM autoencoder branch on native Z24 windows."""

import argparse
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import run_z24_clmm_sensor_conv as archive
from clmm_timesnet import mask_pair_block as protocol
from clmm_timesnet.models.backbone import seed_everything
from clmm_timesnet.whitening_two_bridges_kaggle import CANDIDATE, Z24WhiteningAudit

METHOD = "clmm_lstm_ae"
CONTROL = "clmm_whitening_control"
LSTM = "lstm_ae_observed_control"
NATIVE = archive.NATIVE
LOWER = CANDIDATE + "_lower_raw"
PATCH = 16
HIDDEN = 16
LSTM_EPOCHS = 8
WEIGHT = 0.5
DIRECTIONS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
FUSIONS = {pair: f"fusion_{index}" for index, pair in enumerate(DIRECTIONS)}


class ReverseLSTMAutoencoder(nn.Module):
    """Encode ordered time patches and reconstruct them in reverse order."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(PATCH, HIDDEN, batch_first=True)
        self.decoder = nn.LSTM(1, HIDDEN, batch_first=True)
        self.project = nn.Linear(HIDDEN, PATCH)

    def errors(self, patches):
        _, state = self.encoder(patches)
        decoder_input = patches.new_zeros((len(patches), patches.shape[1], 1))
        decoded, _ = self.decoder(decoder_input, state)
        return (self.project(decoded) - patches.flip(1)).square().mean(dim=(1, 2))


class ObservedLSTM:
    """Train once per healthy setup; score each surviving sensor independently."""

    def __init__(self, fit, reference, seed, device, group, log):
        self.device = device
        seed_everything(seed + 31001)
        self.ae = ReverseLSTMAutoencoder().to(device)
        samples = torch.as_tensor(fit.reshape(-1, archive.POINTS // PATCH, PATCH), dtype=torch.float32)
        loader = DataLoader(TensorDataset(samples), batch_size=32, shuffle=True,
                            generator=torch.Generator().manual_seed(seed + 31001))
        optimizer = torch.optim.AdamW(self.ae.parameters(), lr=1e-3)
        for epoch in range(1, LSTM_EPOCHS + 1):
            self.ae.train()
            total = 0.0
            for (batch,) in loader:
                batch = batch.to(device)
                loss = self.ae.errors(batch).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(batch)
            self.ae.eval()
            healthy = self.channel_error(reference)
            log.append(dict(group=group, seed=seed, epoch=epoch, train_loss=total / len(samples),
                            val_loss=float(healthy.mean())))
        log_healthy = np.log1p(healthy)
        self.center = np.median(log_healthy, axis=0)
        mad = 1.4826 * np.median(np.abs(log_healthy - self.center), axis=0)
        self.scale = np.maximum.reduce((mad, .25 * log_healthy.std(axis=0), np.full_like(mad, .02)))

    @torch.inference_mode()
    def channel_error(self, data):
        samples = torch.as_tensor(data.reshape(-1, archive.POINTS // PATCH, PATCH),
                                  dtype=torch.float32, device=self.device)
        score = torch.cat([self.ae.errors(chunk) for chunk in samples.split(64)])
        return score.cpu().numpy().reshape(data.shape[:2])

    def scores(self, data, kept):
        error = np.log1p(self.channel_error(data[:, kept, :]))
        return ((error - self.center[kept]) / self.scale[kept]).mean(axis=1)

class CLMMLSTM:
    columns = (NATIVE, CANDIDATE, LOWER, LSTM, *FUSIONS.values())

    def __init__(self, fit, reference, seed, args, device, group):
        self.clmm = Z24WhiteningAudit(fit, reference, seed, args, device, group)
        self.lstm = ObservedLSTM(self.prepare(fit)[0], self.prepare(reference)[0], seed, device, group, args.lstm_log)

    def prepare(self, raw):
        return self.clmm.prepare(raw)

    def scores(self, data, kept):
        old = self.clmm.scores(data, kept)
        cols = self.clmm.columns
        native, upper, lower = (old[:, cols.index(name)] for name in (NATIVE, CANDIDATE, LOWER))
        lstm = self.lstm.scores(data, kept)
        branches = {1: upper, -1: lower}
        # Candidate columns preserve window-level fusion before the record median.
        fused = [(1 - WEIGHT) * branches[native_sign] + WEIGHT * native_sign * lstm_sign * lstm
                 for native_sign, lstm_sign in DIRECTIONS]
        return np.column_stack((native, upper, lower, lstm, *fused))


def orient_rows(rows):
    frame = pd.DataFrame(rows)
    native = protocol.native_score_direction("Z24", frame, NATIVE)
    lstm = protocol.native_score_direction("Z24", frame, LSTM)
    choice = FUSIONS[native, lstm]
    branch = CANDIDATE if native > 0 else LOWER
    output = []
    for row in rows:
        clean = {k: v for k, v in row.items() if k not in (CANDIDATE, LOWER, *FUSIONS.values())}
        # The shared evaluator subsequently multiplies all three raw scores by native.
        clean.update({METHOD: row[choice], CONTROL: row[branch], LSTM: native * lstm * row[LSTM]})
        output.append(clean)
    return output, native, lstm


def export_comparison(metrics, out):
    selected = metrics.loc[metrics.policy.eq("masked_q90") & metrics.condition.isin(archive.TARGET)].copy()
    selected["loss_percent"] = selected.condition.map(archive.TARGET)
    counts = selected.groupby(["method", "loss_percent"]).size()
    if len(counts) != 6 or not counts.eq(len(archive.MASKS)).all():
        raise ValueError("Missing paired masks for the proposed score or its two controls")
    means = selected.groupby(["loss_percent", "method"], as_index=False)[archive.METRICS].mean()
    means.to_csv(out / "z24_component_scores_30_50.csv", index=False)
    baseline = pd.read_csv(StringIO(archive.BASELINE_CSV))
    result = means.loc[means.method.eq(METHOD)]
    comparison = pd.concat([result, baseline], ignore_index=True)
    comparison = comparison[["loss_percent", "method", *archive.METRICS]].sort_values(
        ["loss_percent", "auc"], ascending=[True, False],
    )
    comparison.to_csv(out / "z24_comparison_30_50.csv", index=False)
    print(comparison.round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.z24_root / "metadata/records_manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU.")
    torch.set_num_threads(2)
    config = argparse.Namespace(
        z24_root=args.z24_root, seed=archive.SEED, epochs=5, adapter_epochs=8, batch_size=8,
        z24_windows=8, strength=.50, gain_weight=.25, replicates=archive.MASKS,
        layer_probe=False, segment_consensus=False, residual_whitening=True,
        train_log=[], reference_log=[], lstm_log=[],
    )
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows, masks, fits = protocol.run_z24(config, torch.device("cuda"), make_block=CLMMLSTM)
    oriented, native_sign, lstm_sign = orient_rows(rows)
    metrics = protocol.evaluate("Z24", oriented, masks, fits, out,
                                methods=(METHOD, CONTROL, LSTM), share_native_direction=True)
    export_comparison(metrics, out)
    pd.DataFrame(config.train_log).to_csv(out / "adapter_losses.csv", index=False)
    pd.DataFrame(config.lstm_log).to_csv(out / "lstm_ae_losses.csv", index=False)
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=archive.SEED, points=archive.POINTS, mask_ids=list(archive.MASKS),
        lstm_epochs=LSTM_EPOCHS, patch_points=PATCH, hidden_size=HIDDEN,
        lstm_weight=WEIGHT, native_sign=native_sign,
        lstm_sign=lstm_sign, direction_source="labeled clean validation records, separately by score",
        baseline_source="time-sere-45451a (18), seed 20270905, mask_matched",
    ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
