"""Recreate only two Z24 LSTM scores when archived Kaggle outputs are unavailable."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import audit_z24_lstm_energy as audit
from run_z24_clmm_lstm_ae import ObservedLSTM
from clmm_timesnet import mask_pair_block as protocol
from clmm_timesnet.data.hellbridge import Normalizer
from clmm_timesnet.models.backbone import seed_everything

SEED = 20270905
BASELINE_REFERENCE = dict(zip(audit.RATES, (.865079, .882540), strict=True))
NEW_REFERENCE = dict(zip(audit.RATES, (.6494708994708994, .6515873015873016), strict=True))


class LSTMScores:
    columns = (audit.OLD, audit.NEW)

    def __init__(self, fit, reference, seed, args, device, group, source):
        self.scaler = Normalizer.fit(fit)
        train, healthy = (self.scaler.transform(x) for x in (fit, reference))
        self.device = device
        self.source = source
        seed_everything(seed)
        self.original = source.fit_reconstructor(audit.OLD, train, 5, 8, device)
        values = self.old_native_scores(healthy)
        self.center = np.median(values)
        self.scale = max(1.4826 * np.median(np.abs(values - self.center)), .25 * values.std(), 1e-4)
        self.latest = ObservedLSTM(train, healthy, seed, device, group, args.lstm_log)

    def prepare(self, raw):
        return (self.scaler.transform(raw),)

    def old_native_scores(self, values):
        raw = self.source.score_reconstructor(audit.OLD, self.original, values, 8, self.device)
        return np.log1p(np.asarray(raw, dtype=np.float64))

    def scores(self, data, kept):
        masked = np.where(kept[None, :, None], data, 0.0)
        original = (self.old_native_scores(masked) - self.center) / self.scale
        return np.column_stack((original, self.latest.scores(data, kept)))


def orient_and_compare(rows, masks, root, out):
    scores = pd.DataFrame(rows)
    signs = {model: protocol.native_score_direction("Z24", scores, model) for model in LSTMScores.columns}
    for model in LSTMScores.columns:
        scores[model] *= signs[model]
    mask_frame = pd.DataFrame(masks)
    scores.to_csv(out / "regenerated_lstm_scores.csv.gz", index=False)
    mask_frame.to_csv(out / "masks.csv", index=False)
    paired = audit.pair_test(scores, scores, mask_frame, mask_frame)
    checks = []
    for loss, baseline in BASELINE_REFERENCE.items():
        current = paired.loc[paired.condition.eq(loss)]
        for model, expected in ((audit.OLD, baseline), (audit.NEW, NEW_REFERENCE[loss])):
            auc = np.mean([roc_auc_score(g.label, g[model]) for _, g in current.groupby("replicate")])
            checks.append(dict(condition=loss, method=model, old_notebook_auroc=expected,
                               regenerated_auroc=auc, delta_pp=100 * (auc - expected)))
    pd.DataFrame(checks).to_csv(out / "regenerated_vs_archive.csv", index=False)
    manifest = audit.load_manifest(root).assign(record_id=lambda data: data.record_id.astype(str))
    paired, energy_direction = audit.energy_scores(manifest, paired)
    audit.diagnose(paired, out)
    return signs, energy_direction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("z24-root", "baseline-source", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for path in (args.z24_root / "metadata/records_manifest.csv",
                 args.baseline_source / "run_hellbridge_source_baselines.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU.")
    sys.path.insert(0, str(args.baseline_source.resolve()))
    import run_hellbridge_source_baselines as source

    torch.set_num_threads(2)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    options = argparse.Namespace(
        z24_root=args.z24_root, z24_windows=8, seed=SEED,
        replicates=tuple(sorted(audit.REPLICATES)), lstm_log=[],
    )

    def create_block(fit, reference, seed, config, device, group):
        return LSTMScores(fit, reference, seed, config, device, group, source)

    rows, masks, fits = protocol.run_z24(options, torch.device("cuda"), make_block=create_block)
    signs, energy_direction = orient_and_compare(rows, masks, args.z24_root, out)
    pd.DataFrame(options.lstm_log).to_csv(out / "new_lstm_losses.csv", index=False)
    (out / "fit_groups.json").write_text(json.dumps(fits, indent=2), encoding="utf-8")
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=SEED, points=1024, masks=list(options.replicates),
        source="regenerated after Kaggle artifacts were lost", signs=signs,
        energy_direction=energy_direction, original_lstm_epochs=5, new_lstm_epochs=8,
    ), indent=2), encoding="utf-8")
    archive = shutil.make_archive(str(out), "zip", root_dir=out)
    print(f"Saved regenerated scores, masks, and audit: {archive}", flush=True)


if __name__ == "__main__":
    main()
