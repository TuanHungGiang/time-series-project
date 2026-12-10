"""Diagnostic (no protocol change): why does CLMM-Net AUC rise when one HellBridge sensor is removed?

Trains the q1350 HellBridge TimesNet+adapter block for ONE seed with the q1350 settings (batch 48, 50 epochs, patience 10),
then scores the clean case and every drop-one case and stores ALL score columns, including `clmm_paper`
(the stored q1350 files keep only timesnet_native and clmm_local_scan). Scoring follows the q1350 one-loss path
(MatchedSingleSensorScore). Writes scores_all_columns.csv.gz and auc_by_condition.csv; nothing is tuned.

Run: python scripts/diagnose_clmm_paper_column.py --hell-h5 ... --baseline-dir ... --out ... [--seed 20270905]
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clmm_timesnet import qugs_hellbridge_observed_sensors as obs  # noqa: E402
from clmm_timesnet.qugs_hellbridge_benchmark import load_hb, start_model, validate  # noqa: E402
from clmm_timesnet.qugs_hellbridge_single_sensor import MatchedSingleSensorScore  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hell-h5", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270905)
    cli = parser.parse_args()
    cli.device, cli.epochs, cli.patience, cli.batch_size, cli.clmm, cli.local_scan = "cuda", 50, 10, 48, True, True
    torch.set_num_threads(2)
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    cli.out.mkdir(parents=True, exist_ok=True)
    raw = load_hb(cli.hell_h5, cli.out)
    validate(raw)
    data, _, _, _ = obs.design(raw, grouped=False)
    folder = cli.out / "run"
    folder.mkdir(exist_ok=True)
    block = start_model(data, cli.seed, "timesnet_native", cli, source, folder)
    scorer = MatchedSingleSensorScore(block)
    print("columns:", block.columns, flush=True)
    val, test = data.part("val"), data.part("test")
    manifest = data.manifest
    val_in, test_in = (scorer.prepare(data.raw[i]) for i in (val, test))
    y = manifest.loc[test, "label"].to_numpy()
    frames, rows = [], []
    for condition, replicate, kept in data.masks():
        cal, scores = scorer.scores(*val_in, kept=kept), scorer.scores(*test_in, kept=kept)
        columns = list(block.columns)
        for index, values in ((val, cal), (test, scores)):
            frame = manifest.loc[index, ["sample_id", "split", "label", "state"]].copy()
            frame[columns] = values
            frames.append(frame.assign(condition=condition, replicate=replicate))
        rows.append(dict(condition=condition, replicate=replicate, observed=int(kept.sum()),
                         **{f"auc_{c}": roc_auc_score(y, scores[:, i]) for i, c in enumerate(columns)}))
        print(condition, replicate, {k: round(v, 4) for k, v in rows[-1].items() if k.startswith("auc")}, flush=True)
    pd.concat(frames, ignore_index=True).to_csv(cli.out / "scores_all_columns.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(cli.out / "auc_by_condition.csv", index=False)
    print("DIAGNOSTIC_COMPLETE", cli.out, flush=True)


if __name__ == "__main__":
    main()
