"""q1400: CLMM-Net with one healthy-only score head on Z24 and HellBridge (protocol: docs/protocol_two_tail_head.md).

S_w = Z_w + w * |Z_E|; w is chosen per bridge by the healthy-session shift on healthy validation windows only.
No damage label orients any score of this protocol (the label-oriented sign of the older runners is kept only as a
diagnostic column and for the TimesNet baseline convention of the existing evaluator).
"""

import argparse
from functools import partial
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

import run_clmm_shared_early_stop as shared
import run_clmm_weighted_energy_shared as weighted
from clmm_timesnet.mask_pair_block import native_score_direction

WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0)
TIE = 0.01
PAPER = shared.PAPER
NATIVE = shared.NATIVE
ONE_SIDED = "energy_weighted_oneside_diag"
TWO_W = "energy_weighted_two_tail"
TWO_U = "energy_zero_filled_two_tail"
SELECTED = "clmm_head_selected"
CONTROLS = (TWO_W, TWO_U)


def head_name(w):
    return "clmm_head_w" + f"{w:g}".replace(".", "p")


HEADS = tuple(head_name(w) for w in WEIGHTS)
METHODS = (NATIVE, PAPER, *HEADS, SELECTED, *CONTROLS, ONE_SIDED)


def healthy_validation(frame):
    """Rows that selection may use: healthy validation windows, nothing else."""
    healthy = frame.loc[frame.split.eq("val") & frame.label.eq(0)]
    if healthy.empty or not healthy.split.eq("val").all() or healthy.label.ne(0).any():
        raise ValueError("Selection needs healthy validation rows")
    return healthy


def sessions(healthy):
    for key in ("group", "record_id"):
        if healthy[key].nunique() >= 2:
            return healthy[key]
    order = healthy.sort_values("sample_id")
    half = pd.Series(np.arange(len(order)) * 2 // len(order), index=order.index)
    return half.reindex(healthy.index)


def shift(healthy, column):
    """Healthy-session shift of one candidate score (lower = less dependent on the session)."""
    session = sessions(healthy)
    worst = 0.0
    for _, block in healthy.assign(_s=session).groupby("condition"):
        values = []
        for _, rep in block.groupby("replicate"):
            med = rep.groupby("_s")[column].median()
            mad = rep.groupby("_s")[column].apply(lambda s: 1.4826 * np.median(np.abs(s - s.median())))
            scale = max(float(np.median(mad)), 0.05 * float(rep[column].std(ddof=0)), 1e-8)
            values.append((med.max() - med.min()) / scale)
        worst = max(worst, float(np.mean(values)))
    return worst


def choose_weight(frame):
    healthy = healthy_validation(frame)
    table = {w: shift(healthy, head_name(w)) for w in WEIGHTS}
    best = min(table.values())
    chosen = min(w for w, value in table.items() if value <= best + TIE)
    return chosen, table


def orient_and_head(dataset, rows, out):
    frame = pd.DataFrame(rows)
    native = native_score_direction(dataset, frame, NATIVE)  # baseline convention only
    one_sided = native_score_direction(dataset, frame, weighted.WEIGHTED)  # diagnostic only
    for row in rows:
        row.pop(shared.LOWER, None)
        z_w, z_e, z_u = row[PAPER], row[weighted.WEIGHTED], row[weighted.UNIFORM]
        for w in WEIGHTS:
            row[head_name(w)] = z_w + w * abs(z_e)
        row[TWO_W], row[TWO_U] = abs(z_e), abs(z_u)
        row[ONE_SIDED] = z_e * one_sided
        row.pop(weighted.WEIGHTED)
        row.pop(weighted.UNIFORM)
    chosen, table = choose_weight(pd.DataFrame(rows))
    (out / "selection.json").write_text(json.dumps(
        dict(dataset=dataset, chosen_w=chosen, shift_by_w={str(w): v for w, v in table.items()},
             rule="healthy validation windows only; smallest shift, ties within 0.01 to the smaller w"), indent=2),
        encoding="utf-8")
    print(f"{dataset}: selected w={chosen}; shift={table}", flush=True)
    for row in rows:
        row[SELECTED] = row[head_name(chosen)]
        # The evaluator multiplies every method by the native sign; cancel it so only fixed rules orient these scores.
        for name in (PAPER, *HEADS, SELECTED, *CONTROLS):
            row[name] *= native
        row[ONE_SIDED] *= native


def run_dataset(cli, dataset, out, device):
    out.mkdir(parents=True, exist_ok=True)
    completed = out / "completed_metrics.csv"
    if completed.is_file():
        print(f"Reusing completed {dataset} scores", flush=True)
        return pd.read_csv(completed)
    factory = partial(
        weighted.WeightedCLMM, patience=cli.patience, adapter_epochs=cli.adapter_epochs,
        backbone_checkpoints=shared.LossRows(out / "backbone_checkpoints.csv"),
        adapter_log=shared.LossRows(out / "adapter_losses.csv"),
        adapter_checkpoints=shared.LossRows(out / "adapter_checkpoints.csv"),
        weight_log=shared.LossRows(out / "sensor_weights.csv"),
    )
    result = shared.run_job(
        cli, dataset, NATIVE, cli.seed, out, None, device,
        timesnet_factory=factory, timesnet_methods=METHODS,
        orient_rows=lambda name, rows: orient_and_head(name, rows, out),
        epochs=cli.epochs, train_batch_size=cli.train_batch_size,
    )
    tmp = completed.with_suffix(".tmp")
    result.to_csv(tmp, index=False)
    tmp.replace(completed)
    return result


def judge(summary):
    """Pilot rules of the protocol, applied mechanically to summary.csv."""
    rows = []
    for dataset, group in summary.groupby("dataset"):
        for loss in (30, 50):
            part = group.loc[group.loss_percent.eq(loss)].set_index("method")
            sel, nat, pap = (part.loc[m] for m in (SELECTED, NATIVE, PAPER))
            best_control = max(part.loc[m, "auc"] for m in CONTROLS)
            rule1 = sel.auc >= nat.auc and sel.auc >= pap.auc
            rule2 = sel.recall_low_fpr >= nat.recall_low_fpr - 0.05
            rule3 = sel.auc >= best_control - 0.02
            rows.append(dict(dataset=dataset, loss_percent=loss, auc_selected=sel.auc, auc_native=nat.auc,
                             auc_clmm_paper=pap.auc, auc_best_control=best_control,
                             recall_low_fpr_selected=sel.recall_low_fpr, recall_low_fpr_native=nat.recall_low_fpr,
                             rule1_auc_vs_timesnet_and_paper=rule1, rule2_recall_low_fpr=rule2,
                             rule3_vs_best_control=rule3))
    table = pd.DataFrame(rows)
    table["accepted_for_confirmation"] = table.groupby("dataset")[["rule1_auc_vs_timesnet_and_paper", "rule2_recall_low_fpr"]].transform("all").all(axis=1)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--hell-h5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--adapter-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--train-batch-size", type=int, default=weighted.TRAIN_BATCH)
    parser.add_argument("--seed", type=int, default=shared.SEED)
    cli = parser.parse_args()
    if min(cli.epochs, cli.adapter_epochs, cli.patience, cli.train_batch_size) < 1:
        parser.error("Epoch budgets, patience and batch size must be positive.")
    for path in (cli.z24_root / "metadata/records_manifest.csv", cli.hell_h5):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU accelerator.")
    torch.set_num_threads(2)
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        protocol="q1400-two-tail-head-v1", datasets=list(shared.DATASETS), seed=cli.seed, points=1024,
        backbone_epochs=cli.epochs, adapter_epochs=cli.adapter_epochs, patience=cli.patience,
        train_batch_size=cli.train_batch_size, weights=list(WEIGHTS), tie=TIE,
        head="S_w = Z_w(upper tail) + w*|Z_E|", selection="healthy validation windows only (session shift)",
        masks=list(shared.MASKS), z24=str(cli.z24_root), hellbridge=str(cli.hell_h5),
    )
    config = out / "protocol.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"Output folder already contains scores from another configuration: {out}")
    config.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    device = torch.device("cuda")
    tables = [run_dataset(cli, dataset, out / dataset, device) for dataset in shared.DATASETS]
    shared.summarize(out, tables)
    judgement = judge(pd.read_csv(out / "summary.csv"))
    judgement.to_csv(out / "pilot_judgement.csv", index=False)
    print(judgement.round(4).to_string(index=False), flush=True)
    selections = [json.loads((out / d / "selection.json").read_text(encoding="utf-8")) for d in shared.DATASETS]
    (out / "selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    print(shutil.make_archive(str(out), "zip", root_dir=out), flush=True)


if __name__ == "__main__":
    main()
