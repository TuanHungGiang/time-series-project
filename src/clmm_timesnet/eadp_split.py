"""Spectral detectors on the data partition of the EADP preprint (docs/en/protocol_eadp_split.md)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("pca_relative", "pca_pairs", "spectral_autoencoder")
SEED, QUANTILE, BOOT = 20270905, 0.95, 5000
Z24_ROLES = {1: "fit", 2: "fit", 3: "fit", 4: "fit", 5: "ref", 6: "cal", 7: "cal", 8: "test", 9: "test"}
HB_PATTERN = "MVS_P2_{}_NM_Z_"


# ------------------------------------------------------------------ partitions

def z24_partition(meta):
    """Roles for the AVT records; state 01 by setup, state 08 apart, damage states as test."""
    state = meta.state.astype(int)
    role = np.full(len(meta), "", dtype=object)
    avt = meta.excitation.eq("avt").to_numpy()
    healthy = avt & (state == 1).to_numpy()
    role[healthy] = meta.setup[healthy].map(Z24_ROLES).to_numpy()
    role[avt & (state == 8).to_numpy()] = "state08"
    role[avt & meta.label.eq(1).to_numpy()] = "damage"
    return role


def hb_active_and_roles(meta, rms):
    uds = meta.state.eq("UDS").to_numpy()
    early = np.zeros(len(meta), bool)
    for _, part in meta[uds].groupby("record_id"):
        early[part.index[: int(0.7 * len(part))]] = True
    gate = 0.6 * np.median(rms[early])
    active = rms >= gate
    role = np.full(len(meta), "", dtype=object)
    for _, part in meta[uds & active].groupby("record_id"):
        idx = part.sort_values("window_index").index.to_numpy()
        n = len(idx)
        a, b, c = int(round(0.7 * n)), int(round(0.8 * n)), int(round(0.9 * n))
        role[idx[:a]], role[idx[a:b]], role[idx[b:c]], role[idx[c:]] = "fit", "ref", "cal", "test"
    role[(~uds) & active] = "damage"
    return role, float(gate), active


def load_hellbridge(h5):
    import h5py
    from scipy.signal import detrend

    from .axis_compare import CHANNELS

    rows, windows = [], []
    with h5py.File(h5, "r") as source:
        names = sorted(n for n in source if n.startswith("MVS_P2_") and "_NM_Z_" in n)
        for name in names:
            acc = source[name]["acceleration"]
            values = [np.asarray(acc[s][a], np.float32) for s, a in CHANNELS]
            n = min(map(len, values))
            signal = np.stack([v[:n] for v in values])
            state = name.split("_")[2]
            for i in range(n // 1024):
                windows.append(detrend(signal[:, i * 1024:(i + 1) * 1024], axis=1, type="linear").astype(np.float32))
                rows.append(dict(record_id=name, state=state, label=int(state != "UDS"), window_index=i))
            print(f"  load {name}: {n // 1024} windows", flush=True)
    if len(names) != 10:
        raise RuntimeError(f"Expected 10 P2_NM_Z recordings, found {len(names)}")
    return pd.DataFrame(rows), np.stack(windows)


# ------------------------------------------------------------------ metrics

def metrics(s):
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.zeros(len(s["test"])), np.ones(len(s["damage"]))]
    v = np.r_[s["test"], s["damage"]]
    thr = float(np.quantile(s["cal"], QUANTILE, method="higher"))
    recall, fpr = float((s["damage"] > thr).mean()), float((s["test"] > thr).mean())

    def recall_at(rate):
        cut = np.quantile(s["test"], 1 - rate, method="higher")
        return float((s["damage"] > cut).mean())

    row = dict(auroc=roc_auc_score(y, v), pauc05=roc_auc_score(y, v, max_fpr=0.05),
               recall_fpr10=recall_at(0.10), recall_fpr05=recall_at(0.05), threshold=thr,
               recall_thr=recall, fpr_thr=fpr, ba=0.5 * (recall + 1 - fpr),
               n_healthy_test=len(s["test"]), n_damage=len(s["damage"]))
    if "state08" in s:
        row["state08_alarm"] = float((s["state08"] > thr).mean())
    return row


def rank_auc(neg, pos):
    from scipy.stats import rankdata

    r = rankdata(np.r_[neg, pos])
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


def bootstrap_delta(a, b, test_acq, dmg_acq):
    """Resample windows within each acquisition; AUROC(a) - AUROC(b) on the same resample."""
    rng = np.random.default_rng(SEED)
    t_groups = [np.flatnonzero(test_acq == g) for g in np.unique(test_acq)]
    d_groups = [np.flatnonzero(dmg_acq == g) for g in np.unique(dmg_acq)]
    out = np.empty(BOOT)
    for k in range(BOOT):
        ti = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in t_groups])
        di = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in d_groups])
        out[k] = rank_auc(a["test"][ti], a["damage"][di]) - rank_auc(b["test"][ti], b["damage"][di])
    return np.quantile(out, [0.025, 0.975])


# ------------------------------------------------------------------ run

def run_bridge(cli, bridge, device):
    from . import pair_mask_detector as pair
    from .spectral_autoencoder import train_and_score
    from .spectral_ladder import fit_pca, pca_score

    out = cli.out / bridge
    out.mkdir(parents=True, exist_ok=True)
    if bridge == "z24":
        from .z24_v31 import load_z24
        meta, raw = load_z24(cli.z24_root)
        role = z24_partition(meta)
        ep, ec = pair.pairs_for("z24", None)
        extra = {}
    else:
        from .axis_compare import CHANNELS
        meta, raw = load_hellbridge(cli.hell_h5)
        rms = np.sqrt(np.square(raw).mean(axis=(1, 2)))
        role, gate, active = hb_active_and_roles(meta, rms)
        ep, ec = pair.pairs_for("hellbridge", CHANNELS)
        extra = dict(rms_gate=gate, inactive_windows=int((~active).sum()))
    keep = np.flatnonzero(role != "")
    meta, raw, role = meta.iloc[keep].reset_index(drop=True), raw[keep], role[keep]
    meta["role"] = role
    meta.to_csv(out / "partition.csv", index=False)
    print(bridge, meta.groupby("role").size().to_dict(), extra, flush=True)
    lp, power, phase = pair.make_features(raw, ep, ec)
    del raw
    groups = {r: np.flatnonzero(role == r) for r in ("fit", "ref", "cal", "test", "damage", "state08")
              if (role == r).any()}
    fit, ref = groups["fit"], groups["ref"]
    scored = {k: v for k, v in groups.items() if k not in ("fit",)}
    scores = {}
    relative = pair.relative_scores(lp, fit)
    visible = np.ones(lp.shape[1], bool)
    scores["pca_relative"] = {g: relative(ids, visible) for g, ids in scored.items()}
    a = pair.standardize(power, fit)[0].reshape(len(power), -1)
    b = pair.standardize(phase, fit)[0].reshape(len(phase), -1)
    x = np.concatenate((a / np.float32(np.sqrt(a.shape[1])), b / np.float32(np.sqrt(b.shape[1]))), axis=1)
    model = fit_pca(x[fit])
    scores["pca_pairs"] = {g: pca_score(model, x[ids]) for g, ids in scored.items()}
    ae, stats, curve = train_and_score(a, b, fit, ref, scored, device)
    scores["spectral_autoencoder"] = ae
    pd.DataFrame(curve).to_csv(out / "autoencoder_curve.csv", index=False)
    rows, states = [], []
    for arm in ARMS:
        s = scores[arm]
        np.savez_compressed(out / f"scores_{arm}.npz", **s)
        info = dict(bridge=bridge, arm=arm, **metrics(s), **extra)
        if arm == "spectral_autoencoder":
            info.update(stats)
        if arm == "pca_pairs":
            info["components"] = model.n_components_
        rows.append(info)
        dstate = meta.state.to_numpy()[groups["damage"]]
        for st in sorted(set(dstate)):
            states.append(dict(bridge=bridge, arm=arm, state=st,
                               auroc=rank_auc(s["test"], s["damage"][dstate == st])))
    t_acq = meta.record_id.to_numpy()[groups["test"]]
    d_acq = meta.record_id.to_numpy()[groups["damage"]]
    deltas = []
    for left, right in (("pca_pairs", "pca_relative"), ("spectral_autoencoder", "pca_pairs"),
                        ("spectral_autoencoder", "pca_relative")):
        lo, hi = bootstrap_delta(scores[left], scores[right], t_acq, d_acq)
        deltas.append(dict(bridge=bridge, arm=left, baseline=right, ci_low=lo, ci_high=hi))
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(states).to_csv(out / "auroc_by_state.csv", index=False)
    pd.DataFrame(deltas).to_csv(out / "bootstrap.csv", index=False)


def report(out):
    frames = [pd.read_csv(p) for p in sorted(out.glob("*/metrics.csv"))]
    if not frames:
        return
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(out / "summary.csv", index=False)
    cols = ["bridge", "arm", "auroc", "pauc05", "recall_fpr10", "recall_fpr05", "recall_thr", "fpr_thr", "ba"]
    if "state08_alarm" in table:
        cols.append("state08_alarm")
    print(table[cols].round(4).to_string(index=False), flush=True)
    boots = pd.concat([pd.read_csv(p) for p in sorted(out.glob("*/bootstrap.csv"))], ignore_index=True)
    get = lambda b, a, c: float(table.loc[table.bridge.eq(b) & table.arm.eq(a), c].iloc[0])
    rows = []
    for _, r in boots.iterrows():
        rows.append(dict(r, delta_auroc=get(r.bridge, r.arm, "auroc") - get(r.bridge, r.baseline, "auroc"),
                         delta_ba=get(r.bridge, r.arm, "ba") - get(r.bridge, r.baseline, "ba")))
    paired = pd.DataFrame(rows)
    paired.to_csv(out / "paired.csv", index=False)
    print(paired.round(4).to_string(index=False), flush=True)
    bridges = set(table.bridge)
    if bridges == {"z24", "hellbridge"}:
        d = lambda b, a, c, base: get(b, a, c) - get(b, base, c)
        rule2 = (d("z24", "pca_pairs", "auroc", "pca_relative") >= 0.03
                 and d("hellbridge", "pca_pairs", "auroc", "pca_relative") >= 0
                 and all(d(b, "pca_pairs", "ba", "pca_relative") >= 0 for b in bridges))
        rule3 = all(d(b, "spectral_autoencoder", "auroc", "pca_pairs") >= -0.01
                    and d(b, "spectral_autoencoder", "ba", "pca_pairs") >= -0.02 for b in bridges)
        print(f"RULE2_PAIRS_OVER_RELATIVE {rule2} RULE3_AE_NONINFERIOR {rule3}", flush=True)


def smoke(tmp):
    """Partition logic and metrics on synthetic metadata; no data files needed."""
    meta = pd.DataFrame([dict(record_id=f"z24_s{st:02d}_{ex}_setup{su:02d}", state=str(st), excitation=ex, setup=su,
                              label=int(st not in (1, 8)), window_index=w)
                         for st in (1, 3, 8) for ex in ("avt", "fvt") for su in range(1, 10) for w in range(3)])
    role = z24_partition(meta)
    avt1 = meta.excitation.eq("avt") & meta.state.eq("1")
    assert set(role[avt1 & meta.setup.le(4)]) == {"fit"} and set(role[avt1 & meta.setup.eq(5)]) == {"ref"}
    assert set(role[avt1 & meta.setup.isin([6, 7])]) == {"cal"} and set(role[avt1 & meta.setup.ge(8)]) == {"test"}
    assert set(role[meta.excitation.eq("fvt")]) == {""} and set(role[meta.excitation.eq("avt") & meta.state.eq("8")]) == {"state08"}
    hb = pd.DataFrame([dict(record_id=f"MVS_P2_{s}_NM_Z_0{r}", state=s, label=int(s != "UDS"), window_index=w)
                       for s, r in (("UDS", 1), ("UDS", 2), ("DS1", 1)) for w in range(92)])
    rms = np.ones(len(hb))
    rms[hb.window_index.lt(3)] = 0.1
    hrole, gate, active = hb_active_and_roles(hb, rms)
    one = hrole[hb.record_id.eq("MVS_P2_UDS_NM_Z_01").to_numpy()]
    assert (one[:3] == "").all()
    counts = pd.Series(one[3:]).value_counts().to_dict()
    assert counts == {"fit": 62, "ref": 9, "cal": 9, "test": 9}, counts
    order = one[3:]
    assert list(order[:62]) == ["fit"] * 62 and list(order[-9:]) == ["test"] * 9
    rng = np.random.default_rng(0)
    s = dict(cal=rng.normal(size=40), test=rng.normal(size=40), damage=rng.normal(2, 1, size=400))
    m = metrics(s)
    assert 0.85 < m["auroc"] <= 1 and 0 <= m["fpr_thr"] <= 1 and abs(m["ba"] - 0.5 * (m["recall_thr"] + 1 - m["fpr_thr"])) < 1e-12
    lo, hi = bootstrap_delta(s, dict(test=s["test"], damage=s["damage"] - 1), np.repeat([0, 1], 20), np.repeat(np.arange(4), 100))
    assert lo > 0, (lo, hi)
    print("EADP_SPLIT_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bridges", nargs="+", choices=("z24", "hellbridge"), default=("z24", "hellbridge"))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-test", type=Path, metavar="TMPDIR")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke(cli.smoke_test)
        return
    if cli.out is None:
        parser.error("--out is required")
    if not cli.report_only:
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device {device}", flush=True)
        for bridge in cli.bridges:
            run_bridge(cli, bridge, device)
    report(cli.out)


if __name__ == "__main__":
    main()
