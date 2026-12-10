"""Training-free probe on the 18-group Z24 protocol: direction and strength of the energy change under damage."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from clmm_timesnet.data.z24 import load_manifest, split_training_windows, stable_sensor_map
from clmm_timesnet.timesnet_native_1024 import load_z24, subset
from clmm_timesnet.matched_baselines_kaggle import Z24_WINDOWS, Normalizer

root = Path(r"D:/time-series-new/kaggle_z24_split")
manifest = load_manifest(root).assign(sample_id=lambda f: f.record_id)
rows = []
for (setup, exc), channels in stable_sensor_map(manifest).items():
    group = f"{setup:02d}/{exc.upper()}"
    cohort = manifest.loc[manifest.setup.eq(setup) & manifest.excitation.eq(exc)]
    train = cohort[cohort.split.eq("train")]
    fit, ref = split_training_windows([load_z24(Path(r.path), channels) for r in train.itertuples()])
    fit, ref = subset(fit, Z24_WINDOWS), subset(ref, Z24_WINDOWS)
    sc = Normalizer.fit(fit)
    e = lambda x: np.log1p(np.square(sc.transform(x)).mean(axis=(1, 2)))
    ref_e = e(ref); c = np.median(ref_e); s = max(1.4826*np.median(np.abs(ref_e-c)), .25*ref_e.std(), 1e-4)
    for r in cohort[cohort.split.isin(["val", "test"])].itertuples():
        w = load_z24(Path(r.path), channels)
        rows.append(dict(group=group, split=r.split, label=r.label, state=r.state, z=(np.median(e(w))-c)/s))
    print(group, len(channels), flush=True)
d = pd.DataFrame(rows); d.to_csv("outputs_z24_energy_probe.csv", index=False)
t = d[d.split.eq("test")]
print("test AUROC upper tail:", round(roc_auc_score(t.label, t.z), 4), " two-sided:", round(roc_auc_score(t.label, t.z.abs()), 4))
v = d[d.split.eq("val")]
print("val (labelled) AUROC upper:", round(roc_auc_score(v.label, v.z), 4))
print(t.groupby("label").z.describe().round(2))
print(t[t.label.eq(1)].groupby("state").z.agg(["count", "median"]).round(2).to_string())
print(t[t.label.eq(1)].groupby("state").apply(lambda g: roc_auc_score(np.r_[np.zeros((t.label==0).sum()), np.ones(len(g))], np.r_[t[t.label==0].z, g.z])).round(3).to_string())
