"""Score views for protocol q1370, Amendment 1.

Every detector keeps its raw score as the primary view. For each raw column the
hook adds, with one rule for all detectors:

* ``<name>__s2``: energy-adjusted score s - (a + b log E). E is the mean squared
  input of the window over the measured channels. a and b are least-squares
  coefficients fitted on the healthy calibration windows of the same mask only.
* ``<name>__s3``: two-sided score |s - median(s on healthy calibration windows)|.

Controls (added once per dataset): ``energy_only`` (score = log E) and
``random`` (uniform, fixed seed). No label is used to fit or to orient any view.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

CONTROLS = ("energy_only", "random")
SUFFIXES = ("__s2", "__s3")


def log_energy(raw, kept):
    """Log of the mean squared input over the measured channels of each window."""
    return np.log(np.mean(np.asarray(raw, np.float64)[:, kept] ** 2, axis=(1, 2)) + 1e-8)


def energy_fit(calibration_scores, calibration_energy):
    """Least-squares a, b of score ~ a + b log E on healthy calibration windows."""
    design = np.column_stack((np.ones(len(calibration_energy)), calibration_energy))
    (a, b), *_ = np.linalg.lstsq(design, np.asarray(calibration_scores, np.float64), rcond=None)
    return float(a), float(b)


def adjust(scores, energy, a, b):
    return np.asarray(scores, np.float64) - (a + b * energy)


def two_sided(scores, center):
    return np.abs(np.asarray(scores, np.float64) - center)


def make_extender(raw_val, raw_test, seed, controls):
    """Build the ``extend`` hook used by ``qugs_hellbridge_benchmark.evaluate``."""

    def extend(columns, cal, scores, kept, condition, replicate):
        e_cal, e_test = log_energy(raw_val, kept), log_energy(raw_test, kept)
        names, cal_cols, test_cols = list(columns), [cal], [scores]
        for i, name in enumerate(columns):
            a, b = energy_fit(cal[:, i], e_cal)
            center = float(np.median(cal[:, i]))
            names += [name + "__s2", name + "__s3"]
            cal_cols += [adjust(cal[:, i], e_cal, a, b)[:, None], two_sided(cal[:, i], center)[:, None]]
            test_cols += [adjust(scores[:, i], e_test, a, b)[:, None], two_sided(scores[:, i], center)[:, None]]
        if controls:
            rng = np.random.default_rng([seed, 7919])
            names += list(CONTROLS)
            cal_cols += [e_cal[:, None], rng.random((len(e_cal), 1))]
            test_cols += [e_test[:, None], rng.random((len(e_test), 1))]
        return names, np.hstack(cal_cols), np.hstack(test_cols)

    return extend


def pauc(labels, scores, limit=0.05):
    """Partial ROC-AUC up to FPR ``limit`` (McClish standardised, 0.5 = chance)."""
    return float(roc_auc_score(labels, scores, max_fpr=limit))
