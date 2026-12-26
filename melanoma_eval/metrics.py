"""Evaluation metrics for a binary malignant-vs-benign classifier.

Everything here takes continuous scores (logits or probabilities), never hard
predictions. Ranking metrics computed from argmax labels collapse the ROC curve
to a single point and report balanced accuracy under the name "AUC".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def sensitivity_at_specificity(y_true, scores, specificity: float) -> float:
    """Highest sensitivity reachable while keeping specificity >= `specificity`."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = fpr <= 1.0 - specificity + 1e-12
    return float(tpr[ok].max())


def specificity_at_sensitivity(y_true, scores, sensitivity: float) -> float:
    """Highest specificity reachable while keeping sensitivity >= `sensitivity`."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = tpr >= sensitivity - 1e-12
    return float(1.0 - fpr[ok].min())


def threshold_for_sensitivity(y_true, scores, sensitivity: float) -> float:
    """Largest score threshold whose sensitivity is >= `sensitivity`.

    Call this on validation data. The returned threshold is then applied
    unchanged to the test set, which is how a deployed model would behave.
    """
    # Keep every threshold: the default drops collinear points, which can push
    # the returned threshold lower than it needs to be.
    fpr, tpr, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    ok = tpr >= sensitivity - 1e-12
    return float(thresholds[ok].max())


def confusion_at_threshold(y_true, scores, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(bool)
    pred = np.asarray(scores) >= threshold
    tp = int(np.sum(pred & y_true))
    fn = int(np.sum(~pred & y_true))
    tn = int(np.sum(~pred & ~y_true))
    fp = int(np.sum(pred & ~y_true))
    return {
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "accuracy": (tp + tn) / max(len(y_true), 1),
    }


def brier_score(y_true, probs) -> float:
    y_true = np.asarray(y_true, dtype=float)
    return float(np.mean((np.asarray(probs) - y_true) ** 2))


def expected_calibration_error(y_true, probs, n_bins: int = 15) -> float:
    """Equal-width ECE on the predicted probability of the positive class."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(probs[mask].mean() - y_true[mask].mean())
    return float(ece)


def reliability_curve(y_true, probs, n_bins: int = 15):
    """Per-bin (mean predicted probability, observed positive rate, count)."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            rows.append((probs[mask].mean(), y_true[mask].mean(), int(mask.sum())))
    return np.array(rows)


def fit_platt(y_true, logits) -> tuple[float, float]:
    """Platt scaling: (scale, bias) minimising the NLL of sigmoid(scale * logit + bias).

    Fit on validation data only. The scale is kept positive, so the ranking and
    therefore AUROC cannot change; only calibration moves. The bias matters: a
    model whose boundary sits away from logit 0 cannot be fixed by a
    temperature alone. Targets are smoothed as in Platt (1999), which keeps the
    fit finite when validation data is perfectly separable.
    """
    y = np.asarray(y_true, dtype=float)
    z = np.asarray(logits, dtype=float)
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    target = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))

    def nll(params) -> float:
        s = np.exp(params[0]) * z + params[1]
        return float(np.mean(np.logaddexp(0.0, s) - target * s))

    res = minimize(nll, x0=[0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 4000})
    return float(np.exp(res.x[0])), float(res.x[1])


@dataclass
class Interval:
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.3f} ({self.low:.3f}-{self.high:.3f})"

    def as_dict(self) -> dict[str, float]:
        return {"value": self.value, "low": self.low, "high": self.high}


@dataclass(frozen=True)
class Units:
    """Rows that are resampled together, stored flat: unit u is flat[starts[u] : starts[u] + sizes[u]]."""

    flat: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray

    def __len__(self) -> int:
        return len(self.sizes)


def resampling_units(n: int, groups=None) -> Units:
    """The units a bootstrap draws: single rows, or whole groups."""
    if groups is None:
        return Units(np.arange(n), np.arange(n), np.ones(n, dtype=int))
    groups = np.asarray(groups)
    order = np.argsort(groups, kind="stable")
    _, starts = np.unique(groups[order], return_index=True)
    return Units(order, starts, np.diff(np.append(starts, n)))


def resample(units: Units, rng: np.random.Generator) -> np.ndarray:
    """Row indices of one bootstrap draw: as many units as there are, with replacement."""
    pick = rng.integers(0, len(units), len(units))
    sizes = units.sizes[pick]
    ends = np.cumsum(sizes)
    within = np.arange(ends[-1]) - np.repeat(ends - sizes, sizes)  # position of each row inside its unit
    return units.flat[np.repeat(units.starts[pick], sizes) + within]


def bootstrap_ci(
    metric,
    y_true,
    scores,
    groups=None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap for `metric(y_true, scores)`.

    With `groups`, whole groups are resampled together (cluster bootstrap), so
    several images of one lesion do not count as independent evidence.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    rng = np.random.default_rng(seed)
    point = float(metric(y_true, scores))

    units = resampling_units(len(y_true), groups)

    stats = []
    for _ in range(n_boot):
        idx = resample(units, rng)
        yb = y_true[idx]
        if yb.min() == yb.max():  # a resample with one class has no ROC
            continue
        stats.append(metric(yb, scores[idx]))
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return Interval(point, float(low), float(high))


def summarize(
    y_test,
    logits_test,
    y_val,
    logits_val,
    groups_test=None,
    target_sensitivity: float = 0.95,
    target_specificity: float = 0.90,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Full report for one model. Validation data sets the calibration and the
    threshold; every reported number is measured on the test set."""
    y_test = np.asarray(y_test)
    logits_test = np.asarray(logits_test, dtype=float)

    scale, bias = fit_platt(y_val, logits_val)
    p_raw = expit(logits_test)
    p_cal = expit(scale * logits_test + bias)
    threshold = threshold_for_sensitivity(y_val, logits_val, target_sensitivity)

    def ci(metric):
        return bootstrap_ci(metric, y_test, logits_test, groups_test, n_boot, seed=seed)

    operating = confusion_at_threshold(y_test, logits_test, threshold)
    return {
        "n_test": int(len(y_test)),
        "n_positive": int(y_test.sum()),
        "auroc": ci(roc_auc_score).as_dict(),
        "auprc": ci(average_precision_score).as_dict(),
        f"sensitivity_at_{target_specificity:.2f}_specificity": ci(
            lambda y, s: sensitivity_at_specificity(y, s, target_specificity)
        ).as_dict(),
        f"specificity_at_{target_sensitivity:.2f}_sensitivity": ci(
            lambda y, s: specificity_at_sensitivity(y, s, target_sensitivity)
        ).as_dict(),
        "operating_point": {
            "chosen_on": "validation",
            "target_sensitivity": target_sensitivity,
            "logit_threshold": threshold,
            **operating,
            "sensitivity_ci": ci(
                lambda y, s: confusion_at_threshold(y, s, threshold)["sensitivity"]
            ).as_dict(),
            "specificity_ci": ci(
                lambda y, s: confusion_at_threshold(y, s, threshold)["specificity"]
            ).as_dict(),
        },
        "calibration": {
            "scale": scale,
            "bias": bias,
            "ece_raw": expected_calibration_error(y_test, p_raw),
            "ece_calibrated": expected_calibration_error(y_test, p_cal),
            "brier_raw": brier_score(y_test, p_raw),
            "brier_calibrated": brier_score(y_test, p_cal),
        },
    }
