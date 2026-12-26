import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from melanoma_eval import metrics as m


def simulate(n=4000, temperature=1.0, seed=0):
    """Logits whose true positive probability is sigmoid(logit / temperature)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 3, n)
    labels = (rng.random(n) < expit(logits / temperature)).astype(int)
    return labels, logits


def test_sensitivity_at_specificity_hand_example():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.4, 0.6, 0.7, 0.9])
    # Zero false positives needs a threshold above 0.8, which keeps one positive.
    assert m.sensitivity_at_specificity(y, s, 1.0) == pytest.approx(0.25)
    # One false positive allowed (specificity 0.75) admits every positive.
    assert m.sensitivity_at_specificity(y, s, 0.75) == pytest.approx(1.0)
    assert m.specificity_at_sensitivity(y, s, 1.0) == pytest.approx(0.75)
    assert m.specificity_at_sensitivity(y, s, 0.25) == pytest.approx(1.0)


def test_threshold_meets_target_and_is_tight():
    y, s = simulate()
    t = m.threshold_for_sensitivity(y, s, 0.95)
    assert m.confusion_at_threshold(y, s, t)["sensitivity"] >= 0.95
    next_score_up = np.min(s[s > t])
    assert m.confusion_at_threshold(y, s, next_score_up)["sensitivity"] < 0.95


def test_hard_labels_understate_auroc():
    """The notebook's bug: AUROC of argmax labels is balanced accuracy."""
    y, s = simulate()
    hard = (s > 0).astype(int)
    c = m.confusion_at_threshold(y, s, 0.0)
    assert roc_auc_score(y, hard) == pytest.approx((c["sensitivity"] + c["specificity"]) / 2)
    assert roc_auc_score(y, s) > roc_auc_score(y, hard) + 0.03


def test_platt_recovers_known_scale_and_shift():
    rng = np.random.default_rng(0)
    true_logit = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < expit(true_logit)).astype(int)
    s = 2.5 * true_logit + 1.5  # overconfident, and boundary shifted off zero
    scale, bias = m.fit_platt(y, s)
    assert scale == pytest.approx(1 / 2.5, rel=0.1)
    assert bias == pytest.approx(-1.5 / 2.5, abs=0.1)
    assert m.expected_calibration_error(y, expit(scale * s + bias)) < 0.02
    assert m.expected_calibration_error(y, expit(s)) > 0.08
    assert roc_auc_score(y, scale * s + bias) == pytest.approx(roc_auc_score(y, s))


def test_platt_stays_finite_on_separable_data():
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.linspace(-3, 0.5, 50), np.linspace(1.5, 5, 50)])
    scale, bias = m.fit_platt(y, s)
    assert np.isfinite([scale, bias]).all() and scale < 50
    assert -bias / scale == pytest.approx(1.0, abs=0.5)  # boundary lands in the gap


def test_bootstrap_interval_brackets_point_estimate():
    y, s = simulate(n=600)
    ci = m.bootstrap_ci(roc_auc_score, y, s, n_boot=400)
    assert ci.low < ci.value < ci.high
    assert ci.value == pytest.approx(roc_auc_score(y, s))


def test_cluster_bootstrap_is_wider_when_images_repeat():
    y, s = simulate(n=150)
    y4, s4 = np.tile(y, 4), np.tile(s, 4)
    groups = np.tile(np.arange(150), 4)
    naive = m.bootstrap_ci(roc_auc_score, y4, s4, n_boot=600)
    clustered = m.bootstrap_ci(roc_auc_score, y4, s4, groups=groups, n_boot=600)
    assert (clustered.high - clustered.low) > 1.5 * (naive.high - naive.low)


def test_summarize_uses_validation_for_threshold_and_temperature():
    y_val, s_val = simulate(n=3000, temperature=2.0, seed=1)
    y_test, s_test = simulate(n=3000, temperature=2.0, seed=2)
    report = m.summarize(y_test, s_test, y_val, s_val, n_boot=200)
    op = report["operating_point"]
    assert op["logit_threshold"] == pytest.approx(m.threshold_for_sensitivity(y_val, s_val, 0.95))
    assert op["sensitivity"] == pytest.approx(0.95, abs=0.03)
    assert report["calibration"]["ece_calibrated"] < report["calibration"]["ece_raw"]
    assert op["tp"] + op["fn"] == report["n_positive"]


def test_resample_draws_whole_groups_in_the_order_they_were_picked():
    groups = np.array(["b", "a", "b", "c", "a", "b"])
    units = m.resampling_units(len(groups), groups)
    assert len(units) == 3 and units.sizes.tolist() == [2, 3, 1]

    members = {g: np.flatnonzero(groups == g) for g in "abc"}
    pick = np.random.default_rng(5).integers(0, 3, 3)
    expected = np.concatenate([members["abc"[i]] for i in pick])
    assert m.resample(units, np.random.default_rng(5)).tolist() == expected.tolist()

    alone = m.resampling_units(4)
    draw = m.resample(alone, np.random.default_rng(1))
    assert len(alone) == 4 and len(draw) == 4 and set(draw) <= {0, 1, 2, 3}
