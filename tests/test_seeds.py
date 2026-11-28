import pytest

from melanoma_eval import seeds


def entry(auroc, ringed):
    return {
        "test": {
            "auroc_all": auroc,
            "auroc_without_vignetted": {"value": auroc - 0.01},
            "malignant_plain": {"sensitivity": 0.85},
            "malignant_vignetted": {"sensitivity": 1.0},
        },
        "add_vignette_to_benign": {
            "flagged_malignant_original": 0.06,
            "flagged_malignant_radius_0.46": ringed,
            "flagged_malignant_unseen_style": 0.13,
        },
        "transplant_real_ring_to_benign": {"flagged_malignant_mean": ringed},
        "crop_centre": {"benign_plain": {"flagged_malignant_cropped": 0.2}},
    }


def test_summary_and_difference_across_seeds():
    models = {
        "a0": entry(0.980, 0.99), "a1": entry(0.982, 0.97), "a2": entry(0.978, 0.98),
        "b0": entry(0.981, 0.08), "b1": entry(0.979, 0.06), "b2": entry(0.980, 0.07),
    }
    report = seeds.build(models, {"base": ["a0", "a1", "a2"], "ring": ["b0", "b1", "b2"]})

    auroc = report["metrics"]["Test AUROC, all images"]
    assert auroc["base"]["mean"] == pytest.approx(0.980) and auroc["base"]["n"] == 3
    assert auroc["base"]["sd"] == pytest.approx(0.002)
    d = auroc["ring_minus_base"]
    assert d["value"] == pytest.approx(0.0, abs=1e-9) and d["low"] < 0 < d["high"]  # no detectable change

    ring = report["metrics"]["Benign called malignant, synthetic ring"]["ring_minus_base"]
    assert ring["value"] == pytest.approx(-0.91) and ring["high"] < -0.8  # a large, clear drop

    table = seeds.markdown(report)
    assert "| Test AUROC, all images | 0.980 ± 0.002 (0.978-0.982) |" in table
    assert "| Benign called malignant, synthetic ring | 98.0% ± 1.0 (97.0-99.0%) | 7.0% ± 1.0 (6.0-8.0%) |" in table
    assert "-91.0 (" in table and "points |" in table
    assert "| Sensitivity, ringed melanomas | 100.0% ± 0.0 (100.0-100.0%) | 100.0% ± 0.0 (100.0-100.0%) | +0.0 points |" in table
    assert "ring minus base" in table


def test_difference_without_spread_reports_only_the_point():
    assert seeds.difference([0.5], [0.7]) == {"value": pytest.approx(0.2)}
