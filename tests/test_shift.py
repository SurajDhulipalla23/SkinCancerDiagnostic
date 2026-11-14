import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.special import expit

from melanoma_eval import shift


def test_views_split_the_image_into_centre_and_ring():
    x = torch.ones(2, 3, 100, 100)
    centre, border = shift.apply_view(x, "centre"), shift.apply_view(x, "border")
    assert torch.equal(centre + border, x)  # every pixel is in exactly one view
    assert border[0, 0, 50, 50] == 0 and border[0, 0, 5, 5] == 1
    assert 0.45 < border.mean() < 0.55  # each view holds about half the pixels
    assert shift.apply_view(x, "full") is x


def scores(n, separation, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return y, rng.normal(separation * (2 * y - 1), 1.0)


def test_gap_interval_covers_zero_without_shift_and_excludes_it_with_shift():
    y_val, s_val = scores(1500, 1.5, seed=1)
    y_same, s_same = scores(1000, 1.5, seed=2)
    y_hard, s_hard = scores(1000, 0.8, seed=3)  # test positives and negatives overlap more

    same = shift.validation_test_gap(y_val, s_val, y_same, s_same, n_boot=300)
    hard = shift.validation_test_gap(y_val, s_val, y_hard, s_hard, n_boot=300)
    for key in ("auroc_gap", "sensitivity_gap"):
        assert same[key]["low"] < 0 < same[key]["high"]
        assert hard[key]["low"] > 0


def test_domain_auroc_is_chance_for_one_distribution_and_high_for_two():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(600, 20))
    is_test = np.arange(600) % 4 == 0
    groups = np.arange(600).astype(str)
    assert abs(shift.domain_auroc(features, is_test, groups, n_boot=100).value - 0.5) < 0.08

    shifted = features.copy()
    shifted[is_test, 0] += 2.0
    assert shift.domain_auroc(shifted, is_test, groups, n_boot=100).value > 0.85


def test_nearest_train_distance_is_zero_for_a_copy():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(50, 8))
    features[40] = 3.0 * features[7]  # same direction as a training row
    is_train = np.arange(50) < 30
    d = shift.nearest_train_distance(features, is_train)
    assert d.shape == (20,)
    assert d[10] < 1e-6 and d.min() >= -1e-6 and np.median(d) > 0.05


def test_corner_brightness_separates_vignetted_images(tmp_path):
    plain = Image.new("RGB", (200, 200), (200, 170, 160))
    vignetted = Image.new("RGB", (200, 200), (0, 0, 0))
    ImageDraw.Draw(vignetted).ellipse((0, 0, 199, 199), fill=(200, 170, 160))
    plain.save(tmp_path / "plain.png")
    vignetted.save(tmp_path / "vignetted.png")
    assert shift.corner_brightness(tmp_path / "plain.png") > 0.6
    assert shift.corner_brightness(tmp_path / "vignetted.png") < 0.15
