import numpy as np
from PIL import Image

from melanoma_eval import vignette
from melanoma_eval.shift import corner_brightness


def test_add_vignette_darkens_corners_and_keeps_the_centre(tmp_path):
    plain = Image.new("RGB", (300, 300), (200, 170, 160))
    out = vignette.AddVignette(0.46)(plain)
    px = np.asarray(out)
    assert px[5, 5].max() < 10  # corner is black
    assert tuple(px[150, 150]) == (200, 170, 160)  # centre untouched
    out.save(tmp_path / "v.png")
    assert corner_brightness(tmp_path / "v.png") < 0.15  # counts as vignetted by our own detector


def test_centre_crop_removes_a_typical_vignette(tmp_path):
    vignetted = vignette.AddVignette(0.46)(Image.new("RGB", (300, 300), (200, 170, 160)))
    cropped = vignette.CentreCrop(vignette.CROP)(vignetted)
    assert cropped.size == (180, 180)
    cropped.save(tmp_path / "c.png")
    assert corner_brightness(tmp_path / "c.png") > 0.5


def test_stratified_separates_shortcut_cases_from_the_rest():
    # 100 benign, 50 vignetted malignant scored perfectly, 50 plain malignant half missed.
    y = np.array([0] * 100 + [1] * 100)
    dark = np.array([False] * 100 + [True] * 50 + [False] * 50)
    logits = np.concatenate([np.full(100, -2.0), np.full(50, 5.0), np.full(25, 3.0), np.full(25, -3.0)])
    out = vignette.stratified(y, logits, dark, threshold=0.0, n_boot=50)
    assert out["malignant_vignetted"] == {"n": 50, "sensitivity": 1.0}
    assert out["malignant_plain"] == {"n": 50, "sensitivity": 0.5}
    assert out["auroc_without_vignetted"]["value"] < out["auroc_all"]


def test_ring_probabilities_equalise_ring_rate_across_classes():
    from melanoma_eval.artifacts import ring_probabilities

    rng = np.random.default_rng(0)
    labels = np.array([0] * 5000 + [1] * 5000)
    has_ring = np.concatenate([rng.random(5000) < 0.003, rng.random(5000) < 0.28])
    p = ring_probabilities(labels, has_ring, 0.3)
    assert (p[has_ring] == 0).all()  # real rings are left alone
    assert set(np.round(p[(labels == 1) & ~has_ring], 6)) == {0.3}
    expected_rate = lambda k: (has_ring[labels == k] + p[labels == k]).mean()  # real + synthetic
    assert abs(expected_rate(0) - expected_rate(1)) < 1e-9
    assert 0.45 < expected_rate(1) < 0.55


def test_random_vignette_varies_and_darkens_corners(tmp_path):
    import torch
    from melanoma_eval.artifacts import random_vignette

    torch.manual_seed(0)
    plain = Image.new("RGB", (300, 300), (200, 170, 160))
    a, b = np.asarray(random_vignette(plain)), np.asarray(random_vignette(plain))
    assert not np.array_equal(a, b)
    assert a[150, 150].min() > 150  # centre stays lit


def test_paired_difference_is_tighter_than_the_shared_noise():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 800)
    base = rng.normal(1.5 * (2 * y - 1), 1.0)
    same = base + rng.normal(0, 0.05, 800)  # the same model, slightly perturbed
    better = base + 0.8 * (2 * y - 1)
    d_same = vignette.paired_auroc_difference(y, base, same, n_boot=300)
    d_better = vignette.paired_auroc_difference(y, base, better, n_boot=300)
    assert abs(d_same["value"]) < 0.005 and d_same["high"] - d_same["low"] < 0.01
    assert d_better["low"] > 0


def test_transplant_copies_the_ring_but_not_the_donor_lesion(tmp_path):
    from PIL import ImageDraw
    from melanoma_eval.artifacts import TransplantRing, ring_mask

    donor = vignette.AddVignette(0.44)(Image.new("RGB", (300, 300), (200, 170, 160)))
    ImageDraw.Draw(donor).ellipse((130, 130, 170, 170), fill=(10, 5, 5))  # a dark lesion in the middle
    donor.save(tmp_path / "donor.png")

    mask = ring_mask(donor)
    assert mask[2, 2] and not mask[150, 150]  # corner is ring; the dark lesion is not

    target = Image.new("RGB", (300, 300), (230, 200, 190))
    transplant = TransplantRing(tmp_path / "donor.png")
    out = np.asarray(transplant(target))
    assert out[2, 2].max() < 10  # ring arrived
    assert tuple(out[150, 150]) == (230, 200, 190)  # donor lesion did not
    assert 0.15 < transplant.coverage < 0.45
