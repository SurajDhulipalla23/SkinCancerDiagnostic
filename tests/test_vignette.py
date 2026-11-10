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
