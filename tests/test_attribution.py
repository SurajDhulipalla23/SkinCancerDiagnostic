import numpy as np
import pytest
import torch
from PIL import ImageFilter

from conftest import draw_lesion_with_mask
from melanoma_eval import attribution
from melanoma_eval.train import build_model


@pytest.fixture
def example():
    return draw_lesion_with_mask(np.random.default_rng(3), malignant=True, size=96)


def test_lesion_only_keeps_the_lesion_and_flattens_the_rest(example):
    im, mask = example
    out = np.asarray(attribution.lesion_only(im, mask), dtype=float)
    original, inside = np.asarray(im, dtype=float), np.asarray(mask) >= 128
    core = np.asarray(mask.filter(ImageFilter.MinFilter(9))) >= 128

    assert np.abs(out[core] - original[core]).mean() < 2  # lesion interior untouched
    far = ~np.asarray(mask.filter(ImageFilter.MaxFilter(9))).astype(bool)
    assert out[far].std(axis=0).max() < 1e-6  # one flat colour away from the lesion
    assert np.abs(out[far][0] - np.array(attribution.skin_colour(im, mask))).max() < 1e-6
    assert original[~inside].std() > 3  # the original background did vary


def test_surroundings_only_hides_the_whole_lesion(example):
    im, mask = example
    out = np.asarray(attribution.surroundings_only(im, mask), dtype=float)
    inside = np.asarray(mask) >= 128
    left, top, right, bottom = attribution.bounding_box(mask)

    assert np.abs(out[inside] - np.array(attribution.skin_colour(im, mask))).max() < 1e-6
    assert np.array_equal(out[:top], np.asarray(im, dtype=float)[:top])  # rows above the box are untouched
    ys, xs = np.nonzero(inside)
    assert left <= xs.min() and right > xs.max() and top <= ys.min() and bottom > ys.max()


def test_zoom_makes_the_lesion_fill_more_of_the_frame(example):
    im, mask = example
    before = attribution.area_fraction(mask)
    closer_im, closer_mask = attribution.zoom(im, mask, 0.6)

    assert closer_im.size == closer_mask.size == (58, 58)
    assert attribution.area_fraction(closer_mask) > 1.5 * before
    assert attribution.zoom(im, mask, 1.0)[0] is im


def test_ring_region_is_the_area_outside_the_bright_field():
    region = attribution.ring_region(200, radius=0.46)
    assert abs(region.mean() - (1 - np.pi * 0.46**2)) < 0.01
    assert region[0, 0] and not region[100, 100]


def test_grad_cam_maps_sum_to_one_and_match_the_input_size():
    torch.manual_seed(0)
    model = build_model("resnet18", 64, pretrained=False).eval()
    cam, logits = attribution.grad_cam(model, torch.randn(3, 3, 64, 64))

    assert cam.shape == (3, 64, 64) and logits.shape == (3,)
    assert (cam >= 0).all()
    totals = cam.reshape(3, -1).sum(axis=1)
    assert all(abs(t - 1) < 1e-4 or t == 0 for t in totals)
    assert not any(p.grad is not None for p in model.parameters())  # no gradients left on the weights


def test_report_model_on_synthetic_lesions():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    labels = np.array([i % 2 for i in range(24)])
    examples = [draw_lesion_with_mask(rng, bool(k), size=64) for k in labels]
    groups = np.array([f"g{i}" for i in range(24)])
    model = build_model("resnet18", 64, pretrained=False).eval()

    report = attribution.report_model(model, 64, 0.0, examples, labels, groups, np.zeros(24, bool), n_boot=50, has_cam=True)
    report["ring"] = {"n": 1, "share_on_ring": 0.3, "share_on_same_region_without_ring": 0.2, "ring_share_of_image": 0.335}

    assert set(report["auroc"]) == {"full_image", "lesion_only", "surroundings_only", "lesion_area_alone"}
    assert len(report["size"]["benign_called_malignant_by_area_quarter"]) == 4
    assert set(report["size"]["benign_called_malignant_by_zoom"]) == {"1.0", "0.8", "0.6"}
    assert 0 <= report["grad_cam"]["share_inside_lesion"] <= 1
    text = attribution.markdown({"n_images": 24, "n_melanoma": 12, "n_benign": 12, "n_left_out_as_trained_on": 0,
                                 "melanoma_from_validation_split": 0, "models": {"net": report}})
    assert "| net |" in text and "Lesion area alone" in text
