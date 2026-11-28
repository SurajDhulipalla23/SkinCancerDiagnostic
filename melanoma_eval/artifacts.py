"""The dermatoscope ring: detecting it, painting it on, and balancing it across classes.

Some dermatoscopes leave a black ring around a circular field of view. In the
Kaggle melanoma set the ring sits on 28% of malignant and 0.3% of benign
training images, so it works as a label.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

DARK_CORNER = 0.15  # corner brightness below this counts as a ring
# Radius of the bright field as a fraction of the image side. Real rings in the
# training folder span roughly 0.34 to 0.58 (10th to 90th percentile).
RADIUS_RANGE = (0.34, 0.58)
SOFTNESS_RANGE = (0.01, 0.04)
MAX_OFFSET = 0.03


def corner_brightness(path: str | Path, patch: float = 0.1) -> float:
    """Mean brightness (0-1) of the four corner patches. Near zero means a ring."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    h, w = g.shape
    a, b = max(1, round(patch * h)), max(1, round(patch * w))
    return float(np.mean([g[:a, :b].mean(), g[:a, -b:].mean(), g[-a:, :b].mean(), g[-a:, -b:].mean()]))


def corner_brightness_all(paths) -> np.ndarray:
    with ThreadPoolExecutor() as pool:
        return np.array(list(pool.map(corner_brightness, paths)))


class AddVignette:
    """Black out everything outside a circle. `offset` shifts its centre, as a fraction of the side."""

    def __init__(self, radius: float, softness: float = 0.02, offset: tuple[float, float] = (0.0, 0.0)):
        self.radius, self.softness, self.offset = radius, softness, offset

    def __call__(self, im: Image.Image) -> Image.Image:
        w, h = im.size
        r = self.radius * w
        cx, cy = w * (0.5 + self.offset[0]), h * (0.5 + self.offset[1])
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
        if self.softness > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(self.softness * w))
        return Image.composite(im, Image.new("RGB", (w, h), (0, 0, 0)), mask)


def ring_mask(im: Image.Image, dark: float = 0.12) -> np.ndarray:
    """Boolean mask of dark pixels connected to the image border: the ring, not a dark lesion."""
    from scipy import ndimage

    labels, _ = ndimage.label(np.asarray(im.convert("L"), dtype=np.float32) / 255.0 < dark)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return np.isin(labels, edge[edge > 0])


class TransplantRing:
    """Copy the real ring from a donor image onto another image, leaving the donor's lesion behind."""

    def __init__(self, donor_path: str | Path, softness: float = 0.01):
        with Image.open(donor_path) as im:
            self.donor = im.convert("RGB")
        mask = Image.fromarray(ring_mask(self.donor).astype(np.uint8) * 255, "L")
        self.mask = mask.filter(ImageFilter.GaussianBlur(softness * self.donor.size[0]))
        self.coverage = float(np.asarray(self.mask).mean() / 255.0)

    def __call__(self, im: Image.Image) -> Image.Image:
        donor, mask = self.donor, self.mask
        if donor.size != im.size:
            donor, mask = donor.resize(im.size), mask.resize(im.size)
        return Image.composite(donor, im, mask)


def random_vignette(im: Image.Image) -> Image.Image:
    """A ring with radius, edge softness and centre drawn at random."""

    def uniform(low: float, high: float) -> float:
        return low + (high - low) * float(torch.rand(1))  # torch RNG is seeded per DataLoader worker

    return AddVignette(
        uniform(*RADIUS_RANGE),
        uniform(*SOFTNESS_RANGE),
        (uniform(-MAX_OFFSET, MAX_OFFSET), uniform(-MAX_OFFSET, MAX_OFFSET)),
    )(im)


def ring_probabilities(labels, has_ring, p: float) -> np.ndarray:
    """Per-image chance of getting a synthetic ring so both classes end up ringed equally often.

    Malignant images without a ring get one with probability `p`. Benign images
    get one more often, by exactly enough to match the malignant class's total
    ring rate (real plus synthetic). Images that already have a ring are left alone.
    """
    labels, has_ring = np.asarray(labels), np.asarray(has_ring, dtype=bool)
    rate = {k: has_ring[labels == k].mean() for k in (0, 1)}
    target = rate[1] + (1 - rate[1]) * p
    p_benign = np.clip((target - rate[0]) / (1 - rate[0]), 0.0, 1.0)
    out = np.where(labels == 1, p, p_benign).astype(np.float64)
    out[has_ring] = 0.0
    return out
