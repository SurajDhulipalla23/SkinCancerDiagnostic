import numpy as np
import pytest
from PIL import Image, ImageDraw


def draw_lesion(rng: np.random.Generator, malignant: bool, size: int = 96) -> Image.Image:
    """A dark blob on noisy skin: round if benign, spiky if malignant."""
    # Smooth random shading gives every image its own low-frequency signature,
    # as real skin does; without it the perceptual hash sees one image 160 times.
    coarse = Image.fromarray(rng.normal(0, 1, (6, 6)).astype(np.float32), mode="F")
    shading = 15 * np.asarray(coarse.resize((size, size), Image.Resampling.BICUBIC))
    base = rng.normal(190, 6, (size, size, 3)) + shading[:, :, None]
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    cx, cy = size / 2 + rng.uniform(-6, 6, 2)
    radius = rng.uniform(0.18, 0.28) * size
    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    wobble = rng.uniform(0.45, 1.0, 40) if malignant else rng.uniform(0.97, 1.0, 40)
    points = [(cx + radius * w * np.cos(a), cy + radius * w * np.sin(a)) for a, w in zip(angles, wobble)]
    shade = int(rng.uniform(40, 90))
    ImageDraw.Draw(im).polygon(points, fill=(shade, shade // 2, shade // 3))
    return im


@pytest.fixture
def image_root(tmp_path):
    """Kaggle-style folder with one planted leak: a test image re-saved into train."""
    rng = np.random.default_rng(0)
    root = tmp_path / "dataset"
    counts = {"train": 60, "test": 20}
    for split, n in counts.items():
        for folder, malignant in (("benign", False), ("malignant", True)):
            d = root / split / folder
            d.mkdir(parents=True)
            for i in range(n):
                draw_lesion(rng, malignant).save(d / f"{folder}_{i:03d}.jpg", quality=92)
    with Image.open(root / "test" / "malignant" / "malignant_000.jpg") as im:
        im.resize((80, 80)).save(root / "train" / "malignant" / "leaked_copy.jpg", quality=70)
    return root
