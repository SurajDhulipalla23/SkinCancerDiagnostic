import numpy as np
import pytest
from PIL import Image, ImageDraw


def draw_lesion(rng: np.random.Generator, malignant: bool, size: int = 96) -> Image.Image:
    """A dark blob on noisy skin: round if benign, spiky if malignant."""
    return draw_lesion_with_mask(rng, malignant, size)[0]


def draw_lesion_with_mask(rng: np.random.Generator, malignant: bool, size: int = 96):
    """The same lesion together with its outline as a 0/255 mask."""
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
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    return im, mask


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


@pytest.fixture
def external_set(tmp_path):
    """A second dataset from another "source": images, lesion masks and an external manifest.

    Three lesions have a diagnosis that is neither melanoma nor benign.
    """
    import pandas as pd

    rng = np.random.default_rng(7)
    root = tmp_path / "external"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    rows = []
    for i in range(43):
        malignant = i % 2 == 0
        im, mask = draw_lesion_with_mask(rng, malignant)
        im.save(root / "images" / f"EXT_{i:03d}.jpg", quality=92)
        mask.save(root / "masks" / f"EXT_{i:03d}_segmentation.png")
        label = -1 if i >= 40 else int(malignant)
        diagnosis = "Carcinoma" if i >= 40 else ("Melanoma" if malignant else "Nevus")
        rows.append((f"images/EXT_{i:03d}.jpg", label, "test", f"P{i // 2:02d}", "external", diagnosis))
    manifest = root / "manifest.csv"
    pd.DataFrame(rows, columns=["path", "label", "split", "group", "source", "diagnosis"]).to_csv(manifest, index=False)
    return root, manifest
