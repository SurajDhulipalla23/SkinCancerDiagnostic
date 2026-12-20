"""Do the models use the dark-corner vignette as a shortcut for "malignant"?

Some dermatoscopes leave a black ring around a circular field of view. In this
dataset that ring is far more common on malignant images, so a model can score
well by detecting the ring instead of the lesion. Four checks:

stratified      Sensitivity and AUROC with and without vignetted images, on
                validation and test.
add vignette    Paint a synthetic vignette onto benign test images that have
                none. If the model reads lesions, its answers should not move.
real ring       Transplant real rings from ringed melanoma images onto the same benign
                images, to check the result holds beyond the synthetic ring.
remove vignette Crop the centre of vignetted malignant test images so the ring
                is gone, with the same crop on unvignetted images as a control.

Usage:
    python -m melanoma_eval.vignette --manifest manifest.csv --root melanoma_cancer_dataset \
        --runs runs/resnet18 runs/resnet18_ring --figure-runs runs/resnet18_ring --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

from .data import load_manifest
from .metrics import bootstrap_ci, resample, resampling_units, threshold_for_sensitivity
from .artifacts import DARK_CORNER, AddVignette, TransplantRing, corner_brightness_all
from .train import ManifestDataset, build_model, eval_transform, pick_device

# Radii of the bright field to test, as a fraction of the image side.
RADII = (0.55, 0.46, 0.38)
CROP = 0.6  # central crop that fits inside a field of radius >= 0.43
# A ring unlike any drawn by ring augmentation: hard-edged and well off-centre.
UNSEEN_STYLE = AddVignette(0.42, softness=0.0, offset=(0.07, -0.05))


class CentreCrop:
    def __init__(self, fraction: float):
        self.fraction = fraction

    def __call__(self, im: Image.Image) -> Image.Image:
        w, h = im.size
        dx, dy = w * (1 - self.fraction) / 2, h * (1 - self.fraction) / 2
        return im.crop((round(dx), round(dy), round(w - dx), round(h - dy)))


def load_run(run_dir: str | Path):
    """Trained network, its input size and its validation-chosen threshold."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    device = pick_device()
    model = build_model(config["model"], config["image_size"], pretrained=False)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    return model.eval().to(device), config["image_size"]


@torch.no_grad()
def score(model, df, root, image_size: int, edit=None, workers: int = 4) -> np.ndarray:
    steps = [edit] if edit is not None else []
    loader = DataLoader(
        ManifestDataset(df, root, transforms.Compose(steps + [eval_transform(image_size)])),
        batch_size=64, num_workers=workers,
    )
    device = next(model.parameters()).device
    return np.concatenate([model(x.to(device)).squeeze(1).float().cpu().numpy() for x, _ in loader])


def stratified(y, logits, dark, threshold: float, groups=None, n_boot: int = 1000) -> dict:
    """Sensitivity inside and outside the vignetted images, and AUROC without them."""
    y, logits, dark = map(np.asarray, (y, logits, dark))
    pos = y == 1
    flagged = logits >= threshold
    plain_groups = None if groups is None else np.asarray(groups)[~dark]
    return {
        "malignant_vignetted": {"n": int((pos & dark).sum()), "sensitivity": float(flagged[pos & dark].mean())},
        "malignant_plain": {"n": int((pos & ~dark).sum()), "sensitivity": float(flagged[pos & ~dark].mean())},
        "auroc_all": float(roc_auc_score(y, logits)),
        "auroc_without_vignetted": bootstrap_ci(roc_auc_score, y[~dark], logits[~dark], plain_groups, n_boot).as_dict(),
    }


def paired_auroc_difference(y, scores_a, scores_b, groups=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """AUROC of b minus AUROC of a on the same images, with a paired bootstrap interval.

    Resampling the same images for both models cancels the noise they share, so
    this interval is much tighter than comparing two separate intervals.
    """
    y, scores_a, scores_b = map(np.asarray, (y, scores_a, scores_b))
    rng = np.random.default_rng(seed)
    units = resampling_units(len(y), groups)
    diff = lambda idx: roc_auc_score(y[idx], scores_b[idx]) - roc_auc_score(y[idx], scores_a[idx])
    draws = []
    for _ in range(n_boot):
        idx = resample(units, rng)
        if y[idx].min() != y[idx].max():
            draws.append(diff(idx))
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"value": float(diff(np.arange(len(y)))), "low": float(low), "high": float(high)}


def example_figure(run_dir, df, root, dark, out_path, n: int = 5, radius: float = 0.46) -> None:
    """Benign test images before and after a synthetic vignette, with the model's output."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.special import expit

    model, size = load_run(run_dir)
    part = df[(df["split"] == "test") & (df["label"] == 0) & ~dark].head(n)
    edit = AddVignette(radius)
    before = expit(score(model, part, root, size, workers=0))
    after = expit(score(model, part, root, size, edit, workers=0))

    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.4), facecolor="white")
    for i, path in enumerate(part["path"]):
        with Image.open(Path(root) / path) as im:
            im = im.convert("RGB")
            for row, (image, p) in enumerate(((im, before[i]), (edit(im), after[i]))):
                axes[row, i].imshow(image)
                axes[row, i].set_title(f"P(malignant) {p:.2f}", fontsize=10, color="#191919")
                axes[row, i].axis("off")
    fig.suptitle(
        f"Benign test lesions, original (top) and with a synthetic dark ring (bottom): {Path(run_dir).name}",
        x=0.01, ha="left", fontsize=11, color="#191919",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    df = load_manifest(args.manifest).reset_index(drop=True)
    dark = corner_brightness_all([Path(args.root) / p for p in df["path"]]) < args.dark_corner
    split, label = df["split"].to_numpy(), df["label"].to_numpy()
    val, test = split == "val", split == "test"

    benign_plain = df[test & (label == 0) & ~dark]
    malignant_dark = df[test & (label == 1) & dark]
    malignant_plain = df[test & (label == 1) & ~dark]

    # Real rings to transplant: ringed malignant test images whose ring covers a typical share of the frame.
    donors = [TransplantRing(Path(args.root) / p) for p in malignant_dark["path"]]
    donors = [d for d in donors if 0.15 <= d.coverage <= 0.45][: args.donors]

    report: dict = {
        "vignette_rate": {
            f"{s}_{name}": float(dark[(split == s) & (label == k)].mean())
            for s in ("train", "val", "test") for name, k in (("benign", 0), ("malignant", 1))
        },
        "models": {},
    }
    for run_dir in args.runs:
        preds = np.load(Path(run_dir) / "predictions.npz", allow_pickle=False)
        threshold = threshold_for_sensitivity(preds["val_labels"], preds["val_logits"], args.target_sensitivity)
        entry = {
            "val": stratified(label[val], preds["val_logits"], dark[val], threshold, df.loc[val, "group"].to_numpy()),
            "test": stratified(label[test], preds["test_logits"], dark[test], threshold, preds["test_groups"]),
        }
        if (Path(run_dir) / "model.pt").exists():
            model, size = load_run(run_dir)
            flag = lambda part, edit=None: float(
                (score(model, part, args.root, size, edit, args.workers) >= threshold).mean()
            )
            entry["add_vignette_to_benign"] = {
                "n": len(benign_plain),
                "flagged_malignant_original": flag(benign_plain),
                **{f"flagged_malignant_radius_{r:.2f}": flag(benign_plain, AddVignette(r)) for r in RADII},
                "flagged_malignant_unseen_style": flag(benign_plain, UNSEEN_STYLE),
            }
            real = [flag(benign_plain, donor) for donor in donors]
            entry["transplant_real_ring_to_benign"] = {
                "n": len(benign_plain),
                "donors": len(donors),
                "flagged_malignant_original": entry["add_vignette_to_benign"]["flagged_malignant_original"],
                "flagged_malignant_mean": float(np.mean(real)),
                "flagged_malignant_min": float(np.min(real)),
                "flagged_malignant_max": float(np.max(real)),
            }
            entry["crop_centre"] = {
                "crop_fraction": CROP,
                "malignant_vignetted": {
                    "n": len(malignant_dark),
                    "sensitivity_original": flag(malignant_dark),
                    "sensitivity_cropped": flag(malignant_dark, CentreCrop(CROP)),
                },
                "malignant_plain": {
                    "n": len(malignant_plain),
                    "sensitivity_original": flag(malignant_plain),
                    "sensitivity_cropped": flag(malignant_plain, CentreCrop(CROP)),
                },
                "benign_plain": {
                    "n": len(benign_plain),
                    "flagged_malignant_original": flag(benign_plain),
                    "flagged_malignant_cropped": flag(benign_plain, CentreCrop(CROP)),
                },
            }
        report["models"][Path(run_dir).name] = entry

    # Each later run against the first, on the same test images.
    names = [Path(r).name for r in args.runs]
    test_logits = {n: np.load(Path(r) / "predictions.npz")["test_logits"] for n, r in zip(names, args.runs)}
    y_test, g_test, plain = label[test], df.loc[test, "group"].to_numpy(), ~dark[test]
    report["auroc_change_vs_" + names[0]] = {
        n: {
            "all_test_images": paired_auroc_difference(y_test, test_logits[names[0]], test_logits[n], g_test),
            "without_ringed_images": paired_auroc_difference(
                y_test[plain], test_logits[names[0]][plain], test_logits[n][plain], g_test[plain]
            ),
        }
        for n in names[1:]
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vignette.json").write_text(json.dumps(report, indent=2))
    for figure_run in args.figure_runs:
        example_figure(figure_run, df, args.root, dark, out / f"vignette_examples_{Path(figure_run).name}.png")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default="results")
    parser.add_argument("--figure-runs", nargs="*", default=[],
                        help="run directories to illustrate, each in vignette_examples_<run>.png")
    parser.add_argument("--donors", type=int, default=5, help="real rings to transplant onto benign images")
    parser.add_argument("--dark-corner", type=float, default=DARK_CORNER)
    parser.add_argument("--target-sensitivity", type=float, default=0.95)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
