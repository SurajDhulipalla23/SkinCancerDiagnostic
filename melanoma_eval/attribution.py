"""What the classifier looks at, measured with expert lesion outlines.

Uses a dataset whose images come with segmentation masks (ISIC 2018 Task 1).

hide tests   Score each image three ways: as it is, with everything outside the
             lesion painted skin colour ("lesion only"), and with the lesion's
             bounding box painted skin colour ("surroundings only"). A model
             that reads lesions should fall to chance on the last one.
size         The fraction of the frame a lesion fills, used as a score on its
             own, and the malignant call rate on benign lesions as that
             fraction grows, both across images and when zooming in on one.
Grad-CAM     Share of the map that falls inside the lesion outline, against
             the share of the image the outline covers.
ring         On benign images from the training dataset's test split with a
             synthetic dermatoscope ring added: share of the map on the ring.

Copies of images the weights were trained on are left out, as in `external.py`.
Copies of validation-split images are kept.

Usage:
    python -m melanoma_eval.attribution --manifest data/isic2018_task1/manifest.csv \
        --root data/isic2018_task1 --masks data/isic2018_task1/masks \
        --train-manifest manifest.csv --train-root melanoma_cancer_dataset \
        --runs runs/resnet18 runs/resnet18_ring --out results/attribution
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from . import seeds
from .artifacts import DARK_CORNER, AddVignette, corner_brightness_all
from .external import copies, nearest_training_image, rate_interval
from .metrics import bootstrap_ci, threshold_for_sensitivity
from .train import eval_transform
from .vignette import load_run

RING_RADIUS = 0.46  # the synthetic ring used in vignette.py
ZOOMS = (1.0, 0.8, 0.6)  # side of the crop around the lesion, as a fraction of the image
MAX_SIDE = 512  # images are held in memory at this size


def load_example(image_path, mask_path) -> tuple[Image.Image, Image.Image]:
    """Image and lesion mask, both shrunk so the longer side is at most MAX_SIDE."""
    with Image.open(image_path) as im:
        im.draft("RGB", (MAX_SIDE, MAX_SIDE))
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    with Image.open(mask_path) as mask:
        mask = mask.convert("L").resize(im.size, Image.Resampling.NEAREST)
    return im, mask


def skin_colour(im: Image.Image, mask: Image.Image) -> tuple[int, int, int]:
    """Median colour outside the lesion, ignoring a dark dermatoscope ring."""
    pixels = np.asarray(im)
    outside = (np.asarray(mask) < 128) & (pixels.mean(axis=2) > 255 * 0.2)
    chosen = pixels[outside] if outside.sum() > 50 else pixels.reshape(-1, 3)
    return tuple(int(v) for v in np.median(chosen, axis=0))


def bounding_box(mask: Image.Image, margin: float = 0.05) -> tuple[int, int, int, int]:
    """Box around the lesion, grown by `margin` of the image side, clipped to the image."""
    w, h = mask.size
    box = mask.point(lambda v: 255 if v >= 128 else 0).getbbox() or (w // 2, h // 2, w // 2 + 1, h // 2 + 1)
    dx, dy = round(margin * w), round(margin * h)
    return max(0, box[0] - dx), max(0, box[1] - dy), min(w, box[2] + dx), min(h, box[3] + dy)


def lesion_only(im: Image.Image, mask: Image.Image) -> Image.Image:
    """Keep the lesion, paint the rest in the image's own skin colour."""
    soft = mask.filter(ImageFilter.GaussianBlur(0.01 * im.size[0]))
    return Image.composite(im, Image.new("RGB", im.size, skin_colour(im, mask)), soft)


def surroundings_only(im: Image.Image, mask: Image.Image) -> Image.Image:
    """Paint the lesion's bounding box in skin colour, so its shape, colour and texture are gone."""
    out = im.copy()
    ImageDraw.Draw(out).rectangle(bounding_box(mask), fill=skin_colour(im, mask))
    return out


def zoom(im: Image.Image, mask: Image.Image, fraction: float) -> tuple[Image.Image, Image.Image]:
    """Crop a window `fraction` of each side, centred on the lesion and kept inside the image."""
    if fraction >= 1.0:
        return im, mask
    w, h = im.size
    ys, xs = np.nonzero(np.asarray(mask) >= 128)
    cx, cy = (xs.mean(), ys.mean()) if len(xs) else (w / 2, h / 2)
    cw, ch = fraction * w, fraction * h
    left = float(np.clip(cx - cw / 2, 0, w - cw))
    top = float(np.clip(cy - ch / 2, 0, h - ch))
    box = (round(left), round(top), round(left + cw), round(top + ch))
    return im.crop(box), mask.crop(box)


def area_fraction(mask: Image.Image) -> float:
    return float((np.asarray(mask) >= 128).mean())


def as_batch(images, masks, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Model inputs and matching 0/1 masks at the model's input size."""
    tf = eval_transform(size)
    x = torch.stack([tf(im) for im in images])
    m = torch.stack(
        [torch.from_numpy(np.asarray(k.resize((size, size), Image.Resampling.NEAREST)) >= 128) for k in masks]
    )
    return x, m.float()


def grad_cam(model, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM for the malignant logit of a torchvision ResNet.

    Returns one map per image at the input size, each summing to 1 (or all zero
    when nothing in the image pushes towards malignant), and the logits.
    """
    kept = {}
    handle = model.layer4.register_forward_hook(lambda module, inputs, output: kept.update(a=output))
    try:
        with torch.enable_grad():
            logits = model(x).squeeze(1)
            grads = torch.autograd.grad(logits.sum(), kept["a"])[0]
    finally:
        handle.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * kept["a"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    total = cam.flatten(1).sum(dim=1)
    cam = cam / total.clamp_min(1e-12)[:, None, None]
    return cam.detach().float().cpu().numpy(), logits.detach().float().cpu().numpy()


def run_model(model, size: int, images, masks, cams: bool, batch_size: int = 64):
    """Logits for a list of images, plus the share of each Grad-CAM map inside its mask if `cams`."""
    device = next(model.parameters()).device
    logits, inside = [], []
    for start in range(0, len(images), batch_size):
        x, m = as_batch(images[start : start + batch_size], masks[start : start + batch_size], size)
        if cams:
            cam, out = grad_cam(model, x.to(device))
            share = (cam * m.numpy()).reshape(len(cam), -1).sum(axis=1)
            inside.append(np.where(cam.reshape(len(cam), -1).sum(axis=1) > 0, share, np.nan))
        else:
            with torch.no_grad():
                out = model(x.to(device)).squeeze(1).float().cpu().numpy()
        logits.append(out)
    return np.concatenate(logits), (np.concatenate(inside) if cams else None)


def ring_region(size: int, radius: float = RING_RADIUS) -> np.ndarray:
    """Pixels outside the bright field of AddVignette(radius), at the model's input size."""
    yy, xx = np.mgrid[0:size, 0:size]
    return (xx - size / 2 + 0.5) ** 2 + (yy - size / 2 + 0.5) ** 2 > (radius * size) ** 2


def report_model(model, size: int, threshold: float, examples, labels, groups, ringed, n_boot: int, has_cam: bool) -> dict:
    images, masks = [e[0] for e in examples], [e[1] for e in examples]
    y = np.asarray(labels)
    two_class = y >= 0
    benign = y == 0
    area = np.array([area_fraction(m) for m in masks])

    full, inside = run_model(model, size, images, masks, cams=has_cam)
    lesion, _ = run_model(model, size, [lesion_only(i, m) for i, m in examples], masks, cams=False)
    around, _ = run_model(model, size, [surroundings_only(i, m) for i, m in examples], masks, cams=False)

    def auroc(scores) -> dict:
        return bootstrap_ci(roc_auc_score, y[two_class], scores[two_class], groups[two_class], n_boot).as_dict()

    def called(scores, mask) -> dict:
        return rate_interval(scores[mask] >= threshold, groups[mask], n_boot)

    report = {
        "auroc": {
            "full_image": auroc(full),
            "lesion_only": auroc(lesion),
            "surroundings_only": auroc(around),
            "lesion_area_alone": auroc(area),
        },
        "benign_called_malignant": {
            "full_image": called(full, benign),
            "lesion_only": called(lesion, benign),
            "surroundings_only": called(around, benign),
        },
        "melanoma_called_malignant": {
            "full_image": called(full, y == 1),
            "lesion_only": called(lesion, y == 1),
            "surroundings_only": called(around, y == 1),
        },
    }

    # Size: benign lesions sorted into quarters by the share of the frame they fill.
    edges = np.quantile(area[benign], [0.25, 0.5, 0.75])
    quarter = np.digitize(area, edges)
    report["size"] = {
        "benign_area_quartile_edges": [float(e) for e in edges],
        "benign_called_malignant_by_area_quarter": [called(full, benign & (quarter == q)) for q in range(4)],
        "spearman_area_vs_logit_benign": float(spearmanr(area[benign], full[benign]).statistic),
        "benign_called_malignant_by_zoom": {},
    }
    for fraction in ZOOMS:
        if fraction >= 1.0:
            scores = full
        else:
            crops = [zoom(i, m, fraction) for i, m in examples]
            scores, _ = run_model(model, size, [c[0] for c in crops], [c[1] for c in crops], cams=False)
        report["size"]["benign_called_malignant_by_zoom"][f"{fraction:.1f}"] = called(scores, benign)

    if has_cam:
        ok = ~np.isnan(inside)
        plain = ok & ~ringed
        report["grad_cam"] = {
            "n": int(ok.sum()),
            "share_inside_lesion": float(np.mean(inside[ok])),
            "lesion_share_of_image": float(np.mean(area[ok])),
            "concentration": float(np.mean(inside[ok]) / np.mean(area[ok])),
            "share_inside_lesion_ring_free": float(np.mean(inside[plain])),
            "share_inside_lesion_ringed": float(np.mean(inside[ok & ringed])) if (ok & ringed).any() else None,
        }
    return report


def ring_attention(model, size: int, paths, radius: float = RING_RADIUS, batch_size: int = 64) -> dict:
    """Grad-CAM weight on a synthetic ring painted onto ring-free benign images.

    The same region of the unedited images is the control: it shows how much
    weight sits near the border when there is no ring there.
    """
    device = next(model.parameters()).device
    tf, edit, region = eval_transform(size), AddVignette(radius), ring_region(size, radius)
    shares = {"with_ring": [], "without_ring": []}
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        for key, batch in (("with_ring", [edit(im) for im in images]), ("without_ring", images)):
            cam, _ = grad_cam(model, torch.stack([tf(im) for im in batch]).to(device))
            share = (cam * region).reshape(len(cam), -1).sum(axis=1)
            shares[key].append(np.where(cam.reshape(len(cam), -1).sum(axis=1) > 0, share, np.nan))
    with_ring, without = np.concatenate(shares["with_ring"]), np.concatenate(shares["without_ring"])
    return {
        "n": int((~np.isnan(with_ring)).sum()),
        "share_on_ring": float(np.nanmean(with_ring)),
        "share_on_same_region_without_ring": float(np.nanmean(without)),
        "ring_share_of_image": float(region.mean()),
    }


ARM_METRICS = {
    "AUROC, full image": ("auroc", "full_image", "value"),
    "AUROC, lesion only": ("auroc", "lesion_only", "value"),
    "AUROC, surroundings only": ("auroc", "surroundings_only", "value"),
    "Benign called malignant, full image": ("benign_called_malignant", "full_image", "value"),
    "Benign called malignant, zoomed to 0.6": ("size", "benign_called_malignant_by_zoom", "0.6", "value"),
    "Grad-CAM share inside the lesion": ("grad_cam", "share_inside_lesion"),
    "Grad-CAM share on an added ring": ("ring", "share_on_ring"),
    "Grad-CAM share on the same region, no ring": ("ring", "share_on_same_region_without_ring"),
}


def _ci(d: dict, percent: bool = False) -> str:
    if percent:
        return f"{100 * d['value']:.1f}% ({100 * d['low']:.1f}-{100 * d['high']:.1f}%)"
    return f"{d['value']:.3f} ({d['low']:.3f}-{d['high']:.3f})"


def markdown(report: dict) -> str:
    models = report["models"]
    first = next(iter(models.values()))
    edges = first["size"]["benign_area_quartile_edges"]
    lines = [
        "# What the classifier looks at",
        "",
        f"{report['n_images']} images with expert lesion outlines ({report['n_melanoma']} melanoma, "
        f"{report['n_benign']} benign), after leaving out {report['n_left_out_as_trained_on']} copies of images the "
        f"models trained on. {report['melanoma_from_validation_split']} of the melanoma images are copies of "
        "validation-split images: unseen by the weights, but used for early stopping and the threshold. "
        "Brackets are 95% bootstrap intervals.",
        "",
        "AUROC when parts of the image are hidden. The last column uses no model: it scores each image by "
        "the fraction of the frame its lesion fills.",
        "",
        "| Model | Full image | Lesion only | Surroundings only | Lesion area alone |",
        "|---|---|---|---|---|",
    ]
    for name, m in models.items():
        a = m["auroc"]
        lines.append(
            f"| {name} | {_ci(a['full_image'])} | {_ci(a['lesion_only'])} | {_ci(a['surroundings_only'])} | "
            f"{_ci(a['lesion_area_alone'])} |"
        )
    lines += [
        "",
        "Benign lesions called malignant, by how much of the frame the lesion fills "
        f"(quarters split at {100 * edges[0]:.0f}%, {100 * edges[1]:.0f}% and {100 * edges[2]:.0f}% of the image), "
        "and when zooming in on the lesion:",
        "",
        "| Model | Smallest quarter | Second | Third | Largest quarter | Zoom 1.0 | Zoom 0.8 | Zoom 0.6 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in models.items():
        s = m["size"]
        cells = [f"{100 * q['value']:.1f}%" for q in s["benign_called_malignant_by_area_quarter"]]
        cells += [f"{100 * s['benign_called_malignant_by_zoom'][f'{z:.1f}']['value']:.1f}%" for z in ZOOMS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    cams = {name: m for name, m in models.items() if "grad_cam" in m}
    if cams:
        lines += [
            "",
            "Grad-CAM for the malignant output. The lesion outline covers "
            f"{100 * next(iter(cams.values()))['grad_cam']['lesion_share_of_image']:.1f}% of the average image; a "
            f"synthetic ring covers {100 * next(iter(cams.values()))['ring']['ring_share_of_image']:.1f}%.",
            "",
            "| Model | Share of the map inside the lesion | Share on an added ring (benign images) | "
            "Share on the same region with no ring |",
            "|---|---|---|---|",
        ]
        for name, m in cams.items():
            lines.append(
                f"| {name} | {100 * m['grad_cam']['share_inside_lesion']:.1f}% | {100 * m['ring']['share_on_ring']:.1f}% | "
                f"{100 * m['ring']['share_on_same_region_without_ring']:.1f}% |"
            )
    if report.get("seeds", {}).get("metrics"):
        lines += ["", "Across training seeds:", "", seeds.markdown(report["seeds"]).split("\n\n", 1)[1].rstrip()]
    return "\n".join(lines) + "\n"


def example_figure(run_dirs, paths, out_path, radius: float = RING_RADIUS) -> None:
    """Benign lesions with a synthetic ring, and where each model's malignant evidence sits."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.special import expit

    edit = AddVignette(radius)
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(edit(im.convert("RGB")))

    fig, axes = plt.subplots(len(images), 1 + len(run_dirs), figsize=(2.6 * (1 + len(run_dirs)), 2.6 * len(images)),
                             facecolor="white", squeeze=False)
    for row, im in enumerate(images):
        axes[row, 0].imshow(im)
        if row == 0:
            axes[row, 0].set_title("Benign lesion, ring added", fontsize=10, color="#191919", loc="left")
    for col, run_dir in enumerate(run_dirs, start=1):
        model, size = load_run(run_dir)
        tf = eval_transform(size)
        cam, logits = grad_cam(model, torch.stack([tf(im) for im in images]).to(next(model.parameters()).device))
        for row, im in enumerate(images):
            shown = np.asarray(im.resize((size, size)), dtype=np.float32) / 255.0
            weight = (cam[row] / max(cam[row].max(), 1e-12))[:, :, None]
            tint = np.array([0.145, 0.490, 0.878])  # one hue; opacity carries the weight
            axes[row, col].imshow(np.clip(shown * (1 - 0.85 * weight) + tint * 0.85 * weight, 0, 1))
            title = f"P(malignant) {expit(logits[row]):.2f}"
            if row == 0:
                title = f"{Path(run_dir).name}\n{title}"
            axes[row, col].set_title(title, fontsize=10, color="#191919", loc="left")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Blue marks where each model finds evidence for malignant (Grad-CAM)",
                 x=0.01, ha="left", fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    df = pd.read_csv(args.manifest, dtype={"group": str})
    train = pd.read_csv(args.train_manifest, dtype={"group": str})
    root, masks_dir = Path(args.root), Path(args.masks)
    paths = [root / p for p in df["path"]]
    distance, index = nearest_training_image(paths, [Path(args.train_root) / p for p in train["path"]])
    trained_on, held_out = copies(df, train, distance, index, args.max_hash_distance)
    keep = ~trained_on & (df["label"].to_numpy() >= 0)
    if args.limit:
        chosen = np.random.default_rng(0).permutation(np.flatnonzero(keep))[: args.limit]
        keep = np.isin(np.arange(len(keep)), chosen)
    kept = df[keep].reset_index(drop=True)
    kept_paths = [root / p for p in kept["path"]]
    mask_paths = [masks_dir / f"{Path(p).stem}_segmentation.png" for p in kept["path"]]
    with ThreadPoolExecutor() as pool:
        examples = list(pool.map(load_example, kept_paths, mask_paths))
    ringed = corner_brightness_all(kept_paths) < DARK_CORNER

    # Ring-free benign images from the training dataset's own test split, for the ring check.
    test = train[(train["split"] == "test") & (train["label"] == 0)]
    test_paths = [Path(args.train_root) / p for p in test["path"]]
    test_paths = [p for p, c in zip(test_paths, corner_brightness_all(test_paths)) if c >= DARK_CORNER]
    if args.limit:
        test_paths = test_paths[: args.limit]

    report: dict = {
        "n_images": int(len(kept)),
        "n_melanoma": int((kept["label"] == 1).sum()),
        "n_benign": int((kept["label"] == 0).sum()),
        "n_left_out_as_trained_on": int(trained_on.sum()),
        "melanoma_from_validation_split": int((keep & held_out & (df["label"].to_numpy() == 1)).sum()),
        "ringed_rate": float(ringed.mean()),
        "models": {},
    }
    for run_dir in args.runs:
        preds = np.load(Path(run_dir) / "predictions.npz", allow_pickle=False)
        threshold = threshold_for_sensitivity(preds["val_labels"], preds["val_logits"], args.target_sensitivity)
        model, size = load_run(run_dir)
        has_cam = hasattr(model, "layer4")
        entry = report_model(
            model, size, threshold, examples, kept["label"].to_numpy(), kept["group"].to_numpy(dtype=str),
            ringed, args.n_boot, has_cam,
        )
        if has_cam:
            entry["ring"] = ring_attention(model, size, test_paths)
        report["models"][Path(run_dir).name] = entry
    if args.arm:
        report["seeds"] = seeds.build(report["models"], seeds.parse_arms(args.arm), ARM_METRICS)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "attribution.json").write_text(json.dumps(report, indent=2))
    (out / "attribution.md").write_text(markdown(report))
    if args.figure_runs:
        example_figure(args.figure_runs, test_paths[: args.figure_rows], out / "gradcam_ring.png")
    print(markdown(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="external manifest of the images that have masks")
    parser.add_argument("--root", required=True)
    parser.add_argument("--masks", required=True, help="folder of <image>_segmentation.png")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--train-root", required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="trained networks (not the baselines)")
    parser.add_argument("--arm", action="append", help="name=run,run,... for an across-seed summary")
    parser.add_argument("--figure-runs", nargs="*", default=[])
    parser.add_argument("--figure-rows", type=int, default=4)
    parser.add_argument("--out", default="results/attribution")
    parser.add_argument("--max-hash-distance", type=int, default=10)
    parser.add_argument("--target-sensitivity", type=float, default=0.95)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=0, help="use a random N images, for a quick trial")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
