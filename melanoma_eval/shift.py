"""Distribution-shift diagnostics: is the test folder different, and do models use shortcuts?

Four questions, each answered on frozen ImageNet ResNet-50 features so the
answers do not depend on any one trained model:

gap        Is validation performance really higher than test, once the noise in
           both sets and in the threshold choice is accounted for?
domain     Can a classifier tell a train-folder image from a test-folder image?
           An AUROC of 0.5 means the folders are indistinguishable.
proximity  Are test images farther from the training set than validation images?
shortcut   How well can malignancy be predicted from the outer ring of the image
           alone, with the centre blanked out? The ring and the centre each hold
           about half the pixels.

Usage:
    python -m melanoma_eval.shift --manifest manifest.csv --root melanoma_cancer_dataset \
        --runs runs/linear_probe runs/simple_cnn runs/resnet18 --out results
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .baselines import _logistic, fit_logistic, frozen_backbone
from .data import load_manifest
from .metrics import (
    Interval,
    bootstrap_ci,
    confusion_at_threshold,
    resample,
    resampling_units,
    threshold_for_sensitivity,
)
from .train import ManifestDataset, eval_transform

VIEWS = ("full", "centre", "border")
RING = 0.15  # ring width as a fraction of the side; the ring then covers 51% of the image


def apply_view(x: torch.Tensor, view: str, ring: float = RING) -> torch.Tensor:
    """Blank part of a normalised image batch. Zero is the ImageNet mean colour."""
    if view == "full":
        return x
    r = round(ring * x.shape[-1])
    out = x.clone() if view == "border" else torch.zeros_like(x)
    if view == "border":
        out[..., r:-r, r:-r] = 0
    elif view == "centre":
        out[..., r:-r, r:-r] = x[..., r:-r, r:-r]
    else:
        raise ValueError(f"unknown view {view!r}")
    return out


@torch.no_grad()
def extract_views(df, root, pretrained: bool = True, batch_size: int = 64, workers: int = 4) -> dict[str, np.ndarray]:
    """ResNet-50 features of every manifest row under each view."""
    net = frozen_backbone(pretrained)
    device = next(net.parameters()).device
    loader = DataLoader(ManifestDataset(df, root, eval_transform(224)), batch_size=batch_size, num_workers=workers)
    out = {view: [] for view in VIEWS}
    for x, _ in loader:
        x = x.to(device)
        for view in VIEWS:
            out[view].append(net(apply_view(x, view)).float().cpu().numpy())
    return {view: np.concatenate(chunks) for view, chunks in out.items()}


def validation_test_gap(
    y_val, s_val, y_test, s_test, groups_val=None, groups_test=None,
    target_sensitivity: float = 0.95, n_boot: int = 2000, seed: int = 0,
) -> dict:
    """Validation minus test, for AUROC and for sensitivity at the validation threshold.

    Each bootstrap round resamples both sets and re-chooses the threshold on the
    resampled validation set, so the interval includes the uncertainty in the
    threshold itself. An interval that excludes zero is evidence of a real gap.
    """
    y_val, s_val, y_test, s_test = map(np.asarray, (y_val, s_val, y_test, s_test))
    rng = np.random.default_rng(seed)
    units_val = resampling_units(len(y_val), groups_val)
    units_test = resampling_units(len(y_test), groups_test)

    def gaps(iv, it):
        threshold = threshold_for_sensitivity(y_val[iv], s_val[iv], target_sensitivity)
        sens_val = confusion_at_threshold(y_val[iv], s_val[iv], threshold)["sensitivity"]
        sens_test = confusion_at_threshold(y_test[it], s_test[it], threshold)["sensitivity"]
        return roc_auc_score(y_val[iv], s_val[iv]) - roc_auc_score(y_test[it], s_test[it]), sens_val - sens_test

    point = gaps(np.arange(len(y_val)), np.arange(len(y_test)))
    draws = np.array([gaps(resample(units_val, rng), resample(units_test, rng)) for _ in range(n_boot)])
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        "auroc_gap": Interval(float(point[0]), float(low[0]), float(high[0])).as_dict(),
        "sensitivity_gap": Interval(float(point[1]), float(low[1]), float(high[1])).as_dict(),
    }


def domain_auroc(features, is_test, groups, c: float = 0.01, n_boot: int = 1000, seed: int = 0) -> Interval:
    """Cross-validated AUROC of a classifier separating test-folder from train-folder images."""
    is_test = np.asarray(is_test).astype(int)
    scores = np.zeros(len(is_test))
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fit, held in folds.split(features, is_test, groups):
        model = make_pipeline(StandardScaler(), _logistic(c)).fit(features[fit], is_test[fit])
        scores[held] = model.decision_function(features[held])
    return bootstrap_ci(roc_auc_score, is_test, scores, groups, n_boot=n_boot, seed=seed)


def nearest_train_distance(features, is_train, chunk: int = 2048) -> np.ndarray:
    """Cosine distance from each non-training row to its nearest training row."""
    f = features / np.linalg.norm(features, axis=1, keepdims=True)
    train, rest = f[is_train], f[~is_train]
    best = np.concatenate([(rest[i : i + chunk] @ train.T).max(axis=1) for i in range(0, len(rest), chunk)])
    return 1.0 - best


def corner_brightness(path: str | Path, patch: float = 0.1) -> float:
    """Mean brightness (0-1) of the four corner patches. Near zero means a dark
    circular vignette, the signature of some dermatoscopes."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    h, w = g.shape
    a, b = max(1, round(patch * h)), max(1, round(patch * w))
    return float(np.mean([g[:a, :b].mean(), g[:a, -b:].mean(), g[-a:, :b].mean(), g[-a:, -b:].mean()]))


def corner_brightness_all(paths) -> np.ndarray:
    with ThreadPoolExecutor() as pool:
        return np.array(list(pool.map(corner_brightness, paths)))


def shortcut_probe(features, df, n_boot: int = 1000) -> dict:
    """Logistic regression on one view's features: fit on train, pick C on val, score test."""
    parts = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "test")}
    x = {s: features[m] for s, m in parts.items()}
    y = {s: df.loc[m, "label"].to_numpy() for s, m in parts.items()}
    model, c, val_auroc = fit_logistic(x, y, [1e-3, 1e-2, 1e-1])
    test = bootstrap_ci(
        roc_auc_score, y["test"], model.decision_function(x["test"]),
        df.loc[parts["test"], "group"].to_numpy(), n_boot=n_boot,
    )
    return {"C": c, "val_auroc": val_auroc, "test_auroc": test.as_dict()}


def load_features(df, root, cache: Path, pretrained: bool, workers: int) -> dict[str, np.ndarray]:
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if list(data["paths"]) == list(df["path"]):
            return {view: data[view] for view in VIEWS}
    feats = extract_views(df, root, pretrained=pretrained, workers=workers)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, paths=df["path"].to_numpy(dtype=str), **feats)
    return feats


def run(args: argparse.Namespace) -> dict:
    df = load_manifest(args.manifest).reset_index(drop=True)
    feats = load_features(df, args.root, Path(args.cache), args.pretrained, args.workers)
    full = feats["full"]
    label = df["label"].to_numpy()
    groups = df["group"].to_numpy()
    is_test_folder = (df["source"] == "test").to_numpy()
    split = df["split"].to_numpy()
    report: dict = {}

    # 1. Is the validation-test gap real?
    report["gap"] = {}
    for run_dir in args.runs:
        p = np.load(Path(run_dir) / "predictions.npz", allow_pickle=False)
        report["gap"][Path(run_dir).name] = validation_test_gap(
            p["val_labels"], p["val_logits"], p["test_labels"], p["test_logits"],
            groups[split == "val"], p["test_groups"], n_boot=args.n_boot,
        )

    # 2. Can the folders be told apart?
    report["domain"] = {
        name: domain_auroc(full[m], is_test_folder[m], groups[m]).as_dict()
        for name, m in (("all", np.ones(len(df), bool)), ("benign", label == 0), ("malignant", label == 1))
    }

    # 3. Are test images farther from the training set?
    distance = np.full(len(df), np.nan)
    distance[split != "train"] = nearest_train_distance(full, split == "train")
    report["proximity"] = {}
    for name, m in (("benign", label == 0), ("malignant", label == 1)):
        held = m & np.isin(split, ["val", "test"])
        report["proximity"][name] = {
            "median_val": float(np.median(distance[m & (split == "val")])),
            "median_test": float(np.median(distance[m & (split == "test")])),
            "p_test_farther_than_val": bootstrap_ci(
                roc_auc_score, (split[held] == "test").astype(int), distance[held], groups[held], n_boot=1000
            ).as_dict(),
        }

    # 4. Shortcut signal outside the lesion
    report["shortcut"] = {view: shortcut_probe(feats[view], df, n_boot=1000) for view in VIEWS}

    # 5. Dark-corner vignette: how common, and is it tied to the label?
    corners = corner_brightness_all([Path(args.root) / p for p in df["path"]])
    dark = corners < args.dark_corner
    report["vignette"] = {
        f"{folder}_{name}": {"n": int(m.sum()), "dark_corner_rate": float(dark[m].mean())}
        for folder, fm in (("train", ~is_test_folder), ("test", is_test_folder))
        for name, lm in (("benign", label == 0), ("malignant", label == 1))
        for m in [fm & lm]
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "shift.json").write_text(json.dumps(report, indent=2))
    np.savez(  # per-image values, kept beside the feature cache for follow-up analysis
        Path(args.cache).with_name("shift_arrays.npz"),
        distance=distance, corners=corners, paths=df["path"].to_numpy(dtype=str),
    )
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--runs", nargs="*", default=[], help="run directories to test for a validation-test gap")
    parser.add_argument("--out", default="results")
    parser.add_argument("--cache", default="runs/shift_features.npz")
    parser.add_argument("--dark-corner", type=float, default=0.15, help="corner brightness below this counts as a vignette")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
