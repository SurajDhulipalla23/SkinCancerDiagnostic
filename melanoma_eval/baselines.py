"""Baselines a deep model has to beat before its number means anything.

circularity   The hand-built feature from edge_detection.py (Otsu segmentation,
              Canny edges, circularity of the contour nearest the image centre),
              fed to logistic regression instead of a fixed 0.4 cut-off.
linear_probe  Logistic regression on frozen ImageNet ResNet-50 features. It
              shows how much of the result comes from generic visual features.

Both write the same predictions.npz as train.py, and the fitted model as
model.joblib so it can score images from another dataset.

Usage:
    python -m melanoma_eval.baselines circularity --manifest manifest.csv \
        --root melanoma_cancer_dataset --out runs/circularity
    python -m melanoma_eval.baselines linear_probe --manifest manifest.csv \
        --root melanoma_cancer_dataset --out runs/linear_probe
"""

from __future__ import annotations

import argparse
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision import models

from .data import load_manifest
from .train import ManifestDataset, eval_transform, pick_device, save_predictions


def lesion_circularity(path: str | Path) -> float:
    """4*pi*area / perimeter^2 of the contour nearest the image centre, or NaN.

    Same steps as edge_detection.py, so the baseline is the original method.
    """
    image = cv2.imread(str(path))
    if image is None:
        return float("nan")
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(mask, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    centre = np.array(image.shape[1::-1]) / 2

    best, best_distance = None, float("inf")
    for contour in contours:
        m = cv2.moments(contour)
        if m["m00"] == 0:
            continue
        centroid = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
        distance = float(np.linalg.norm(centroid - centre))
        if distance < best_distance:
            best, best_distance = contour, distance
    if best is None:
        return float("nan")
    perimeter, area = cv2.arcLength(best, True), cv2.contourArea(best)
    if area <= 0 or perimeter <= 0:
        return float("nan")
    return float(4 * np.pi * area / perimeter**2)


def circularity_features(paths) -> np.ndarray:
    """Two columns: circularity (0 where missing) and a missing flag."""
    with ThreadPoolExecutor() as pool:
        values = np.array(list(pool.map(lesion_circularity, paths)))
    missing = np.isnan(values)
    return np.column_stack([np.where(missing, 0.0, values), missing.astype(float)])


def frozen_backbone(pretrained: bool) -> nn.Module:
    net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Identity()
    return net.eval().to(pick_device())


@torch.no_grad()
def resnet_features(net: nn.Module, paths_df, root, batch_size: int, workers: int) -> np.ndarray:
    device = next(net.parameters()).device
    loader = DataLoader(
        ManifestDataset(paths_df, root, eval_transform(224)), batch_size=batch_size, num_workers=workers
    )
    return np.concatenate([net(x.to(device)).float().cpu().numpy() for x, _ in loader])


def _logistic(c: float) -> LogisticRegression:
    # scikit-learn 1.10 renamed the inverse strength C to the strength alpha = 1 / C.
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / c, max_iter=2000)
    return LogisticRegression(C=c, max_iter=2000)


def fit_logistic(x: dict, y: dict, c_grid) -> tuple[object, float, float]:
    """Fit on train, choose the regularisation strength on validation AUROC."""
    best = (None, None, -1.0)
    for c in c_grid:
        model = make_pipeline(StandardScaler(), _logistic(c))
        model.fit(x["train"], y["train"])
        auroc = float(roc_auc_score(y["val"], model.decision_function(x["val"])))
        if auroc > best[2]:
            best = (model, c, auroc)
    return best


def featurizer(baseline: str, pretrained: bool = True, batch_size: int = 64, workers: int = 4):
    """Function from (manifest rows, image root) to the baseline's feature matrix."""
    if baseline == "circularity":
        return lambda part, root: circularity_features([Path(root) / p for p in part["path"]])
    net = frozen_backbone(pretrained)  # one network for every call
    return lambda part, root: resnet_features(net, part, root, batch_size, workers)


def score(run_dir: str | Path, part, root, workers: int = 4) -> np.ndarray:
    """Logits from a saved baseline on any manifest rows, for example another dataset."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    features = featurizer(config["baseline"], config["pretrained"], config["batch_size"], workers)
    return joblib.load(run_dir / "model.joblib").decision_function(features(part, root))


def run(args: argparse.Namespace) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_manifest(args.manifest)
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    y = {s: p["label"].to_numpy() for s, p in parts.items()}

    features = featurizer(args.baseline, args.pretrained, args.batch_size, args.workers)
    x = {s: features(part, args.root) for s, part in parts.items()}
    if args.baseline == "circularity":
        c_grid = [1.0]
        extra = {"missing_rate": {s: float(v[:, 1].mean()) for s, v in x.items()}}
    else:
        c_grid = [1e-3, 1e-2, 1e-1, 1.0]
        extra = {}

    model, c, val_auroc = fit_logistic(x, y, c_grid)
    joblib.dump(model, out / "model.joblib")
    save_predictions(
        out,
        parts,
        val_logits=model.decision_function(x["val"]),
        test_logits=model.decision_function(x["test"]),
    )
    config = {**vars(args), "C": c, "best_val_auroc": val_auroc, **extra}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"{args.baseline}: C={c}  val_auroc {val_auroc:.4f}")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", choices=["circularity", "linear_probe"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
