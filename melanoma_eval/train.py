"""Train a classifier from a split manifest and save its validation and test logits.

The best epoch is chosen by validation AUROC. The test set is scored once, at
the end, with that checkpoint. Everything `evaluate.py` needs lands in
`<out>/predictions.npz`.

Usage:
    python -m melanoma_eval.train --manifest manifest.csv --root melanoma_cancer_dataset \
        --model resnet18 --out runs/resnet18

    # the original notebook's network and settings, for a like-for-like rerun
    python -m melanoma_eval.train --manifest manifest.csv --root melanoma_cancer_dataset \
        --model simple_cnn --image-size 256 --no-augment --epochs 10 --out runs/simple_cnn
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .artifacts import DARK_CORNER, corner_brightness_all, random_vignette, ring_probabilities
from .data import load_manifest

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ManifestDataset(Dataset):
    """Images and labels from manifest rows.

    `ring_probability` gives each row's chance of having a synthetic dermatoscope
    ring painted on before the transform (training only).
    """

    def __init__(self, df: pd.DataFrame, root: str | Path, transform, ring_probability=None):
        self.paths = [Path(root) / p for p in df["path"]]
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.transform = transform
        self.ring_probability = ring_probability

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        if self.ring_probability is not None and float(torch.rand(1)) < self.ring_probability[i]:
            im = random_vignette(im)
        return self.transform(im), self.labels[i]


def eval_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def train_transform(image_size: int, augment: bool):
    if not augment:
        return eval_transform(image_size)
    # A lesion has no canonical orientation, so flips and rotations are free.
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class SimpleCNN(nn.Module):
    """The network from melanomaCNN.ipynb, with one output logit instead of two."""

    def __init__(self, image_size: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        side = image_size // 4
        self.head = nn.Sequential(nn.Linear(64 * side * side, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(torch.flatten(self.features(x), 1))


def build_model(name: str, image_size: int, pretrained: bool) -> nn.Module:
    if name == "simple_cnn":
        return SimpleCNN(image_size)
    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    elif name == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
    else:
        raise ValueError(f"unknown model {name!r}")
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out = [model(x.to(device)).squeeze(1).float().cpu().numpy() for x, _ in loader]
    return np.concatenate(out)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    df = load_manifest(args.manifest)
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    for name, part in parts.items():
        if part["label"].nunique() < 2:
            raise ValueError(f"split {name!r} needs both classes, has {len(part)} rows")

    ring = None
    if args.ring_augment > 0:
        # Equalise how often each class shows a dermatoscope ring, so it stops predicting the label.
        paths = [Path(args.root) / p for p in parts["train"]["path"]]
        has_ring = corner_brightness_all(paths) < DARK_CORNER
        ring = ring_probabilities(parts["train"]["label"].to_numpy(), has_ring, args.ring_augment)
        print(f"ring augmentation: {has_ring.mean():.1%} of training images already ringed, "
              f"adding to {ring.mean():.1%} more per epoch")

    def loader(split: str, train: bool) -> DataLoader:
        tf = train_transform(args.image_size, args.augment) if train else eval_transform(args.image_size)
        return DataLoader(
            ManifestDataset(parts[split], args.root, tf, ring if train else None),
            batch_size=args.batch_size,
            shuffle=train,
            num_workers=args.workers,
            drop_last=train and len(parts[split]) > args.batch_size,
        )

    train_loader = loader("train", True)
    val_loader = loader("val", False)

    model = build_model(args.model, args.image_size, args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()

    history, best_auroc, stale = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x).squeeze(1), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            seen += len(y)
        scheduler.step()

        val_auroc = float(roc_auc_score(parts["val"]["label"], predict_logits(model, val_loader, device)))
        history.append({"epoch": epoch, "train_loss": total / seen, "val_auroc": val_auroc})
        print(f"epoch {epoch:02d}  train_loss {total / seen:.4f}  val_auroc {val_auroc:.4f}")

        if val_auroc > best_auroc:
            best_auroc, stale = val_auroc, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"no validation gain for {args.patience} epochs, stopping")
                break

    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    save_predictions(
        out,
        parts,
        val_logits=predict_logits(model, val_loader, device),
        test_logits=predict_logits(model, loader("test", False), device),
    )
    config = {**vars(args), "device": str(device), "best_val_auroc": best_auroc, "history": history}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    return config


def save_predictions(out: Path, parts: dict, val_logits: np.ndarray, test_logits: np.ndarray) -> None:
    """The one file format `evaluate.py` reads. Baselines write it too."""
    np.savez(
        Path(out) / "predictions.npz",
        val_logits=val_logits,
        val_labels=parts["val"]["label"].to_numpy(),
        test_logits=test_logits,
        test_labels=parts["test"]["label"].to_numpy(),
        test_groups=parts["test"]["group"].to_numpy(dtype=str),
        test_paths=parts["test"]["path"].to_numpy(dtype=str),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True, help="folder the manifest paths are relative to")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="resnet18", choices=["simple_cnn", "resnet18", "resnet50"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ring-augment", type=float, default=0.0,
                        help="chance of painting a synthetic ring on a ring-free malignant training image; "
                             "benign images get proportionally more so both classes are ringed equally often")
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
