"""Build a split manifest: one CSV row per image with label, split and group.

The manifest is the single source of truth for which image is in which split.
Training, baselines and evaluation all read it, so no script can quietly
evaluate on images another script trained on.

Two things the original notebook did not do are handled here:

* a validation split, so model selection, calibration and threshold choice
  never touch the test set;
* a near-duplicate audit. The Kaggle melanoma folder has no lesion or patient
  ids, so images are clustered by perceptual hash and a cluster is never split
  between train, validation and test.

Usage:
    python -m melanoma_eval.data imagefolder --root melanoma_cancer_dataset --out manifest.csv
    python -m melanoma_eval.data metadata --csv HAM10000_metadata.csv --image-dir images \
        --image-col image_id --label-col dx --positive mel --group-col lesion_id --out ham.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
POSITIVE_FOLDER = "malignant"
NEGATIVE_FOLDER = "benign"


def perceptual_hash(path: str | Path, hash_size: int = 12) -> np.ndarray:
    """DCT perceptual hash: the sign of each low-frequency coefficient about their median.

    Returns `hash_size**2 - 1` bits. Low frequencies survive resizing and JPEG
    re-encoding, which a pixel-difference hash does not on noisy skin texture.
    Flipped or rotated copies are not detected.
    """
    side = hash_size * 4
    with Image.open(path) as im:
        small = im.convert("L").resize((side, side), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(small, dtype=np.float64), norm="ortho")[:hash_size, :hash_size].reshape(-1)[1:]
    return low > np.median(low)


def cluster_near_duplicates(bits: np.ndarray, max_distance: int, chunk: int = 1024) -> np.ndarray:
    """Cluster rows of a boolean hash matrix whose Hamming distance is <= max_distance.

    Returns one integer cluster id per row (single linkage via union-find).
    """
    n = len(bits)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    b = bits.astype(np.float32)
    nb = 1.0 - b
    for start in range(0, n, chunk):
        a = b[start : start + chunk]
        dist = a @ nb.T + (1.0 - a) @ b.T
        rows, cols = np.nonzero(dist <= max_distance + 0.5)
        for r, c in zip(rows + start, cols):
            if c > r:
                ra, rc = find(int(r)), find(int(c))
                if ra != rc:
                    parent[max(ra, rc)] = min(ra, rc)
    return np.array([find(i) for i in range(n)])


def _carve_validation(df: pd.DataFrame, pool: np.ndarray, val_fraction: float, seed: int) -> np.ndarray:
    """Pick validation rows from `pool`, stratified by label and whole groups at a time."""
    n_splits = max(2, round(1.0 / val_fraction))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    sub = df.loc[pool]
    _, val_idx = next(splitter.split(sub, sub["label"], sub["group"]))
    return sub.index[val_idx].to_numpy()


def manifest_from_imagefolder(
    root: str | Path,
    val_fraction: float = 0.15,
    max_hash_distance: int = 10,
    hash_size: int = 12,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Manifest for a `root/{train,test}/{benign,malignant}/*.jpg` layout.

    The shipped test folder stays the test set so results remain comparable with
    earlier numbers. The default distance of 10 bits was set by eye on the Kaggle
    melanoma set: pairs up to 10 were the same lesion, pairs at 12 and above were
    mostly different small moles that share a composition. Training images that
    near-duplicate a test image are marked `excluded`; the rest are divided into
    train and validation.
    """
    root = Path(root)
    rows = []
    for source in ("train", "test"):
        for folder, label in ((NEGATIVE_FOLDER, 0), (POSITIVE_FOLDER, 1)):
            for p in sorted((root / source / folder).glob("*")):
                if p.suffix.lower() in IMAGE_SUFFIXES:
                    rows.append({"path": str(p.relative_to(root)), "label": label, "source": source})
    if not rows:
        raise FileNotFoundError(f"no images under {root}/{{train,test}}/{{benign,malignant}}")
    df = pd.DataFrame(rows)

    with ThreadPoolExecutor() as pool:
        bits = np.stack(list(pool.map(lambda p: perceptual_hash(root / p, hash_size), df["path"])))
    cluster = cluster_near_duplicates(bits, max_hash_distance)
    df["group"] = [f"c{c:06d}" for c in cluster]

    is_test = df["source"] == "test"
    leaked_groups = set(df.loc[is_test, "group"])
    leaked = ~is_test & df["group"].isin(leaked_groups)

    df["split"] = "train"
    df.loc[is_test, "split"] = "test"
    df.loc[leaked, "split"] = "excluded"
    pool_idx = df.index[df["split"] == "train"].to_numpy()
    df.loc[_carve_validation(df, pool_idx, val_fraction, seed), "split"] = "val"

    sizes = df.groupby("group").size()
    mixed = df.groupby("group")["label"].nunique()
    audit = {
        "images": int(len(df)),
        "duplicate_clusters": int((sizes > 1).sum()),
        "images_in_duplicate_clusters": int(sizes[sizes > 1].sum()),
        "train_images_duplicating_test": int(leaked.sum()),
        "clusters_with_both_labels": int((mixed > 1).sum()),
        "max_hash_distance": max_hash_distance,
        "hash_bits": hash_size * hash_size - 1,
    }
    return df[["path", "label", "split", "group", "source"]], audit


def manifest_from_metadata(
    csv: str | Path,
    image_col: str,
    label_col: str,
    positive: list[str],
    group_col: str | None = None,
    image_dir: str = "",
    suffix: str = ".jpg",
    all_test: bool = False,
    val_fraction: float = 0.15,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> pd.DataFrame:
    """Manifest from a metadata table that carries real lesion or patient ids.

    `all_test=True` marks every row as test, for a dataset used purely as an
    external check on a model trained elsewhere.
    """
    meta = pd.read_csv(csv)
    df = pd.DataFrame(
        {
            "path": [str(Path(image_dir) / f"{name}{suffix}") for name in meta[image_col]],
            "label": meta[label_col].astype(str).isin(positive).astype(int),
            "group": meta[group_col].astype(str) if group_col else meta[image_col].astype(str),
            "source": Path(csv).stem,
        }
    )
    if all_test:
        df["split"] = "test"
        return df[["path", "label", "split", "group", "source"]]

    df["split"] = "train"
    n_splits = max(2, round(1.0 / test_fraction))
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, test_idx = next(outer.split(df, df["label"], df["group"]))
    df.loc[df.index[test_idx], "split"] = "test"
    pool_idx = df.index[df["split"] == "train"].to_numpy()
    df.loc[_carve_validation(df, pool_idx, val_fraction / (1 - test_fraction), seed), "split"] = "val"
    return df[["path", "label", "split", "group", "source"]]


def check_manifest(df: pd.DataFrame) -> None:
    """Fail loudly if a group appears in more than one of train / val / test."""
    used = df[df["split"].isin(["train", "val", "test"])]
    spread = used.groupby("group")["split"].nunique()
    bad = spread[spread > 1]
    if len(bad):
        raise ValueError(f"{len(bad)} groups span more than one split, e.g. {list(bad.index[:5])}")


def load_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"group": str})
    check_manifest(df)
    return df


def _describe(df: pd.DataFrame) -> str:
    table = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    table.columns = [NEGATIVE_FOLDER if c == 0 else POSITIVE_FOLDER for c in table.columns]
    return table.to_string()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    folder = sub.add_parser("imagefolder", help="train/test folders of benign/malignant images")
    folder.add_argument("--root", required=True)
    folder.add_argument("--out", required=True)
    folder.add_argument("--val-fraction", type=float, default=0.15)
    folder.add_argument("--max-hash-distance", type=int, default=10, help="bits out of 143; raise to merge more")
    folder.add_argument("--seed", type=int, default=0)

    meta = sub.add_parser("metadata", help="metadata CSV with lesion or patient ids")
    meta.add_argument("--csv", required=True)
    meta.add_argument("--out", required=True)
    meta.add_argument("--image-col", required=True)
    meta.add_argument("--label-col", required=True)
    meta.add_argument("--positive", nargs="+", required=True, help="label values counted as malignant")
    meta.add_argument("--group-col")
    meta.add_argument("--image-dir", default="")
    meta.add_argument("--suffix", default=".jpg")
    meta.add_argument("--all-test", action="store_true")
    meta.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    if args.command == "imagefolder":
        df, audit = manifest_from_imagefolder(
            args.root, args.val_fraction, args.max_hash_distance, seed=args.seed
        )
        print("Near-duplicate audit:")
        for key, value in audit.items():
            print(f"  {key}: {value}")
    else:
        df = manifest_from_metadata(
            args.csv,
            args.image_col,
            args.label_col,
            args.positive,
            args.group_col,
            args.image_dir,
            args.suffix,
            args.all_test,
            seed=args.seed,
        )
    check_manifest(df)
    df.to_csv(args.out, index=False)
    print(_describe(df))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
