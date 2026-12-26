"""Download a public collection from the ISIC Archive: a metadata table and its images.

The archive's API pages through a collection 100 images at a time. Each image
carries its diagnosis, how the diagnosis was confirmed, and lesion and patient
ids where the contributor supplied them.

Usage:
    # Hospital Italiano de Buenos Aires, 2019-2022 (collection 251)
    python -m melanoma_eval.isic --collection 251 --out data/hiba --image-type dermoscopic
    # 256-pixel thumbnails instead of full images
    python -m melanoma_eval.isic --collection 63 --out data/isic2018_task1 --thumbnails
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

API = "https://api.isic-archive.com/api/v2/"
IMAGE_HOSTS = ("https://isic-archive.s3.us-east-1.amazonaws.com/", "https://isic-archive.s3.amazonaws.com/")
HEADERS = {"User-Agent": "melanoma-eval"}


def _get(url: str, timeout: float = 60.0) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as response:
        return response.read()


def flatten(record: dict) -> dict:
    """One API image record as a flat row."""
    meta = record.get("metadata", {})
    files = record.get("files", {})
    return {
        "isic_id": record["isic_id"],
        "license": record.get("copyright_license"),
        "attribution": record.get("attribution"),
        "url_full": files.get("full", {}).get("url"),
        "url_thumbnail": files.get("thumbnail_256", {}).get("url"),
        "bytes_full": files.get("full", {}).get("size"),
        **meta.get("acquisition", {}),
        **meta.get("clinical", {}),
    }


def fetch_metadata(collection: int, limit: int = 100) -> pd.DataFrame:
    url = f"{API}images/search/?collections={int(collection)}&limit={limit}"
    rows = []
    while url:
        if not url.startswith(API):
            raise ValueError(f"unexpected page address {url!r}")
        page = json.loads(_get(url))
        rows += [flatten(r) for r in page["results"]]
        url = page.get("next")
    return pd.DataFrame(rows)


def download_images(table: pd.DataFrame, out_dir: str | Path, thumbnails: bool = False, workers: int = 8) -> int:
    """Fetch each row's image to `<out_dir>/<isic_id>.jpg`, skipping files already there."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    column = "url_thumbnail" if thumbnails else "url_full"

    def fetch(row) -> int:
        target = out_dir / f"{row.isic_id}.jpg"
        if target.exists() and target.stat().st_size > 0:
            return 0
        url = getattr(row, column)
        if not url.startswith(IMAGE_HOSTS):
            raise ValueError(f"unexpected image address {url!r}")
        partial = target.with_suffix(".part")
        partial.write_bytes(_get(url, timeout=120.0))
        partial.rename(target)
        return 1

    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(fetch, table.itertuples(index=False)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", type=int, required=True, help="collection id on the ISIC Archive")
    parser.add_argument("--out", required=True, help="folder for metadata.csv and images/")
    parser.add_argument("--image-type", help="keep only this image_type, e.g. dermoscopic")
    parser.add_argument("--thumbnails", action="store_true", help="256-pixel thumbnails instead of full images")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = fetch_metadata(args.collection)
    if args.image_type:
        table = table[table["image_type"] == args.image_type].reset_index(drop=True)
    table.to_csv(out / "metadata.csv", index=False)
    size = table["bytes_full"].sum() / 1e6
    print(f"{len(table)} images in collection {args.collection}, {size:.0f} MB at full size")
    if not args.metadata_only:
        fetched = download_images(table, out / "images", args.thumbnails, args.workers)
        print(f"downloaded {fetched} images to {out / 'images'}")


if __name__ == "__main__":
    main()
