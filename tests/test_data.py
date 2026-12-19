import numpy as np
import pandas as pd
import pytest
from PIL import Image

from melanoma_eval import data


def test_hash_survives_resize_and_recompression(image_root, tmp_path):
    src = image_root / "test" / "benign" / "benign_000.jpg"
    other = image_root / "test" / "benign" / "benign_001.jpg"
    copy = tmp_path / "copy.jpg"
    with Image.open(src) as im:
        im.resize((70, 70)).save(copy, quality=60)
    same = np.sum(data.perceptual_hash(src) != data.perceptual_hash(copy))
    different = np.sum(data.perceptual_hash(src) != data.perceptual_hash(other))
    assert same <= 10 < different


def test_cluster_near_duplicates_links_only_close_rows():
    rng = np.random.default_rng(0)
    bits = rng.random((50, 256)) < 0.5
    bits[10] = bits[3]
    bits[10, :4] ^= True  # distance 4 from row 3
    cluster = data.cluster_near_duplicates(bits, max_distance=6, chunk=16)
    assert cluster[10] == cluster[3]
    assert len(set(cluster)) == 49


def test_imagefolder_manifest_excludes_leak_and_keeps_groups_whole(image_root):
    df, audit = data.manifest_from_imagefolder(image_root)
    leaked = df[df["path"].str.endswith("leaked_copy.jpg")].iloc[0]
    assert leaked["split"] == "excluded"
    assert audit["train_images_duplicating_test"] == 1

    assert set(df.loc[df["source"] == "test", "split"]) == {"test"}
    assert {"train", "val", "test"} <= set(df["split"])
    for split in ("train", "val", "test"):
        assert df.loc[df["split"] == split, "label"].nunique() == 2
    data.check_manifest(df)


def test_check_manifest_rejects_group_in_two_splits():
    df = pd.DataFrame(
        {"path": ["a", "b"], "label": [0, 0], "split": ["train", "test"], "group": ["g", "g"]}
    )
    with pytest.raises(ValueError, match="span more than one split"):
        data.check_manifest(df)


def test_metadata_manifest_splits_by_lesion(tmp_path):
    rng = np.random.default_rng(0)
    lesions = np.repeat(np.arange(120), 3)  # three images per lesion
    dx = np.where(lesions % 4 == 0, "mel", "nv")
    csv = tmp_path / "meta.csv"
    pd.DataFrame({"image_id": [f"img{i}" for i in rng.permutation(360)], "dx": dx, "lesion_id": lesions}).to_csv(
        csv, index=False
    )
    df = data.manifest_from_metadata(csv, "image_id", "dx", ["mel"], group_col="lesion_id")
    data.check_manifest(df)
    assert df["label"].sum() == 90
    assert set(df["split"]) == {"train", "val", "test"}
    assert set(data.manifest_from_metadata(csv, "image_id", "dx", ["mel"], all_test=True)["split"]) == {"test"}
