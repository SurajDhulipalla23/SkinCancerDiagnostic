import argparse

import numpy as np
import pandas as pd
from PIL import Image

from melanoma_eval import external, isic


def test_ham10000_manifest_separates_melanoma_benign_and_other(tmp_path):
    columns = ["image", "MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
    rows = [("A", 1, 0, 0, 0, 0, 0, 0), ("B", 0, 1, 0, 0, 0, 0, 0), ("C", 0, 0, 1, 0, 0, 0, 0), ("D", 0, 0, 0, 0, 0, 0, 1)]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "labels.csv", index=False)
    pd.DataFrame({"image": list("ABCD"), "lesion_id": ["L1", "L1", "L2", "L3"]}).to_csv(tmp_path / "groups.csv", index=False)

    df = external.ham10000_manifest(tmp_path / "labels.csv", tmp_path / "groups.csv")

    assert df["label"].tolist() == [1, 0, external.OTHER, 0]
    assert df["diagnosis"].tolist() == ["MEL", "NV", "BCC", "VASC"]
    assert df["group"].tolist() == ["L1", "L1", "L2", "L3"]
    assert df["path"][0] == "images/A.jpg" and set(df["split"]) == {"test"}


def test_isic_manifest_labels_and_groups(tmp_path):
    record = {
        "isic_id": "ISIC_1",
        "copyright_license": "CC-BY",
        "files": {"full": {"url": "https://example.org/1.jpg", "size": 10}, "thumbnail_256": {"url": "t"}},
        "metadata": {
            "acquisition": {"image_type": "dermoscopic"},
            "clinical": {"diagnosis_1": "Malignant", "diagnosis_3": "Melanoma Invasive", "patient_id": "P1"},
        },
    }
    row = isic.flatten(record)
    assert row["url_full"].endswith("1.jpg") and row["image_type"] == "dermoscopic" and row["patient_id"] == "P1"

    rows = [
        row,
        {"isic_id": "ISIC_2", "diagnosis_1": "Benign", "diagnosis_3": "Nevus", "lesion_id": "L2"},
        {"isic_id": "ISIC_3", "diagnosis_1": "Malignant", "diagnosis_3": "Basal cell carcinoma"},
        {"isic_id": "ISIC_4", "diagnosis_1": "Benign", "diagnosis_2": "Benign soft tissue proliferations - Vascular"},
    ]
    (tmp_path / "hospital").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "hospital" / "metadata.csv", index=False)

    df = external.isic_manifest(tmp_path / "hospital" / "metadata.csv")

    assert df["label"].tolist() == [1, 0, external.OTHER, 0]
    assert df["diagnosis"].tolist()[:3] == ["Melanoma", "Nevus", "Basal cell carcinoma"]
    assert df["group"].tolist() == ["P1", "L2", "ISIC_3", "ISIC_4"]  # patient, then lesion, then the image itself
    assert set(df["source"]) == {"hospital"}


def test_overlap_audit_finds_a_training_image_inside_the_external_set(image_root, external_set):
    root, manifest = external_set
    df = pd.read_csv(manifest)
    train_paths = sorted((image_root / "train").rglob("*.jpg"))
    with Image.open(train_paths[5]) as im:  # a training image, re-saved smaller into the external set
        im.resize((70, 70)).save(root / "images" / "EXT_000.jpg", quality=75)

    distance, index = external.nearest_training_image([root / p for p in df["path"]], train_paths)

    assert distance[0] <= 10 and index[0] == 5
    assert (distance[1:] > 10).all()
    train = pd.DataFrame({"split": "train", "label": 1}, index=range(len(train_paths)))
    report = external.overlap_report(df, train, distance, index, max_distance=10)
    assert report["n_also_in_training_dataset"] == report["n_left_out_as_trained_on"] == 1
    assert report["by_diagnosis_split_label"] == [
        {"diagnosis": "Melanoma", "training_split": "train", "training_label": 1, "n": 1}
    ]
    assert report["melanoma_never_seen"] == int((df["label"] == 1).sum()) - 1
    assert external.copies(df, train, distance, index, 10)[0].sum() == 1

    # The same copy sitting in the validation split is kept, and counted as not external.
    report = external.overlap_report(df, train.assign(split="val"), distance, index, max_distance=10)
    assert report["n_left_out_as_trained_on"] == 0 and report["melanoma_from_validation_split"] == 1


def _synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    label = np.r_[np.ones(n // 4, int), np.zeros(n // 2, int), np.full(n // 4, external.OTHER)]
    diagnosis = np.where(label == 1, "Melanoma", np.where(label == 0, "Nevus", "Carcinoma"))
    df = pd.DataFrame({"label": label, "group": [f"g{i // 2}" for i in range(n)], "diagnosis": diagnosis})
    logits = rng.normal(0, 1, n) + 3.0 * (label == 1)
    dark = np.arange(n) % 5 == 0
    logits = logits + 4.0 * (dark & (label == 0))  # a model that reads a ring as malignant
    y_val = np.r_[np.ones(200, int), np.zeros(200, int)]
    val_logits = rng.normal(0, 1, 400) + 3.0 * y_val
    return df, logits, y_val, val_logits, dark


def test_report_run_measures_shift_rings_and_other_diagnoses():
    df, logits, y_val, val_logits, dark = _synthetic()
    report = external.report_run(df, logits, y_val, val_logits, dark, n_boot=200)

    assert (report["n_melanoma"], report["n_benign"], report["n_other"]) == (100, 200, 100)
    assert 0.75 < report["headline"]["auroc"]["value"] < 0.95  # held down by the ringed benign images
    rings = report["rings"]
    assert rings["benign_ringed_called_malignant"]["value"] > 0.9 > 0.5 > rings["benign_plain_called_malignant"]["value"]
    assert report["by_diagnosis"]["Carcinoma"]["label"] == external.OTHER
    assert report["by_diagnosis"]["Nevus"]["n"] == 200
    # Melanoma is a third of the images here and half of validation: the correction must help.
    cal = report["headline"]["calibration"]
    assert abs(cal["external_prevalence"] - 1 / 3) < 1e-9 and cal["validation_prevalence"] == 0.5
    assert cal["brier_prior_corrected"] <= cal["brier_calibrated"] + 1e-9
    assert "| Model | AUROC |" in external.markdown("demo", {"overlap": _overlap(), "models": {"m": report}})


def test_report_run_without_melanoma_reports_only_false_positives():
    df, logits, y_val, val_logits, dark = _synthetic()
    benign_only = (df["label"] != 1).to_numpy()
    report = external.report_run(df[benign_only], logits[benign_only], y_val, val_logits, dark[benign_only], n_boot=100)

    assert "headline" not in report and report["n_melanoma"] == 0
    assert 0 < report["benign_called_malignant"]["value"] < 1
    assert report["rings"]["melanoma_ringed_called_malignant"] == {"n": 0}
    text = external.markdown("demo", {"overlap": _overlap(), "models": {"m": report}})
    assert "AUROC" not in text and "Nevus (n=200)" in text


def _overlap():
    return {"n_images": 400, "n_also_in_training_dataset": 0, "n_left_out_as_trained_on": 0,
            "max_hash_distance": 10, "melanoma_never_seen": 100, "melanoma_from_validation_split": 0}


def test_rate_interval_resamples_groups_together():
    flags = np.r_[np.ones(50), np.zeros(50)]
    alone = external.rate_interval(flags, n_boot=500)
    grouped = external.rate_interval(flags, groups=np.repeat(np.arange(10), 10), n_boot=500)

    assert alone["value"] == grouped["value"] == 0.5 and alone["n"] == 100
    assert grouped["high"] - grouped["low"] > alone["high"] - alone["low"]  # ten groups carry less evidence
    assert external.rate_interval([]) == {"n": 0}
