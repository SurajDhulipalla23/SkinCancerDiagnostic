"""External validation: models trained on the Kaggle set, scored on images from other sources.

Nothing is refitted. The operating threshold and the Platt scaling come from the
training dataset's validation split and are applied unchanged, so the numbers
are what a user of the trained model would get.

Before scoring, every external image is compared with every image of the
training dataset by perceptual hash, because a public dataset assembled from
other public datasets can contain the "external" set. Copies of images the
weights were trained on are left out. Copies of validation-split images are
kept and counted separately: the weights never saw them, but early stopping and
the threshold did, so they are not external evidence.

Labels. Melanoma is positive and lesions the source calls benign are negative.
Other diagnoses (basal and squamous cell carcinoma, actinic keratosis) are
neither. They stay out of the headline metrics and are reported per diagnosis.

Usage:
    python -m melanoma_eval.external manifest-isic --metadata data/hiba/metadata.csv \
        --out data/hiba/manifest.csv
    python -m melanoma_eval.external evaluate --name hiba --manifest data/hiba/manifest.csv \
        --root data/hiba --train-manifest manifest.csv --train-root melanoma_cancer_dataset \
        --runs runs/linear_probe runs/simple_cnn runs/resnet18 runs/resnet18_ring --out results/external
    python -m melanoma_eval.external provenance --train-manifest manifest.csv \
        --train-root melanoma_cancer_dataset --sets ham10000=data/ham10000 hiba=data/hiba \
        --runs runs/resnet18 runs/resnet18_ring --out results/external
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from . import baselines, seeds
from .artifacts import DARK_CORNER, corner_brightness_all
from .data import perceptual_hash
from .metrics import (
    Interval,
    brier_score,
    expected_calibration_error,
    resample,
    resampling_units,
    summarize,
    threshold_for_sensitivity,
)
from .vignette import load_run, score

COLUMNS = ["path", "label", "split", "group", "source", "diagnosis"]
HAM_BENIGN = {"NV", "BKL", "DF", "VASC"}
OTHER = -1  # neither melanoma nor benign


def ham10000_manifest(labels_csv, groupings_csv, image_dir: str = "images") -> pd.DataFrame:
    """HAM10000 as distributed for ISIC 2018 Task 3: one-hot diagnoses plus lesion ids."""
    labels = pd.read_csv(labels_csv)
    table = labels.merge(pd.read_csv(groupings_csv), on="image", validate="one_to_one")
    diagnosis = table[["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]].idxmax(axis=1)
    label = np.where(diagnosis == "MEL", 1, np.where(diagnosis.isin(HAM_BENIGN), 0, OTHER))
    return pd.DataFrame(
        {
            "path": [f"{image_dir}/{name}.jpg" for name in table["image"]],
            "label": label,
            "split": "test",
            "group": table["lesion_id"].astype(str),
            "source": "ham10000",
            "diagnosis": diagnosis,
        }
    )[COLUMNS]


def isic_manifest(metadata_csv, image_dir: str = "images", source: str | None = None) -> pd.DataFrame:
    """Any ISIC Archive collection, from the table `melanoma_eval.isic` writes.

    Images are grouped by patient where the archive has one, else by lesion,
    else each image stands alone.
    """
    meta = pd.read_csv(metadata_csv)
    for column in ("diagnosis_1", "diagnosis_2", "diagnosis_3", "patient_id", "lesion_id"):
        if column not in meta:
            meta[column] = np.nan
    melanoma = meta["diagnosis_2"].fillna("").str.contains("Melanoma") | meta["diagnosis_3"].fillna("").str.startswith(
        "Melanoma"
    )
    label = np.where(melanoma, 1, np.where(meta["diagnosis_1"] == "Benign", 0, OTHER))
    diagnosis = np.where(melanoma, "Melanoma", meta["diagnosis_3"].fillna(meta["diagnosis_2"]).fillna("Unknown"))
    group = meta["patient_id"].fillna(meta["lesion_id"]).fillna(meta["isic_id"])
    return pd.DataFrame(
        {
            "path": [f"{image_dir}/{name}.jpg" for name in meta["isic_id"]],
            "label": label,
            "split": "test",
            "group": group.astype(str),
            "source": source or Path(metadata_csv).resolve().parent.name,
            "diagnosis": diagnosis,
        }
    )[COLUMNS]


def nearest_training_image(paths, train_paths, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Hamming distance from each image to its closest training-dataset image, and that image's index."""
    with ThreadPoolExecutor() as pool:
        ours = np.array(list(pool.map(perceptual_hash, paths)), dtype=np.float32)
        theirs = np.array(list(pool.map(perceptual_hash, train_paths)), dtype=np.float32)
    distance = np.empty(len(ours))
    index = np.empty(len(ours), dtype=int)
    for start in range(0, len(ours), chunk):
        a = ours[start : start + chunk]
        d = a @ (1.0 - theirs).T + (1.0 - a) @ theirs.T
        distance[start : start + chunk], index[start : start + chunk] = d.min(axis=1), d.argmin(axis=1)
    return distance, index


def copies(df: pd.DataFrame, train: pd.DataFrame, distance, index, max_distance: int) -> tuple[np.ndarray, np.ndarray]:
    """Two masks over the external images: copies of training-split images, and copies of other splits."""
    leaked = np.asarray(distance) <= max_distance
    in_training_split = leaked & (train["split"].to_numpy()[index] == "train")
    return in_training_split, leaked & ~in_training_split


def overlap_report(df: pd.DataFrame, train: pd.DataFrame, distance, index, max_distance: int) -> dict:
    """Which external images are also in the training dataset, by diagnosis and by the split they sit in."""
    trained_on, held_out = copies(df, train, distance, index, max_distance)
    leaked = trained_on | held_out
    matched = train.iloc[index[leaked]]
    pairs = pd.DataFrame(
        {
            "diagnosis": df["diagnosis"].to_numpy()[leaked],
            "training_split": matched["split"].to_numpy(),
            "training_label": matched["label"].to_numpy(),
        }
    )
    counts = pairs.groupby(["diagnosis", "training_split", "training_label"]).size()
    label = df["label"].to_numpy()
    return {
        "max_hash_distance": max_distance,
        "n_images": int(len(df)),
        "n_also_in_training_dataset": int(leaked.sum()),
        "n_left_out_as_trained_on": int(trained_on.sum()),
        "by_diagnosis_split_label": [
            {"diagnosis": d, "training_split": s, "training_label": int(k), "n": int(n)}
            for (d, s, k), n in counts.items()
        ],
        "melanoma_never_seen": int(((label == 1) & ~leaked).sum()),
        "melanoma_from_validation_split": int(((label == 1) & held_out).sum()),
        "benign_never_seen": int(((label == 0) & ~leaked).sum()),
    }


def external_logits(run_dir, name: str, df: pd.DataFrame, root, workers: int = 4) -> np.ndarray:
    """Logits of a saved run on an external manifest, cached beside the run."""
    run_dir = Path(run_dir)
    cache = run_dir / f"external_{name}.npz"
    paths = df["path"].to_numpy(dtype=str)
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        if np.array_equal(saved["paths"], paths):
            return saved["logits"]
    if (run_dir / "model.pt").exists():
        model, size = load_run(run_dir)
        logits = score(model, df, root, size, workers=workers)
    else:
        logits = baselines.score(run_dir, df, root, workers)
    np.savez(cache, logits=logits, paths=paths)
    return logits


def rate_interval(flags, groups=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """A proportion with a cluster-bootstrap 95% interval."""
    flags = np.asarray(flags, dtype=float)
    if len(flags) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    units = resampling_units(len(flags), groups)
    draws = [flags[resample(units, rng)].mean() for _ in range(n_boot)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"n": int(len(flags)), **Interval(float(flags.mean()), float(low), float(high)).as_dict()}


def report_run(
    df: pd.DataFrame,
    logits,
    val_labels,
    val_logits,
    dark,
    target_sensitivity: float = 0.95,
    target_specificity: float = 0.90,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """One model on one external set. `df` must already exclude copies of images the model trained on."""
    logits, dark = np.asarray(logits, dtype=float), np.asarray(dark, dtype=bool)
    label, groups = df["label"].to_numpy(), df["group"].to_numpy(dtype=str)
    threshold = threshold_for_sensitivity(val_labels, val_logits, target_sensitivity)
    called = logits >= threshold
    melanoma, benign = label == 1, label == 0

    def rate(mask) -> dict:
        return rate_interval(called[mask], groups[mask], n_boot, seed)

    report: dict = {
        "n_melanoma": int(melanoma.sum()),
        "n_benign": int(benign.sum()),
        "n_other": int((label == OTHER).sum()),
        "logit_threshold": float(threshold),
        "benign_called_malignant": rate(benign),
        "by_diagnosis": {
            str(d): {"label": int(label[df["diagnosis"].to_numpy() == d][0]), **rate(df["diagnosis"].to_numpy() == d)}
            for d in sorted(df["diagnosis"].unique())
        },
        "rings": {
            "ringed_rate_melanoma": float(dark[melanoma].mean()) if melanoma.any() else None,
            "ringed_rate_benign": float(dark[benign].mean()) if benign.any() else None,
            "benign_ringed_called_malignant": rate(benign & dark),
            "benign_plain_called_malignant": rate(benign & ~dark),
            "melanoma_ringed_called_malignant": rate(melanoma & dark),
            "melanoma_plain_called_malignant": rate(melanoma & ~dark),
        },
    }
    if melanoma.any() and benign.any():
        primary = melanoma | benign
        y, s = label[primary], logits[primary]
        headline = summarize(
            y, s, val_labels, val_logits, groups[primary], target_sensitivity, target_specificity, n_boot, seed
        )
        # Platt scaling was fitted where melanoma was about half the images. Moving the
        # intercept by the change in log-odds corrects for a different prevalence. It uses
        # the external prevalence, which a deployment would have to estimate.
        cal = headline["calibration"]
        shift = logit(y.mean()) - logit(np.mean(val_labels))
        p = expit(cal["scale"] * s + cal["bias"] + shift)
        headline["calibration"].update(
            validation_prevalence=float(np.mean(val_labels)),
            external_prevalence=float(y.mean()),
            ece_prior_corrected=expected_calibration_error(y, p),
            brier_prior_corrected=brier_score(y, p),
        )
        report["headline"] = headline
    return report


# label -> path into one model's report, for the across-seed summary
ARM_METRICS = {
    "AUROC, melanoma against benign": ("headline", "auroc", "value"),
    "Sensitivity at the validation threshold": ("headline", "operating_point", "sensitivity"),
    "Specificity at the validation threshold": ("headline", "operating_point", "specificity"),
    "Benign called malignant, no ring": ("rings", "benign_plain_called_malignant", "value"),
    "Benign called malignant, ringed": ("rings", "benign_ringed_called_malignant", "value"),
}


def _ci(d: dict, percent: bool = False) -> str:
    if d.get("n") == 0 or "value" not in d:
        return "n/a"
    if percent:
        return f"{100 * d['value']:.1f}% ({100 * d['low']:.1f}-{100 * d['high']:.1f}%)"
    return f"{d['value']:.3f} ({d['low']:.3f}-{d['high']:.3f})"


def markdown(name: str, report: dict) -> str:
    overlap, models = report["overlap"], report["models"]
    first = next(iter(models.values()))
    lines = [
        f"# External validation: {name}",
        "",
        f"{overlap['n_images']} images. "
        + (
            f"{overlap['n_also_in_training_dataset']} are also in the training dataset (perceptual hash within "
            f"{overlap['max_hash_distance']} of 143 bits); the {overlap['n_left_out_as_trained_on']} in its "
            "training split are left out. That leaves "
            if overlap["n_also_in_training_dataset"]
            else f"None is also in the training dataset (perceptual hash within {overlap['max_hash_distance']} "
            "of 143 bits). The set holds "
        )
        + f"{first['n_melanoma']} melanoma, {first['n_benign']} benign and {first['n_other']} other images. "
        "Brackets are 95% bootstrap intervals, resampling patients or lesions together.",
        "",
    ]
    if overlap["melanoma_from_validation_split"]:
        new = overlap["melanoma_never_seen"]
        lines += [
            "**Not external for melanoma.** "
            + (f"{new} of the melanoma images are new to the models. The other " if new else "None of the melanoma images is new to the models. All ")
            + f"{overlap['melanoma_from_validation_split']} are copies of images in the training dataset's "
            "validation split: the weights never saw them, but early stopping and the threshold did. "
            "The benign images are new. Read the AUROC as discrimination within one image source, not as "
            "external performance.",
            "",
        ]
    if any("headline" in m for m in models.values()):
        lines += [
            "| Model | AUROC | AUPRC | Sens. / spec. at validation threshold | ECE after Platt | ECE, prevalence corrected |",
            "|---|---|---|---|---|---|",
        ]
        for run, m in models.items():
            h = m["headline"]
            op, cal = h["operating_point"], h["calibration"]
            lines.append(
                f"| {run} | {_ci(h['auroc'])} | {_ci(h['auprc'])} | {op['sensitivity']:.3f} / {op['specificity']:.3f} | "
                f"{cal['ece_calibrated']:.3f} | {cal['ece_prior_corrected']:.3f} |"
            )
        lines.append("")
    diagnoses = list(first["by_diagnosis"])
    lines += [
        "Share of each diagnosis called malignant at the validation threshold:",
        "",
        "| Model | " + " | ".join(f"{d} (n={first['by_diagnosis'][d]['n']})" for d in diagnoses) + " |",
        "|---|" + "---|" * len(diagnoses),
    ]
    for run, m in models.items():
        lines.append(f"| {run} | " + " | ".join(f"{100 * m['by_diagnosis'][d]['value']:.1f}%" for d in diagnoses) + " |")
    lines += [
        "",
        "Benign images called malignant, with and without a dark ring "
        f"({100 * (first['rings']['ringed_rate_benign'] or 0):.1f}% of benign images are ringed):",
        "",
        "| Model | No ring | Ringed |",
        "|---|---|---|",
    ]
    for run, m in models.items():
        r = m["rings"]
        lines.append(
            f"| {run} | {_ci(r['benign_plain_called_malignant'], True)} | {_ci(r['benign_ringed_called_malignant'], True)} |"
        )
    if report.get("seeds", {}).get("metrics"):
        lines += ["", "Across training seeds:", "", seeds.markdown(report["seeds"]).split("\n\n", 1)[1].rstrip()]
    return "\n".join(lines) + "\n"


def comparison_figure(internal: dict, external_report: dict, runs: list[str], path, external_name: str) -> None:
    """AUROC of each model on the training dataset's own test split and on the external set."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, secondary, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    series = [
        ("Test split of the training dataset", "#257de0", [internal[r]["auroc"] for r in runs]),
        (external_name, "#f47230", [external_report["models"][r]["headline"]["auroc"] for r in runs]),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 0.62 * len(runs) + 1.5), facecolor="white")
    rows = np.arange(len(runs))[::-1]
    ax.axvline(0.5, color=axis, linewidth=1, linestyle="--")
    for offset, (label, colour, values) in zip((0.13, -0.13), series):
        for y, v in zip(rows, values):
            ax.plot([v["low"], v["high"]], [y + offset] * 2, color=colour, linewidth=2, solid_capstyle="round")
            ax.text(v["high"] + 0.008, y + offset, f"{v['value']:.2f}", va="center", fontsize=9, color=ink)
        ax.plot([v["value"] for v in values], rows + offset, "o", color=colour, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.set_yticks(rows, runs)
    ax.set_xlim(0.45, 1.04)
    ax.set_ylim(-0.6, len(runs) - 0.4)
    ax.set_xlabel("AUROC, with 95% bootstrap interval (dashed line: chance)", color=secondary)
    ax.set_title("Melanoma against benign lesions: same models, two test sets", loc="left", color=ink, fontsize=11)
    ax.grid(axis="x", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=secondary, length=0)
    for label in ax.get_yticklabels():
        label.set_color(ink)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(axis)
    ax.legend(loc="lower left", frameon=False, labelcolor=ink, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate(args: argparse.Namespace) -> dict:
    df = pd.read_csv(args.manifest, dtype={"group": str})
    train = pd.read_csv(args.train_manifest, dtype={"group": str})
    paths = [Path(args.root) / p for p in df["path"]]
    distance, index = nearest_training_image(paths, [Path(args.train_root) / p for p in train["path"]])
    trained_on, _ = copies(df, train, distance, index, args.max_hash_distance)
    keep = ~trained_on
    dark = corner_brightness_all(paths) < args.dark_corner

    report: dict = {
        "name": args.name,
        "overlap": overlap_report(df, train, distance, index, args.max_hash_distance),
        "models": {},
    }
    kept = df[keep].reset_index(drop=True)
    for run_dir in args.runs:
        preds = np.load(Path(run_dir) / "predictions.npz", allow_pickle=False)
        logits = external_logits(run_dir, args.name, df, args.root, args.workers)
        report["models"][Path(run_dir).name] = report_run(
            kept, logits[keep], preds["val_labels"], preds["val_logits"], dark[keep],
            args.target_sensitivity, args.target_specificity, args.n_boot, args.seed,
        )
    if args.arm:
        report["seeds"] = seeds.build(report["models"], seeds.parse_arms(args.arm), ARM_METRICS)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(report, indent=2))
    (out / f"{args.name}.md").write_text(markdown(args.name, report))
    if args.internal_results:
        internal = json.loads(Path(args.internal_results).read_text())
        shown = [Path(r).name for r in args.runs if Path(r).name in internal and "headline" in report["models"][Path(r).name]]
        comparison_figure(internal, report, shown, out / f"{args.name}_auroc.png", args.label or args.name)
    print(markdown(args.name, report))
    return report


def provenance(args: argparse.Namespace) -> dict:
    """Where the training dataset's images come from, and what that does to its own validation numbers.

    Each `name=folder` in `--sets` is a public collection with a manifest.csv. A training-dataset
    image counts as coming from a collection when the collection holds a near-identical image.
    """
    from sklearn.metrics import roc_auc_score

    train = pd.read_csv(args.train_manifest, dtype={"group": str})
    train_paths = [Path(args.train_root) / p for p in train["path"]]
    origin = np.full(len(train), "unknown", dtype=object)
    collections = {}
    for spec in args.sets:
        name, folder = spec.split("=", 1)
        df = pd.read_csv(Path(folder) / "manifest.csv", dtype={"group": str})
        distance, index = nearest_training_image([Path(folder) / p for p in df["path"]], train_paths)
        leaked = distance <= args.max_hash_distance
        origin[index[leaked]] = name
        collections[name] = {
            "n_images": int(len(df)),
            "melanoma": int((df["label"] == 1).sum()),
            "melanoma_in_training_dataset": int(((df["label"] == 1) & leaked).sum()),
            "benign": int((df["label"] == 0).sum()),
            "benign_in_training_dataset": int(((df["label"] == 0) & leaked).sum()),
        }

    known = origin != "unknown"
    report: dict = {
        "max_hash_distance": args.max_hash_distance,
        "collections": collections,
        "training_dataset": {
            f"{split}_{'malignant' if k else 'benign'}": {
                "n": int(((train["split"] == split) & (train["label"] == k)).sum()),
                **{
                    name: int(((train["split"] == split) & (train["label"] == k) & (origin == name)).sum())
                    for name in collections
                },
            }
            for split in ("train", "val", "test")
            for k in (1, 0)
        },
        "models": {},
    }
    val = (train["split"] == "val").to_numpy()
    y_val, traced = train["label"].to_numpy()[val], known[val]
    for run_dir in args.runs:
        preds = np.load(Path(run_dir) / "predictions.npz", allow_pickle=False)
        threshold = threshold_for_sensitivity(preds["val_labels"], preds["val_logits"], args.target_sensitivity)
        called = preds["val_logits"] >= threshold
        called_test = preds["test_logits"] >= threshold
        report["models"][Path(run_dir).name] = {
            "validation_auroc": float(roc_auc_score(y_val, preds["val_logits"])),
            "validation_auroc_without_traced_images": float(roc_auc_score(y_val[~traced], preds["val_logits"][~traced])),
            "test_auroc": float(roc_auc_score(preds["test_labels"], preds["test_logits"])),
            "validation_sensitivity_traced_melanoma": _share(called[traced & (y_val == 1)]),
            "validation_sensitivity_other_melanoma": _share(called[~traced & (y_val == 1)]),
            "test_sensitivity": float(called_test[preds["test_labels"] == 1].mean()),
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(json.dumps(report, indent=2))
    (out / "provenance.md").write_text(provenance_markdown(report))
    print(provenance_markdown(report))
    return report


def _share(flags) -> float | None:
    return float(np.mean(flags)) if len(flags) else None


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def provenance_markdown(report: dict) -> str:
    names = list(report["collections"])
    lines = [
        "# Where the training dataset's images come from",
        "",
        "Images of the training dataset that are near-identical to an image in a public collection "
        f"(perceptual hash within {report['max_hash_distance']} of 143 bits).",
        "",
        "| Split and class | Images | " + " | ".join(f"From {n}" for n in names) + " | Traced |",
        "|---|---|" + "---|" * (len(names) + 1),
    ]
    for key, row in report["training_dataset"].items():
        total = sum(row[n] for n in names)
        share = f"{100 * total / row['n']:.0f}%" if row["n"] else "n/a"
        lines.append(f"| {key.replace('_', ' ')} | {row['n']} | " + " | ".join(str(row[n]) for n in names) + f" | {share} |")
    lines += ["", "| Collection | Melanoma images | In the training dataset | Benign images | In the training dataset |", "|---|---|---|---|---|"]
    for name, c in report["collections"].items():
        lines.append(
            f"| {name} | {c['melanoma']} | {c['melanoma_in_training_dataset']} | {c['benign']} | "
            f"{c['benign_in_training_dataset']} |"
        )
    lines += [
        "",
        "Validation was carved from the training folder, so it holds traced melanomas; the test folder holds none.",
        "",
        "| Model | Validation AUROC | Validation AUROC without traced images | Test AUROC | "
        "Validation sensitivity, traced melanoma | Validation sensitivity, other melanoma | Test sensitivity |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in report["models"].items():
        lines.append(
            f"| {name} | {m['validation_auroc']:.3f} | {m['validation_auroc_without_traced_images']:.3f} | "
            f"{m['test_auroc']:.3f} | {_percent(m['validation_sensitivity_traced_melanoma'])} | "
            f"{_percent(m['validation_sensitivity_other_melanoma'])} | {_percent(m['test_sensitivity'])} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    ham = sub.add_parser("manifest-ham10000", help="manifest from the ISIC 2018 Task 3 files")
    ham.add_argument("--labels", required=True, help="ISIC2018_Task3_Training_GroundTruth.csv")
    ham.add_argument("--groupings", required=True, help="ISIC2018_Task3_Training_LesionGroupings.csv")
    ham.add_argument("--image-dir", default="images")
    ham.add_argument("--out", required=True)

    isic = sub.add_parser("manifest-isic", help="manifest from a metadata.csv written by melanoma_eval.isic")
    isic.add_argument("--metadata", required=True)
    isic.add_argument("--image-dir", default="images")
    isic.add_argument("--out", required=True)

    ev = sub.add_parser("evaluate", help="audit overlap, score saved runs, write the report")
    ev.add_argument("--name", required=True)
    ev.add_argument("--manifest", required=True)
    ev.add_argument("--root", required=True)
    ev.add_argument("--train-manifest", required=True)
    ev.add_argument("--train-root", required=True)
    ev.add_argument("--runs", nargs="+", required=True)
    ev.add_argument("--arm", action="append", help="name=run,run,... for an across-seed summary")
    ev.add_argument("--out", default="results/external")
    ev.add_argument("--internal-results", help="results.json from melanoma_eval.evaluate, to draw <name>_auroc.png")
    ev.add_argument("--label", help="name of the external set in the figure")
    ev.add_argument("--max-hash-distance", type=int, default=10)
    ev.add_argument("--dark-corner", type=float, default=DARK_CORNER)
    ev.add_argument("--target-sensitivity", type=float, default=0.95)
    ev.add_argument("--target-specificity", type=float, default=0.90)
    ev.add_argument("--n-boot", type=int, default=2000)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--workers", type=int, default=4)

    prov = sub.add_parser("provenance", help="trace training-dataset images to public collections")
    prov.add_argument("--train-manifest", required=True)
    prov.add_argument("--train-root", required=True)
    prov.add_argument("--sets", nargs="+", required=True, help="name=folder, each folder holding manifest.csv")
    prov.add_argument("--runs", nargs="+", required=True)
    prov.add_argument("--out", default="results/external")
    prov.add_argument("--max-hash-distance", type=int, default=10)
    prov.add_argument("--target-sensitivity", type=float, default=0.95)

    args = parser.parse_args()
    if args.command == "provenance":
        provenance(args)
        return
    if args.command == "manifest-ham10000":
        table = ham10000_manifest(args.labels, args.groupings, args.image_dir)
    elif args.command == "manifest-isic":
        table = isic_manifest(args.metadata, args.image_dir)
    else:
        evaluate(args)
        return
    table.to_csv(args.out, index=False)
    print(table.groupby(["diagnosis", "label"]).size().to_string())


if __name__ == "__main__":
    main()
