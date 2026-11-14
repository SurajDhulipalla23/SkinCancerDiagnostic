"""Score one or more runs on the test set and write a comparison report.

Reads `<run>/predictions.npz` from each run directory. Validation predictions
fix the calibration and the operating threshold; the test set is only measured.

Usage:
    python -m melanoma_eval.evaluate runs/circularity runs/linear_probe runs/simple_cnn runs/resnet18 \
        --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.metrics import precision_recall_curve, roc_curve

from .metrics import reliability_curve, summarize

# Categorical slots in fixed order: a model keeps its colour across every panel.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load_run(run_dir: str | Path) -> dict:
    data = np.load(Path(run_dir) / "predictions.npz", allow_pickle=False)
    return {key: data[key] for key in data.files}


def evaluate_runs(run_dirs, n_boot: int, target_sensitivity: float, target_specificity: float, seed: int):
    reports, raw = {}, {}
    for run_dir in run_dirs:
        name = Path(run_dir).name
        if name in reports:
            raise ValueError(f"two runs are both named {name!r}")
        run = load_run(run_dir)
        raw[name] = run
        reports[name] = summarize(
            run["test_labels"],
            run["test_logits"],
            run["val_labels"],
            run["val_logits"],
            groups_test=run["test_groups"],
            target_sensitivity=target_sensitivity,
            target_specificity=target_specificity,
            n_boot=n_boot,
            seed=seed,
        )
    return reports, raw


def _ci(d: dict) -> str:
    return f"{d['value']:.3f} ({d['low']:.3f}-{d['high']:.3f})"


def markdown_table(reports: dict, target_sensitivity: float, target_specificity: float) -> str:
    sens_key = f"sensitivity_at_{target_specificity:.2f}_specificity"
    spec_key = f"specificity_at_{target_sensitivity:.2f}_sensitivity"
    first = next(iter(reports.values()))
    lines = [
        f"Test set: {first['n_test']} images, {first['n_positive']} malignant. "
        "Brackets are 95% bootstrap intervals, resampling duplicate clusters together.",
        "",
        f"| Model | AUROC | AUPRC | Sens. at {target_specificity:.0%} spec. | "
        f"Spec. at {target_sensitivity:.0%} sens. | Sens. / spec. at validation threshold | ECE raw | ECE calibrated |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in reports.items():
        op, cal = r["operating_point"], r["calibration"]
        lines.append(
            f"| {name} | {_ci(r['auroc'])} | {_ci(r['auprc'])} | {_ci(r[sens_key])} | {_ci(r[spec_key])} | "
            f"{op['sensitivity']:.3f} / {op['specificity']:.3f} | {cal['ece_raw']:.3f} | {cal['ece_calibrated']:.3f} |"
        )
    lines += [
        "",
        f"The validation threshold targets {target_sensitivity:.0%} sensitivity on the validation split "
        "and is applied unchanged to the test set. ECE calibrated is after Platt scaling fitted on validation.",
    ]
    return "\n".join(lines) + "\n"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK_SECONDARY)
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def plot_curves(reports: dict, raw: dict, path: Path) -> None:
    if len(reports) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} runs fit in one figure")
    fig, (ax_roc, ax_pr, ax_cal) = plt.subplots(1, 3, figsize=(15, 5.2), facecolor="white")
    ax_roc.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--")
    ax_cal.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--")

    for color, (name, report) in zip(SERIES, reports.items()):
        y, logits = raw[name]["test_labels"], raw[name]["test_logits"]
        fpr, tpr, _ = roc_curve(y, logits)
        precision, recall, _ = precision_recall_curve(y, logits)
        cal = report["calibration"]
        probs = expit(cal["scale"] * logits + cal["bias"])
        bins = reliability_curve(y, probs, n_bins=10)

        ax_roc.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUROC {report['auroc']['value']:.3f})")
        ax_pr.plot(recall, precision, color=color, linewidth=2, label=name)
        ax_cal.plot(bins[:, 0], bins[:, 1], color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=name)

    _style(ax_roc, "ROC, test set", "False positive rate", "Sensitivity")
    _style(ax_pr, "Precision-recall, test set", "Sensitivity (recall)", "Precision")
    _style(ax_cal, "Reliability after Platt scaling", "Predicted probability of malignancy", "Observed malignant rate")
    ax_roc.legend(loc="lower right", frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="run directories containing predictions.npz")
    parser.add_argument("--out", default="results")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--target-sensitivity", type=float, default=0.95)
    parser.add_argument("--target-specificity", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reports, raw = evaluate_runs(args.runs, args.n_boot, args.target_sensitivity, args.target_specificity, args.seed)
    table = markdown_table(reports, args.target_sensitivity, args.target_specificity)

    (out / "results.json").write_text(json.dumps(reports, indent=2))
    (out / "results.md").write_text(table)
    plot_curves(reports, raw, out / "curves.png")
    print(table)
    print(f"wrote {out}/results.json, results.md, curves.png")


if __name__ == "__main__":
    main()
