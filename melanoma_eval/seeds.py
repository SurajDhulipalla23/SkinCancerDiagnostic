"""Summarise ring-test results across training seeds for two or more arms.

Reads the `vignette.json` written by `melanoma_eval.vignette` over every run,
groups runs into arms, and reports each metric's mean, spread and range across
seeds, plus the difference between the first arm and each other arm.

The seeds vary training only (initialisation, batch order, augmentation). The
train, validation and test splits are the same for every run.

Usage:
    python -m melanoma_eval.seeds --vignette results/seeds/vignette.json \
        --arm resnet18=resnet18,resnet18_s1,resnet18_s2,resnet18_s3 \
        --arm resnet18_ring=resnet18_ring,resnet18_ring_s1,resnet18_ring_s2,resnet18_ring_s3 \
        --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

# label -> path into one model's entry in vignette.json. Labels containing
# "AUROC" are printed as AUROC, the rest as percentages.
METRICS = {
    "Test AUROC, all images": ("test", "auroc_all"),
    "Test AUROC, ring-free images": ("test", "auroc_without_vignetted", "value"),
    "Benign called malignant, no ring": ("add_vignette_to_benign", "flagged_malignant_original"),
    "Benign called malignant, synthetic ring": ("add_vignette_to_benign", "flagged_malignant_radius_0.46"),
    "Benign called malignant, real ring transplanted": ("transplant_real_ring_to_benign", "flagged_malignant_mean"),
    "Benign called malignant, hard-edged off-centre ring": ("add_vignette_to_benign", "flagged_malignant_unseen_style"),
    "Benign called malignant, centre crop": ("crop_centre", "benign_plain", "flagged_malignant_cropped"),
    "Sensitivity, ring-free melanomas": ("test", "malignant_plain", "sensitivity"),
    "Sensitivity, ringed melanomas": ("test", "malignant_vignetted", "sensitivity"),
}


def lookup(entry: dict, path: tuple) -> float:
    for key in path:
        entry = entry[key]
    return float(entry)


def summarise(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "min": float(v.min()),
        "max": float(v.max()),
        "values": [float(x) for x in v],
    }


def difference(a, b) -> dict:
    """Mean of b minus mean of a, with a Welch 95% interval. Needs at least two seeds per arm."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    out = {"value": float(b.mean() - a.mean())}
    if len(a) < 2 or len(b) < 2:
        return out
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if va + vb < 1e-18:
        return out
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    half = float(stats.t.ppf(0.975, dof) * np.sqrt(va + vb))
    out.update(low=out["value"] - half, high=out["value"] + half)
    return out


def build(models: dict, arms: dict[str, list[str]], metrics: dict | None = None) -> dict:
    """Each metric's spread across seeds per arm, and each arm's difference from the first.

    A metric that some run lacks is left out, for example an AUROC on a set with one class.
    """
    report = {"arms": arms, "metrics": {}}
    reference = next(iter(arms))
    for label, path in (METRICS if metrics is None else metrics).items():
        try:
            values = {arm: [lookup(models[run], path) for run in runs] for arm, runs in arms.items()}
        except (KeyError, TypeError):
            continue
        report["metrics"][label] = {
            **{arm: summarise(v) for arm, v in values.items()},
            **{
                f"{arm}_minus_{reference}": difference(values[reference], values[arm])
                for arm in arms
                if arm != reference
            },
        }
    return report


def parse_arms(specs) -> dict[str, list[str]]:
    """["name=run,run", ...] from the command line as {name: [run, ...]}."""
    return {name: runs.split(",") for name, runs in (spec.split("=", 1) for spec in specs)}


def markdown(report: dict) -> str:
    arms = list(report["arms"])
    reference = arms[0]
    seeds = {arm: len(runs) for arm, runs in report["arms"].items()}

    def fmt(label: str, s: dict) -> str:
        if "AUROC" in label:
            return f"{s['mean']:.3f} ± {s['sd']:.3f} ({s['min']:.3f}-{s['max']:.3f})"
        return f"{100 * s['mean']:.1f}% ± {100 * s['sd']:.1f} ({100 * s['min']:.1f}-{100 * s['max']:.1f}%)"

    def diff(label: str, d: dict) -> str:
        scale, digits, unit = (1, 3, "") if "AUROC" in label else (100, 1, " points")
        text = f"{scale * d['value']:+.{digits}f}"
        if "low" in d:
            text += f" ({scale * d['low']:+.{digits}f} to {scale * d['high']:+.{digits}f})"
        return text + unit

    others = arms[1:]
    header = ["Metric"] + [f"{arm} ({seeds[arm]} seeds)" for arm in arms] + [f"{arm} minus {reference}" for arm in others]
    lines = [
        "Mean ± standard deviation across training seeds, with the range in brackets. "
        "Differences carry a Welch 95% interval; rates differ in percentage points.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for label, entry in report["metrics"].items():
        cells = (
            [label]
            + [fmt(label, entry[arm]) for arm in arms]
            + [diff(label, entry[f"{arm}_minus_{reference}"]) for arm in others]
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vignette", required=True, help="vignette.json covering every run")
    parser.add_argument("--arm", action="append", required=True, help="name=run,run,... (first arm is the reference)")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    arms = parse_arms(args.arm)
    report = build(json.loads(Path(args.vignette).read_text())["models"], arms)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "seeds.json").write_text(json.dumps(report, indent=2))
    (out / "seeds.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
