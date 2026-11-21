"""End to end on synthetic lesions: manifest -> baselines -> CNN -> report."""

import argparse
import json

import numpy as np

from melanoma_eval import baselines, data, evaluate, train


def test_full_pipeline_on_synthetic_lesions(image_root, tmp_path):
    df, _ = data.manifest_from_imagefolder(image_root)
    manifest = tmp_path / "manifest.csv"
    df.to_csv(manifest, index=False)
    common = dict(manifest=str(manifest), root=str(image_root), workers=0, pretrained=False)

    baselines.run(argparse.Namespace(baseline="circularity", out=str(tmp_path / "circularity"), batch_size=16, **common))
    baselines.run(argparse.Namespace(baseline="linear_probe", out=str(tmp_path / "linear_probe"), batch_size=16, **common))
    train.run(
        argparse.Namespace(
            model="simple_cnn", out=str(tmp_path / "simple_cnn"), image_size=64, epochs=2, patience=2,
            batch_size=16, lr=1e-3, weight_decay=0.0, seed=0, augment=True, ring_augment=0.3, **common,
        )
    )

    runs = [tmp_path / name for name in ("circularity", "linear_probe", "simple_cnn")]
    reports, raw = evaluate.evaluate_runs(runs, n_boot=100, target_sensitivity=0.95, target_specificity=0.90, seed=0)
    out = tmp_path / "results"
    out.mkdir()
    evaluate.plot_curves(reports, raw, out / "curves.png")
    table = evaluate.markdown_table(reports, 0.95, 0.90)

    n_test = int((df["split"] == "test").sum())
    for name, report in reports.items():
        assert report["n_test"] == n_test
        assert len(raw[name]["test_logits"]) == n_test
        assert np.isfinite(raw[name]["test_logits"]).all()
        assert f"| {name} |" in table
    # Shape is the only signal in the synthetic data, so the shape feature must find it.
    assert reports["circularity"]["auroc"]["value"] > 0.9
    assert (out / "curves.png").stat().st_size > 10_000
    json.dumps(reports)
