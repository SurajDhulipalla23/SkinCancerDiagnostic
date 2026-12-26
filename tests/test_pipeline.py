"""End to end on synthetic lesions: manifest -> baselines -> CNN -> report -> external set -> attribution."""

import argparse
import json

import numpy as np

from melanoma_eval import attribution, baselines, data, evaluate, external, train


def test_full_pipeline_on_synthetic_lesions(image_root, external_set, tmp_path):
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

    # The same saved runs on a second dataset: nothing refitted, overlap audited first.
    (out / "results.json").write_text(json.dumps(reports))
    ext_root, ext_manifest = external_set
    shared = dict(
        manifest=str(ext_manifest), root=str(ext_root), train_manifest=str(manifest), train_root=str(image_root),
        max_hash_distance=10, target_sensitivity=0.95, n_boot=50,
    )
    report = external.evaluate(
        argparse.Namespace(
            name="second_source", runs=[str(r) for r in runs], arm=["a=circularity", "b=simple_cnn"],
            out=str(out / "external"), internal_results=str(out / "results.json"), label="Second source",
            dark_corner=0.15, target_specificity=0.90, seed=0, workers=0, **shared,
        )
    )
    assert report["overlap"]["n_also_in_training_dataset"] == 0
    for name in ("circularity", "linear_probe", "simple_cnn"):
        entry = report["models"][name]
        assert (entry["n_melanoma"], entry["n_benign"], entry["n_other"]) == (20, 20, 3)
        assert 0 <= entry["headline"]["auroc"]["value"] <= 1
    assert report["models"]["circularity"]["headline"]["auroc"]["value"] > 0.9  # shape still separates them
    assert "AUROC, melanoma against benign" in report["seeds"]["metrics"]
    assert (out / "external" / "second_source_auroc.png").stat().st_size > 5_000
    assert (tmp_path / "simple_cnn" / "external_second_source.npz").exists()  # cached for the next call

    prov = external.provenance(
        argparse.Namespace(
            train_manifest=str(manifest), train_root=str(image_root), sets=[f"second={ext_root}"],
            runs=[str(tmp_path / "simple_cnn")], out=str(out / "external"), max_hash_distance=10, target_sensitivity=0.95,
        )
    )
    assert prov["collections"]["second"]["melanoma_in_training_dataset"] == 0
    assert prov["training_dataset"]["train_malignant"]["second"] == 0
    assert prov["models"]["simple_cnn"]["validation_sensitivity_traced_melanoma"] is None  # nothing was traced

    # Hide tests and the size analysis on the lesion masks; a network without layer4 gets no Grad-CAM.
    attr = attribution.run(
        argparse.Namespace(
            masks=str(ext_root / "masks"), runs=[str(tmp_path / "simple_cnn")], arm=None, figure_runs=[],
            figure_rows=2, out=str(out / "attribution"), limit=0, **shared,
        )
    )
    assert attr["n_images"] == 40 and "grad_cam" not in attr["models"]["simple_cnn"]
    assert set(attr["models"]["simple_cnn"]["size"]["benign_called_malignant_by_zoom"]) == {"1.0", "0.8", "0.6"}
    assert (out / "attribution" / "attribution.md").read_text().startswith("# What the classifier looks at")
