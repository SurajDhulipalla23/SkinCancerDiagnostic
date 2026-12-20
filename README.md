# Software to control a Skin Cancer diagnosis confocal microscope
Included are the:
* Software to control the compact506 galvanometers for our specific scan pattern synchronized with the Detector to recreate the image
* GUI
* Edge detection algorithm to call a lesion benign or malignant (near chance: AUROC 0.57, see below)
* CNN trained on a 10,000-image dataset: 91% accuracy, AUROC 0.97 (see [Evaluating the classifier](#evaluating-the-classifier))

## Instrument control

`scanner.py` builds the raster waveform and acquires a frame. The galvo output and the
detector input share one hardware sample clock and start trigger, so each pixel is the
detector reading taken at its galvo position, and timing does not depend on Python loop speed.

* `synchronized_galvo_detector.py` acquires and displays one frame.
* `GalvoControl.py` runs the scan pattern alone, for alignment.
* `Detector.py` reads the detector alone, unsynchronised, for checking signal level.

`ScanConfig` in `scanner.py` holds the device name, resolution, voltage range, pixel rate and
`pixel_delay`. The delay defaults to one sample and should be calibrated on a sharp-edged target
to absorb galvo lag.

This code is tested against a simulated DAQ (`tests/test_scanner.py`) and has not been run on
the instrument since the rewrite. It needs a DAQ device with hardware-timed analog output.

## Evaluating the classifier

`melanoma_eval/` replaces the evaluation cells in `melanomaCNN.ipynb`.

### Results

Test set: 1000 images, 500 malignant. Brackets are 95% bootstrap intervals, resampling duplicate clusters together.

| Model | AUROC | AUPRC | Sens. at 90% spec. | Spec. at 95% sens. | Sens. / spec. at validation threshold | ECE raw | ECE calibrated |
|---|---|---|---|---|---|---|---|
| circularity | 0.567 (0.531-0.604) | 0.631 (0.586-0.676) | 0.260 (0.214-0.301) | 0.010 (0.002-0.024) | 0.942 / 0.010 | 0.020 | 0.019 |
| linear_probe | 0.965 (0.954-0.975) | 0.973 (0.965-0.981) | 0.916 (0.883-0.939) | 0.758 (0.652-0.860) | 0.916 / 0.898 | 0.027 | 0.031 |
| simple_cnn | 0.968 (0.958-0.977) | 0.975 (0.967-0.982) | 0.910 (0.883-0.935) | 0.794 (0.629-0.858) | 0.912 / 0.894 | 0.048 | 0.034 |
| resnet18 | 0.981 (0.974-0.987) | 0.984 (0.978-0.989) | 0.932 (0.903-0.956) | 0.864 (0.805-0.912) | 0.906 / 0.936 | 0.040 | 0.030 |

The validation threshold targets 95% sensitivity on the validation split and is applied unchanged to the test set. ECE calibrated is after Platt scaling fitted on validation.

![ROC, precision-recall and reliability curves](results/curves.png)

* `simple_cnn` is the notebook's network. At the default threshold it scores 90.9% accuracy,
  matching the notebook's 90.5%. Its AUROC is 0.968; the notebook's "0.90" was balanced accuracy.
* It does not beat `linear_probe`, a logistic regression on frozen ImageNet features.
  Fine-tuning a pretrained ResNet-18 does better than both.
* `circularity`, the feature the GUI uses, is close to chance.
* No model reaches the 95% sensitivity it was tuned for on validation; all land near 91% on
  test. Validation AUROC was also about 0.01 higher than test for every model, so the shipped
  test folder is harder than a split carved from the training folder.
* 16 training images near-duplicate a test image (7 are identical) and are excluded.

Limits: one seed per model, one dataset with balanced classes, no external test set, and no
lesion or patient ids. `simple_cnn` here uses AdamW with a cosine schedule and early stopping,
where the notebook used Adam at a fixed rate.

### Distribution shift and shortcuts

The headline numbers above overstate how well these models read lesions. Details are in
`results/shift.json` and `results/vignette.json`.

**The validation-to-test gap is real but small.** Resampling both sets and re-choosing the
threshold each round, validation exceeds test by about 0.01 AUROC and 0.04 sensitivity for
every model, and every 95% interval excludes zero.

**Only the malignant images differ between folders.** A classifier on frozen ResNet-50
features cannot tell train-folder benign images from test-folder ones (AUROC 0.51, interval
0.48-0.54) but can for malignant images (0.61, interval 0.59-0.64). Test images are no farther
from the training set than validation images are.

**The difference is a dermatoscope artifact that doubles as a label.** Some images have a
black ring around a circular field of view:

| Images with dark corners | Benign | Malignant |
|---|---|---|
| Train folder | 0.3% | 27.9% |
| Test folder | 0.6% | 40.8% |

**The models use it.** Painting a synthetic ring onto the 497 benign test images that have
none, and changing nothing else:

| Benign test images called malignant | Original | Ring added |
|---|---|---|
| simple_cnn | 10.5% | 100% |
| resnet18 | 6.0% | 99.2% |

![Benign lesions before and after a synthetic dark ring](results/vignette_examples.png)

**Without the artifact the models are weaker than they look.** At the validation-chosen
threshold, test sensitivity is 99.5-100% on malignant images with the ring and 84.5-85.8% on
those without. Removing ringed images drops test AUROC from 0.981 to 0.969 (0.957-0.978) for
resnet18 and from 0.968 to 0.946 (0.928-0.961) for simple_cnn.

Not settled: cropping the centre to remove the ring leaves ringed melanomas detected, but the
same crop on benign images raises the malignant call rate from 6% to 22% (resnet18), so the
models also react to how large a lesion appears in frame and the crop test cannot isolate the
ring. Nothing here has been tried as a fix yet.

### Method

What it does differently:

* **Three splits.** A validation split picks the epoch, the calibration and the decision
  threshold. The test set is scored once.
* **Near-duplicate audit.** The dataset has no lesion or patient ids, so images are clustered
  by perceptual hash. Training images that duplicate a test image are excluded, and a cluster
  is never divided between splits. Flipped or rotated copies are not detected.
* **Metrics from scores.** AUROC and AUPRC use the model's continuous output. The notebook
  passed argmax labels, which reports balanced accuracy under the name AUC.
* **Clinically shaped numbers.** Sensitivity at 90% specificity, specificity at 95%
  sensitivity, and the sensitivity and specificity actually obtained when the threshold is
  chosen on validation data.
* **Uncertainty.** 95% bootstrap intervals, resampling duplicate clusters together.
* **Calibration.** Platt scaling fitted on validation, with expected calibration error before
  and after on test.
* **Baselines.** The circularity feature from `edge_detection.py` as a logistic regression,
  and a linear probe on frozen ImageNet ResNet-50 features.

Setup, with the dataset unpacked at `melanoma_cancer_dataset/{train,test}/{benign,malignant}`:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

Run:

```bash
D=melanoma_cancer_dataset
python -m melanoma_eval.data imagefolder --root $D --out manifest.csv
python -m melanoma_eval.baselines circularity  --manifest manifest.csv --root $D --out runs/circularity
python -m melanoma_eval.baselines linear_probe --manifest manifest.csv --root $D --out runs/linear_probe
python -m melanoma_eval.train --model simple_cnn --image-size 256 --no-augment --epochs 10 \
    --manifest manifest.csv --root $D --out runs/simple_cnn
python -m melanoma_eval.train --model resnet18 --manifest manifest.csv --root $D --out runs/resnet18
python -m melanoma_eval.evaluate runs/circularity runs/linear_probe runs/simple_cnn runs/resnet18 --out resultspython -m melanoma_eval.shift --manifest manifest.csv --root $D \
    --runs runs/linear_probe runs/simple_cnn runs/resnet18 --out results
python -m melanoma_eval.vignette --manifest manifest.csv --root $D \
    --runs runs/linear_probe runs/simple_cnn runs/resnet18 --figure-run runs/resnet18 --out results
```

`results/` then holds `results.md` (the comparison table), `results.json` and `curves.png`.
For a dataset with real lesion ids, such as HAM10000, build the manifest with
`python -m melanoma_eval.data metadata` instead; `--all-test` marks it as an external test set.
