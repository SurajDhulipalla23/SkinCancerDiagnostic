# Software to control a Skin Cancer diagnosis confocal microscope

[![tests](https://github.com/SurajDhulipalla23/SkinCancerDiagnostic/actions/workflows/tests.yml/badge.svg)](https://github.com/SurajDhulipalla23/SkinCancerDiagnostic/actions/workflows/tests.yml)

**What the classifier work found.** A ResNet-18 trained on a public 10,000-image melanoma
dataset scores AUROC 0.98 on that dataset's own test set. On 885 images from a hospital it
never saw, AUROC falls to 0.85 and specificity falls from 93% to 38%. Two shortcuts account
for part of the drop. The dataset's benign and malignant images come from different sources.
And a black dermatoscope ring appears on 28% of its malignant training images and 0.3% of its
benign ones, so painting a ring onto a benign lesion makes the model call it malignant 99% of
the time. Training with the ring balanced across classes removes that shortcut (6%), costs
nothing on the internal test set, and raises external AUROC to 0.88 and specificity to 56%:
each of the four retrained seeds beats each of the four original ones. Specificity still does
not transfer, and inside a single image source the model separates melanoma from benign
lesions no better than lesion size does.

![Benign lesions with a synthetic ring: the original model calls them malignant, the ring-augmented model does not](results/attribution/gradcam_ring.png)

Included are the:
* Software to control the compact506 galvanometers for our specific scan pattern synchronized with the Detector to recreate the image
* GUI
* Edge detection algorithm to call a lesion benign or malignant (near chance: AUROC 0.57, see below)
* CNN trained on a 10,000-image dataset: 91% accuracy and AUROC 0.97 on its own test set, AUROC 0.79 on an
  external hospital's images (see [Evaluating the classifier](#evaluating-the-classifier))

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
| resnet18_ring | 0.981 (0.974-0.987) | 0.984 (0.978-0.989) | 0.944 (0.919-0.965) | 0.888 (0.827-0.933) | 0.932 / 0.918 | 0.035 | 0.021 |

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
  [Where the training images come from](#where-the-training-images-come-from) explains part of it.
* 16 training images near-duplicate a test image (7 are identical) and are excluded.
* `resnet18_ring` is `resnet18` trained with ring augmentation, described below.

Limits: one seed per model in this table, one dataset with balanced classes, and no lesion or
patient ids. These numbers do not hold outside the dataset: see
[External validation](#external-validation). `simple_cnn` here uses AdamW with a cosine
schedule and early stopping, where the notebook used Adam at a fixed rate.

### Distribution shift and shortcuts

The first four models lean on an imaging artifact. Details are in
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

![Benign lesions before and after a synthetic dark ring, resnet18](results/vignette_examples_resnet18.png)

**Ring-free images give the conservative numbers.** At the validation-chosen threshold, test
sensitivity is 99.5-100% on malignant images with the ring and 84.5-85.8% on those without.
Removing ringed images drops test AUROC from 0.981 to 0.969 (0.957-0.978) for resnet18 and
from 0.968 to 0.946 (0.928-0.961) for simple_cnn.

#### Fix: equalise the ring across classes

`--ring-augment 0.3` paints a synthetic ring (random radius, edge softness and centre) onto
training images so that both classes show a ring equally often: 30% of ring-free malignant
images, and enough benign images (about 49%) to match the malignant class's real plus
synthetic rate. The ring then carries no information about the label.

| Benign test images called malignant (n = 497) | resnet18 | resnet18_ring |
|---|---|---|
| No ring | 6.0% | 7.8% |
| Synthetic ring added | 99.2% | 8.0% |
| Real ring transplanted from a ringed melanoma (mean of 5 donors, range) | 79.3% (22.9-99.4%) | 6.9% (5.4-8.7%) |

![The same lesions scored by the ring-augmented model](results/vignette_examples_resnet18_ring.png)

| Test AUROC | resnet18 | resnet18_ring | Paired change (95% interval) |
|---|---|---|---|
| All images | 0.981 | 0.981 | +0.000 (-0.002 to +0.003) |
| Ring-free images | 0.969 | 0.969 | +0.001 (-0.004 to +0.006) |

The fix removes the shortcut at no cost in AUROC. It does not make the model better at
ring-free lesions.

**The result holds across four training seeds.** Both variants were retrained three more
times. Seeds change the initialisation, batch order and augmentation; the splits stay fixed.
Mean ± standard deviation with the range in brackets, and a Welch 95% interval on the
difference ([results/seeds](results/seeds/seeds.md)):

| Metric | resnet18 (4 seeds) | resnet18_ring (4 seeds) | resnet18_ring minus resnet18 |
|---|---|---|---|
| Test AUROC, all images | 0.980 ± 0.002 (0.977-0.981) | 0.980 ± 0.002 (0.978-0.982) | +0.000 (-0.003 to +0.003) |
| Test AUROC, ring-free images | 0.967 ± 0.003 (0.963-0.970) | 0.967 ± 0.003 (0.964-0.971) | +0.000 (-0.005 to +0.006) |
| Benign called malignant, no ring | 6.3% ± 1.0 (5.0-7.2%) | 7.2% ± 0.9 (6.2-8.0%) | +0.9 (-0.7 to +2.5) points |
| Benign called malignant, synthetic ring | 99.5% ± 0.3 (99.2-99.8%) | 6.1% ± 1.6 (4.2-8.0%) | -93.4 (-95.8 to -90.9) points |
| Benign called malignant, real ring transplanted | 80.1% ± 1.5 (78.6-82.1%) | 5.7% ± 1.1 (4.3-6.9%) | -74.4 (-76.7 to -72.0) points |
| Benign called malignant, hard-edged off-centre ring | 16.1% ± 2.4 (13.3-19.1%) | 9.5% ± 4.4 (4.4-13.5%) | -6.7 (-13.3 to -0.0) points |
| Benign called malignant, centre crop | 24.7% ± 2.4 (22.1-28.0%) | 28.1% ± 4.6 (23.9-34.4%) | +3.3 (-3.6 to +10.2) points |
| Sensitivity, ring-free melanomas | 84.5% ± 0.3 (84.1-84.8%) | 86.2% ± 1.7 (84.8-88.5%) | +1.8 (-0.9 to +4.4) points |
| Sensitivity, ringed melanomas | 99.9% ± 0.2 (99.5-100.0%) | 100.0% ± 0.0 (100.0-100.0%) | +0.1 (-0.3 to +0.5) points |

Every `resnet18` seed learns the shortcut (99.2-99.8% with a synthetic ring) and no
`resnet18_ring` seed does (4.2-8.0%). AUROC varies more between seeds (0.977 to 0.982) than
between the two variants. The other differences between variants are within seed noise.

Not settled:

* `resnet18_ring` ignores added rings yet still detects all 204 ringed test melanomas, on
  every seed. Those lesions may simply be easy, or the model may use other traits of that
  image source (colour, magnification) that this dataset cannot separate. So the ring-free
  AUROC is a conservative estimate, not proof that the original 0.981 was inflated.
* Cropping the centre raises the malignant call rate on benign images from 6% to 25%
  (resnet18) and from 7% to 28% (resnet18_ring), averaged over seeds, so the models also react
  to how large a lesion appears in frame. Ring augmentation neither causes nor fixes this.
* A hard-edged, off-centre synthetic ring moves `resnet18` only to 16%, so the original
  shortcut is specific to rings that look like real ones.
* Four seeds settle the ring result. They cannot resolve differences of a point or two, such
  as the 1.8-point gain in sensitivity on ring-free melanomas.
* The seeds repeat training on one split. The other models have one seed each.

The first point now has an answer: the ring-augmented model does use other traits of the
cameras that produce rings. See
[Where the ring fix does not help](#where-the-ring-fix-does-not-help).

### External validation

Every model above is scored on images from outside the training dataset. Nothing is refitted:
the weights, the calibration and the decision threshold are the ones chosen on the training
dataset's validation split. Before scoring, each external image is compared by perceptual hash
with every image of the training dataset, and copies of training-split images are dropped.
Reports are in [results/external](results/external).

#### Where the training images come from

The overlap check turned up the dataset's construction:

| Public collection | Melanoma images | Of those, in the training dataset | Benign images | Of those, in the training dataset |
|---|---|---|---|---|
| HAM10000 | 1113 | 1113 | 8061 | 1 |
| ISIC 2018 Task 1 | 519 | 519 | 2074 | 1 |
| Hospital Italiano de Buenos Aires | 194 | 0 | 691 | 0 |

* Every melanoma image of HAM10000 and of ISIC 2018 Task 1 is in the training dataset's
  training folder, and almost none of their benign images is. They make up 35% of its
  malignant training images. Its benign images were taken from somewhere else.
* So the two classes differ by source as well as by diagnosis, and a model can score well by
  recognising the source. The ring is one visible trait of a source.
* HAM10000 and ISIC 2018 Task 1 cannot serve as external test sets for melanoma: the models
  have seen every one. They are used below only for their benign images, which are new.
* The test folder holds no image from either collection, while validation, carved from the
  training folder, holds 247. That accounts for part of the validation-to-test gap. For
  `resnet18`, validation sensitivity is 97.6% on the traced melanomas and 93.6% on the rest,
  against 90.6% on test. Dropping traced images moves validation AUROC from 0.990 to 0.987,
  a third of the way to the test value of 0.981. The other models show the same pattern
  ([provenance](results/external/provenance.md)).

#### Specificity does not transfer

Share of benign images called malignant at the validation-chosen threshold. Mean ± standard
deviation over four seeds:

| Benign images from | Images | resnet18 | resnet18_ring |
|---|---|---|---|
| Training dataset, test split | 500 | 6.7% ± 1.0 | 7.6% ± 0.8 |
| HAM10000 | 8060 | 52.0% ± 1.0 | 54.2% ± 2.2 |
| ISIC 2018 Task 1 | 2074 | 80.9% ± 4.0 | 85.0% ± 2.1 |
| Hospital Italiano de Buenos Aires | 691 | 61.7% ± 8.4 | 44.1% ± 1.4 |

A threshold that gives 7% false alarms on the dataset's own benign images gives 44% to 85%
on benign images from three other sources. The 93% specificity in the results table measures
how well the models recognise that dataset's benign source, whose origin is not traced here.

#### Hospital Italiano de Buenos Aires

1270 dermoscopic images of 584 patients, collected from 2019 to 2022 and published after the
training dataset. None matches a training-dataset image. The comparison is 194 melanomas
against 691 benign lesions. The 385 basal cell carcinomas, squamous cell carcinomas and actinic
keratoses are outside what the models were trained on and are reported separately. Brackets
are 95% bootstrap intervals, resampling patients.

| Model | AUROC, own test set | AUROC, external | Sens. / spec. at validation threshold | ECE after Platt | ECE, prevalence corrected |
|---|---|---|---|---|---|
| circularity | 0.567 | 0.515 (0.469-0.561) | 0.928 / 0.017 | 0.265 | 0.008 |
| linear_probe | 0.965 | 0.851 (0.811-0.884) | 0.979 / 0.224 | 0.475 | 0.346 |
| simple_cnn | 0.968 | 0.789 (0.727-0.839) | 0.938 / 0.462 | 0.393 | 0.311 |
| resnet18 | 0.981 | 0.853 (0.801-0.891) | 0.979 / 0.421 | 0.384 | 0.268 |
| resnet18_ring | 0.981 | 0.880 (0.837-0.913) | 0.969 / 0.551 | 0.289 | 0.208 |

![AUROC of each model on its own test set and on the external hospital's images](results/external/hiba_auroc.png)

| Metric, external set | resnet18 (4 seeds) | resnet18_ring (4 seeds) | resnet18_ring minus resnet18 |
|---|---|---|---|
| AUROC, melanoma against benign | 0.848 ± 0.015 (0.833-0.868) | 0.876 ± 0.003 (0.872-0.880) | +0.028 (+0.004 to +0.051) |
| Sensitivity at the validation threshold | 97.9% ± 0.0 (97.9-97.9%) | 96.8% ± 0.6 (95.9-97.4%) | -1.2 (-2.2 to -0.1) points |
| Specificity at the validation threshold | 38.3% ± 8.4 (25.9-44.4%) | 55.9% ± 1.4 (54.8-57.9%) | +17.6 (+4.4 to +30.8) points |
| Benign called malignant, no ring | 59.6% ± 9.0 (53.9-72.9%) | 47.4% ± 1.4 (45.5-48.7%) | -12.3 (-26.3 to +1.8) points |
| Benign called malignant, ringed | 70.3% ± 6.8 (62.4-78.9%) | 30.5% ± 2.6 (27.8-33.1%) | -39.8 (-50.1 to -29.6) points |

* AUROC falls by 0.10 to 0.18 for every learned model. Sensitivity holds at 94-98% because
  the models call most lesions malignant: `resnet18` calls 52% of nevi malignant.
* Fine-tuning buys nothing that transfers. The frozen-feature `linear_probe` matches
  `resnet18` externally (0.851 against 0.853) though it trails it on the own test set.
* Ring augmentation transfers. 19% of this hospital's benign images have a real ring.
  `resnet18_ring` calls 31% of them malignant where `resnet18` calls 70%, and its AUROC and
  specificity are higher on every seed. It also varies less between seeds.
* Calibration does not transfer. Melanoma prevalence is 22% here against 48% in validation,
  but correcting the probabilities for that leaves an expected calibration error of 0.21 to
  0.35.
* Of the cancers the models were not trained on, they call 86-94% of basal cell carcinomas
  and 83-96% of squamous cell carcinomas malignant.

Limits: one hospital. Images are resized to a square as in training, which distorts this
set's non-square images; that choice was fixed before any external result was seen.

#### Where the ring fix does not help

HAM10000 has 170 benign images with a real ring. `resnet18` calls 98.2% of them malignant and
`resnet18_ring` 96.3%, against 51% and 53% of its ring-free benign images. The ring-augmented
model ignores a painted ring and a ring transplanted from another image, but these images
differ from the rest in more than the ring: they come from a camera with its own colour,
blur and magnification. Balancing one visible artifact does not remove a source shortcut.

### What the model looks at

ISIC 2018 Task 1 supplies an expert outline of each lesion, which allows hiding parts of an
image. 2143 images are used: 2074 benign images that are new to the models, and 69 melanomas
that are copies of validation-split images, so AUROC here is discrimination inside one image
source and not external performance. Mean ± standard deviation over four seeds
([results/attribution](results/attribution/attribution.md)):

| AUROC, melanoma against benign | resnet18 | resnet18_ring |
|---|---|---|
| Full image | 0.689 ± 0.013 | 0.681 ± 0.019 |
| Lesion only (surroundings replaced by skin colour) | 0.676 ± 0.023 | 0.687 ± 0.011 |
| Surroundings only (lesion's bounding box replaced by skin colour) | 0.497 ± 0.035 | 0.427 ± 0.034 |
| No model: fraction of the frame the lesion fills | 0.696 | 0.696 |

* **The signal is in the lesion.** Hiding the surroundings leaves AUROC unchanged, and hiding
  the lesion takes it to chance or below.
* **Much of that signal is lesion size.** With the image source held fixed, both models reach
  0.68-0.69, and ranking images by lesion area alone reaches 0.70.
* **Larger means more malignant to the model.** `resnet18` calls 67% of the smallest quarter
  of benign lesions malignant and 94% of the largest quarter. Cropping in on the same benign
  lesions so they fill more of the frame raises the rate from 81% to 92%. This is the
  centre-crop effect seen earlier, measured against real lesion outlines. Ring augmentation
  does not change it (75% to 96% by size, 85% to 94% by crop).
* **Grad-CAM agrees, coarsely.** 41-43% of the evidence for "malignant" lies inside the lesion
  outline, which covers 20% of the frame. On ring-free benign test images with a synthetic
  ring added, `resnet18` puts 35% ± 3 of its evidence on the ring, against 17% ± 10 on the
  same region when no ring is there. `resnet18_ring` puts 4% there and, on 83% of those
  images, finds no evidence for malignant at all. The maps are 7 × 7 cells stretched over the
  image, so they illustrate the intervention results above and do not replace them. The
  figure at the top of this page shows four examples.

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
* **External sets.** Scored with frozen weights, calibration and threshold, after a hash
  comparison against the whole training dataset. Diagnoses the models were not trained on are
  reported separately.
* **Interventions before saliency.** Claims about what a model uses rest on edited images
  (ring added, ring transplanted, lesion hidden, surroundings hidden, zoom). Grad-CAM is shown
  as illustration.

Setup, with the dataset unpacked at `melanoma_cancer_dataset/{train,test}/{benign,malignant}`:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest
```

`requirements.txt` pins the versions the results were produced with (Python 3.12).
`pyproject.toml` gives the supported ranges. The tests build their own synthetic images and
need no dataset; `.github/workflows/tests.yml` runs them on every push and pull request.

Run:

```bash
D=melanoma_cancer_dataset
python -m melanoma_eval.data imagefolder --root $D --out manifest.csv
python -m melanoma_eval.baselines circularity  --manifest manifest.csv --root $D --out runs/circularity
python -m melanoma_eval.baselines linear_probe --manifest manifest.csv --root $D --out runs/linear_probe
python -m melanoma_eval.train --model simple_cnn --image-size 256 --no-augment --epochs 10 \
    --manifest manifest.csv --root $D --out runs/simple_cnn
python -m melanoma_eval.train --model resnet18 --manifest manifest.csv --root $D --out runs/resnet18
python -m melanoma_eval.train --model resnet18 --ring-augment 0.3 --manifest manifest.csv --root $D \
    --out runs/resnet18_ring
python -m melanoma_eval.evaluate runs/circularity runs/linear_probe runs/simple_cnn runs/resnet18 \
    runs/resnet18_ring --out results
python -m melanoma_eval.shift --manifest manifest.csv --root $D \
    --runs runs/linear_probe runs/simple_cnn runs/resnet18 --out results
python -m melanoma_eval.vignette --manifest manifest.csv --root $D \
    --runs runs/resnet18 runs/resnet18_ring runs/simple_cnn runs/linear_probe \
    --figure-runs runs/resnet18 runs/resnet18_ring --out results

# three more seeds of each ResNet-18 variant, then the across-seed summary
for s in 1 2 3; do
  python -m melanoma_eval.train --model resnet18 --seed $s --manifest manifest.csv --root $D \
      --out runs/resnet18_s$s
  python -m melanoma_eval.train --model resnet18 --seed $s --ring-augment 0.3 --manifest manifest.csv \
      --root $D --out runs/resnet18_ring_s$s
done
python -m melanoma_eval.vignette --manifest manifest.csv --root $D --out results/seeds \
    --runs runs/resnet18 runs/resnet18_s1 runs/resnet18_s2 runs/resnet18_s3 \
    runs/resnet18_ring runs/resnet18_ring_s1 runs/resnet18_ring_s2 runs/resnet18_ring_s3
python -m melanoma_eval.seeds --vignette results/seeds/vignette.json --out results/seeds \
    --arm resnet18=resnet18,resnet18_s1,resnet18_s2,resnet18_s3 \
    --arm resnet18_ring=resnet18_ring,resnet18_ring_s1,resnet18_ring_s2,resnet18_ring_s3
```

`results/` then holds `results.md` (the comparison table), `results.json` and `curves.png`.

External validation and attribution. `melanoma_eval.isic` downloads a collection from the ISIC
Archive (251 is Hospital Italiano de Buenos Aires, 63 is ISIC 2018 Task 1). HAM10000 and the
Task 1 lesion masks come from the ISIC 2018 challenge files
(`ISIC2018_Task3_Training_Input.zip`, `ISIC2018_Task3_Training_GroundTruth.zip`,
`ISIC2018_Task3_Training_LesionGroupings.csv`, `ISIC2018_Task1_Training_GroundTruth.zip`),
unpacked to `data/ham10000/images`, `data/ham10000/labels` and `data/isic2018_task1/masks`.

```bash
RUNS="runs/circularity runs/linear_probe runs/simple_cnn runs/resnet18 runs/resnet18_ring"
SEEDS="runs/resnet18_s1 runs/resnet18_s2 runs/resnet18_s3 runs/resnet18_ring_s1 runs/resnet18_ring_s2 runs/resnet18_ring_s3"
ARMS="--arm resnet18=resnet18,resnet18_s1,resnet18_s2,resnet18_s3 --arm resnet18_ring=resnet18_ring,resnet18_ring_s1,resnet18_ring_s2,resnet18_ring_s3"

python -m melanoma_eval.isic --collection 251 --image-type dermoscopic --out data/hiba
python -m melanoma_eval.isic --collection 63 --out data/isic2018_task1
for name in hiba isic2018_task1; do
  python -m melanoma_eval.external manifest-isic --metadata data/$name/metadata.csv \
      --out data/$name/manifest.csv
done
python -m melanoma_eval.external manifest-ham10000 \
    --labels data/ham10000/labels/ISIC2018_Task3_Training_GroundTruth.csv \
    --groupings data/ham10000/labels/ISIC2018_Task3_Training_LesionGroupings.csv \
    --out data/ham10000/manifest.csv

for name in hiba isic2018_task1 ham10000; do
  python -m melanoma_eval.external evaluate --name $name --manifest data/$name/manifest.csv \
      --root data/$name --train-manifest manifest.csv --train-root $D --runs $RUNS $SEEDS $ARMS \
      --out results/external
done   # for hiba, add: --internal-results results/results.json --label "Hospital Italiano de Buenos Aires (external)"
python -m melanoma_eval.external provenance --train-manifest manifest.csv --train-root $D \
    --sets ham10000=data/ham10000 isic2018_task1=data/isic2018_task1 hiba=data/hiba \
    --runs $RUNS --out results/external
python -m melanoma_eval.attribution --manifest data/isic2018_task1/manifest.csv \
    --root data/isic2018_task1 --masks data/isic2018_task1/masks \
    --train-manifest manifest.csv --train-root $D --runs runs/simple_cnn runs/resnet18 \
    runs/resnet18_ring $SEEDS $ARMS --figure-runs runs/resnet18 runs/resnet18_ring \
    --out results/attribution
```

### Data and licences

The figures contain example images from the two public-domain sets. No other image from
these datasets is stored in this repository. `images/` and `saves/` hold a few sample
images for the GUI that predate this work, three of them from the ISIC Archive.

| Dataset | Used for | Licence | Source |
|---|---|---|---|
| Melanoma Skin Cancer Dataset of 10000 Images | Training, validation, internal test | CC0 | Kaggle, `hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images` |
| Hospital Italiano de Buenos Aires Skin Lesions Images (2019-2022) | External test | CC BY | ISIC Archive, collection 251. Ricci Lara et al., *Scientific Data* 2023 |
| ISIC 2018 Task 1 training images and lesion masks | Provenance, unseen benign images, lesion outlines | CC0 | ISIC Archive, collection 63. Codella et al. 2019 |
| HAM10000 | Provenance, unseen benign images | CC BY-NC 4.0 | ISIC 2018 Task 3 files. Tschandl, Rosendahl and Kittler, *Scientific Data* 2018 |

The code is under the MIT licence ([LICENSE](LICENSE)).
