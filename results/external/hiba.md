# External validation: hiba

1270 images. None is also in the training dataset (perceptual hash within 10 of 143 bits). The set holds 194 melanoma, 691 benign and 385 other images. Brackets are 95% bootstrap intervals, resampling patients or lesions together.

| Model | AUROC | AUPRC | Sens. / spec. at validation threshold | ECE after Platt | ECE, prevalence corrected |
|---|---|---|---|---|---|
| circularity | 0.515 (0.469-0.561) | 0.226 (0.176-0.295) | 0.928 / 0.017 | 0.265 | 0.008 |
| linear_probe | 0.851 (0.811-0.884) | 0.645 (0.557-0.729) | 0.979 / 0.224 | 0.475 | 0.346 |
| simple_cnn | 0.789 (0.727-0.839) | 0.500 (0.425-0.582) | 0.938 / 0.462 | 0.393 | 0.311 |
| resnet18 | 0.853 (0.801-0.891) | 0.568 (0.486-0.654) | 0.979 / 0.421 | 0.384 | 0.268 |
| resnet18_ring | 0.880 (0.837-0.913) | 0.608 (0.525-0.698) | 0.969 / 0.551 | 0.289 | 0.208 |
| resnet18_s1 | 0.840 (0.783-0.884) | 0.524 (0.445-0.615) | 0.979 / 0.444 | 0.376 | 0.285 |
| resnet18_s2 | 0.833 (0.784-0.873) | 0.531 (0.441-0.623) | 0.979 / 0.259 | 0.439 | 0.298 |
| resnet18_s3 | 0.868 (0.819-0.904) | 0.601 (0.513-0.689) | 0.979 / 0.408 | 0.372 | 0.260 |
| resnet18_ring_s1 | 0.872 (0.825-0.909) | 0.611 (0.530-0.697) | 0.959 / 0.557 | 0.289 | 0.205 |
| resnet18_ring_s2 | 0.874 (0.827-0.909) | 0.607 (0.525-0.690) | 0.974 / 0.548 | 0.298 | 0.216 |
| resnet18_ring_s3 | 0.877 (0.832-0.912) | 0.595 (0.511-0.688) | 0.969 / 0.579 | 0.272 | 0.193 |

Share of each diagnosis called malignant at the validation threshold:

| Model | Basal cell carcinoma (n=228) | Benign soft tissue proliferations - Vascular (n=41) | Dermatofibroma (n=39) | Lichen planus like keratosis (n=1) | Melanoma (n=194) | Nevus (n=549) | Seborrheic keratosis (n=47) | Solar lentigo (n=14) | Solar or actinic keratosis (n=46) | Squamous cell carcinoma, NOS (n=111) |
|---|---|---|---|---|---|---|---|---|---|---|
| circularity | 99.6% | 100.0% | 97.4% | 100.0% | 92.8% | 98.5% | 95.7% | 92.9% | 100.0% | 97.3% |
| linear_probe | 94.3% | 75.6% | 87.2% | 100.0% | 97.9% | 75.8% | 87.2% | 92.9% | 91.3% | 95.5% |
| simple_cnn | 86.0% | 73.2% | 84.6% | 100.0% | 93.8% | 47.4% | 83.0% | 64.3% | 71.7% | 82.9% |
| resnet18 | 89.9% | 82.9% | 84.6% | 0.0% | 97.9% | 52.1% | 76.6% | 78.6% | 71.7% | 83.8% |
| resnet18_ring | 88.6% | 73.2% | 56.4% | 0.0% | 96.9% | 38.8% | 78.7% | 57.1% | 76.1% | 91.0% |
| resnet18_s1 | 93.4% | 75.6% | 89.7% | 100.0% | 97.9% | 49.0% | 83.0% | 64.3% | 82.6% | 94.6% |
| resnet18_s2 | 93.0% | 90.2% | 84.6% | 100.0% | 97.9% | 71.4% | 80.9% | 78.6% | 80.4% | 90.1% |
| resnet18_s3 | 96.5% | 90.2% | 87.2% | 100.0% | 97.9% | 52.1% | 85.1% | 78.6% | 84.8% | 92.8% |
| resnet18_ring_s1 | 89.0% | 73.2% | 64.1% | 100.0% | 95.9% | 37.7% | 74.5% | 57.1% | 65.2% | 93.7% |
| resnet18_ring_s2 | 93.9% | 63.4% | 71.8% | 100.0% | 97.4% | 38.4% | 80.9% | 57.1% | 76.1% | 90.1% |
| resnet18_ring_s3 | 88.2% | 63.4% | 53.8% | 100.0% | 96.9% | 36.2% | 78.7% | 50.0% | 69.6% | 91.9% |

Benign images called malignant, with and without a dark ring (19.2% of benign images are ringed):

| Model | No ring | Ringed |
|---|---|---|
| circularity | 98.4% (97.3-99.4%) | 97.7% (93.6-100.0%) |
| linear_probe | 74.6% (66.7-82.0%) | 90.2% (80.2-99.0%) |
| simple_cnn | 57.7% (45.5-73.1%) | 37.6% (21.2-77.0%) |
| resnet18 | 54.8% (45.3-67.2%) | 70.7% (52.6-92.4%) |
| resnet18_ring | 48.7% (37.0-64.3%) | 28.6% (15.9-57.5%) |
| resnet18_s1 | 53.9% (40.8-70.9%) | 62.4% (46.5-88.9%) |
| resnet18_s2 | 72.9% (66.9-78.4%) | 78.9% (61.2-96.1%) |
| resnet18_s3 | 56.8% (44.3-72.8%) | 69.2% (48.8-94.9%) |
| resnet18_ring_s1 | 47.1% (35.8-62.2%) | 32.3% (19.1-63.2%) |
| resnet18_ring_s2 | 48.0% (36.6-63.0%) | 33.1% (19.2-64.7%) |
| resnet18_ring_s3 | 45.5% (34.5-60.4%) | 27.8% (15.0-56.8%) |

Across training seeds:

| Metric | resnet18 (4 seeds) | resnet18_ring (4 seeds) | resnet18_ring minus resnet18 |
|---|---|---|---|
| AUROC, melanoma against benign | 0.848 ± 0.015 (0.833-0.868) | 0.876 ± 0.003 (0.872-0.880) | +0.028 (+0.004 to +0.051) |
| Sensitivity at the validation threshold | 97.9% ± 0.0 (97.9-97.9%) | 96.8% ± 0.6 (95.9-97.4%) | -1.2 (-2.2 to -0.1) points |
| Specificity at the validation threshold | 38.3% ± 8.4 (25.9-44.4%) | 55.9% ± 1.4 (54.8-57.9%) | +17.6 (+4.4 to +30.8) points |
| Benign called malignant, no ring | 59.6% ± 9.0 (53.9-72.9%) | 47.4% ± 1.4 (45.5-48.7%) | -12.3 (-26.3 to +1.8) points |
| Benign called malignant, ringed | 70.3% ± 6.8 (62.4-78.9%) | 30.5% ± 2.6 (27.8-33.1%) | -39.8 (-50.1 to -29.6) points |
