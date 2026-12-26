# External validation: isic2018_task1

2594 images. 520 are also in the training dataset (perceptual hash within 10 of 143 bits); the 450 in its training split are left out. That leaves 69 melanoma, 2074 benign and 1 other images. Brackets are 95% bootstrap intervals, resampling patients or lesions together.

**Not external for melanoma.** None of the melanoma images is new to the models. All 69 are copies of images in the training dataset's validation split: the weights never saw them, but early stopping and the threshold did. The benign images are new. Read the AUROC as discrimination within one image source, not as external performance.

| Model | AUROC | AUPRC | Sens. / spec. at validation threshold | ECE after Platt | ECE, prevalence corrected |
|---|---|---|---|---|---|
| circularity | 0.615 (0.539-0.683) | 0.049 (0.035-0.072) | 0.971 / 0.032 | 0.457 | 0.002 |
| linear_probe | 0.632 (0.567-0.701) | 0.056 (0.040-0.088) | 0.957 / 0.169 | 0.652 | 0.243 |
| simple_cnn | 0.557 (0.491-0.621) | 0.044 (0.030-0.082) | 0.957 / 0.090 | 0.734 | 0.292 |
| resnet18 | 0.686 (0.624-0.745) | 0.084 (0.054-0.142) | 0.942 / 0.221 | 0.659 | 0.293 |
| resnet18_ring | 0.706 (0.644-0.764) | 0.098 (0.060-0.171) | 0.971 / 0.151 | 0.697 | 0.317 |
| resnet18_s1 | 0.709 (0.651-0.764) | 0.087 (0.054-0.156) | 0.942 / 0.219 | 0.650 | 0.290 |
| resnet18_s2 | 0.689 (0.623-0.750) | 0.083 (0.054-0.143) | 0.913 / 0.190 | 0.676 | 0.309 |
| resnet18_s3 | 0.677 (0.610-0.741) | 0.108 (0.061-0.185) | 0.971 / 0.135 | 0.678 | 0.269 |
| resnet18_ring_s1 | 0.686 (0.626-0.743) | 0.089 (0.053-0.163) | 0.986 / 0.179 | 0.686 | 0.311 |
| resnet18_ring_s2 | 0.663 (0.602-0.725) | 0.074 (0.049-0.129) | 0.971 / 0.137 | 0.713 | 0.362 |
| resnet18_ring_s3 | 0.669 (0.611-0.730) | 0.078 (0.050-0.141) | 1.000 / 0.132 | 0.713 | 0.339 |

Share of each diagnosis called malignant at the validation threshold:

| Model | Atypical melanocytic neoplasm (n=1) | Collision - Only benign proliferations (n=2) | Epidermal nevus (n=1) | Melanoma (n=69) | Nevus (n=1863) | Seborrheic keratosis (n=208) |
|---|---|---|---|---|---|---|
| circularity | 100.0% | 100.0% | 100.0% | 97.1% | 96.7% | 98.1% |
| linear_probe | 100.0% | 100.0% | 100.0% | 95.7% | 83.2% | 81.7% |
| simple_cnn | 100.0% | 50.0% | 100.0% | 95.7% | 91.4% | 88.0% |
| resnet18 | 100.0% | 50.0% | 100.0% | 94.2% | 79.2% | 65.9% |
| resnet18_ring | 100.0% | 100.0% | 100.0% | 97.1% | 86.1% | 73.6% |
| resnet18_s1 | 100.0% | 50.0% | 100.0% | 94.2% | 79.4% | 66.8% |
| resnet18_s2 | 100.0% | 50.0% | 100.0% | 91.3% | 82.4% | 68.3% |
| resnet18_s3 | 100.0% | 100.0% | 100.0% | 97.1% | 87.4% | 77.9% |
| resnet18_ring_s1 | 100.0% | 50.0% | 100.0% | 98.6% | 82.5% | 78.8% |
| resnet18_ring_s2 | 100.0% | 100.0% | 100.0% | 97.1% | 87.0% | 79.3% |
| resnet18_ring_s3 | 100.0% | 100.0% | 0.0% | 100.0% | 87.5% | 80.8% |

Benign images called malignant, with and without a dark ring (1.4% of benign images are ringed):

| Model | No ring | Ringed |
|---|---|---|
| circularity | 96.9% (96.1-97.6%) | 92.9% (82.1-100.0%) |
| linear_probe | 83.1% (81.4-84.8%) | 82.1% (63.3-100.0%) |
| simple_cnn | 91.0% (89.7-92.2%) | 96.4% (88.9-100.0%) |
| resnet18 | 77.6% (75.8-79.4%) | 96.4% (89.7-100.0%) |
| resnet18_ring | 84.8% (83.2-86.3%) | 92.9% (82.8-100.0%) |
| resnet18_s1 | 77.9% (76.0-79.6%) | 96.4% (89.7-100.0%) |
| resnet18_s2 | 80.7% (79.0-82.4%) | 96.4% (89.7-100.0%) |
| resnet18_s3 | 86.4% (84.9-87.8%) | 96.4% (89.7-100.0%) |
| resnet18_ring_s1 | 81.9% (80.3-83.6%) | 96.4% (89.7-100.0%) |
| resnet18_ring_s2 | 86.1% (84.5-87.5%) | 100.0% (100.0-100.0%) |
| resnet18_ring_s3 | 86.7% (85.2-88.1%) | 96.4% (88.5-100.0%) |

Across training seeds:

| Metric | resnet18 (4 seeds) | resnet18_ring (4 seeds) | resnet18_ring minus resnet18 |
|---|---|---|---|
| AUROC, melanoma against benign | 0.690 ± 0.013 (0.677-0.709) | 0.681 ± 0.019 (0.663-0.706) | -0.009 (-0.039 to +0.021) |
| Sensitivity at the validation threshold | 94.2% ± 2.4 (91.3-97.1%) | 98.2% ± 1.4 (97.1-100.0%) | +4.0 (+0.4 to +7.5) points |
| Specificity at the validation threshold | 19.1% ± 4.0 (13.5-22.1%) | 15.0% ± 2.1 (13.2-17.9%) | -4.1 (-10.2 to +1.9) points |
| Benign called malignant, no ring | 80.6% ± 4.1 (77.6-86.4%) | 84.8% ± 2.1 (81.9-86.7%) | +4.2 (-1.9 to +10.3) points |
| Benign called malignant, ringed | 96.4% ± 0.0 (96.4-96.4%) | 96.4% ± 2.9 (92.9-100.0%) | +0.0 (-4.6 to +4.6) points |
