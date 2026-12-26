# What the classifier looks at

2143 images with expert lesion outlines (69 melanoma, 2074 benign), after leaving out 450 copies of images the models trained on. 69 of the melanoma images are copies of validation-split images: unseen by the weights, but used for early stopping and the threshold. Brackets are 95% bootstrap intervals.

AUROC when parts of the image are hidden. The last column uses no model: it scores each image by the fraction of the frame its lesion fills.

| Model | Full image | Lesion only | Surroundings only | Lesion area alone |
|---|---|---|---|---|
| simple_cnn | 0.557 (0.491-0.620) | 0.536 (0.468-0.600) | 0.574 (0.514-0.637) | 0.696 (0.635-0.757) |
| resnet18 | 0.686 (0.623-0.745) | 0.697 (0.630-0.757) | 0.453 (0.384-0.524) | 0.696 (0.635-0.757) |
| resnet18_ring | 0.706 (0.644-0.763) | 0.687 (0.621-0.749) | 0.413 (0.337-0.496) | 0.696 (0.635-0.757) |
| resnet18_s1 | 0.707 (0.650-0.763) | 0.648 (0.582-0.711) | 0.522 (0.451-0.589) | 0.696 (0.635-0.757) |
| resnet18_s2 | 0.688 (0.621-0.750) | 0.694 (0.625-0.756) | 0.529 (0.464-0.592) | 0.696 (0.635-0.757) |
| resnet18_s3 | 0.676 (0.609-0.741) | 0.666 (0.597-0.732) | 0.483 (0.414-0.554) | 0.696 (0.635-0.757) |
| resnet18_ring_s1 | 0.686 (0.625-0.743) | 0.680 (0.616-0.743) | 0.478 (0.406-0.555) | 0.696 (0.635-0.757) |
| resnet18_ring_s2 | 0.663 (0.602-0.724) | 0.703 (0.645-0.759) | 0.407 (0.337-0.483) | 0.696 (0.635-0.757) |
| resnet18_ring_s3 | 0.669 (0.610-0.730) | 0.678 (0.615-0.739) | 0.410 (0.342-0.484) | 0.696 (0.635-0.757) |

Benign lesions called malignant, by how much of the frame the lesion fills (quarters split at 4%, 12% and 28% of the image), and when zooming in on the lesion:

| Model | Smallest quarter | Second | Third | Largest quarter | Zoom 1.0 | Zoom 0.8 | Zoom 0.6 |
|---|---|---|---|---|---|---|---|
| simple_cnn | 87.9% | 88.0% | 93.2% | 95.6% | 91.2% | 91.9% | 95.4% |
| resnet18 | 63.0% | 67.8% | 88.2% | 92.9% | 78.0% | 85.3% | 89.4% |
| resnet18_ring | 74.4% | 77.6% | 91.5% | 95.8% | 84.8% | 90.5% | 94.2% |
| resnet18_s1 | 58.2% | 72.0% | 89.2% | 93.8% | 78.3% | 89.2% | 93.8% |
| resnet18_s2 | 67.8% | 72.2% | 89.2% | 94.0% | 80.8% | 89.1% | 93.3% |
| resnet18_s3 | 78.8% | 81.1% | 90.9% | 95.0% | 86.5% | 89.4% | 93.2% |
| resnet18_ring_s1 | 70.7% | 71.2% | 89.4% | 96.1% | 81.9% | 88.9% | 92.0% |
| resnet18_ring_s2 | 74.6% | 79.2% | 93.8% | 97.7% | 86.3% | 92.0% | 94.9% |
| resnet18_ring_s3 | 79.2% | 80.5% | 91.7% | 96.0% | 86.8% | 90.6% | 93.6% |

Grad-CAM for the malignant output. The lesion outline covers 20.5% of the average image; a synthetic ring covers 33.5%.

| Model | Share of the map inside the lesion | Share on an added ring (benign images) | Share on the same region with no ring |
|---|---|---|---|
| resnet18 | 37.9% | 34.5% | 31.6% |
| resnet18_ring | 42.8% | 3.3% | 6.5% |
| resnet18_s1 | 43.1% | 35.3% | 11.1% |
| resnet18_s2 | 42.9% | 31.9% | 15.0% |
| resnet18_s3 | 41.5% | 37.9% | 10.3% |
| resnet18_ring_s1 | 43.2% | 3.2% | 6.8% |
| resnet18_ring_s2 | 45.2% | 3.5% | 9.7% |
| resnet18_ring_s3 | 40.6% | 4.8% | 14.5% |

Across training seeds:

| Metric | resnet18 (4 seeds) | resnet18_ring (4 seeds) | resnet18_ring minus resnet18 |
|---|---|---|---|
| AUROC, full image | 0.689 ± 0.013 (0.676-0.707) | 0.681 ± 0.019 (0.663-0.706) | -0.008 (-0.038 to +0.021) |
| AUROC, lesion only | 0.676 ± 0.023 (0.648-0.697) | 0.687 ± 0.011 (0.678-0.703) | +0.011 (-0.024 to +0.046) |
| AUROC, surroundings only | 0.497 ± 0.035 (0.453-0.529) | 0.427 ± 0.034 (0.407-0.478) | -0.070 (-0.130 to -0.009) |
| Benign called malignant, full image | 80.9% ± 3.9 (78.0-86.5%) | 85.0% ± 2.2 (81.9-86.8%) | +4.1 (-1.8 to +10.0) points |
| Benign called malignant, zoomed to 0.6 | 92.4% ± 2.0 (89.4-93.8%) | 93.7% ± 1.2 (92.0-94.9%) | +1.3 (-1.8 to +4.3) points |
| Grad-CAM share inside the lesion | 41.3% ± 2.4 (37.9-43.1%) | 43.0% ± 1.9 (40.6-45.2%) | +1.6 (-2.2 to +5.4) points |
| Grad-CAM share on an added ring | 34.9% ± 2.5 (31.9-37.9%) | 3.7% ± 0.8 (3.2-4.8%) | -31.2 (-35.0 to -27.3) points |
| Grad-CAM share on the same region, no ring | 17.0% ± 9.9 (10.3-31.6%) | 9.4% ± 3.7 (6.5-14.5%) | -7.6 (-22.6 to +7.4) points |
