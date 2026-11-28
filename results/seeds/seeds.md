Mean ± standard deviation across training seeds, with the range in brackets. Differences carry a Welch 95% interval; rates differ in percentage points.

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
