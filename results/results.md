Test set: 1000 images, 500 malignant. Brackets are 95% bootstrap intervals, resampling duplicate clusters together.

| Model | AUROC | AUPRC | Sens. at 90% spec. | Spec. at 95% sens. | Sens. / spec. at validation threshold | ECE raw | ECE calibrated |
|---|---|---|---|---|---|---|---|
| circularity | 0.567 (0.531-0.604) | 0.631 (0.586-0.676) | 0.260 (0.214-0.301) | 0.010 (0.002-0.024) | 0.942 / 0.010 | 0.020 | 0.019 |
| linear_probe | 0.965 (0.954-0.975) | 0.973 (0.965-0.981) | 0.916 (0.883-0.939) | 0.758 (0.652-0.860) | 0.916 / 0.898 | 0.027 | 0.031 |
| simple_cnn | 0.968 (0.958-0.977) | 0.975 (0.967-0.982) | 0.910 (0.883-0.935) | 0.794 (0.629-0.858) | 0.912 / 0.894 | 0.048 | 0.034 |
| resnet18 | 0.981 (0.974-0.987) | 0.984 (0.978-0.989) | 0.932 (0.903-0.956) | 0.864 (0.805-0.912) | 0.906 / 0.936 | 0.040 | 0.030 |
| resnet18_ring | 0.981 (0.974-0.987) | 0.984 (0.978-0.989) | 0.944 (0.919-0.965) | 0.888 (0.827-0.933) | 0.932 / 0.918 | 0.035 | 0.021 |

The validation threshold targets 95% sensitivity on the validation split and is applied unchanged to the test set. ECE calibrated is after Platt scaling fitted on validation.
