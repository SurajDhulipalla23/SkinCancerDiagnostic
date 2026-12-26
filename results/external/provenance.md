# Where the training dataset's images come from

Images of the training dataset that are near-identical to an image in a public collection (perceptual hash within 10 of 143 bits).

| Split and class | Images | From ham10000 | From isic2018_task1 | From hiba | Traced |
|---|---|---|---|---|---|
| train malignant | 3935 | 935 | 449 | 0 | 35% |
| train benign | 4284 | 1 | 0 | 0 | 0% |
| val malignant | 656 | 178 | 69 | 0 | 38% |
| val benign | 714 | 0 | 0 | 0 | 0% |
| test malignant | 500 | 0 | 0 | 0 | 0% |
| test benign | 500 | 0 | 1 | 0 | 0% |

| Collection | Melanoma images | In the training dataset | Benign images | In the training dataset |
|---|---|---|---|---|
| ham10000 | 1113 | 1113 | 8061 | 1 |
| isic2018_task1 | 519 | 519 | 2074 | 1 |
| hiba | 194 | 0 | 691 | 0 |

Validation was carved from the training folder, so it holds traced melanomas; the test folder holds none.

| Model | Validation AUROC | Validation AUROC without traced images | Test AUROC | Validation sensitivity, traced melanoma | Validation sensitivity, other melanoma | Test sensitivity |
|---|---|---|---|---|---|---|
| circularity | 0.533 | 0.541 | 0.567 | 96.0% | 94.6% | 94.2% |
| linear_probe | 0.979 | 0.974 | 0.965 | 97.2% | 93.9% | 91.6% |
| simple_cnn | 0.981 | 0.977 | 0.968 | 98.4% | 93.2% | 91.2% |
| resnet18 | 0.990 | 0.987 | 0.981 | 97.6% | 93.6% | 90.6% |
| resnet18_ring | 0.988 | 0.983 | 0.981 | 99.2% | 92.7% | 93.2% |
