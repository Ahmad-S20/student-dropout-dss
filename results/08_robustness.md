| test           | level                              |   recall |   precision |    f1 |   roc_auc |   cost |
|:---------------|:-----------------------------------|---------:|------------:|------:|----------:|-------:|
| clean test set | -                                  |    0.937 |       0.698 | 0.800 |     0.950 |    205 |
| missing values | 10% of cells                       |    0.923 |       0.665 | 0.773 |     0.913 |    242 |
| missing values | 20% of cells                       |    0.887 |       0.624 | 0.733 |     0.893 |    312 |
| missing values | 40% of cells                       |    0.856 |       0.599 | 0.704 |     0.840 |    368 |
| gaussian noise | 0.1 x std                          |    0.937 |       0.680 | 0.788 |     0.947 |    215 |
| gaussian noise | 0.3 x std                          |    0.919 |       0.656 | 0.765 |     0.932 |    252 |
| gaussian noise | 0.5 x std                          |    0.884 |       0.602 | 0.716 |     0.895 |    331 |
| gaussian noise | 1.0 x std                          |    0.849 |       0.578 | 0.688 |     0.832 |    391 |
| sub-population | age <= 20 (n=422)                  |    0.903 |       0.576 | 0.703 |     0.928 |    130 |
| sub-population | age > 25 (mature students) (n=174) |    0.974 |       0.863 | 0.915 |     0.966 |     33 |
| sub-population | evening attendance (n=76)          |    0.974 |       0.776 | 0.864 |     0.977 |     16 |
| sub-population | scholarship holders (n=174)        |    0.923 |       0.558 | 0.696 |     0.926 |     29 |
| shift          | 1st sem grade - 2                  |    0.947 |       0.676 | 0.789 |     0.951 |    204 |