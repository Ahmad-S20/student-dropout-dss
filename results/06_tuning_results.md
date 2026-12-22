| model               | best_params                                                   |   train_roc_auc |   cv_roc_auc |   cv_std |   gap (train-cv) |   combinations_tried |
|:--------------------|:--------------------------------------------------------------|----------------:|-------------:|---------:|-----------------:|---------------------:|
| Logistic Regression | {"C": 1}                                                      |           0.948 |        0.932 |    0.004 |            0.016 |                    5 |
| SVM                 | {"C": 1, "gamma": 0.01}                                       |           0.945 |        0.930 |    0.008 |            0.015 |                    9 |
| Random Forest       | {"max_depth": 12, "max_features": 0.5, "min_samples_leaf": 1} |           0.998 |        0.930 |    0.009 |            0.069 |                   16 |
| Decision Tree       | {"max_depth": 8, "min_samples_leaf": 30}                      |           0.936 |        0.902 |    0.011 |            0.035 |                   24 |
| KNN                 | {"n_neighbors": 31, "weights": "distance"}                    |           1.000 |        0.897 |    0.005 |            0.103 |                   14 |
| Naive Bayes         | {"var_smoothing": 0.1}                                        |           0.881 |        0.873 |    0.016 |            0.008 |                    5 |