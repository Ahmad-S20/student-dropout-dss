| model               | features         |   n_features_used |   roc_auc |    f1 |
|:--------------------|:-----------------|------------------:|----------:|------:|
| Logistic Regression | all (99)         |                99 |     0.932 | 0.849 |
| Logistic Regression | SelectKBest k=10 |                10 |     0.920 | 0.829 |
| Logistic Regression | SelectKBest k=20 |                20 |     0.926 | 0.836 |
| Logistic Regression | PCA 95% variance |                45 |     0.928 | 0.834 |
| KNN                 | all (99)         |                99 |     0.890 | 0.739 |
| KNN                 | SelectKBest k=10 |                10 |     0.907 | 0.805 |
| KNN                 | SelectKBest k=20 |                20 |     0.896 | 0.790 |
| KNN                 | PCA 95% variance |                45 |     0.887 | 0.744 |
| Random Forest       | all (99)         |                99 |     0.929 | 0.837 |
| Random Forest       | SelectKBest k=10 |                10 |     0.915 | 0.831 |
| Random Forest       | SelectKBest k=20 |                20 |     0.920 | 0.834 |
| Random Forest       | PCA 95% variance |                45 |     0.908 | 0.812 |