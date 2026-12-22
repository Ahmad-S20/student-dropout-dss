# Individual contribution statement

| Student | Main responsibilities |
|---|---|
| Ahmad Seif (12217370) | Problem definition and configuration; data loading, target definition and leakage analysis; EDA and data dictionary; KNN from scratch and its verification; Experiments 1 and 2; Streamlit application with input checks and explanations; fold-variation reporting; automated tests; what-if tool; final results |
| Yahya Jaara (12240366) | Preprocessing pipeline and classifiers; baseline model comparison; Experiment 3 (tuning, under/overfitting); Experiment 4 (metrics and threshold); final test evaluation; Experiment 5 (robustness); bootstrap confidence intervals; shared cost function; continuous integration; reproduction script; technical report |
| Both | Design decisions, reproducing the pipeline on both machines, defense preparation |

## Unsuccessful or rejected trials
- Keeping "Enrolled" as class 0: rejected, because unknown outcomes would create wrong labels
- Using 2nd-semester features: strongest feature (AUC 0.892), but future information, so removed as leakage
- KNN on raw features: ROC-AUC 0.838 vs 0.890 scaled
- SVM on raw features: recall 0.420, F1 0.569
- SelectKBest k=10 for Logistic Regression / Random Forest: 0.920 / 0.915 vs 0.932 / 0.929 with all features
- PCA (95% variance): no gain for any model
- Unlimited-depth decision tree: train 1.000, validation 0.807 (overfitting)
- KNN with K=1: train 1.000, validation 0.771 (overfitting)
- Default threshold 0.5: cost 1,192 vs 914 at 0.19

Full log: `results/experiment_log.csv` and `results/06_grid_*.csv`.
