"""
STEP 2 - Baseline + 6 models with default settings, 5-fold CV on the TRAINING set only.
Run:  python 02_models.py
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import SEED, CV_FOLDS, COLORS
from src.data import get_split
from src.models import get_models, make_pipeline
from src.utils import save_table, save_fig, log_experiment

X_train, X_test, y_train, y_test = get_split()   # X_test is NOT used here
print(f"Train: {len(X_train)} rows  |  Test (locked): {len(X_test)} rows")

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
scoring = {
    "accuracy": "accuracy",
    # zero_division=0: the baseline never predicts "dropout", so precision = 0/0 -> report 0
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}

rows = []
for name, model in get_models().items():
    pipe = make_pipeline(X_train, model)
    s = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True)
    row = {"model": name}
    for m in scoring:
        row[m] = s[f"test_{m}"].mean()
    row["roc_auc_std"] = s["test_roc_auc"].std()
    row["f1_std"] = s["test_f1"].std()
    rows.append(row)
    log_experiment("02 default models", name, {m: row[m] for m in scoring})

table = pd.DataFrame(rows)
print("\nCross-validation results (mean of 5 folds, threshold 0.5):")
save_table(table, "02_model_comparison")

fig, ax = plt.subplots(figsize=(7, 3.5))
t = table.sort_values("roc_auc")
ax.barh(t["model"], t["roc_auc"], xerr=t["roc_auc_std"], capsize=3, error_kw={"elinewidth": 1, "ecolor": "#666666"},
        color=[COLORS[0] if "Baseline" not in m else "#999999" for m in t["model"]], height=0.6)
for i, v in enumerate(t["roc_auc"]):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(0.4, 1.0)
ax.set_xlabel("ROC-AUC (5-fold CV)")
ax.set_title("Default models vs baseline")
save_fig(fig, "02_model_comparison")


# Are the top models really different? Compare the gap with the fold-to-fold variation.
top = table[table.model != "Baseline (majority)"].sort_values("roc_auc", ascending=False).head(3)
gap = top["roc_auc"].iloc[0] - top["roc_auc"].iloc[1]
print(f"\nTop 3: {', '.join(f'{m} {v:.3f}±{s:.3f}' for m, v, s in zip(top.model, top.roc_auc, top.roc_auc_std))}")
print(f"Gap between #1 and #2 = {gap:.3f}  vs  fold std ≈ {top['roc_auc_std'].iloc[0]:.3f}"
      f"  -> {'statistically tied' if gap < top['roc_auc_std'].iloc[0] else 'clear winner'}")
