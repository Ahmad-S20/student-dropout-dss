"""
EXPERIMENT 1 - Raw vs scaled features for distance-based models (KNN, SVM).
Run:  python 04_exp1_scaling.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import SEED, CV_FOLDS, COLORS
from src.data import get_split, column_groups
from src.models import get_models, make_pipeline, DISTANCE_MODELS
from src.utils import save_table, save_fig, log_experiment

X_train, _, y_train, _ = get_split()
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

# Show WHY scaling matters: the ranges are very different
num, _ = column_groups(X_train)
ranges = (X_train[num].max() - X_train[num].min()).sort_values(ascending=False)
print("Largest feature ranges (these dominate the Euclidean distance when raw):")
print(ranges.head(6).round(1).to_string())
print("Smallest:")
print(ranges.tail(4).round(2).to_string())

models = get_models()
models["Logistic Regression (control)"] = models["Logistic Regression"]
rows = []
for name in DISTANCE_MODELS + ["Logistic Regression (control)"]:
    for scale in [False, True]:
        s = cross_validate(make_pipeline(X_train, models[name], scale=scale), X_train, y_train,
                           cv=cv, scoring=["roc_auc", "f1", "recall"])
        row = {"model": name, "features": "scaled" if scale else "raw",
               "roc_auc": s["test_roc_auc"].mean(), "f1": s["test_f1"].mean(), "recall": s["test_recall"].mean()}
        rows.append(row)
        log_experiment("04 exp1 scaling", f"{name} {row['features']}", {k: row[k] for k in ["roc_auc", "f1", "recall"]})

table = pd.DataFrame(rows)
save_table(table, "04_exp1_scaling")

fig, ax = plt.subplots(figsize=(6.5, 3.5))
names = table["model"].unique()
x = np.arange(len(names))
for i, (feat, color) in enumerate([("raw", COLORS[1]), ("scaled", COLORS[0])]):
    vals = table[table.features == feat].set_index("model").loc[names, "f1"]
    ax.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=color, label=feat)
ax.set_xticks(x, names, fontsize=8)
ax.set_ylabel("F1 (5-fold CV)")
ax.set_ylim(0, 1)
ax.legend(frameon=False)
ax.set_title("Experiment 1: raw vs scaled features")
save_fig(fig, "04_exp1_scaling")
