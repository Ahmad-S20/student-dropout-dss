"""
STEP 1 - Understand the data (EDA = Exploratory Data Analysis)
Checks the brief asks for: missing values, outliers, class imbalance, leakage.
Run:  python 01_eda.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from src.config import TARGET, COLORS, GREY
from src.data import load_raw, prepare, leakage_columns, column_groups
from src.utils import save_table, save_fig

raw = load_raw()
print(f"Raw shape: {raw.shape[0]} rows x {raw.shape[1]} columns")

# --- 1. Target classes -----------------------------------------------------------
print("\nOriginal target classes:")
print(raw[TARGET].value_counts())

X, y = prepare(raw)
print(f"\nAfter removing 'Enrolled' and 2nd-semester columns: {X.shape[0]} rows, {X.shape[1]} features")
print(f"Dropout rate (positive class): {y.mean():.1%}")

fig, ax = plt.subplots(figsize=(5, 3))
counts = raw[TARGET].value_counts()
ax.bar(counts.index, counts.values, color=[COLORS[1] if c == "Dropout" else (GREY if c == "Enrolled" else COLORS[0]) for c in counts.index], width=0.6)
for i, v in enumerate(counts.values):
    ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
ax.set_title("Students per outcome (Enrolled is removed)")
ax.set_ylabel("Students")
save_fig(fig, "01_class_balance")

# --- 2. Missing values & duplicates -----------------------------------------------
print(f"\nMissing values in total: {int(raw.isna().sum().sum())}")
print(f"Duplicate rows: {int(raw.duplicated().sum())}")

# --- 3. Outliers (IQR rule) on continuous columns ---------------------------------
num, cat = column_groups(X)
continuous = [c for c in num if X[c].nunique() > 10]
rows = []
for c in continuous:
    q1, q3 = X[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((X[c] < q1 - 1.5 * iqr) | (X[c] > q3 + 1.5 * iqr)).sum())
    rows.append({"feature": c, "min": X[c].min(), "median": X[c].median(), "max": X[c].max(), "outliers_IQR": n_out})
print("\nOutliers (values outside 1.5 x IQR):")
save_table(pd.DataFrame(rows), "01_outliers")

# --- 4. Leakage check: how well does EACH feature alone separate the classes? -----
# A single feature with ROC-AUC near 1.0 is suspicious (it may contain the answer).
raw_bin = raw[~raw[TARGET].isin(["Enrolled"])]
y_all = (raw_bin[TARGET] == "Dropout").astype(int)
rows = []
for c in raw_bin.columns.drop(TARGET):
    auc = roc_auc_score(y_all, raw_bin[c])
    rows.append({"feature": c, "single_feature_AUC": max(auc, 1 - auc),
                 "status": "REMOVED (2nd sem = future info)" if c in leakage_columns([c]) else "kept"})
leak = pd.DataFrame(rows).sort_values("single_feature_AUC", ascending=False)
print("\nSingle-feature ROC-AUC (top 12):")
save_table(leak.head(12), "01_leakage_check")

# --- 5. Feature vs target: dropout rate for some key features ---------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, c in zip(axes, ["Tuition fees up to date", "Scholarship holder", "Debtor"]):
    rate = y.groupby(X[c]).mean()
    ax.bar([f"{c.split()[0]}={int(k)}" for k in rate.index], rate.values, color=COLORS[0], width=0.6)
    ax.set_title(c, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Dropout rate")
save_fig(fig, "01_dropout_rate_by_feature")

fig, ax = plt.subplots(figsize=(6, 3.5))
c = "Curricular units 1st sem (approved)"
for label, color, name in [(0, COLORS[0], "Graduate"), (1, COLORS[1], "Dropout")]:
    ax.hist(X.loc[y == label, c], bins=range(0, 27), alpha=0.6, color=color, label=name)
ax.set_xlabel(c)
ax.set_ylabel("Students")
ax.legend(frameon=False)
ax.set_title("1st-semester approved units: strongest signal")
save_fig(fig, "01_approved_units_hist")

# --- 6. Data dictionary skeleton (types + ranges) ---------------------------------
dd = pd.DataFrame({
    "feature": X.columns,
    "type": ["categorical (code)" if c in cat else ("binary" if X[c].nunique() == 2 else "numeric") for c in X.columns],
    "n_unique": [X[c].nunique() for c in X.columns],
    "min": [X[c].min() for c in X.columns],
    "max": [X[c].max() for c in X.columns],
})
dd.to_csv("results/01_data_dictionary_auto.csv", index=False)
print("\nSaved results/01_data_dictionary_auto.csv")
