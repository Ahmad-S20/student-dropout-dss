"""
STEP 1 - Understand the data (EDA = Exploratory Data Analysis)
Part 1: first look -> size, target classes, missing values, duplicates.
Part 2: binary target (Dropout vs Graduate, Enrolled removed).
Part 3: leakage check (which features carry future information?).
Run:  python 01_eda.py
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from src.config import TARGET, COLORS, GREY
from src.data import load_raw, prepare, leakage_columns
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

# --- 3. Leakage check: how well does EACH feature alone separate the classes? -----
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
