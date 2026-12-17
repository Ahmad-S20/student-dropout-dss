"""
STEP 1 - Understand the data (EDA = Exploratory Data Analysis)
Part 1: first look -> size, target classes, missing values, duplicates.
Run:  python 01_eda.py
"""
import matplotlib.pyplot as plt

from src.config import TARGET, COLORS, GREY
from src.data import load_raw
from src.utils import save_fig

raw = load_raw()
print(f"Raw shape: {raw.shape[0]} rows x {raw.shape[1]} columns")

# --- 1. Target classes -----------------------------------------------------------
print("\nOriginal target classes:")
print(raw[TARGET].value_counts())

fig, ax = plt.subplots(figsize=(5, 3))
counts = raw[TARGET].value_counts()
ax.bar(counts.index, counts.values, color=[COLORS[1] if c == "Dropout" else (GREY if c == "Enrolled" else COLORS[0]) for c in counts.index], width=0.6)
for i, v in enumerate(counts.values):
    ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
ax.set_title("Students per outcome")
ax.set_ylabel("Students")
save_fig(fig, "01_class_balance")

# --- 2. Missing values & duplicates -----------------------------------------------
print(f"\nMissing values in total: {int(raw.isna().sum().sum())}")
print(f"Duplicate rows: {int(raw.duplicated().sum())}")

# --- 3. Column types --------------------------------------------------------------
print("\nColumn types:")
print(raw.dtypes.value_counts())
