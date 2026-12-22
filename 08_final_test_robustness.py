"""
STEP 8 - FINAL evaluation on the locked test set (run this ONCE, after all choices are made),
then EXPERIMENT 5 - robustness on COPIES of the test data, error analysis, and saving the model.
Run:  python 08_final_test_robustness.py      (needs 06 and 07 to have run)
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, accuracy_score)

from src.config import SEED, RESULTS, MODELS_DIR, COLORS, COST_FN, COST_FP
from src.data import get_split, column_groups
from src.models import get_models, make_pipeline
from src.utils import save_table, save_fig, log_experiment, total_cost

X_train, X_test, y_train, y_test = get_split()
choice = json.loads((RESULTS / "07_final_choice.json").read_text())
name, T = choice["model"], choice["threshold"]
models = get_models()

final = make_pipeline(X_train, models[name].set_params(**choice["params"])).fit(X_train, y_train)
baseline = make_pipeline(X_train, models["Baseline (majority)"]).fit(X_train, y_train)


def evaluate(model, X, y, t):
    p = model.predict_proba(X)[:, 1]
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn, "cost": total_cost(y, pred)}


# ---------------- FINAL TEST (the only time the test set is used) -----------------
res = [{"model": f"{name} @ {T}", **evaluate(final, X_test, y_test, T)},
       {"model": f"{name} @ 0.5", **evaluate(final, X_test, y_test, 0.5)},
       {"model": "Baseline (majority)", **evaluate(baseline, X_test, y_test, 0.5)}]
print(f"=== FINAL TEST RESULTS ({len(y_test)} unseen students) ===")
save_table(pd.DataFrame(res), "08_final_test")
log_experiment("08 FINAL TEST", f"{name} t={T}", {k: v for k, v in res[0].items() if k != "model"})


# ---------------- BOOTSTRAP 95% CONFIDENCE INTERVALS (test set) ------------------
# Resample the 726 test students with replacement 1,000 times and recompute the metrics.
rng_b = np.random.default_rng(SEED)
p_t, yt = final.predict_proba(X_test)[:, 1], y_test.values
boot = {"recall": [], "precision": [], "f1": [], "roc_auc": []}
for _ in range(1000):
    idx = rng_b.integers(0, len(yt), len(yt))
    yb, pb = yt[idx], p_t[idx]
    if len(np.unique(yb)) < 2:
        continue
    pred_b = (pb >= T).astype(int)
    boot["recall"].append(recall_score(yb, pred_b))
    boot["precision"].append(precision_score(yb, pred_b, zero_division=0))
    boot["f1"].append(f1_score(yb, pred_b))
    boot["roc_auc"].append(roc_auc_score(yb, pb))
ci = pd.DataFrame([{"metric": k, "value": res[0][k], "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)}
                   for k, v in boot.items()])
print("\n95% bootstrap confidence intervals (1,000 resamples of the test set):")
save_table(ci, "08_bootstrap_ci")

# Calibration: are the scores real probabilities?
p_test = final.predict_proba(X_test)[:, 1]
frac_pos, mean_pred = calibration_curve(y_test, p_test, n_bins=8, strategy="quantile")
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1, label="perfectly calibrated")
ax.plot(mean_pred, frac_pos, "o-", color=COLORS[0], markersize=5, label=name)
ax.set_xlabel("predicted score"); ax.set_ylabel("actual dropout fraction")
ax.set_title("Calibration on the test set"); ax.legend(frameon=False, fontsize=8)
save_fig(fig, "08_calibration")

# ---------------- ERROR ANALYSIS -------------------------------------------------
err = X_test.copy()
err["true"] = y_test.values
err["score"] = p_test
err["pred"] = (p_test >= T).astype(int)
fn_cases = err[(err.true == 1) & (err.pred == 0)].sort_values("score").head(10)
fp_cases = err[(err.true == 0) & (err.pred == 1)].sort_values("score", ascending=False).head(10)
fn_cases.to_csv(RESULTS / "08_worst_false_negatives.csv")
fp_cases.to_csv(RESULTS / "08_worst_false_positives.csv")
key = ["Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)", "Tuition fees up to date",
       "Age at enrollment", "score"]
key = [k for k in key if k in err.columns]
print("\nMissed dropouts the model was most confident about (false negatives):")
print(fn_cases[key].head(5).round(2).to_string())

# ---------------- EXPERIMENT 5: ROBUSTNESS (on copies of the test set) -------------
rng = np.random.default_rng(SEED)
num, _ = column_groups(X_train)
continuous = [c for c in num if X_train[c].nunique() > 10]
rows = [{"test": "clean test set", "level": "-", **evaluate(final, X_test, y_test, T)}]

# (a) missing values: blank out a % of ALL cells (imputer fills them with training median/mode)
for frac in [0.1, 0.2, 0.4]:
    Xc = X_test.copy().astype(float)
    mask = rng.random(Xc.shape) < frac
    Xc = Xc.mask(mask)
    rows.append({"test": "missing values", "level": f"{int(frac*100)}% of cells", **evaluate(final, Xc, y_test, T)})

# (b) noise: add Gaussian noise to continuous columns, size = level x training std
std = X_train[continuous].std()
for lvl in [0.1, 0.3, 0.5, 1.0]:
    Xc = X_test.copy()
    Xc[continuous] = Xc[continuous] + rng.normal(0, 1, Xc[continuous].shape) * (std.values * lvl)
    rows.append({"test": "gaussian noise", "level": f"{lvl} x std", **evaluate(final, Xc, y_test, T)})

# (c) distribution change: sub-populations that differ from the "typical" student
groups = {
    "age <= 20": X_test["Age at enrollment"] <= 20,
    "age > 25 (mature students)": X_test["Age at enrollment"] > 25,
}
if "Daytime/evening attendance" in X_test:
    groups["evening attendance"] = X_test["Daytime/evening attendance"] == 0
if "Scholarship holder" in X_test:
    groups["scholarship holders"] = X_test["Scholarship holder"] == 1
for g, m in groups.items():
    if m.sum() >= 20 and y_test[m].nunique() == 2:
        rows.append({"test": "sub-population", "level": f"{g} (n={int(m.sum())})", **evaluate(final, X_test[m], y_test[m], T)})

# (d) shift: everybody's 1st-semester grade drops by 2 points (e.g. a harder exam year)
c = "Curricular units 1st sem (grade)"
if c in X_test:
    Xc = X_test.copy(); Xc[c] = (Xc[c] - 2).clip(lower=0)
    rows.append({"test": "shift", "level": "1st sem grade - 2", **evaluate(final, Xc, y_test, T)})

rob = pd.DataFrame(rows)[["test", "level", "recall", "precision", "f1", "roc_auc", "cost"]]
print("\n=== Experiment 5: robustness ===")
save_table(rob, "08_robustness")
for r in rows[1:]:
    log_experiment("08 exp5 robustness", f"{r['test']} {r['level']}", {"f1": r["f1"], "recall": r["recall"]})

fig, ax = plt.subplots(figsize=(7.5, 4))
labels = [f"{a}: {b}" if b != "-" else a for a, b in zip(rob["test"], rob["level"])]
ax.barh(labels[::-1], rob["f1"][::-1], color=[COLORS[0] if t == "clean test set" else COLORS[2] for t in rob["test"][::-1]], height=0.6)
ax.axvline(rob["f1"].iloc[0], color="#999999", ls="--", lw=1)
ax.set_xlabel("F1 on test copy"); ax.set_xlim(0, 1)
ax.tick_params(axis="y", labelsize=8)
ax.set_title("Experiment 5: robustness")
save_fig(fig, "08_robustness")

# ---------------- SAVE FOR THE APP -------------------------------------------------
num, cat = column_groups(X_train)
bundle = {
    "model": final, "model_name": name, "threshold": T, "features": list(X_train.columns),
    "defaults": {c: (float(X_train[c].median()) if c in num else int(X_train[c].mode()[0])) for c in X_train.columns},
    "categories": {c: sorted(int(v) for v in X_train[c].unique()) for c in cat},
    "ranges": {c: (float(X_train[c].min()), float(X_train[c].max())) for c in num},
    "binary": [c for c in num if X_train[c].nunique() == 2],
    "test_metrics": res[0],
    "examples": X_test.sample(30, random_state=SEED).to_dict("records"),
    "example_labels": y_test.loc[X_test.sample(30, random_state=SEED).index].tolist(),
}
joblib.dump(bundle, MODELS_DIR / "final_model.joblib")
print(f"\nSaved models/final_model.joblib  ({name}, threshold {T})")
