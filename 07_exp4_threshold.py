"""
EXPERIMENT 4 - Precision / recall / F1 / ROC-AUC / confusion matrices for the tuned models,
then choose the decision threshold from the COST of errors, using validation (out-of-fold) predictions.
Run:  python 07_exp4_threshold.py      (needs 06 to have run)
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import SEED, CV_FOLDS, COLORS, RESULTS, COST_FN, COST_FP
from src.data import get_split
from src.models import get_models, make_pipeline
from src.utils import save_table, save_fig, log_experiment

X_train, _, y_train, _ = get_split()
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
best_params = json.loads((RESULTS / "06_best_params.json").read_text())
models = get_models()


def tuned(name):
    return make_pipeline(X_train, models[name].set_params(**best_params.get(name, {})))


# Out-of-fold probabilities: every training row is scored by a model that did NOT see it.
names = ["Baseline (majority)"] + list(best_params)
oof = {n: cross_val_predict(tuned(n), X_train, y_train, cv=cv, method="predict_proba")[:, 1] for n in names}


def cost(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return fn * COST_FN + fp * COST_FP


rows = []
for n, p in oof.items():
    pred = (p >= 0.5).astype(int)
    rows.append({"model": n, "precision": precision_score(y_train, pred, zero_division=0),
                 "recall": recall_score(y_train, pred), "f1": f1_score(y_train, pred),
                 "roc_auc": roc_auc_score(y_train, p), "cost@0.5": cost(y_train, pred)})
table = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
print("Tuned models, out-of-fold, threshold 0.5:")
save_table(table, "07_metrics_tuned")

# Confusion matrices
fig, axes = plt.subplots(2, 4, figsize=(12, 5.6))
for ax, n in zip(axes.ravel(), names):
    cm = confusion_matrix(y_train, (oof[n] >= 0.5).astype(int))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "#191919")
    ax.set_title(n, fontsize=9); ax.grid(False)
    ax.set_xticks([0, 1], ["Grad", "Drop"]); ax.set_yticks([0, 1], ["Grad", "Drop"])
    ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("true", fontsize=8)
for ax in axes.ravel()[len(names):]:
    ax.axis("off")
save_fig(fig, "07_confusion_matrices")

# ROC curves
fig, ax = plt.subplots(figsize=(5, 4.5))
for (n, p), c in zip([(k, v) for k, v in oof.items() if "Baseline" not in k], COLORS):
    fpr, tpr, _ = roc_curve(y_train, p)
    ax.plot(fpr, tpr, color=c, lw=1.6, label=f"{n} ({roc_auc_score(y_train, p):.3f})")
ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1, label="random")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves (out-of-fold)"); ax.legend(frameon=False, fontsize=7)
save_fig(fig, "07_roc_curves")

# --- Choose the final model: best CV ROC-AUC from tuning (threshold-independent) -----
tuning = pd.read_csv(RESULTS / "06_tuning_results.csv")
final_name = tuning.sort_values("cv_roc_auc", ascending=False)["model"].iloc[0]
p = oof[final_name]

# --- Threshold sweep: total cost = FN*COST_FN + FP*COST_FP ------------------------
ths = np.round(np.arange(0.05, 0.96, 0.01), 2)
costs = np.array([cost(y_train, (p >= t).astype(int)) for t in ths])
best_t = float(ths[np.argmin(costs)])
sweep = pd.DataFrame({"threshold": ths, "cost": costs,
                      "precision": [precision_score(y_train, (p >= t).astype(int), zero_division=0) for t in ths],
                      "recall": [recall_score(y_train, (p >= t).astype(int)) for t in ths]})
sweep.to_csv(RESULTS / "07_threshold_sweep.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(ths, costs, color=COLORS[0])
ax[0].axvline(best_t, color="#999999", ls="--", lw=1)
ax[0].axvline(0.5, color=COLORS[1], ls=":", lw=1)
ax[0].text(best_t, costs.max(), f" chosen {best_t:.2f}", fontsize=8, va="top", color="#666666")
ax[0].text(0.5, costs.max() * 0.9, " default 0.50", fontsize=8, va="top", color="#666666")
ax[0].set_xlabel("threshold"); ax[0].set_ylabel(f"total cost (FN×{COST_FN} + FP×{COST_FP})")
ax[0].set_title(f"{final_name}: cost vs threshold")
ax[1].plot(ths, sweep["precision"], color=COLORS[2], label="precision")
ax[1].plot(ths, sweep["recall"], color=COLORS[1], label="recall")
ax[1].axvline(best_t, color="#999999", ls="--", lw=1)
ax[1].set_xlabel("threshold"); ax[1].set_ylim(0, 1.02); ax[1].legend(frameon=False)
ax[1].set_title("Precision / recall trade-off")
save_fig(fig, "07_threshold_choice")

compare = []
for t in [0.5, best_t]:
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_train, pred).ravel()
    compare.append({"threshold": t, "precision": precision_score(y_train, pred), "recall": recall_score(y_train, pred),
                    "f1": f1_score(y_train, pred), "FN (missed dropouts)": fn, "FP (extra meetings)": fp,
                    "cost": cost(y_train, pred)})
print(f"\nFinal model: {final_name}   chosen threshold: {best_t}")
save_table(pd.DataFrame(compare), "07_threshold_compare")
log_experiment("07 exp4 threshold", final_name, {"threshold": best_t, "cost_at_0.5": compare[0]["cost"],
               "cost_at_best": compare[1]["cost"]})

(RESULTS / "07_final_choice.json").write_text(json.dumps(
    {"model": final_name, "params": best_params[final_name], "threshold": best_t,
     "cost_fn": COST_FN, "cost_fp": COST_FP}, indent=2, default=str))
print("Saved results/07_final_choice.json")