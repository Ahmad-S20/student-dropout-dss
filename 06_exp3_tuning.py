"""
EXPERIMENT 3 - Hyper-parameter tuning with GridSearchCV + under/overfitting curves.
Run:  python 06_exp3_tuning.py
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold, validation_curve

from src.config import SEED, CV_FOLDS, COLORS, RESULTS
from src.data import get_split
from src.models import get_models, make_pipeline, PARAM_GRIDS
from src.utils import save_table, save_fig, log_experiment

X_train, _, y_train, _ = get_split()
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
models = get_models()

# --- 1. Grid search for every model -----------------------------------------------
rows, best_params = [], {}
for name, grid in PARAM_GRIDS.items():
    gs = GridSearchCV(make_pipeline(X_train, models[name]), grid, cv=cv, scoring="roc_auc",
                      return_train_score=True, n_jobs=-1)
    gs.fit(X_train, y_train)
    i = gs.best_index_
    best_params[name] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    rows.append({"model": name, "best_params": json.dumps(best_params[name]),
                 "train_roc_auc": gs.cv_results_["mean_train_score"][i],
                 "cv_roc_auc": gs.best_score_,
                 "cv_std": gs.cv_results_["std_test_score"][i],
                 "gap (train-cv)": gs.cv_results_["mean_train_score"][i] - gs.best_score_,
                 "combinations_tried": len(gs.cv_results_["params"])})
    log_experiment("06 exp3 tuning", name, {"cv_roc_auc": gs.best_score_}, json.dumps(best_params[name]))
    # every combination is kept -> includes the bad ones (experiment log)
    pd.DataFrame(gs.cv_results_)[["params", "mean_train_score", "mean_test_score"]].to_csv(
        RESULTS / f"06_grid_{name.replace(' ', '_')}.csv", index=False)

table = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
save_table(table, "06_tuning_results")
(RESULTS / "06_best_params.json").write_text(json.dumps(best_params, indent=2, default=str))


# --- 2. Validation curves: show underfitting and overfitting ----------------------
def curve(name, param, values, xlabel, fname, title):
    pipe = make_pipeline(X_train, models[name])
    tr, va = validation_curve(pipe, X_train, y_train, param_name=f"model__{param}", param_range=values,
                              cv=cv, scoring="roc_auc", n_jobs=-1)
    xs = np.arange(len(values))
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(xs, tr.mean(1), "o-", color=COLORS[1], label="training", markersize=4)
    ax.plot(xs, va.mean(1), "o-", color=COLORS[0], label="validation (CV)", markersize=4)
    ax.fill_between(xs, va.mean(1) - va.std(1), va.mean(1) + va.std(1), color=COLORS[0], alpha=0.15)
    best = int(np.argmax(va.mean(1)))
    ax.axvline(best, color="#999999", ls="--", lw=1)
    ax.text(best, ax.get_ylim()[0] + 0.01, f" best = {values[best]}", fontsize=8, color="#666666")
    ax.set_xticks(xs, [str(v) for v in values])
    ax.set_xlabel(xlabel); ax.set_ylabel("ROC-AUC"); ax.set_title(title)
    ax.legend(frameon=False)
    save_fig(fig, fname)
    df = pd.DataFrame({param: [str(v) for v in values], "train": tr.mean(1), "validation": va.mean(1)})
    save_table(df, fname)


curve("Decision Tree", "max_depth", [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, None], "max_depth (tree complexity →)",
      "06_curve_tree_depth", "Decision tree: underfit (left) → overfit (right)")
curve("KNN", "n_neighbors", [1, 3, 5, 9, 15, 25, 51, 101, 201, 401], "K (← complex | simple →)",
      "06_curve_knn_k", "KNN: overfit (small K) → underfit (large K)")
