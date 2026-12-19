"""
EXPERIMENT 2 - All features vs a selected subset (SelectKBest, mutual information) vs PCA.
Selection / PCA sit INSIDE the pipeline -> fitted on training folds only (no leakage).
Run:  python 05_exp2_features.py
"""
from functools import partial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import SEED, CV_FOLDS, COLORS
from src.data import get_split
from src.models import get_models, make_pipeline, make_preprocessor
from src.utils import save_table, save_fig, log_experiment

X_train, _, y_train, _ = get_split()
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
mi = partial(mutual_info_classif, random_state=SEED)

n_all = make_preprocessor(X_train).fit_transform(X_train).shape[1]
settings = {
    f"all ({n_all})": None,
    "SelectKBest k=10": [("select", SelectKBest(mi, k=10))],
    "SelectKBest k=20": [("select", SelectKBest(mi, k=20))],
    "PCA 95% variance": [("pca", PCA(n_components=0.95, random_state=SEED))],
}

models = get_models()
rows = []
for name in ["Logistic Regression", "KNN", "Random Forest"]:
    for setting, extra in settings.items():
        s = cross_validate(make_pipeline(X_train, models[name], extra_steps=extra), X_train, y_train,
                           cv=cv, scoring=["roc_auc", "f1"], return_estimator=True)
        est = s["estimator"][0]
        n_used = (est.named_steps["pca"].n_components_ if "pca" in est.named_steps
                  else est.named_steps["select"].k if "select" in est.named_steps else n_all)
        row = {"model": name, "features": setting, "n_features_used": int(n_used),
               "roc_auc": s["test_roc_auc"].mean(), "f1": s["test_f1"].mean()}
        rows.append(row)
        log_experiment("05 exp2 features", f"{name} | {setting}", {"roc_auc": row["roc_auc"], "f1": row["f1"]})

table = pd.DataFrame(rows)
save_table(table, "05_exp2_features")

# Which features does mutual information rank highest? (fitted on the training set, for the report)
prep = make_preprocessor(X_train).fit(X_train)
A = prep.transform(X_train)
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
scores = mi(A, y_train)
top = pd.DataFrame({"feature": names, "mutual_information": scores}).sort_values("mutual_information", ascending=False)
print("\nTop 10 features by mutual information:")
save_table(top.head(10), "05_top_features_mi")

fig, ax = plt.subplots(figsize=(7, 4))
models_ = table["model"].unique()
x = np.arange(len(models_))
for i, (setting, color) in enumerate(zip(settings, COLORS)):
    vals = table[table.features == setting].set_index("model").loc[models_, "roc_auc"]
    ax.bar(x + (i - 1.5) * 0.2, vals, width=0.19, color=color, label=setting)
ax.set_xticks(x, models_)
ax.set_ylim(0.5, 1)
ax.set_ylabel("ROC-AUC (5-fold CV)")
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
ax.set_title("Experiment 2: all features vs selection vs PCA")
save_fig(fig, "05_exp2_features")
