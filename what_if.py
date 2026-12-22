"""
What-if tool for the oral defense: change ONE setting and see its effect in seconds.
Uses the training set only (5-fold CV). Nothing is saved, results/ is not touched.

Examples:
  python what_if.py --cost-fn 10                       # a missed dropout costs 10 -> new threshold?
  python what_if.py --threshold 0.3                    # metrics at another threshold
  python what_if.py --k 3                              # KNN with another K
  python what_if.py --depth 12                         # decision tree depth (0 = no limit)
  python what_if.py --drop "Tuition fees up to date"   # final model without one feature
"""
import argparse
import json

import numpy as np
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from src.config import SEED, CV_FOLDS, RESULTS, COST_FN, COST_FP
from src.data import get_split
from src.models import get_models, make_pipeline
from src.utils import save_table  # noqa: F401  (imports the shared warning filter / plot style)

ap = argparse.ArgumentParser(description="Change one setting and see what happens.")
ap.add_argument("--cost-fn", type=float, help=f"cost of a missed dropout (now {COST_FN})")
ap.add_argument("--cost-fp", type=float, help=f"cost of an unnecessary meeting (now {COST_FP})")
ap.add_argument("--threshold", type=float, help="decision threshold to try")
ap.add_argument("--k", type=int, help="number of neighbours for KNN")
ap.add_argument("--depth", type=int, help="max depth of the decision tree (0 = no limit)")
ap.add_argument("--drop", type=str, help="name of one feature to remove")
a = ap.parse_args()
if all(v is None for v in vars(a).values()):
    ap.print_help()
    raise SystemExit

X, _, y, _ = get_split()                       # training data only: the test set stays locked
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
choice = json.loads((RESULTS / "07_final_choice.json").read_text())
best = json.loads((RESULTS / "06_best_params.json").read_text())


def final_model(data):
    return make_pipeline(data, get_models()[choice["model"]].set_params(**choice["params"]))


def cv_scores(pipe, data):
    s = cross_validate(pipe, data, y, cv=cv, scoring=["roc_auc", "f1"], return_train_score=True)
    return s["train_roc_auc"].mean(), s["test_roc_auc"].mean(), s["test_f1"].mean()


def show(label, yv, p, t, cfn, cfp):
    pred = (p >= t).astype(int)
    fn = int(((yv == 1) & (pred == 0)).sum())
    fp = int(((yv == 0) & (pred == 1)).sum())
    print(f"  {label:<24} t={t:.2f}  recall={recall_score(yv, pred):.3f}  "
          f"precision={precision_score(yv, pred, zero_division=0):.3f}  FN={fn:<4} FP={fp:<4} cost={fn * cfn + fp * cfp:.0f}")


# ---- costs / threshold --------------------------------------------------------------
if a.cost_fn is not None or a.cost_fp is not None or a.threshold is not None:
    cfn = a.cost_fn if a.cost_fn is not None else COST_FN
    cfp = a.cost_fp if a.cost_fp is not None else COST_FP
    p = cross_val_predict(final_model(X), X, y, cv=cv, method="predict_proba")[:, 1]
    yv = y.values
    print(f"\n{choice['model']}, out-of-fold scores, costs FN x {cfn:g} + FP x {cfp:g}")
    show("current threshold", yv, p, choice["threshold"], cfn, cfp)
    if a.threshold is not None:
        show("your threshold", yv, p, a.threshold, cfn, cfp)
    else:
        ths = np.round(np.arange(0.05, 0.96, 0.01), 2)
        costs = [(((yv == 1) & (p < t)).sum() * cfn + ((yv == 0) & (p >= t)).sum() * cfp) for t in ths]
        show("best for these costs", yv, p, float(ths[int(np.argmin(costs))]), cfn, cfp)
        print(f"  theory for calibrated scores: C_FP / (C_FP + C_FN) = {cfp / (cfp + cfn):.2f}")

# ---- KNN neighbours -------------------------------------------------------------------
if a.k is not None:
    base = best.get("KNN", {})
    print(f"\nKNN (5-fold CV)          train AUC   CV AUC   CV F1")
    for label, k in [(f"tuned K = {base.get('n_neighbors')}", base.get("n_neighbors")), (f"your K = {a.k}", a.k)]:
        m = get_models()["KNN"].set_params(n_neighbors=k, weights=base.get("weights", "uniform"))
        tr, va, f1 = cv_scores(make_pipeline(X, m), X)
        print(f"  {label:<22} {tr:8.3f} {va:8.3f} {f1:8.3f}")

# ---- tree depth -----------------------------------------------------------------------
if a.depth is not None:
    depth = None if a.depth == 0 else a.depth
    print(f"\nDecision tree (5-fold CV) train AUC   CV AUC   CV F1   gap")
    for label, d in [("depth 5 (curve best)", 5), (f"your depth = {depth}", depth)]:
        m = get_models()["Decision Tree"].set_params(max_depth=d, min_samples_leaf=1)
        tr, va, f1 = cv_scores(make_pipeline(X, m), X)
        print(f"  {label:<23} {tr:8.3f} {va:8.3f} {f1:8.3f} {tr - va:6.3f}")

# ---- drop one feature -----------------------------------------------------------------
if a.drop is not None:
    if a.drop not in X.columns:
        raise SystemExit(f"Unknown feature '{a.drop}'. Choose one of:\n  " + "\n  ".join(X.columns))
    Xd = X.drop(columns=[a.drop])
    print(f"\n{choice['model']} (5-fold CV)   CV AUC   CV F1")
    _, va, f1 = cv_scores(final_model(X), X)
    print(f"  all features              {va:.3f}   {f1:.3f}")
    _, va2, f12 = cv_scores(final_model(Xd), Xd)
    print(f"  without '{a.drop}'  {va2:.3f}   {f12:.3f}   (change {va2 - va:+.3f})")
