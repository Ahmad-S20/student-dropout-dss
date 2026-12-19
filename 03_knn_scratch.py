"""
STEP 3 - Our NumPy KNN vs scikit-learn's KNN on the SAME inputs.
Uses a validation split carved out of the training set (test set stays locked).
Run:  python 03_knn_scratch.py          (optional: python 03_knn_scratch.py 7   -> K=7)
"""
import sys
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from src.config import SEED
from src.data import get_split
from src.knn_scratch import KNNScratch
from src.models import make_preprocessor
from src.utils import log_experiment

K = int(sys.argv[1]) if len(sys.argv) > 1 else 15

X_train, X_test, y_train, y_test = get_split()
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED)

# Same preprocessing for both models, fitted on X_tr only
prep = make_preprocessor(X_tr, scale=True).fit(X_tr)
A_tr, A_val = prep.transform(X_tr), prep.transform(X_val)

t0 = time.time(); ours = KNNScratch(n_neighbors=K).fit(A_tr, y_tr.values)
p_ours = ours.predict_proba(A_val)[:, 1]; pred_ours = ours.predict(A_val); t_ours = time.time() - t0

t0 = time.time()
lib = KNeighborsClassifier(n_neighbors=K, algorithm="brute").fit(A_tr, y_tr.values)
p_lib = lib.predict_proba(A_val)[:, 1]; pred_lib = lib.predict(A_val); t_lib = time.time() - t0

print(f"K = {K}, validation rows = {len(y_val)}, features after preprocessing = {A_tr.shape[1]}")
print(f"{'':22s}{'scratch':>10s}{'sklearn':>10s}")
for name, f in [("accuracy", accuracy_score), ("F1", f1_score)]:
    print(f"{name:22s}{f(y_val, pred_ours):10.4f}{f(y_val, pred_lib):10.4f}")
print(f"{'ROC-AUC':22s}{roc_auc_score(y_val, p_ours):10.4f}{roc_auc_score(y_val, p_lib):10.4f}")
print(f"{'time (s)':22s}{t_ours:10.3f}{t_lib:10.3f}")
agree = (pred_ours == pred_lib).mean()
max_diff = np.abs(p_ours - p_lib).max()
print(f"\nSame predicted class on {agree:.2%} of validation rows")
print(f"Largest difference in score: {max_diff:.6f}")
print("VERIFIED: identical to scikit-learn" if agree == 1 and max_diff < 1e-9
      else "Small differences come from ties in distance (equal distances ordered differently).")
log_experiment("03 KNN scratch vs sklearn", f"K={K}", {"agreement": agree, "max_score_diff": max_diff,
               "auc_scratch": roc_auc_score(y_val, p_ours), "auc_sklearn": roc_auc_score(y_val, p_lib)})

# Trace one prediction (practice for the oral defense)
print("\n--- Trace of validation student #0 ---")
ours.explain(A_val[0])
print(f"True label: {y_val.iloc[0]}")

# Tiny hand-checkable example
print("\n--- Toy example you can do on paper ---")
toy_X = np.array([[1, 1], [2, 1], [4, 4], [5, 4], [5, 5]])
toy_y = np.array([0, 0, 1, 1, 1])
KNNScratch(n_neighbors=3).fit(toy_X, toy_y).explain([2, 2])
