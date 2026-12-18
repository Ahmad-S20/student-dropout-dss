"""
All project settings live here, so every script uses the SAME choices.
Change a value here once -> every script picks it up.
This file grows with the project: we add a setting when we discover we need it.
"""
from pathlib import Path

# ---- Reproducibility --------------------------------------------------------
# WHY: random splits, random forests, CV folds all use randomness.
# Fixing the seed means running the code twice gives the exact same numbers.
SEED = 42

# ---- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "data.csv"
RESULTS = ROOT / "results"
MODELS_DIR = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# ---- Problem definition ------------------------------------------------------
# Decision: at the END OF THE 1ST SEMESTER, should an advisor contact this
# student for early support?  Positive class (1) = student will drop out.
TARGET = "Target"
POSITIVE_LABEL = "Dropout"

# ---- Cost of errors (used to choose the decision threshold) -----------------
# FN = we miss a student who then drops out  -> very costly (student lost)
# FP = advisor meets a student who was fine  -> cheap (one extra meeting)
COST_FN = 5
COST_FP = 1

# ---- Evaluation --------------------------------------------------------------
TEST_SIZE = 0.20   # 20% locked away as the final test set
CV_FOLDS = 5       # 5-fold stratified cross-validation on the training set


# Integer-coded columns whose numbers are CATEGORIES, not amounts
# (e.g. Course 9119 is not "bigger" than Course 171). They get one-hot encoded.
CATEGORICAL = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

# Chart colours (colour-blind-safe palette), used by every plot
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#666666"

# "Enrolled" students have no final outcome yet (we don't know if they will
# graduate or drop out), so we remove them instead of guessing a label.
DROP_LABELS = ["Enrolled"]


# Leakage: 2nd-semester columns do not exist yet at decision time
# (end of 1st semester), so using them would be cheating.
LEAKAGE_PATTERNS = ["2nd sem"]
