"""Preprocessing pipeline + the models we compare."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED
from src.data import column_groups


def make_preprocessor(X, scale=True):
    """
    numeric  -> fill missing with median -> (optional) standardise
    category -> fill missing with most frequent -> one-hot
                (categories seen < 30 times are merged into one "rare" column)

    WHY a Pipeline: when it sits inside cross-validation, the imputer/scaler/encoder
    are fitted ONLY on the training folds, so validation data never leaks into them.
    WHY an imputer although the data has no missing values: the app and the
    robustness test (missing values) need the model to survive empty inputs.
    """
    num, cat = column_groups(X)
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), num), ("cat", cat_pipe, cat)],
        sparse_threshold=0,  # always return a normal dense array
    )


def make_pipeline(X, model, scale=True, extra_steps=None):
    steps = [("prep", make_preprocessor(X, scale))]
    if extra_steps:
        steps += extra_steps
    steps.append(("model", model))
    return Pipeline(steps)


def get_models():
    """Baseline + 6 classifiers with reasonable starting settings."""
    return {
        "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=3000),
        "SVM": SVC(probability=True, random_state=SEED),
    }


# Hyper-parameter grids for GridSearchCV ("model__" = the step name in the pipeline)
PARAM_GRIDS = {
    "KNN": {"model__n_neighbors": [3, 5, 9, 15, 21, 31, 51], "model__weights": ["uniform", "distance"]},
    "Naive Bayes": {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]},
    "Decision Tree": {"model__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
                      "model__min_samples_leaf": [1, 10, 30]},
    "Random Forest": {"model__max_depth": [4, 8, 12, None], "model__min_samples_leaf": [1, 5],
                      "model__max_features": ["sqrt", 0.5]},
    "Logistic Regression": {"model__C": [0.001, 0.01, 0.1, 1, 10]},
    "SVM": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
}

# Models whose predictions depend on distances -> sensitive to scaling
DISTANCE_MODELS = ["KNN", "SVM"]
