"""Loading the dataset, building the binary target, and the fixed train/test split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (DATA_PATH, TARGET, POSITIVE_LABEL, DROP_LABELS,
                        LEAKAGE_PATTERNS, CATEGORICAL, SEED, TEST_SIZE)


def load_raw(path=DATA_PATH):
    """Read the original UCI file (semicolon separated)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download it from https://archive.ics.uci.edu/dataset/697 and put data.csv in the data/ folder.")
    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:     # some copies use commas if panda found only 1 column that is wrong
        df = pd.read_csv(path)
    df.columns = df.columns.str.strip()  # clean the column names
    return df

def leakage_columns(columns):
    """Columns that contain future information (e.g. '2nd sem')."""
    return [c for c in columns if any(p in c for p in LEAKAGE_PATTERNS)]

def prepare(df):
    """Raw table -> (X, y) for our binary decision."""
    df = df[~df[TARGET].isin(DROP_LABELS)].copy()
    y = (df[TARGET] == POSITIVE_LABEL).astype(int)
    X = df.drop(columns=[TARGET] + leakage_columns(df.columns))
    return X, y


def get_split():
    """The ONE fixed stratified split used by every script.

    stratify=y keeps the dropout ratio identical in train and test.
    random_state=SEED makes it the same split every run.
    The test part must NOT be used until the final evaluation.
    """
    X, y = prepare(load_raw())
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)



def column_groups(X):
    """Split column names into numeric and categorical lists."""
    cat = [c for c in CATEGORICAL if c in X.columns]
    num = [c for c in X.columns if c not in cat]
    return num, cat
