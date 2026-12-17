"""Loading the dataset."""
import pandas as pd

from src.config import DATA_PATH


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
