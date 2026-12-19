"""Loading and cleaning of the IBM HR attrition data."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_raw(path=config.DATA_PATH):
    """Read the CSV exactly as downloaded from Kaggle."""
    if not path.exists():
        raise FileNotFoundError(
            "Dataset not found: put WA_Fn-UseC_-HR-Employee-Attrition.csv into data/ "
            "(see PROJECT.md, reproduction steps)."
        )
    return pd.read_csv(path)


def clean(df):
    """Drop constant and ID columns and encode the target (Yes=1, No=0)."""
    out = df.drop(columns=config.CONSTANT_COLS + config.ID_COLS)
    out[config.TARGET] = out[config.TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return out


def get_xy(df):
    """Split a cleaned frame into features and target."""
    return df.drop(columns=config.TARGET), df[config.TARGET]


def split(X, y):
    """Stratified train/test split, created once and reused everywhere."""
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
