"""Saving results, cross-validation helpers, group metrics and plotting."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

from src import config


def save_table(df, name, index=False):
    """Write a results table to reports/tables/ and return it for display."""
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES_DIR / name, index=index, float_format="%.6f")
    return df


def save_fig(fig, name):
    """Write a figure to reports/figures/."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=150, bbox_inches="tight")


def rate_by(df, column, target=config.TARGET):
    """Count, number of leavers and attrition rate for each value of a column."""
    out = df.groupby(column, observed=True)[target].agg(n="size", leavers="sum", attrition_rate="mean")
    return out.reset_index()


def get_cv():
    """The single CV splitter shared by every model comparison."""
    return StratifiedKFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)


def threshold_metrics(y_true, proba, threshold):
    """Recall, precision and F1 of the positive class at a given threshold."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "recall": recall_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def best_f1_threshold(y_true, proba):
    """Threshold that maximises F1. Call it on out-of-fold TRAIN predictions only."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[np.argmax(f1)])
