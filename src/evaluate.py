"""Saving results, cross-validation helpers, group metrics and plotting."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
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


def fold_scores(pipeline, X, y, thresholds=None):
    """Fit on each training fold and score the matching validation fold.

    `thresholds` maps a column suffix to a decision threshold.
    """
    thresholds = thresholds or {"0.5": 0.5}
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(get_cv().split(X, y), start=1):
        model = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[valid_idx])[:, 1]
        y_valid = y.iloc[valid_idx]
        row = {
            "fold": fold,
            "roc_auc": roc_auc_score(y_valid, proba),
            "pr_auc": average_precision_score(y_valid, proba),
        }
        for suffix, threshold in thresholds.items():
            for metric, value in threshold_metrics(y_valid, proba, threshold).items():
                row[f"{metric}@{suffix}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(folds, by):
    """Mean, std, min and max of every metric over folds."""
    metrics = [c for c in folds.columns if c not in by + ["fold"]]
    out = folds.groupby(by, sort=False)[metrics].agg(["mean", "std", "min", "max"])
    out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
    return out.reset_index()


def group_metrics(y_true, proba, threshold, groups, group_name):
    """Test errors per group: size, positives, ROC-AUC, recall and false positive rate."""
    frame = pd.DataFrame(
        {"y": np.asarray(y_true), "p": np.asarray(proba), "g": np.asarray(groups)}
    )
    rows = []
    for value, part in frame.groupby("g", sort=False):
        pred = part["p"] >= threshold
        positives = int(part["y"].sum())
        negatives = len(part) - positives
        both = positives > 0 and negatives > 0
        rows.append(
            {
                "grouping": group_name,
                "group": value,
                "n": len(part),
                "positives": positives,
                "roc_auc": roc_auc_score(part["y"], part["p"]) if both else np.nan,
                "roc_auc_note": "" if both else "N/A: only one class in group",
                "recall": float(pred[part["y"] == 1].mean()) if positives else np.nan,
                "false_positive_rate": float(pred[part["y"] == 0].mean()) if negatives else np.nan,
            }
        )
    return pd.DataFrame(rows)
