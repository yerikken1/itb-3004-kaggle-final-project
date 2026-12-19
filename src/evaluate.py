"""Saving results, cross-validation helpers, group metrics and plotting."""
import pandas as pd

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
