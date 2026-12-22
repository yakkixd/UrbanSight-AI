import numpy as np
import pandas as pd


def rank_summary(values, value):
    """Rank of `value` among `values` (1 = highest) plus the share of districts it exceeds.

    Missing values are ignored. Returns None when `value` itself is missing.
    """
    series = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if series.empty or value is None or pd.isna(value):
        return None
    total = int(series.size)
    higher = int((series > value).sum())
    lower = int((series < value).sum())
    return {
        "rank": higher + 1,
        "total": total,
        "percent_lower": 100.0 * lower / total,
    }
