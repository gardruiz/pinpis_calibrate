"""
Empirical p-value calculations for pinpis-calibrate.

The functions here compare an observed gene-level dN/dS or piN/piS value
against a matched neutral null distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PValueResult:
    """
    Result of comparing one observed value to one neutral null distribution.
    """

    p_value: float | None
    percentile: float | None
    p_low: float | None
    p_high: float | None
    n_null_simulations: int
    warning: str = ""


def empirical_pvalue(
    observed: float,
    null_values: pd.Series | list[float],
    *,
    correction: bool = True,
) -> PValueResult:
    """
    Calculate empirical two-tailed p-value and percentile.

    Parameters
    ----------
    observed:
        Observed gene-level dN/dS or piN/piS value.
    null_values:
        Neutral null values from the matched variant-site bin.
    correction:
        If True, use finite-simulation correction:
            p_low  = (count(null <= observed) + 1) / (n + 1)
            p_high = (count(null >= observed) + 1) / (n + 1)

    Returns
    -------
    PValueResult
        p_value, percentile, p_low, p_high, n_null_simulations, warning.
    """

    warning = ""

    if observed is None or pd.isna(observed):
        return PValueResult(
            p_value=None,
            percentile=None,
            p_low=None,
            p_high=None,
            n_null_simulations=0,
            warning="observed dN/dS is missing; no p-value calculated.",
        )

    try:
        x = float(observed)
    except Exception:
        return PValueResult(
            p_value=None,
            percentile=None,
            p_low=None,
            p_high=None,
            n_null_simulations=0,
            warning=f"observed dN/dS={observed!r} is not numeric; no p-value calculated.",
        )

    if not math.isfinite(x):
        return PValueResult(
            p_value=None,
            percentile=None,
            p_low=None,
            p_high=None,
            n_null_simulations=0,
            warning=f"observed dN/dS={x!r} is not finite; no p-value calculated.",
        )

    if x < 0:
        return PValueResult(
            p_value=None,
            percentile=None,
            p_low=None,
            p_high=None,
            n_null_simulations=0,
            warning=f"observed dN/dS={x} is negative; no p-value calculated.",
        )

    null = pd.Series(null_values, dtype="float64").dropna()
    null = null[null.map(math.isfinite)]
    n = int(len(null))

    if n == 0:
        return PValueResult(
            p_value=None,
            percentile=None,
            p_low=None,
            p_high=None,
            n_null_simulations=0,
            warning="matched null bin has no simulations; no p-value calculated.",
        )

    count_low = int((null <= x).sum())
    count_high = int((null >= x).sum())

    if correction:
        p_low = (count_low + 1) / (n + 1)
        p_high = (count_high + 1) / (n + 1)
    else:
        p_low = count_low / n
        p_high = count_high / n

    p_value = min(1.0, 2.0 * min(p_low, p_high))
    percentile = 100.0 * p_low

    return PValueResult(
        p_value=float(p_value),
        percentile=float(percentile),
        p_low=float(p_low),
        p_high=float(p_high),
        n_null_simulations=n,
        warning=warning,
    )


def support_warning(
    n_null_simulations: int,
    *,
    min_simulations_per_bin: int = 1000,
    preferred_simulations_per_bin: int = 2500,
) -> str:
    """
    Return a warning string based on null-bin simulation support.
    """

    n = int(n_null_simulations)

    if n < 100:
        return (
            f"matched null bin contains only {n} simulations; "
            "p-value is unreliable."
        )

    if n < min_simulations_per_bin:
        return (
            f"matched null bin contains only {n} simulations; "
            "p-value may be unstable."
        )

    if n < preferred_simulations_per_bin:
        return (
            f"matched null bin contains {n} simulations; "
            "usable but preliminary."
        )

    return ""


def combine_warnings(*warnings: str | None) -> str:
    """
    Combine warning strings into one semicolon-separated warning.
    """

    clean = [str(w).strip() for w in warnings if w is not None and str(w).strip()]
    return "; ".join(clean)
