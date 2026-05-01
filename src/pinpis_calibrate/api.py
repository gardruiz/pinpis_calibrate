"""
User-facing Python API for pinpis-calibrate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from pinpis_calibrate.null_model import NullModel, load_null_model as _load_null_model
from pinpis_calibrate.pvalues import (
    empirical_pvalue,
    support_warning,
    combine_warnings,
)


def load_null_model(path: str | Path) -> NullModel:
    """
    Load a precomputed neutral null model.
    """
    return _load_null_model(path)


def pvalue(
    dnds: float,
    variant_sites: int,
    null_model: str | Path | NullModel,
    *,
    include_null_info: bool = False,
    verbose: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    """
    Calculate a variant-site-aware empirical p-value for one gene.

    Parameters
    ----------
    dnds:
        Observed gene-level dN/dS or piN/piS estimate.
    variant_sites:
        Number of variant sites in the gene.
    null_model:
        Path to a null model directory or a loaded NullModel object.
    include_null_info:
        Include null bin and simulation support columns.
    verbose:
        Include p_low, p_high, neutral quantiles, null strategy, and warnings.
    strict:
        If True, invalid variant-site values raise errors.
        If False, invalid/non-inferable values return NA-like results with warnings.
    """

    null = _coerce_null_model(null_model)

    try:
        b = null.get_bin(variant_sites, strict=strict)
    except ValueError:
        if strict:
            raise
        b = None

    if b is None:
        warning = (
            f"variant_sites={variant_sites} is not valid for dN/dS inference; "
            "no p-value calculated."
        )
        return _empty_result(
            include_null_info=include_null_info,
            verbose=verbose,
            warning=warning,
        )

    vals = null.get_values(b.null_bin)
    res = empirical_pvalue(dnds, vals)
    summary = null.get_summary(b.null_bin)

    max_calibrated = null.max_calibrated_variant_sites()
    overflow_warning = ""
    try:
        k = int(variant_sites)
        if b.is_overflow and max_calibrated is not None and k > max_calibrated:
            overflow_warning = (
                f"variant_sites={k} exceeds calibrated maximum {max_calibrated}; "
                f"using fallback bin {b.null_bin}."
            )
    except Exception:
        pass

    warn = combine_warnings(
        res.warning,
        support_warning(res.n_null_simulations),
        overflow_warning,
    )

    out: dict[str, Any] = {
        "p_value": res.p_value,
        "percentile": res.percentile,
    }

    if include_null_info or verbose:
        out.update(
            {
                "null_bin": b.null_bin,
                "n_null_simulations": res.n_null_simulations,
            }
        )

    if verbose:
        out.update(
            {
                "p_low": res.p_low,
                "p_high": res.p_high,
                "neutral_q2.5": summary.get("q2.5"),
                "neutral_q50": summary.get("q50"),
                "neutral_q97.5": summary.get("q97.5"),
                "null_strategy": b.null_strategy,
                "null_support": summary.get("null_support"),
                "warning": warn,
            }
        )

    return out


def add_pvalues(
    df: pd.DataFrame,
    dnds_col: str,
    variant_col: str,
    null_model: str | Path | NullModel,
    *,
    include_null_info: bool = False,
    verbose: bool = False,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Add variant-site-aware empirical p-values to a DataFrame.

    Default output adds:
        p_value, percentile

    With include_null_info=True, also adds:
        null_bin, n_null_simulations

    With verbose=True, also adds:
        p_low, p_high, neutral_q2.5, neutral_q50, neutral_q97.5,
        null_strategy, null_support, warning
    """

    if dnds_col not in df.columns:
        raise ValueError(f"Input table is missing dN/dS column: {dnds_col}")

    if variant_col not in df.columns:
        raise ValueError(f"Input table is missing variant-site column: {variant_col}")

    null = _coerce_null_model(null_model)

    rows: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        rows.append(
            pvalue(
                dnds=row[dnds_col],
                variant_sites=row[variant_col],
                null_model=null,
                include_null_info=include_null_info,
                verbose=verbose,
                strict=strict,
            )
        )

    result = pd.concat(
        [df.reset_index(drop=True), pd.DataFrame(rows).reset_index(drop=True)],
        axis=1,
    )

    return result


def _coerce_null_model(null_model: str | Path | NullModel) -> NullModel:
    """
    Accept either a path or an already loaded NullModel.
    """

    if isinstance(null_model, NullModel):
        return null_model

    return load_null_model(null_model)


def _empty_result(
    *,
    include_null_info: bool,
    verbose: bool,
    warning: str,
) -> dict[str, Any]:
    """
    Return a consistent empty result for non-inferable rows.
    """

    out: dict[str, Any] = {
        "p_value": None,
        "percentile": None,
    }

    if include_null_info or verbose:
        out.update(
            {
                "null_bin": None,
                "n_null_simulations": 0,
            }
        )

    if verbose:
        out.update(
            {
                "p_low": None,
                "p_high": None,
                "neutral_q2.5": None,
                "neutral_q50": None,
                "neutral_q97.5": None,
                "null_strategy": None,
                "null_support": None,
                "warning": warning,
            }
        )

    return out
