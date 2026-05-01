"""
Binning utilities for pinpis-calibrate.

The default binning strategy is designed for variant-site-aware
neutral calibration of gene-level dN/dS or piN/piS estimates.

Default strategy:
    1–50 variant sites: exact-count bins
    51–200 variant sites: bins of width 10
    201–500 variant sites: bins of width 50
    >500 variant sites: assigned to the final overflow bin

Important:
    variant_sites = 0 is not valid for dN/dS inference, but table/CLI
    workflows should not crash. Instead, those rows should receive no bin
    and a warning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


OVERFLOW_MAX_VARIANT_SITES = 10**12


@dataclass(frozen=True)
class VariantSiteBin:
    """A variant-site bin used to match observations to neutral simulations."""

    null_bin: str
    min_variant_sites: int
    max_variant_sites: int
    null_strategy: str

    def contains(self, variant_sites: int) -> bool:
        """Return True if a variant-site count belongs to this bin."""
        return self.min_variant_sites <= variant_sites <= self.max_variant_sites

    @property
    def is_overflow(self) -> bool:
        """Return True if this is the overflow/fallback bin."""
        return self.null_strategy == "overflow"


def make_default_bins(
    exact_max: int = 50,
    bin10_max: int = 200,
    bin50_max: int = 500,
    include_overflow_bin: bool = True,
) -> list[VariantSiteBin]:
    """
    Create the default variant-site binning scheme.

    Parameters
    ----------
    exact_max:
        Highest variant-site count treated as an exact-count bin.
    bin10_max:
        Highest variant-site count included in bins of width 10.
    bin50_max:
        Highest variant-site count included in bins of width 50.
    include_overflow_bin:
        If True, the final bin is extended to include variant-site counts
        above bin50_max.

    Returns
    -------
    list[VariantSiteBin]
        Ordered list of variant-site bins.
    """

    _validate_bin_parameters(
        exact_max=exact_max,
        bin10_max=bin10_max,
        bin50_max=bin50_max,
    )

    bins: list[VariantSiteBin] = []

    # Exact-count bins: 1, 2, ..., exact_max.
    # We intentionally skip 0 because variant_sites=0 is not informative.
    for k in range(1, exact_max + 1):
        bins.append(
            VariantSiteBin(
                null_bin=str(k),
                min_variant_sites=k,
                max_variant_sites=k,
                null_strategy="exact",
            )
        )

    # Width-10 bins: exact_max + 1 to bin10_max.
    start = exact_max + 1
    while start <= bin10_max:
        end = min(start + 9, bin10_max)
        bins.append(
            VariantSiteBin(
                null_bin=f"{start}-{end}",
                min_variant_sites=start,
                max_variant_sites=end,
                null_strategy="bin10",
            )
        )
        start = end + 1

    # Width-50 bins: bin10_max + 1 to bin50_max.
    start = bin10_max + 1
    while start <= bin50_max:
        end = min(start + 49, bin50_max)

        is_last_bin = end == bin50_max and include_overflow_bin

        if is_last_bin:
            bins.append(
                VariantSiteBin(
                    null_bin=f"{start}+",
                    min_variant_sites=start,
                    max_variant_sites=OVERFLOW_MAX_VARIANT_SITES,
                    null_strategy="overflow",
                )
            )
        else:
            bins.append(
                VariantSiteBin(
                    null_bin=f"{start}-{end}",
                    min_variant_sites=start,
                    max_variant_sites=end,
                    null_strategy="bin50",
                )
            )

        start = end + 1

    return bins


def bins_to_dataframe(bins: Iterable[VariantSiteBin]) -> pd.DataFrame:
    """
    Convert VariantSiteBin objects to a pandas DataFrame.
    """

    return pd.DataFrame(
        [
            {
                "null_bin": b.null_bin,
                "min_variant_sites": b.min_variant_sites,
                "max_variant_sites": b.max_variant_sites,
                "null_strategy": b.null_strategy,
            }
            for b in bins
        ]
    )


def dataframe_to_bins(df: pd.DataFrame) -> list[VariantSiteBin]:
    """
    Convert a bins DataFrame back into VariantSiteBin objects.

    Required columns:
        null_bin, min_variant_sites, max_variant_sites, null_strategy
    """

    required = {
        "null_bin",
        "min_variant_sites",
        "max_variant_sites",
        "null_strategy",
    }
    missing = required - set(df.columns)

    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Bins table is missing required columns: {missing_str}")

    bins: list[VariantSiteBin] = []

    for _, row in df.iterrows():
        bins.append(
            VariantSiteBin(
                null_bin=str(row["null_bin"]),
                min_variant_sites=int(row["min_variant_sites"]),
                max_variant_sites=int(row["max_variant_sites"]),
                null_strategy=str(row["null_strategy"]),
            )
        )

    _validate_bins_do_not_overlap(bins)
    return bins


def find_bin_for_variant_sites(
    variant_sites: int,
    bins: Iterable[VariantSiteBin],
    *,
    strict: bool = True,
) -> VariantSiteBin | None:
    """
    Find the bin corresponding to a variant-site count.

    Parameters
    ----------
    variant_sites:
        Number of variant sites in the observed gene or simulation.
    bins:
        Iterable of VariantSiteBin objects.
    strict:
        If True, invalid/non-inferable values raise ValueError.
        If False, invalid/non-inferable values return None.

    Returns
    -------
    VariantSiteBin or None
        The matching bin, or None if strict=False and no valid bin exists.
    """

    try:
        k = _validate_variant_sites(variant_sites)
    except ValueError:
        if strict:
            raise
        return None

    if k == 0:
        if strict:
            raise ValueError(
                "variant_sites=0 is not valid for dN/dS inference. "
                "No neutral bin will be assigned."
            )
        return None

    for b in bins:
        if b.contains(k):
            return b

    if strict:
        raise ValueError(
            f"variant_sites={k} is outside the calibrated range of the null model."
        )

    return None


def assign_bins_to_dataframe(
    df: pd.DataFrame,
    variant_col: str,
    bins: Iterable[VariantSiteBin],
    output_col: str = "null_bin",
    strategy_col: str | None = "null_strategy",
    warning_col: str | None = "warning",
) -> pd.DataFrame:
    """
    Assign variant-site bins to every row in a DataFrame.

    This function is designed for table/CLI workflows and therefore does
    not crash when it encounters variant_sites=0 or invalid values.
    Instead, it assigns missing bin values and records warnings.

    Parameters
    ----------
    df:
        Input table containing a variant-site column.
    variant_col:
        Name of the column containing variant-site counts.
    bins:
        Iterable of VariantSiteBin objects.
    output_col:
        Name of the output column containing the bin identifier.
    strategy_col:
        Optional output column containing the binning strategy.
        Pass None to skip this column.
    warning_col:
        Optional output column containing row-specific binning warnings.
        Pass None to skip this column.

    Returns
    -------
    pandas.DataFrame
        Copy of input DataFrame with bin columns added.
    """

    if variant_col not in df.columns:
        raise ValueError(f"Input table is missing variant column: {variant_col}")

    bin_list = list(bins)
    _validate_bins_do_not_overlap(bin_list)

    out = df.copy()

    null_bins: list[str | None] = []
    strategies: list[str | None] = []
    warnings: list[str] = []

    calibrated_max = _get_calibrated_nonoverflow_max(bin_list)

    for value in out[variant_col]:
        if pd.isna(value):
            null_bins.append(None)
            strategies.append(None)
            warnings.append("variant_sites is missing; no null bin assigned.")
            continue

        try:
            k = int(value)
        except Exception:
            null_bins.append(None)
            strategies.append(None)
            warnings.append(
                f"variant_sites={value!r} is not an integer; no null bin assigned."
            )
            continue

        if k < 0:
            null_bins.append(None)
            strategies.append(None)
            warnings.append(
                f"variant_sites={k} is negative; no null bin assigned."
            )
            continue

        if k == 0:
            null_bins.append(None)
            strategies.append(None)
            warnings.append(
                "variant_sites=0 is not valid for dN/dS inference; "
                "no null bin assigned."
            )
            continue

        match = find_bin_for_variant_sites(k, bin_list, strict=False)

        if match is None:
            null_bins.append(None)
            strategies.append(None)
            warnings.append(
                f"variant_sites={k} is outside the calibrated range; "
                "no null bin assigned."
            )
            continue

        null_bins.append(match.null_bin)
        strategies.append(match.null_strategy)

        if match.is_overflow and calibrated_max is not None and k > calibrated_max:
            warnings.append(
                f"variant_sites={k} exceeds calibrated maximum "
                f"{calibrated_max}; using fallback bin {match.null_bin}."
            )
        else:
            warnings.append("")

    out[output_col] = null_bins

    if strategy_col is not None:
        out[strategy_col] = strategies

    if warning_col is not None:
        out[warning_col] = warnings

    return out


def _validate_variant_sites(variant_sites: int) -> int:
    """
    Validate and normalize one variant-site count.
    """

    if pd.isna(variant_sites):
        raise ValueError("variant_sites cannot be missing.")

    try:
        k = int(variant_sites)
    except Exception as exc:
        raise ValueError(
            f"variant_sites must be an integer, got {variant_sites!r}"
        ) from exc

    if k < 0:
        raise ValueError(f"variant_sites must be non-negative, got {k}")

    return k


def _validate_bin_parameters(
    exact_max: int,
    bin10_max: int,
    bin50_max: int,
) -> None:
    """
    Validate default binning parameters.
    """

    if exact_max < 1:
        raise ValueError("exact_max must be >= 1")

    if bin10_max <= exact_max:
        raise ValueError("bin10_max must be greater than exact_max")

    if bin50_max <= bin10_max:
        raise ValueError("bin50_max must be greater than bin10_max")


def _validate_bins_do_not_overlap(bins: Iterable[VariantSiteBin]) -> None:
    """
    Check that bins are ordered and non-overlapping.
    """

    sorted_bins = sorted(bins, key=lambda b: b.min_variant_sites)

    previous_end: int | None = None

    for b in sorted_bins:
        if b.min_variant_sites > b.max_variant_sites:
            raise ValueError(
                f"Invalid bin {b.null_bin}: min_variant_sites > max_variant_sites"
            )

        if previous_end is not None and b.min_variant_sites <= previous_end:
            raise ValueError(f"Overlapping bins detected near bin {b.null_bin}.")

        previous_end = b.max_variant_sites


def _get_calibrated_nonoverflow_max(
    bins: Iterable[VariantSiteBin],
) -> int | None:
    """
    Return the maximum finite calibrated variant-site count.

    For the default binning scheme, this returns 450 because the final
    451+ bin is an overflow bin. In user-facing warnings we often still
    describe the calibrated finite design as extending to 500, but the
    fallback bin begins at 451.
    """

    finite_maxes = [
        b.max_variant_sites
        for b in bins
        if not b.is_overflow and b.max_variant_sites < OVERFLOW_MAX_VARIANT_SITES
    ]

    if not finite_maxes:
        return None

    return max(finite_maxes)
