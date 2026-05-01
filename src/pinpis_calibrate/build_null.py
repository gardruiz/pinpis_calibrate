"""
Build precomputed neutral null models for pinpis-calibrate.

This module reads raw neutral simulations, assigns each simulation to a
variant-site bin, summarizes the null distribution in each bin, and writes
a reusable null model directory.

Expected raw simulation columns by default:
    File    Avg_dN    Avg_dS    dN/dS    Variable_sites
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from pinpis_calibrate.bins import (
    make_default_bins,
    bins_to_dataframe,
    assign_bins_to_dataframe,
)


DEFAULT_QUANTILES = [0.005, 0.01, 0.025, 0.05, 0.5, 0.95, 0.975, 0.99, 0.995]


def build_null_model(
    simulations: str | Path,
    outdir: str | Path,
    dnds_col: str = "dN/dS",
    variant_col: str = "Variable_sites",
    null_model_name: str | None = None,
    exact_max: int = 50,
    bin10_max: int = 200,
    bin50_max: int = 500,
    min_simulations_per_bin: int = 1000,
    preferred_simulations_per_bin: int = 2500,
) -> dict:
    """
    Build a precomputed neutral null model from raw simulations.

    Parameters
    ----------
    simulations:
        Path to raw simulation table.
    outdir:
        Output directory for the null model.
    dnds_col:
        Column containing simulated dN/dS or piN/piS values.
    variant_col:
        Column containing number of variant sites.
    null_model_name:
        Name of the null model. If None, uses output directory name.
    exact_max:
        Highest variant-site count treated as exact bin.
    bin10_max:
        Highest variant-site count included in width-10 bins.
    bin50_max:
        Highest finite calibrated variant-site count.
    min_simulations_per_bin:
        Minimum recommended number of simulations per bin.
    preferred_simulations_per_bin:
        Preferred pre-release number of simulations per bin.

    Returns
    -------
    dict
        Summary statistics for the build.
    """

    simulations = Path(simulations)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if null_model_name is None:
        null_model_name = outdir.name

    df = read_simulations(
        simulations=simulations,
        dnds_col=dnds_col,
        variant_col=variant_col,
    )

    n_input_rows = len(df)

    bins = make_default_bins(
        exact_max=exact_max,
        bin10_max=bin10_max,
        bin50_max=bin50_max,
        include_overflow_bin=True,
    )

    bins_df = bins_to_dataframe(bins)

    assigned = assign_bins_to_dataframe(
        df=df,
        variant_col=variant_col,
        bins=bins,
        output_col="null_bin",
        strategy_col="null_strategy",
        warning_col="warning",
    )

    # Rename user-selected columns to internal standard names.
    assigned = assigned.rename(
        columns={
            dnds_col: "dnds",
            variant_col: "variant_sites",
        }
    )

    # Keep only valid simulations with a dN/dS value and an assigned bin.
    invalid_mask = assigned["null_bin"].isna() | assigned["dnds"].isna()
    invalid_rows = assigned.loc[invalid_mask].copy()
    valid = assigned.loc[~invalid_mask].copy()

    # Simulations above 500 should not be used to build the 451+ null unless
    # you explicitly simulated that range. For now, keep only variant_sites <= bin50_max.
    # Observed genes >500 will later use the final fallback bin, but the null itself
    # is built from the calibrated 451-500 simulations.
    above_calibrated_mask = valid["variant_sites"] > bin50_max
    n_above_calibrated_excluded = int(above_calibrated_mask.sum())
    valid = valid.loc[~above_calibrated_mask].copy()

    # Since the final bin is labeled 451+, values 451-500 support it.
    values = valid[["null_bin", "dnds", "variant_sites"]].copy()
    values = values.sort_values(["null_bin", "dnds"]).reset_index(drop=True)

    summary = summarize_null_bins(
        values=values,
        bins_df=bins_df,
        min_simulations_per_bin=min_simulations_per_bin,
        preferred_simulations_per_bin=preferred_simulations_per_bin,
    )

    metadata = make_metadata(
        null_model_name=null_model_name,
        simulations=simulations,
        dnds_col=dnds_col,
        variant_col=variant_col,
        exact_max=exact_max,
        bin10_max=bin10_max,
        bin50_max=bin50_max,
        min_simulations_per_bin=min_simulations_per_bin,
        preferred_simulations_per_bin=preferred_simulations_per_bin,
        n_input_rows=n_input_rows,
        n_valid_rows=len(values),
        n_invalid_or_noninferable_rows=len(invalid_rows),
        n_above_calibrated_excluded=n_above_calibrated_excluded,
        n_bins=len(bins_df),
    )

    # Write files.
    bins_df.to_csv(outdir / "bins.tsv", sep="\t", index=False)
    summary.to_csv(outdir / "summary.tsv", sep="\t", index=False)
    values.to_csv(outdir / "values.tsv", sep="\t", index=False)

    with open(outdir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    if len(invalid_rows) > 0:
        invalid_rows.to_csv(outdir / "excluded_rows.tsv", sep="\t", index=False)

    build_report = {
        "null_model_name": null_model_name,
        "outdir": str(outdir),
        "n_input_rows": n_input_rows,
        "n_valid_rows": len(values),
        "n_invalid_or_noninferable_rows": len(invalid_rows),
        "n_above_calibrated_excluded": n_above_calibrated_excluded,
        "n_bins": len(bins_df),
        "min_n_per_bin": int(summary["n_null_simulations"].min()),
        "median_n_per_bin": float(summary["n_null_simulations"].median()),
        "bins_below_minimum": int(
            (summary["n_null_simulations"] < min_simulations_per_bin).sum()
        ),
        "bins_below_preferred": int(
            (summary["n_null_simulations"] < preferred_simulations_per_bin).sum()
        ),
    }

    return build_report


def read_simulations(
    simulations: str | Path,
    dnds_col: str,
    variant_col: str,
) -> pd.DataFrame:
    """
    Read and validate the raw simulation table.
    """

    simulations = Path(simulations)

    if not simulations.exists():
        raise FileNotFoundError(f"Simulation file does not exist: {simulations}")

    df = pd.read_csv(simulations, sep=None, engine="python")

    required = {dnds_col, variant_col}
    missing = required - set(df.columns)

    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Simulation table is missing required columns: {missing_str}")

    df = df.copy()

    df[dnds_col] = pd.to_numeric(df[dnds_col], errors="coerce")
    df[variant_col] = pd.to_numeric(df[variant_col], errors="coerce")

    # dN/dS should not be negative. Missing/infinite values are removed later.
    df.loc[df[dnds_col] < 0, dnds_col] = pd.NA
    df.loc[~pd.Series(df[dnds_col]).map(pd.notna), dnds_col] = pd.NA

    return df


def summarize_null_bins(
    values: pd.DataFrame,
    bins_df: pd.DataFrame,
    min_simulations_per_bin: int = 1000,
    preferred_simulations_per_bin: int = 2500,
    quantiles: list[float] | None = None,
) -> pd.DataFrame:
    """
    Summarize neutral dN/dS values by null bin.
    """

    if quantiles is None:
        quantiles = DEFAULT_QUANTILES

    summaries: list[dict] = []

    grouped = values.groupby("null_bin", sort=False)

    for _, bin_row in bins_df.iterrows():
        null_bin = str(bin_row["null_bin"])

        if null_bin not in grouped.groups:
            d = pd.Series(dtype=float)
        else:
            d = grouped.get_group(null_bin)["dnds"].dropna().astype(float)

        row = {
            "null_bin": null_bin,
            "min_variant_sites": int(bin_row["min_variant_sites"]),
            "max_variant_sites": int(bin_row["max_variant_sites"]),
            "null_strategy": str(bin_row["null_strategy"]),
            "n_null_simulations": int(len(d)),
        }

        if len(d) == 0:
            for q in quantiles:
                row[_quantile_name(q)] = pd.NA
            row["mean"] = pd.NA
            row["sd"] = pd.NA
            row["min"] = pd.NA
            row["max"] = pd.NA
        else:
            qs = d.quantile(quantiles)
            for q in quantiles:
                row[_quantile_name(q)] = float(qs.loc[q])

            row["mean"] = float(d.mean())
            row["sd"] = float(d.std(ddof=1)) if len(d) > 1 else 0.0
            row["min"] = float(d.min())
            row["max"] = float(d.max())

        row["null_support"] = support_label(
            row["n_null_simulations"],
            min_simulations_per_bin=min_simulations_per_bin,
            preferred_simulations_per_bin=preferred_simulations_per_bin,
        )

        summaries.append(row)

    return pd.DataFrame(summaries)


def support_label(
    n: int,
    min_simulations_per_bin: int = 1000,
    preferred_simulations_per_bin: int = 2500,
) -> str:
    """
    Label simulation support for a null bin.
    """

    if n >= 10000:
        return "strong"
    if n >= preferred_simulations_per_bin:
        return "good"
    if n >= min_simulations_per_bin:
        return "usable_preliminary"
    if n >= 100:
        return "weak"
    return "unreliable"


def make_metadata(
    null_model_name: str,
    simulations: Path,
    dnds_col: str,
    variant_col: str,
    exact_max: int,
    bin10_max: int,
    bin50_max: int,
    min_simulations_per_bin: int,
    preferred_simulations_per_bin: int,
    n_input_rows: int,
    n_valid_rows: int,
    n_invalid_or_noninferable_rows: int,
    n_above_calibrated_excluded: int,
    n_bins: int,
) -> dict:
    """
    Create null-model metadata.
    """

    return {
        "null_model_name": null_model_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "pooled neutral coding-sequence simulations",
        "matched_variable": "variant_sites",
        "statistic": "gene-level dN/dS or piN/piS",
        "simulation_input": str(simulations),
        "input_dnds_column": dnds_col,
        "input_variant_column": variant_col,
        "binning_strategy": (
            f"1-{exact_max} exact, "
            f"{exact_max + 1}-{bin10_max} bins of 10, "
            f"{bin10_max + 1}-{bin50_max} bins of 50, "
            f">{bin50_max} uses final fallback bin"
        ),
        "exact_max": exact_max,
        "bin10_max": bin10_max,
        "bin50_max": bin50_max,
        "overflow_bin_behavior": (
            "Observed values above bin50_max are assigned to the final fallback bin. "
            "The null model itself is built only from simulations with variant_sites <= bin50_max."
        ),
        "minimum_recommended_simulations_per_bin": min_simulations_per_bin,
        "preferred_simulations_per_bin": preferred_simulations_per_bin,
        "n_input_rows": n_input_rows,
        "n_valid_rows_used": n_valid_rows,
        "n_invalid_or_noninferable_rows": n_invalid_or_noninferable_rows,
        "n_above_calibrated_excluded": n_above_calibrated_excluded,
        "n_bins": n_bins,
        "version": "prerelease_v0",
    }


def _quantile_name(q: float) -> str:
    """
    Convert a quantile value to a column name.

    Examples
    --------
    0.025 -> q2.5
    0.5   -> q50
    0.995 -> q99.5
    """

    percent = q * 100

    if percent.is_integer():
        return f"q{int(percent)}"

    return f"q{percent:g}"
