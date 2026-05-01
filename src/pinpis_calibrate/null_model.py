"""
Load and query precomputed neutral null models for pinpis-calibrate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pinpis_calibrate.bins import (
    VariantSiteBin,
    dataframe_to_bins,
    find_bin_for_variant_sites,
)


DEFAULT_NULL_MODEL_NAME = "variant_site_neutral_null_prerelease_v0"


@dataclass
class NullModel:
    """
    A precomputed variant-site-matched neutral null model.
    """

    path: Path
    bins: list[VariantSiteBin]
    summary: pd.DataFrame
    values: pd.DataFrame
    metadata: dict

    def get_bin(
        self,
        variant_sites: int,
        *,
        strict: bool = True,
    ) -> VariantSiteBin | None:
        """
        Return the null bin matching a variant-site count.
        """
        return find_bin_for_variant_sites(variant_sites, self.bins, strict=strict)

    def get_values(self, null_bin: str) -> pd.Series:
        """
        Return neutral dN/dS values for a null bin.
        """
        x = self.values.loc[
            self.values["null_bin"].astype(str) == str(null_bin),
            "dnds",
        ]
        return x.dropna().astype(float)

    def get_summary(self, null_bin: str) -> dict:
        """
        Return summary metadata for a null bin.
        """
        hits = self.summary.loc[self.summary["null_bin"].astype(str) == str(null_bin)]

        if hits.empty:
            raise ValueError(f"Null bin not found in summary: {null_bin}")

        return hits.iloc[0].to_dict()

    def max_calibrated_variant_sites(self) -> int | None:
        """
        Return finite calibrated maximum variant-site count.

        For the default null model this should be 500.
        """
        value = self.metadata.get("bin50_max")
        if value is None:
            return None
        return int(value)


def get_default_null_model_path(
    name: str = DEFAULT_NULL_MODEL_NAME,
) -> Path:
    """
    Return the path to a bundled default null model.

    Bundled null models live inside:

        src/pinpis_calibrate/data/null_models/<name>/
    """

    path = Path(__file__).resolve().parent / "data" / "null_models" / name

    if not path.exists():
        raise FileNotFoundError(
            "Default bundled null model was not found. Expected path: "
            f"{path}"
        )

    return path


def load_default_null_model(
    name: str = DEFAULT_NULL_MODEL_NAME,
) -> NullModel:
    """
    Load the bundled default null model.
    """

    return load_null_model(get_default_null_model_path(name))


def load_null_model(path: str | Path | None = None) -> NullModel:
    """
    Load a precomputed null model directory.

    If path is None, the bundled default null model is loaded.

    Required files:
        bins.tsv
        summary.tsv
        values.tsv
        metadata.json
    """

    if path is None:
        path = get_default_null_model_path()

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Null model directory does not exist: {path}")

    bins_path = path / "bins.tsv"
    summary_path = path / "summary.tsv"
    values_path = path / "values.tsv"
    metadata_path = path / "metadata.json"

    missing = [
        str(p.name)
        for p in [bins_path, summary_path, values_path, metadata_path]
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Null model directory is missing required file(s): {', '.join(missing)}"
        )

    bins_df = pd.read_csv(bins_path, sep="\t")
    summary = pd.read_csv(summary_path, sep="\t")
    values = pd.read_csv(values_path, sep="\t")

    with open(metadata_path, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    bins = dataframe_to_bins(bins_df)

    _validate_null_model_tables(summary=summary, values=values)

    return NullModel(
        path=path,
        bins=bins,
        summary=summary,
        values=values,
        metadata=metadata,
    )


def _validate_null_model_tables(summary: pd.DataFrame, values: pd.DataFrame) -> None:
    """
    Basic validation of loaded null model tables.
    """

    required_summary = {
        "null_bin",
        "min_variant_sites",
        "max_variant_sites",
        "null_strategy",
        "n_null_simulations",
    }

    required_values = {
        "null_bin",
        "dnds",
        "variant_sites",
    }

    missing_summary = required_summary - set(summary.columns)
    missing_values = required_values - set(values.columns)

    if missing_summary:
        raise ValueError(
            "summary.tsv is missing required column(s): "
            + ", ".join(sorted(missing_summary))
        )

    if missing_values:
        raise ValueError(
            "values.tsv is missing required column(s): "
            + ", ".join(sorted(missing_values))
        )

    values["dnds"] = pd.to_numeric(values["dnds"], errors="coerce")
    values["variant_sites"] = pd.to_numeric(values["variant_sites"], errors="coerce")
