"""
Command-line interface for pinpis-calibrate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pinpis_calibrate.api import add_pvalues, load_null_model
from pinpis_calibrate.build_null import build_null_model


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="pinpis",
        description=(
            "Variant-site-aware empirical p-values for gene-level dN/dS "
            "or piN/piS estimates using precomputed neutral simulations."
        ),
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    add_build_null_parser(subparsers)
    add_pvalue_parser(subparsers)
    add_info_parser(subparsers)

    args = parser.parse_args()

    if args.command == "build-null":
        run_build_null(args)
    elif args.command == "pvalue":
        run_pvalue(args)
    elif args.command == "info":
        run_info(args)
    else:
        parser.error(f"Unknown command: {args.command}")


def add_build_null_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "build-null",
        help="Build a precomputed neutral null model from simulations.",
    )

    p.add_argument("--simulations", required=True, help="Raw simulation table.")
    p.add_argument("--out", required=True, help="Output null-model directory.")
    p.add_argument("--dnds-col", default="dN/dS", help="Simulation dN/dS column.")
    p.add_argument(
        "--variant-col",
        default="Variable_sites",
        help="Simulation variant-site column.",
    )
    p.add_argument("--name", default=None, help="Null model name.")
    p.add_argument("--exact-max", type=int, default=50)
    p.add_argument("--bin10-max", type=int, default=200)
    p.add_argument("--bin50-max", type=int, default=500)
    p.add_argument("--min-simulations-per-bin", type=int, default=1000)
    p.add_argument("--preferred-simulations-per-bin", type=int, default=2500)


def add_pvalue_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "pvalue",
        help="Add empirical p-values to a gene-level dN/dS table.",
    )

    p.add_argument("--input", required=True, help="Input table.")
    p.add_argument("--out", required=True, help="Output table.")
    p.add_argument("--dnds-col", required=True, help="Observed dN/dS column.")
    p.add_argument(
        "--variant-col",
        required=True,
        help="Observed variant-site column.",
    )
    p.add_argument(
        "--null-model",
        default=None,
        help=(
            "Path to precomputed null model directory. "
            "If omitted, the bundled default null model is used."
        ),
    )
    p.add_argument(
        "--sep",
        default="\t",
        help="Input/output separator. Default: tab.",
    )
    p.add_argument(
        "--include-null-info",
        action="store_true",
        help="Add null_bin and n_null_simulations columns.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Add p_low, p_high, neutral quantiles, support, and warnings.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Stop on invalid/non-inferable rows instead of returning NA.",
    )


def add_info_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "info",
        help="Print a summary of a precomputed null model.",
    )

    p.add_argument(
        "--null-model",
        default=None,
        help=(
            "Path to precomputed null model directory. "
            "If omitted, the bundled default null model is used."
        ),
    )


def run_build_null(args: argparse.Namespace) -> None:
    report = build_null_model(
        simulations=args.simulations,
        outdir=args.out,
        dnds_col=args.dnds_col,
        variant_col=args.variant_col,
        null_model_name=args.name,
        exact_max=args.exact_max,
        bin10_max=args.bin10_max,
        bin50_max=args.bin50_max,
        min_simulations_per_bin=args.min_simulations_per_bin,
        preferred_simulations_per_bin=args.preferred_simulations_per_bin,
    )

    print("Built null model")
    for key, value in report.items():
        print(f"{key}: {value}")

    if report["bins_below_minimum"] > 0:
        print(
            "WARNING: some bins are below the minimum recommended number "
            "of simulations."
        )


def run_pvalue(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.input, sep=args.sep)

    null = load_null_model(args.null_model)

    result = add_pvalues(
        df,
        dnds_col=args.dnds_col,
        variant_col=args.variant_col,
        null_model=null,
        include_null_info=args.include_null_info,
        verbose=args.verbose,
        strict=args.strict,
    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, sep=args.sep, index=False)

    print(f"Using null model: {null.metadata.get('null_model_name', null.path.name)}")
    print(f"Null model path: {null.path}")
    print(f"Rows processed: {len(result)}")

    if "n_null_simulations" in result.columns:
        used = result["n_null_simulations"].dropna()
        used = used[used > 0]

        if len(used) > 0:
            print(f"Median null simulations per matched bin: {used.median():.0f}")
            print(f"Minimum null simulations in used bins: {used.min():.0f}")

    if "warning" in result.columns:
        n_warnings = int(result["warning"].fillna("").astype(str).str.len().gt(0).sum())
        print(f"Rows with warnings: {n_warnings}")

    print(f"Output written to: {args.out}")


def run_info(args: argparse.Namespace) -> None:
    null = load_null_model(args.null_model)
    summary = null.summary
    metadata = null.metadata

    print(f"Null model: {metadata.get('null_model_name', null.path.name)}")
    print(f"Path: {null.path}")
    print(f"Type: {metadata.get('scope', 'NA')}")
    print(f"Matched variable: {metadata.get('matched_variable', 'NA')}")
    print(f"Statistic: {metadata.get('statistic', 'NA')}")
    print(f"Binning: {metadata.get('binning_strategy', 'NA')}")
    print(f"Total simulations used: {metadata.get('n_valid_rows_used', len(null.values))}")
    print(f"Number of bins: {len(summary)}")
    print(f"Median simulations per bin: {summary['n_null_simulations'].median():.0f}")
    print(f"Minimum simulations in any bin: {summary['n_null_simulations'].min():.0f}")

    if "null_support" in summary.columns:
        print("\nSupport counts:")
        counts = summary["null_support"].value_counts()
        for label, count in counts.items():
            print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
