#!/usr/bin/env python3
"""Build a self-supervised event dataset from 1-min bars and anomaly scores.

Pipeline:
  1. Load raw 1-min bars from parquet chunks
  2. (Optional) Join JEPA anomaly scores from export_anomaly_scores.py
  3. Run data quality assessment — flag and exclude corrupted windows
  4. Detect point anomalies (price jump, volume shock, etc.)
  5. Cluster consecutive anomalies into events
  6. Label post-event paths (continuation, reversal, recovery, etc.)
  7. Output event table + labeled bars for downstream modeling

Usage:
    python -m tools.build_event_dataset \
        --bars-dir /path/to/ohlcv-1min-by-symbol \
        --anomaly-scores var/anomaly/scores.parquet \
        --out-dir var/anomaly/events \
        --start 20230101 --end 20260101 \
        --symbols 600000,600519,000858

Output:
    <out-dir>/events.parquet       — clustered events with path labels
    <out-dir>/labeled_bars.parquet  — bars with anomaly flags
    <out-dir>/data_quality.parquet  — per-stock-day data quality reports
    <out-dir>/config.json           — event detection configuration used
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mc_jepa.anomaly.data_quality import assess_data_quality  # noqa: E402
from mc_jepa.anomaly.events import (  # noqa: E402
    EventClusterConfig,
    build_event_dataset,
    detect_point_anomalies,
    cluster_events,
    label_event_paths,
    events_to_dataframe,
)


def load_bars(
    bars_dir: Path,
    symbols: list[str] | None = None,
    start: int = 20230101,
    end: int = 20260101,
) -> pd.DataFrame:
    """Load 1-min bars from by-symbol parquet chunks."""
    bars_dir = Path(bars_dir)
    chunks = sorted(bars_dir.glob("chunk_*.parquet"))
    if not chunks:
        chunks = sorted(bars_dir.glob("*.parquet"))
    if not chunks:
        raise FileNotFoundError(f"No parquet files found in {bars_dir}")

    dfs = []
    for chunk in chunks:
        df = pd.read_parquet(chunk)
        if symbols is not None:
            df = df[df["stock_symbol"].isin(symbols)]
        if "date_int" in df.columns:
            df = df[(df["date_int"] >= start) & (df["date_int"] < end)]
        if len(df) > 0:
            dfs.append(df)

    if not dfs:
        raise ValueError("No data after filtering")

    result = pd.concat(dfs, ignore_index=True)

    # Normalize column names
    rename_map = {}
    if "stock_symbol" in result.columns:
        rename_map["stock_symbol"] = "symbol"
    result = result.rename(columns=rename_map)

    # Ensure required columns
    required = ["symbol", "date_int", "time_int", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in result.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    result = result.sort_values(["symbol", "date_int", "time_int"]).reset_index(drop=True)
    return result


def run_data_quality_assessment(
    bars_df: pd.DataFrame,
    expected_bars_per_day: int = 240,
) -> pd.DataFrame:
    """Run data quality assessment on each stock-day."""
    rows = []
    for (symbol, date_int), group in bars_df.groupby(["symbol", "date_int"]):
        report = assess_data_quality(
            group,
            symbol=symbol,
            date_int=int(date_int),
            expected_bars_per_day=expected_bars_per_day,
        )
        row = {
            "symbol": symbol,
            "date_int": int(date_int),
            "overall_score": report.overall_score,
            "is_usable": report.is_usable,
        }
        for check, score in report.flags.items():
            row[f"flag_{check}"] = score
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--bars-dir", type=Path, required=True)
    ap.add_argument("--anomaly-scores", type=Path, default=None,
                    help="optional: output of export_anomaly_scores.py")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--start", type=int, default=20230101)
    ap.add_argument("--end", type=int, default=20260101)
    ap.add_argument("--symbols", type=str, default=None,
                    help="comma-separated symbol list (default: all)")
    ap.add_argument("--price-jump-std-mult", type=float, default=4.0)
    ap.add_argument("--volume-shock-mult", type=float, default=5.0)
    ap.add_argument("--volatility-percentile", type=float, default=0.99)
    ap.add_argument("--liquidity-percentile", type=float, default=0.99)
    ap.add_argument("--cluster-gap-bars", type=int, default=10)
    ap.add_argument("--cluster-max-duration", type=int, default=60)
    ap.add_argument("--min-events-per-type", type=int, default=50)
    ap.add_argument("--skip-data-quality", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load bars
    symbols = args.symbols.split(",") if args.symbols else None
    print(f"Loading bars from {args.bars_dir}...")
    bars_df = load_bars(args.bars_dir, symbols=symbols, start=args.start, end=args.end)
    print(f"Loaded {len(bars_df)} bars, {bars_df['symbol'].nunique()} symbols, "
          f"{bars_df['date_int'].nunique()} dates")

    # Data quality assessment
    if not args.skip_data_quality:
        print("Running data quality assessment...")
        dq_df = run_data_quality_assessment(bars_df)
        dq_df.to_parquet(args.out_dir / "data_quality.parquet", index=False)

        unusable = dq_df[~dq_df["is_usable"]]
        print(f"Data quality: {len(dq_df)} stock-days assessed, "
              f"{len(unusable)} flagged as unusable")
        if len(unusable) > 0:
            print(f"  Worst offenders:")
            worst = dq_df.nlargest(10, "overall_score")[["symbol", "date_int", "overall_score"]]
            print(worst.to_string(index=False))

        # Filter out unusable stock-days
        usable_keys = set(zip(dq_df[dq_df["is_usable"]]["symbol"],
                               dq_df[dq_df["is_usable"]]["date_int"]))
        bars_df = bars_df[
            bars_df.apply(lambda r: (r["symbol"], r["date_int"]) in usable_keys, axis=1)
        ]
        print(f"After data quality filter: {len(bars_df)} bars")

    # Build event configuration
    config = EventClusterConfig(
        price_jump_robust_std_mult=args.price_jump_std_mult,
        volume_shock_median_mult=args.volume_shock_mult,
        volatility_burst_percentile=args.volatility_percentile,
        liquidity_shock_percentile=args.liquidity_percentile,
        cluster_gap_bars=args.cluster_gap_bars,
        cluster_max_duration_bars=args.cluster_max_duration,
    )

    # Save config
    config_dict = {
        "price_jump_robust_std_mult": config.price_jump_robust_std_mult,
        "volume_shock_median_mult": config.volume_shock_median_mult,
        "volatility_burst_percentile": config.volatility_burst_percentile,
        "liquidity_shock_percentile": config.liquidity_shock_percentile,
        "cluster_gap_bars": config.cluster_gap_bars,
        "cluster_max_duration_bars": config.cluster_max_duration_bars,
        "label_horizons": list(config.label_horizons),
    }
    with open(args.out_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2)

    # Build event dataset
    print("\nBuilding event dataset...")
    events_df, labeled_bars = build_event_dataset(
        bars_df,
        config=config,
        min_events_per_type=args.min_events_per_type,
    )

    # Save outputs
    events_df.to_parquet(args.out_dir / "events.parquet", index=False)
    print(f"Wrote {len(events_df)} events to {args.out_dir / 'events.parquet'}")

    # Save labeled bars (only anomaly-relevant columns to save space)
    label_cols = [
        "symbol", "date_int", "time_int", "close", "volume",
        "is_price_jump", "is_volume_shock", "is_volatility_burst", "is_liquidity_shock",
        "_return_robust_z", "_rv_percentile", "_illiq_percentile",
    ]
    available_cols = [c for c in label_cols if c in labeled_bars.columns]
    labeled_bars[available_cols].to_parquet(
        args.out_dir / "labeled_bars.parquet", index=False
    )
    print(f"Wrote {len(labeled_bars)} labeled bars to {args.out_dir / 'labeled_bars.parquet'}")

    # Print summary
    if len(events_df) > 0:
        print("\n=== Event Summary ===")
        print(f"Total events: {len(events_df)}")
        print(f"Unique symbols: {events_df['symbol'].nunique()}")
        print("\nBy event type:")
        print(events_df["event_type"].value_counts().to_string())
        print("\nBy path label:")
        print(events_df["path_label"].value_counts().to_string())
        print("\nPath label x Event type:")
        print(pd.crosstab(events_df["event_type"], events_df["path_label"]).to_string())

        # Forward return statistics by path
        print("\nForward return (240m) by path label:")
        fwd_stats = events_df.groupby("path_label")["forward_return_240m"].agg(
            ["count", "mean", "std", "median"]
        )
        print(fwd_stats.to_string())


if __name__ == "__main__":
    main()
