#!/usr/bin/env python3
"""Phase 1 (robust): Acquire essential daily market data from BaoStock.

Simplified and resilient version:
  - Fetches CSI 300 (primary market proxy) + SSE Composite + ChiNext
  - Saves incrementally (partial progress preserved)
  - Per-query timeout handling
  - Skips AkShare (too slow/unreliable for bulk)

Usage:
    python tools/backtest/acquire_market_data_v2.py --start 2020-01-01 --end 2025-12-31
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

OUTPUT_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Essential indices only — CSI 300 is the primary market proxy
ESSENTIAL_INDICES = {
    "sh.000300": "CSI 300",       # Primary: large-cap benchmark
    "sh.000001": "SSE Composite",  # Secondary: broad market
    "sz.399006": "ChiNext",        # Tertiary: growth/small-cap sentiment
}


def fetch_one_index(code: str, name: str, start: str, end: str, max_retries: int = 2) -> pd.DataFrame | None:
    """Fetch one index with retry logic."""
    output_file = OUTPUT_DIR / f"index_{code.replace('.', '_')}.parquet"

    # Skip if already downloaded
    if output_file.exists():
        existing = pd.read_parquet(output_file)
        print(f"  {name} ({code}): already have {len(existing)} days, skipping")
        return existing

    import baostock as bs

    for attempt in range(max_retries + 1):
        try:
            lg = bs.login()
            if lg.error_code != "0":
                print(f"  {name}: login failed: {lg.error_msg}")
                return None

            rs = bs.query_history_k_data_plus(
                code,
                "date,code,open,high,low,close,preclose,volume,amount,pctChg",
                start_date=start,
                end_date=end,
                frequency="d",
                adjustflag="3",
            )

            if rs.error_code != "0":
                print(f"  {name}: query failed: {rs.error_msg}")
                bs.logout()
                if attempt < max_retries:
                    time.sleep(2)
                    continue
                return None

            rows = []
            while rs.next():
                rows.append(rs.get_row_data())

            bs.logout()

            if not rows:
                print(f"  {name}: no data returned")
                return None

            df = pd.DataFrame(rows, columns=rs.fields)
            df["date"] = pd.to_datetime(df["date"])
            for col in ["open", "high", "low", "close", "preclose", "volume", "amount", "pctChg"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            # Save immediately
            df.to_parquet(output_file, index=False)
            print(f"  {name} ({code}): OK ({len(df)} days) → saved")
            return df

        except Exception as e:
            print(f"  {name}: error (attempt {attempt+1}): {e}")
            try:
                bs.logout()
            except Exception:
                pass
            if attempt < max_retries:
                time.sleep(3)

    print(f"  {name}: FAILED after {max_retries + 1} attempts")
    return None


def build_market_signals() -> dict:
    """Build market-level signals from downloaded index data."""
    print("\n=== Building Market Signals ===")

    # Load all available index data
    index_data = {}
    for code, name in ESSENTIAL_INDICES.items():
        f = OUTPUT_DIR / f"index_{code.replace('.', '_')}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date")
            df["return"] = df["close"].pct_change()
            index_data[code] = df
            print(f"  Loaded {name}: {len(df)} days")

    if not index_data:
        print("  No index data available!")
        return {}

    # Build equal-weight market return from available indices
    returns_list = []
    volumes_list = []

    for code, df in index_data.items():
        ret = df.set_index("date")["return"].rename(f"ret_{code}")
        vol = df.set_index("date")["volume"].rename(f"vol_{code}")
        returns_list.append(ret)
        volumes_list.append(vol)

    # Combine returns
    returns_df = pd.concat(returns_list, axis=1)
    returns_df["market_return"] = returns_df.mean(axis=1)
    returns_df["market_dispersion"] = returns_df.std(axis=1)  # cross-index dispersion

    # Combine volumes
    volume_df = pd.concat(volumes_list, axis=1)
    volume_df["market_volume"] = volume_df.sum(axis=1)

    # Save market signals
    market_returns = returns_df[["market_return", "market_dispersion"]].reset_index()
    market_returns.columns = ["date", "market_return", "market_dispersion"]
    market_returns.to_parquet(OUTPUT_DIR / "market_daily_returns.parquet", index=False)

    market_volume = volume_df[["market_volume"]].reset_index()
    market_volume.columns = ["date", "market_volume"]
    market_volume.to_parquet(OUTPUT_DIR / "market_daily_volume.parquet", index=False)

    print(f"\n  Market returns: {len(market_returns)} days")
    print(f"  Date range: {market_returns['date'].min()} to {market_returns['date'].max()}")
    print(f"  Mean daily return: {market_returns['market_return'].mean():.6f}")
    print(f"  Daily vol: {market_returns['market_return'].std():.6f}")
    print(f"  Mean dispersion: {market_returns['market_dispersion'].mean():.6f}")

    # Also save individual index returns for reference
    for code, df in index_data.items():
        safe = code.replace(".", "_")
        ret_series = df.set_index("date")["return"].rename("return").reset_index()
        ret_series.to_parquet(OUTPUT_DIR / f"returns_{safe}.parquet", index=False)

    return {
        "n_days": len(market_returns),
        "date_min": str(market_returns["date"].min()),
        "date_max": str(market_returns["date"].max()),
        "indices": list(index_data.keys()),
        "mean_return": float(market_returns["market_return"].mean()),
        "daily_vol": float(market_returns["market_return"].std()),
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=str, default="2020-01-01")
    parser.add_argument("--end", type=str, default="2025-12-31")
    args = parser.parse_args()

    print("=" * 70)
    print("  Phase 1 (robust): Market Data Acquisition")
    print(f"  Period: {args.start} to {args.end}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 70)

    print("\n=== Fetching Indices from BaoStock ===")
    for code, name in ESSENTIAL_INDICES.items():
        fetch_one_index(code, name, args.start, args.end)
        time.sleep(1)  # polite delay between queries

    # Build market signals
    summary = build_market_signals()

    # Save summary
    with open(OUTPUT_DIR / "acquisition_summary.json", "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "period": {"start": args.start, "end": args.end},
            "summary": summary,
        }, f, indent=2)

    print("\n" + "=" * 70)
    print("  Phase 1 Complete")
    print(f"  Data saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
