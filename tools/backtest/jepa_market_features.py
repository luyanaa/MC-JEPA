#!/usr/bin/env python3
"""Aggregate stock-level JEPA anomaly scores into daily market-level features.

Addresses P0-2 (temporal visibility) for the existing exported score files.

## Temporal visibility model (A-share 1-min bars)

- 240 trading bars per day: morning 9:30-11:30 (bars 0-119),
  afternoon 13:00-15:00 (bars 120-239).
- A prediction initiated at bar m (inclusive) with horizon h and
  target_block_len L has target block [m+h, m+h+L). The anomaly score
  can only be computed after the LAST target bar closes:
      last_target_bar = m + h + L - 1
      available_day_offset = last_target_bar // 240   (in TRADING days)

- Decision-time labels are mapped to bar minutes conservatively
  (assuming the label refers to a bar that has already closed):

    10:00 -> 30   10:30 -> 60   11:00 -> 90   11:30 -> 119
    13:30 -> 150  14:00 -> 180  14:30 -> 210  15:00 -> 239

- available_date = prediction_date + offset TRADING days (using the
  actual market calendar, not calendar days).

## Semantic mapping (P0-1 corrected)

The existing files were exported with the v1 tool:
    a_idio    = a_u - a_c   -> this is condition_GAIN (not idiosyncratic!)
    explained = 1 - a_c/a_u -> equals (a_u - a_c)/a_u = condition_explained
                              (signed; negative = condition degradation)

Derived v2 fields:
    condition_gain        = a_u - a_c          (signed)
    condition_degradation = max(a_c - a_u, 0)
    explained_neg_share   = fraction of stocks with explained < 0
                            ("condition failure rate" — key state variable)

NOTE: condition_magnitude (M) and condition_alignment require the
prediction vectors and are NOT recoverable from these files. They need
a re-export with the v2 export tool.

## Checkpoint caveat (P0-2)

The training cutoff date of the frozen checkpoint cannot be verified
from the exported files alone. If the checkpoint was trained on data
after the evaluation dates, the scores are NOT truly out-of-sample.
This must be verified with the training run's config before claiming
any OOS validity.

Usage:
    python tools/backtest/jepa_market_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"
ANOMALY_DIR = REPO_ROOT.parent / "anomaly_results"

# ============================================================
# Temporal visibility model (P0-2)
# ============================================================

BARS_PER_DAY = 240
TARGET_BLOCK_LEN = 30  # from model config (target_block_len=30)

# Decision time label -> bar minute within trading day (conservative:
# assumes the labeled bar has already closed when the prediction is made).
# Morning session: bars 0-119 (9:30-11:30), afternoon: bars 120-239 (13:00-15:00).
TIME_TO_BAR_MINUTE = {
    100000: 30,   # 10:00
    103000: 60,   # 10:30
    110000: 90,   # 11:00
    113000: 119,  # 11:30 (last morning bar)
    133000: 150,  # 13:30
    140000: 180,  # 14:00
    143000: 210,  # 14:30
    150000: 239,  # 15:00 (last bar of day)
}


def available_day_offset(time_int: int, horizon: int, target_block_len: int = TARGET_BLOCK_LEN) -> int:
    """Trading-day offset between prediction date and score availability.

    offset = (bar_minute + horizon + target_block_len - 1) // 240
    """
    m = TIME_TO_BAR_MINUTE[int(time_int)]
    last_target_bar = m + int(horizon) + target_block_len - 1
    return last_target_bar // BARS_PER_DAY


def build_availability_table() -> pd.DataFrame:
    """Build the full (time, horizon) -> day-offset table for reference."""
    rows = []
    for t, m in TIME_TO_BAR_MINUTE.items():
        for h in (1, 60, 240):
            off = available_day_offset(t, h)
            rows.append({
                "time": t,
                "bar_minute": m,
                "horizon": h,
                "last_target_bar": m + h + TARGET_BLOCK_LEN - 1,
                "day_offset": off,
            })
    return pd.DataFrame(rows)


# ============================================================
# Daily aggregation
# ============================================================

def load_trading_calendar() -> list[pd.Timestamp]:
    """Load the trading calendar from market data."""
    returns_df = pd.read_parquet(DATA_DIR / "market_daily_returns.parquet")
    dates = pd.to_datetime(returns_df["date"]).sort_values().unique()
    return list(pd.DatetimeIndex(dates))


def add_available_dates(
    scores_df: pd.DataFrame,
    calendar: list[pd.Timestamp],
    target_block_len: int = TARGET_BLOCK_LEN,
) -> pd.DataFrame:
    """Add available_date column to stock-level scores.

    available_date = prediction_date + offset trading days (market calendar).
    Rows whose available date falls outside the calendar are dropped.
    """
    df = scores_df.copy()
    df["pred_date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")

    # Compute day offset per row
    df["day_offset"] = df.apply(
        lambda r: available_day_offset(r["time"], r["horizon"], target_block_len),
        axis=1,
    )

    # Map prediction date -> calendar index -> available date
    cal_index = {d: i for i, d in enumerate(calendar)}
    n = len(calendar)

    def _avail(row):
        idx = cal_index.get(row["pred_date"])
        if idx is None:
            return pd.NaT
        avail_idx = idx + int(row["day_offset"])
        if avail_idx >= n:
            return pd.NaT
        return calendar[avail_idx]

    df["available_date"] = df.apply(_avail, axis=1)
    n_dropped = df["available_date"].isna().sum()
    if n_dropped:
        print(f"  Dropped {n_dropped} rows with available_date outside calendar")
    df = df.dropna(subset=["available_date"])
    return df


def aggregate_daily_features(
    scores_df: pd.DataFrame,
    calendar: list[pd.Timestamp],
    target_block_len: int = TARGET_BLOCK_LEN,
) -> pd.DataFrame:
    """Aggregate stock-level scores into daily market-level JEPA features.

    Grouping key: (available_date, horizon). All stocks and all decision
    times whose scores become available on the same date are pooled.

    Returns DataFrame indexed by available_date with per-horizon columns
    prefixed h1_, h60_, h240_.
    """
    df = add_available_dates(scores_df, calendar, target_block_len)

    # Derived v2 fields (P0-1 corrected semantics)
    df["condition_gain"] = df["a_u"] - df["a_c"]
    df["condition_degradation"] = (df["a_c"] - df["a_u"]).clip(lower=0)
    df["explained_neg"] = (df["explained"] < 0).astype(float)

    agg_funcs = {
        "a_u": ["mean", "median", "std"],
        "a_c": ["mean"],
        "condition_gain": ["mean"],
        "condition_degradation": ["mean"],
        "explained": ["mean"],
        "explained_neg": ["mean"],   # condition failure rate
        "symbol": ["count"],
    }

    grouped = df.groupby(["available_date", "horizon"]).agg(agg_funcs)
    grouped.columns = [f"{a}_{b}" for a, b in grouped.columns]
    grouped = grouped.reset_index()

    # Pivot to wide format: one row per available_date, columns per horizon
    wide = grouped.pivot(index="available_date", columns="horizon")
    wide.columns = [f"h{int(h)}_{stat}" for stat, h in wide.columns]
    wide = wide.reset_index()

    # Rename key columns for clarity
    rename = {}
    for h in (1, 60, 240):
        rename[f"h{h}_a_u_mean"] = f"h{h}_a_u_mean"
        rename[f"h{h}_explained_neg_mean"] = f"h{h}_fail_rate"
        rename[f"h{h}_symbol_count"] = f"h{h}_n_stocks"
    wide = wide.rename(columns=rename)

    # Cross-horizon summary: pool all horizons available on each date
    # (only meaningful where multiple horizons share an available date)
    return wide.sort_values("available_date").reset_index(drop=True)


def load_all_scores() -> dict[str, pd.DataFrame]:
    """Load the three exported score files."""
    files = {
        "IS_2021H1": ANOMALY_DIR / "scores_is_2021H1.parquet",
        "OOS_2024H1": ANOMALY_DIR / "scores_oos_2024H1.parquet",
        "OOS_2024H2": ANOMALY_DIR / "scores_oos_2024H2.parquet",
    }
    out = {}
    for name, path in files.items():
        if path.exists():
            out[name] = pd.read_parquet(path)
        else:
            print(f"  WARNING: {path} not found")
    return out


def main() -> None:
    print("=" * 80)
    print("  JEPA Daily Market Feature Aggregation (P0-2 compliant)")
    print("=" * 80)

    # Availability table
    print("\n[1/4] Availability table (prediction -> available):")
    avail = build_availability_table()
    print(avail.to_string(index=False))

    # Calendar
    calendar = load_trading_calendar()
    print(f"\n[2/4] Trading calendar: {len(calendar)} days, "
          f"{calendar[0].date()} to {calendar[-1].date()}")

    # Load and aggregate each period
    print("\n[3/4] Aggregating daily features...")
    scores = load_all_scores()
    daily_features = {}
    for name, df in scores.items():
        print(f"\n  {name}: {len(df):,} rows")
        feat = aggregate_daily_features(df, calendar)
        daily_features[name] = feat
        print(f"    -> {len(feat)} available dates, "
              f"{feat['available_date'].min().date()} to {feat['available_date'].max().date()}")

    # Combine all periods
    all_feat = pd.concat(daily_features.values(), ignore_index=True)
    all_feat = all_feat.drop_duplicates(subset=["available_date"]).sort_values("available_date")

    # Save
    out_path = DATA_DIR / "jepa_daily_features.parquet"
    all_feat.to_parquet(out_path, index=False)
    print(f"\n[4/4] Saved {len(all_feat)} days to {out_path}")

    # Quick summary of the key state variable
    print("\n=== Key state variable: condition failure rate (explained < 0 share) ===")
    for h in (1, 60, 240):
        col = f"h{h}_fail_rate"
        if col in all_feat.columns:
            s = all_feat[col].dropna()
            print(f"  h={h}: mean={s.mean():.3f}  std={s.std():.3f}  "
                  f"min={s.min():.3f}  max={s.max():.3f}  n={len(s)}")

    print("\n" + "=" * 80)
    print("  Done")
    print("=" * 80)


if __name__ == "__main__":
    main()
