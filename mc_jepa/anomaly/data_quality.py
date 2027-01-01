"""Data quality anomaly detection.

CRITICAL: This module MUST remain independent from JEPA prediction errors.
If data anomalies (wrong ticks, bad adjustments, missing bars) are mixed into
the JEPA anomaly scores, the model will learn to "predict" data errors as if
they were market signals — the most dangerous failure mode.

Detects:
  1. Price spikes — |return| exceeding plausible limits (bad ticks)
  2. Adjustment errors — discontinuities at known corporate action dates
  3. Missing bars — gaps against the exchange calendar
  4. OHLC inconsistencies — high < low, close outside [low, high], etc.
  5. Volume anomalies — zero/negative volume on trades, impossible values
  6. Stale prices — repeated identical prices across consecutive bars

Usage:
    from mc_jepa.anomaly.data_quality import assess_data_quality
    report = assess_data_quality(df, calendar=exchange_calendar)
    if report.overall_score > 0.5:
        # exclude this window from anomaly detection / training
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class DataQualityReport:
    """Result of a data quality assessment for one stock-window."""

    symbol: str
    date_int: int
    overall_score: float           # 0.0 (clean) .. 1.0 (severely corrupted)
    flags: dict[str, float] = field(default_factory=dict)  # per-check scores
    details: dict[str, list] = field(default_factory=dict)  # per-check details
    is_usable: bool = True         # False if any critical check fails

    def summary(self) -> str:
        lines = [f"DataQuality[{self.symbol} @ {self.date_int}]: score={self.overall_score:.3f} usable={self.is_usable}"]
        for check, score in self.flags.items():
            icon = "✓" if score < 0.3 else ("⚠" if score < 0.7 else "✗")
            lines.append(f"  {icon} {check}: {score:.3f}")
        return "\n".join(lines)


def detect_price_spikes(
    returns: np.ndarray,
    threshold: float = 0.20,
    limit_up_down: float = 0.105,
) -> tuple[np.ndarray, list[int]]:
    """Detect price spikes that exceed plausible daily limits.

    For A-shares, the default daily limit is ±10% (±20% for ChiNext/STAR).
    A 1-min return exceeding ~10.5% is almost certainly a bad tick or an
    unadjusted corporate action.

    Args:
        returns: 1-min log or simple returns.
        threshold: absolute return threshold for flagging.
        limit_up_down: the exchange's daily price limit (used as reference).

    Returns:
        (spike_mask, spike_indices)
    """
    spike_mask = np.abs(returns) > threshold
    indices = np.where(spike_mask)[0].tolist()
    return spike_mask, indices


def detect_ohlc_inconsistencies(
    df: pd.DataFrame,
    limit_prices: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Detect OHLC bar inconsistencies.

    P0 fix (A-share limit-up/limit-down false positives): the old code
    counted O=H=L=C with volume>0 as an inconsistency and ``assess_data_quality``
    marked the ENTIRE stock-day unusable if even one such bar existed.
    In A-share 1-min data, limit-sealed bars (一字涨跌停) and low-priced
    stocks with no price change within a minute are extremely common — the
    old rule mass-excluded precisely the most important extreme-market
    samples.

    Now returns SEPARATE hard and soft masks:

    Hard violations (mathematical impossibilities — true data errors):
      - high < low
      - close > high or close < low
      - open > high or open < low

    Soft warnings (common market behavior, NOT data errors):
      - O=H=L=C with volume>0 (limit-sealed bars, single-minute no-change
        bars on low-priced stocks). Exempted entirely when ``limit_prices``
        (limit_down, limit_up) is supplied and the bar price equals either
        limit price.

    Args:
        df: DataFrame with [open, high, low, close, volume].
        limit_prices: optional (limit_down, limit_up) prices for the day.
            All-equal bars priced exactly at either limit are exempted
            from the soft warning.

    Returns:
        (hard_mask, soft_mask, issues)
    """
    issues: list[str] = []
    hard_mask = np.zeros(len(df), dtype=bool)
    soft_mask = np.zeros(len(df), dtype=bool)

    high_lt_low = df["high"] < df["low"]
    if high_lt_low.any():
        hard_mask |= high_lt_low.to_numpy()
        issues.append(f"HARD high<low at {int(high_lt_low.sum())} bars")

    close_outside = (df["close"] > df["high"]) | (df["close"] < df["low"])
    if close_outside.any():
        hard_mask |= close_outside.to_numpy()
        issues.append(f"HARD close outside [low,high] at {int(close_outside.sum())} bars")

    open_outside = (df["open"] > df["high"]) | (df["open"] < df["low"])
    if open_outside.any():
        hard_mask |= open_outside.to_numpy()
        issues.append(f"HARD open outside [low,high] at {int(open_outside.sum())} bars")

    # All-equal OHLC with volume: SOFT warning (was hard — the P0 bug).
    if "volume" in df.columns:
        all_equal = (
            (df["open"] == df["close"])
            & (df["close"] == df["high"])
            & (df["high"] == df["low"])
            & (df["volume"] > 0)
        )
        if limit_prices is not None:
            limit_down, limit_up = limit_prices
            at_limit = (df["close"] == limit_down) | (df["close"] == limit_up)
            all_equal = all_equal & ~at_limit  # exempt limit-sealed bars
        if all_equal.any():
            soft_mask |= all_equal.to_numpy()
            issues.append(
                f"SOFT OHLC all-equal with volume>0 at {int(all_equal.sum())} bars "
                f"(limit-sealed / low-price no-change bars are normal in A-shares)"
            )

    return hard_mask, soft_mask, issues


def detect_missing_bars(
    timestamps: np.ndarray,
    expected_calendar: np.ndarray,
    tolerance: int = 0,
) -> tuple[np.ndarray, list[int]]:
    """Detect missing bars against the expected exchange calendar.

    Args:
        timestamps: actual bar timestamps (YYYYMMDDHHMMSS as int64).
        expected_calendar: expected timestamps for a complete trading day.
        tolerance: allowed number of missing bars before flagging.

    Returns:
        (missing_mask_for_expected, missing_indices)
    """
    ts_set = set(timestamps.tolist())
    missing = np.array([t not in ts_set for t in expected_calendar])
    indices = np.where(missing)[0].tolist()
    return missing, indices


def detect_stale_prices(
    closes: np.ndarray,
    volumes: np.ndarray,
    max_consecutive: int = 5,
) -> tuple[np.ndarray, list[int]]:
    """Detect stale prices — identical close repeated across consecutive bars with volume.

    In liquid markets, 5+ consecutive identical closes with nonzero volume
    suggests a data feed problem.
    """
    n = len(closes)
    stale_mask = np.zeros(n, dtype=bool)
    indices = []

    run_start = 0
    for i in range(1, n):
        if closes[i] == closes[i - 1] and volumes[i] > 0:
            continue
        run_len = i - run_start
        if run_len >= max_consecutive:
            stale_mask[run_start:i] = True
            indices.extend(range(run_start, i))
        run_start = i

    # Check final run
    run_len = n - run_start
    if run_len >= max_consecutive:
        stale_mask[run_start:n] = True
        indices.extend(range(run_start, n))

    return stale_mask, indices


def detect_adjustment_discontinuities(
    closes: np.ndarray,
    dates: np.ndarray,
    adjustment_dates: np.ndarray,
    threshold: float = 0.15,
) -> tuple[np.ndarray, list[int]]:
    """Detect discontinuities at known corporate action dates.

    If a stock has a known split/dividend date but the price shows a large
    discontinuity on that date, the adjustment factor was likely not applied.
    """
    returns = np.diff(closes) / closes[:-1]
    ret_dates = dates[1:]

    mask = np.zeros(len(returns), dtype=bool)
    indices = []

    for adj_date in adjustment_dates:
        idx = np.where(ret_dates == adj_date)[0]
        if len(idx) > 0:
            i = idx[0]
            if abs(returns[i]) > threshold:
                mask[i] = True
                indices.append(i)

    return mask, indices


def assess_data_quality(
    df: pd.DataFrame,
    symbol: str = "",
    date_int: int = 0,
    expected_bars_per_day: int = 240,
    price_spike_threshold: float = 0.20,
    stale_max_consecutive: int = 5,
    adjustment_dates: np.ndarray | None = None,
    limit_prices: tuple[float, float] | None = None,
    max_hard_violations: int = 0,
) -> DataQualityReport:
    """Comprehensive data quality assessment for one stock-day of 1-min bars.

    P0 fix (A-share limit-up/limit-down false positives):
      - ``is_usable`` is now determined ONLY by hard checks (mathematical
        impossibilities: high<low, OHLC out of bounds, price spikes beyond
        plausible limits, adjustment errors, negative volume). Soft warnings
        (all-equal OHLC bars, stale prices) contribute to ``overall_score``
        but NEVER make a day unusable — limit-sealed bars and low-price
        no-change bars are normal A-share behavior.
      - ``limit_prices`` (limit_down, limit_up) exempts limit-sealed bars
        from even the soft warning.
      - ``max_hard_violations`` allows tolerating a small number of hard
        bad bars (default 0 = strict).

    Args:
        df: DataFrame with columns [open, high, low, close, volume] and
            optionally [date_int, time_int] for one stock-day.
        symbol: stock symbol for reporting.
        date_int: date as YYYYMMDD int.
        expected_bars_per_day: expected number of 1-min bars (240 for A-shares).
        price_spike_threshold: |return| threshold for spike detection.
        stale_max_consecutive: max consecutive identical closes before flagging.
        adjustment_dates: known corporate action dates for adjustment checking.
        limit_prices: optional (limit_down, limit_up) for limit-bar exemption.
        max_hard_violations: tolerated number of hard-violation bars.

    Returns:
        DataQualityReport with per-check scores and overall usability flag.
    """
    flags: dict[str, float] = {}
    details: dict[str, list] = {}

    n = len(df)
    if n == 0:
        return DataQualityReport(
            symbol=symbol, date_int=date_int, overall_score=1.0,
            flags={"empty": 1.0}, is_usable=False,
        )

    # 1. Bar count check
    bar_count_score = min(1.0, abs(n - expected_bars_per_day) / expected_bars_per_day)
    flags["bar_count"] = bar_count_score
    if n < expected_bars_per_day * 0.5:
        details["bar_count"] = [f"only {n}/{expected_bars_per_day} bars"]

    # 2. OHLC consistency — HARD (mathematical) vs SOFT (market behavior)
    hard_mask, soft_mask, ohlc_issues = detect_ohlc_inconsistencies(df, limit_prices)
    n_hard = int(hard_mask.sum())
    flags["ohlc_consistency"] = hard_mask.mean() if n > 0 else 0.0       # hard only
    flags["ohlc_all_equal_soft"] = soft_mask.mean() if n > 0 else 0.0    # soft, informational
    if ohlc_issues:
        details["ohlc_consistency"] = ohlc_issues

    # 3. Price spikes (hard: beyond plausible 1-min moves)
    n_spikes = 0
    if "close" in df.columns and n > 1:
        returns = df["close"].pct_change().fillna(0).to_numpy()
        spike_mask, spike_idx = detect_price_spikes(returns, threshold=price_spike_threshold)
        n_spikes = int(spike_mask.sum())
        flags["price_spikes"] = spike_mask.mean()
        if spike_idx:
            details["price_spikes"] = [f"bar {i}: ret={returns[i]:.4f}" for i in spike_idx[:10]]
    else:
        flags["price_spikes"] = 0.0

    # 4. Stale prices (SOFT warning — common on illiquid/limit-sealed stocks)
    if "close" in df.columns and "volume" in df.columns and n > 1:
        stale_mask, stale_idx = detect_stale_prices(
            df["close"].to_numpy(), df["volume"].to_numpy(),
            max_consecutive=stale_max_consecutive,
        )
        flags["stale_prices"] = stale_mask.mean()
        if stale_idx:
            details["stale_prices"] = [f"bars {stale_idx[0]}..{stale_idx[-1]}"]
    else:
        flags["stale_prices"] = 0.0

    # 5. Adjustment discontinuities (hard)
    n_adj = 0
    if adjustment_dates is not None and "close" in df.columns and "date_int" in df.columns:
        adj_mask, adj_idx = detect_adjustment_discontinuities(
            df["close"].to_numpy(),
            df["date_int"].to_numpy(),
            adjustment_dates,
        )
        n_adj = len(adj_idx)
        flags["adjustment_errors"] = adj_mask.mean() if len(adj_mask) > 0 else 0.0
        if adj_idx:
            details["adjustment_errors"] = [f"bar {i}" for i in adj_idx]
    else:
        flags["adjustment_errors"] = 0.0

    # 6. Volume sanity (hard: negative volume; soft: zero volume with price move)
    n_neg_vol = 0
    if "volume" in df.columns:
        vol = df["volume"].to_numpy()
        neg_vol = (vol < 0)
        n_neg_vol = int(neg_vol.sum())
        zero_vol_with_move = ((vol == 0) & (df["close"].diff().fillna(0) != 0)).mean()
        flags["volume_sanity"] = float(max(neg_vol.mean(), zero_vol_with_move))
        flags["volume_negative_hard"] = float(neg_vol.mean())
    else:
        flags["volume_sanity"] = 0.0
        flags["volume_negative_hard"] = 0.0

    # Overall score: weighted max of critical checks (soft warnings included
    # at low weight — they signal review, not exclusion)
    critical_checks = ["ohlc_consistency", "price_spikes", "adjustment_errors"]
    critical_max = max(flags.get(c, 0.0) for c in critical_checks)
    overall = 0.5 * critical_max + 0.5 * float(np.mean(list(flags.values())))

    # Usability: determined ONLY by hard checks.
    # Soft warnings (all-equal OHLC, stale prices) never exclude a day.
    total_hard_bars = n_hard + n_spikes + n_adj + n_neg_vol
    is_usable = (
        total_hard_bars <= max_hard_violations
        and bar_count_score < 0.5
    )

    return DataQualityReport(
        symbol=symbol,
        date_int=date_int,
        overall_score=float(overall),
        flags=flags,
        details=details,
        is_usable=is_usable,
    )
