"""Calibration of anomaly scores by market session, time-of-day, and liquidity group.

Critical insight: the "normal" level of volatility at market open may already
exceed the "extreme" level at mid-day. A single global threshold would flag
every opening bar as anomalous and miss real mid-day anomalies.

This module provides:
  1. Group definition (session, time-of-day bucket, liquidity tier)
  2. Per-group score normalization (robust z-score within group)
  3. Adaptive conformal calibration for dynamic threshold adjustment
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# --- Group definitions ---

def session_of_time(time_int: int) -> str:
    """Classify a HHMMSS time into a trading session."""
    hh = time_int // 10000
    mm = (time_int // 100) % 100
    if (hh == 9 and mm >= 30) or (hh == 10) or (hh == 11 and mm <= 30):
        return "morning"
    if (hh == 13) or (hh == 14) or (hh == 15 and mm == 0):
        return "afternoon"
    return "other"


def time_of_day_bucket(time_int: int, bucket_minutes: int = 30) -> str:
    """Classify time into intraday buckets (e.g., '09:30-10:00', '10:00-10:30')."""
    hh = time_int // 10000
    mm = (time_int // 100) % 100
    total_min = hh * 60 + mm
    bucket_start = (total_min // bucket_minutes) * bucket_minutes
    bh = bucket_start // 60
    bm = bucket_start % 60
    bucket_end = bucket_start + bucket_minutes
    eh = bucket_end // 60
    em = bucket_end % 60
    return f"{bh:02d}:{bm:02d}-{eh:02d}:{em:02d}"


def liquidity_tier_of_stock(
    median_daily_amount: float,
    high_threshold: float = 1e8,   # 100M CNY
    low_threshold: float = 1e7,    # 10M CNY
) -> str:
    """Classify a stock into a liquidity tier based on median daily turnover."""
    if median_daily_amount >= high_threshold:
        return "high"
    if median_daily_amount >= low_threshold:
        return "mid"
    return "low"


def market_cap_tier_of_stock(market_cap: float) -> str:
    """Classify by market cap (for A-shares, approximate thresholds)."""
    if market_cap >= 1e11:   # 100B CNY
        return "large"
    if market_cap >= 2e10:   # 20B CNY
        return "mid"
    return "small"


# --- Calibrator ---

@dataclass
class GroupCalibration:
    """Calibration statistics for one group."""

    group_key: str
    count: int = 0
    median: dict[str, float] = field(default_factory=dict)
    mad: dict[str, float] = field(default_factory=dict)
    quantiles: dict[str, dict[float, float]] = field(default_factory=dict)

    def normalize(self, score_name: str, value: float) -> float:
        """Normalize a score to a robust z-score within this group."""
        med = self.median.get(score_name, 0.0)
        mad = self.mad.get(score_name, 1.0)
        if mad < 1e-10:
            return 0.0
        return (value - med) / (1.4826 * mad)

    def threshold(self, score_name: str, quantile: float = 0.99) -> float:
        """Get the threshold at a given quantile for this group."""
        q = self.quantiles.get(score_name, {})
        # Find the closest stored quantile
        if not q:
            return float("inf")
        closest = min(q.keys(), key=lambda x: abs(x - quantile))
        return q[closest]


class Calibrator:
    """Multi-group calibrator for anomaly scores.

    Maintains separate calibration statistics for each (session, time bucket,
    liquidity tier) group, so scores are comparable across groups.

    Usage:
        cal = Calibrator()
        cal.fit(scores_df, group_cols=["session", "time_bucket", "liquidity_tier"])
        normalized_df = cal.transform(scores_df)
    """

    def __init__(self) -> None:
        self.groups: dict[str, GroupCalibration] = {}
        self.score_columns: list[str] = []
        self.group_columns: list[str] = []
        self._fitted: bool = False

    def _make_group_key(self, row: pd.Series) -> str:
        parts = [str(row[c]) for c in self.group_columns]
        return "|".join(parts)

    def fit(
        self,
        df: pd.DataFrame,
        group_cols: list[str],
        score_cols: list[str],
        quantiles: list[float] | None = None,
    ) -> "Calibrator":
        """Fit calibration statistics from historical anomaly scores.

        Args:
            df: DataFrame with group columns and score columns.
            group_cols: columns defining calibration groups.
            score_cols: anomaly score columns to calibrate.
            quantiles: quantiles to precompute for threshold lookup.
        """
        if quantiles is None:
            quantiles = [0.50, 0.75, 0.90, 0.95, 0.99, 0.999]

        self.group_columns = group_cols
        self.score_columns = score_cols
        self.groups = {}

        for _, row in df.iterrows():
            key = self._make_group_key(row)
            if key not in self.groups:
                self.groups[key] = GroupCalibration(group_key=key)

        # Collect values per group per score
        group_values: dict[str, dict[str, list[float]]] = {
            k: {c: [] for c in score_cols} for k in self.groups
        }

        for _, row in df.iterrows():
            key = self._make_group_key(row)
            for col in score_cols:
                val = row.get(col)
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    group_values[key][col].append(float(val))

        # Compute statistics
        for key, gc in self.groups.items():
            gc.count = len(group_values[key][score_cols[0]]) if score_cols else 0
            for col in score_cols:
                vals = np.array(group_values[key][col])
                if len(vals) == 0:
                    continue
                gc.median[col] = float(np.median(vals))
                gc.mad[col] = float(np.median(np.abs(vals - gc.median[col])))
                gc.quantiles[col] = {
                    q: float(np.quantile(vals, q)) for q in quantiles
                }

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize scores in df using fitted group statistics.

        Adds a '_norm' suffix column for each score column.
        """
        if not self._fitted:
            raise RuntimeError("Calibrator must be fit before transform")

        df = df.copy()
        for col in self.score_columns:
            norm_col = f"{col}_norm"
            df[norm_col] = 0.0

        for idx, row in df.iterrows():
            key = self._make_group_key(row)
            gc = self.groups.get(key)
            if gc is None:
                continue
            for col in self.score_columns:
                val = row.get(col)
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    df.at[idx, f"{col}_norm"] = gc.normalize(col, float(val))

        return df

    def get_threshold(
        self,
        row: pd.Series,
        score_col: str,
        quantile: float = 0.99,
    ) -> float:
        """Get the calibrated threshold for a specific row's group."""
        key = self._make_group_key(row)
        gc = self.groups.get(key)
        if gc is None:
            return float("inf")
        return gc.threshold(score_col, quantile)

    def summary(self) -> pd.DataFrame:
        """Return a summary DataFrame of all group calibration stats."""
        rows = []
        for key, gc in self.groups.items():
            row = {"group": key, "count": gc.count}
            for col in self.score_columns:
                row[f"{col}_median"] = gc.median.get(col, np.nan)
                row[f"{col}_mad"] = gc.mad.get(col, np.nan)
                row[f"{col}_q99"] = gc.quantiles.get(col, {}).get(0.99, np.nan)
            rows.append(row)
        return pd.DataFrame(rows)


# --- Adaptive Conformal Calibration ---

class AdaptiveConformalCalibrator:
    """Adaptive conformal prediction for dynamic anomaly threshold calibration.

    Maintains a running quantile of nonconformity scores and adapts the
    threshold as the distribution shifts. This handles regime changes without
    manual re-calibration.

    Reference: Gibbs & Candes (2021), "Adaptive Conformal Inference Under
    Distribution Shift."
    """

    def __init__(
        self,
        alpha: float = 0.05,
        gamma: float = 0.01,
        initial_threshold: float = 1.0,
    ) -> None:
        self.alpha = alpha              # target miscoverage rate
        self.gamma = gamma              # adaptation step size
        self.threshold = initial_threshold
        self.errors: list[float] = []   # recent |score - threshold| errors

    def update(self, score: float) -> bool:
        """Update the threshold with a new observed score.

        Uses the adaptive conformal inference update:
            threshold += gamma * (1{score > threshold} - alpha)

        - When score > threshold (anomaly detected): threshold increases
          (become more conservative, since anomalies are frequent)
        - When score <= threshold (normal): threshold decreases
          (become more sensitive, since anomalies are rare)

        Args:
            score: the latest anomaly score.

        Returns:
            True if the score exceeds the current threshold (anomaly detected).
        """
        is_anomaly = score > self.threshold
        err = (1.0 if is_anomaly else 0.0) - self.alpha
        self.threshold += self.gamma * err
        self.threshold = max(0.0, self.threshold)
        self.errors.append(err)
        # Keep only recent history
        if len(self.errors) > 1000:
            self.errors = self.errors[-1000:]
        return is_anomaly

    def get_threshold(self) -> float:
        return self.threshold

    def reset(self, threshold: float = 1.0) -> None:
        self.threshold = threshold
        self.errors = []


# ============================================================
# Encoded from JEPA anomaly score analysis (2021H1 IS + 2024 OOS)
# ============================================================
#
# Findings that motivated these functions:
#   F3: A^U level strongly predicts 'explained' — calibration must be
#       horizon-aware (F4) and time-of-day-aware (F5).
#   F4: h=1 explained ~3%, h=240 explained ~8% — different horizons need
#       different thresholds.
#   F5: 'explained' increases toward end of day — time-of-day buckets
#       must be fine-grained (not just morning/afternoon).
#   F6: Daily 'explained' varies significantly — a trailing reliability
#       measure should be computed alongside calibration.


def horizon_group(horizon: int) -> str:
    """Classify horizon into a calibration group (F4).

    h=1 and h=60 have significantly lower 'explained' than h=240,
    so they need separate calibration.
    """
    if horizon <= 1:
        return "h1"
    if horizon <= 60:
        return "h60"
    return "h240"


def fine_time_of_day_bucket(time_int: int) -> str:
    """Fine-grained time-of-day bucket for calibration (F5).

    Based on analysis: 'explained' increases monotonically toward end of day.
    Buckets aligned with the 8 decision times from anomaly score export:
      10:00, 10:30, 11:00, 11:30, 13:30, 14:00, 14:30, 15:00
    """
    hh = time_int // 10000
    mm = (time_int // 100) % 100
    total_min = hh * 60 + mm

    if total_min < 11 * 60:          # 10:00, 10:30
        return "morning_early"
    if total_min < 13 * 60 + 30:     # 11:00, 11:30
        return "morning_late"
    if total_min < 14 * 60 + 30:     # 13:30, 14:00
        return "afternoon_early"
    return "afternoon_late"           # 14:30, 15:00


def prepare_calibration_groups(
    df: pd.DataFrame,
    time_col: str = "time",
    horizon_col: str = "horizon",
    liquidity_tier_col: str | None = None,
) -> pd.DataFrame:
    """Add recommended calibration group columns to an anomaly scores DataFrame.

    Encoded from analysis findings F4 (horizon) and F5 (time-of-day).

    Args:
        df: anomaly scores DataFrame with at least [time, horizon] columns.
        time_col: column name for HHMMSS time integers.
        horizon_col: column name for horizon values.
        liquidity_tier_col: optional pre-computed liquidity tier column.

    Returns:
        DataFrame with added columns: session, time_bucket, horizon_group.
    """
    df = df.copy()

    if time_col in df.columns:
        df["session"] = df[time_col].apply(session_of_time)
        df["time_bucket"] = df[time_col].apply(fine_time_of_day_bucket)

    if horizon_col in df.columns:
        df["horizon_group"] = df[horizon_col].apply(horizon_group)

    return df


def recommended_group_cols(has_liquidity: bool = False) -> list[str]:
    """Return the recommended calibration group columns.

    Based on analysis findings:
      - horizon_group (F4): h=1/h=60/h=240 have different 'explained' levels
      - time_bucket (F5): fine-grained time-of-day matters
      - session: morning vs afternoon baseline difference
      - liquidity_tier (optional): if available
    """
    cols = ["horizon_group", "time_bucket", "session"]
    if has_liquidity:
        cols.append("liquidity_tier")
    return cols


def calibrate_anomaly_scores(
    scores_df: pd.DataFrame,
    score_cols: list[str] | None = None,
    has_liquidity: bool = False,
    liquidity_tier_col: str | None = None,
    quantiles: list[float] | None = None,
) -> tuple[pd.DataFrame, Calibrator]:
    """Full calibration pipeline for JEPA anomaly scores.

    Encoded from analysis of 2021H1 IS + 2024H1/H2 OOS anomaly scores.

    Steps:
      1. Add calibration group columns (horizon, time-of-day, session)
      2. Fit Calibrator on the recommended groups
      3. Transform scores to group-normalized z-scores

    Args:
        scores_df: DataFrame from export_anomaly_scores.py with columns
            [symbol, date, time, horizon, a_u, a_c, a_idio, explained, ...].
        score_cols: columns to calibrate (default: [a_u, a_c, a_idio, explained]).
        has_liquidity: whether liquidity_tier column is available.
        liquidity_tier_col: name of liquidity tier column if has_liquidity.
        quantiles: quantiles to precompute for threshold lookup.

    Returns:
        (calibrated_df, fitted_calibrator)
    """
    if score_cols is None:
        score_cols = ["a_u", "a_c", "a_idio", "explained"]

    # Step 1: Add group columns
    df = prepare_calibration_groups(
        scores_df,
        liquidity_tier_col=liquidity_tier_col,
    )

    # Step 2: Determine group columns
    group_cols = recommended_group_cols(has_liquidity=has_liquidity)
    if has_liquidity and liquidity_tier_col:
        group_cols = [liquidity_tier_col if c == "liquidity_tier" else c for c in group_cols]

    # Filter to columns that actually exist
    group_cols = [c for c in group_cols if c in df.columns]
    score_cols = [c for c in score_cols if c in df.columns]

    # Step 3: Fit and transform
    cal = Calibrator()
    cal.fit(df, group_cols=group_cols, score_cols=score_cols, quantiles=quantiles)
    calibrated = cal.transform(df)

    return calibrated, cal


def compute_daily_condition_reliability(
    scores_df: pd.DataFrame,
    date_col: str = "date",
    explained_col: str = "explained",
    horizon_col: str = "horizon",
    horizon: int | None = None,
) -> pd.Series:
    """Compute daily market condition reliability from anomaly scores (F6).

    This is the trailing daily mean of 'explained' — used as a signal in
    the TimingStateMachine to detect when the market condition is
    miscalibrated (sustained negative 'explained').

    Args:
        scores_df: anomaly scores DataFrame.
        date_col: date column name.
        explained_col: 'explained' column name.
        horizon_col: horizon column name.
        horizon: filter to specific horizon (None = all horizons).

    Returns:
        Series indexed by date with daily mean 'explained'.
    """
    df = scores_df
    if horizon is not None and horizon_col in df.columns:
        df = df[df[horizon_col] == horizon]

    daily = df.groupby(date_col)[explained_col].mean()
    return daily


def compute_trailing_reliability(
    scores_df: pd.DataFrame,
    lookback_days: int = 20,
    **kwargs,
) -> pd.Series:
    """Compute trailing rolling mean of daily condition reliability (F6).

    Args:
        scores_df: anomaly scores DataFrame.
        lookback_days: trailing window in trading days.
        **kwargs: passed to compute_daily_condition_reliability.

    Returns:
        Series indexed by date with trailing mean 'explained'.
    """
    daily = compute_daily_condition_reliability(scores_df, **kwargs)
    return daily.rolling(window=lookback_days, min_periods=5).mean()
