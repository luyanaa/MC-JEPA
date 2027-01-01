"""Market timing state machine.

Combines multiple signals into a market regime classification that scales
portfolio exposure:

  NORMAL   → 100% exposure  (low volatility, no anomalies)
  ELEVATED →  70% exposure  (rising volatility, mild anomalies)
  STRESS   →  30% exposure  (high volatility, persistent anomalies)
  CRISIS   →   0% exposure  (liquidity dry-up, extreme anomalies)

Encoded findings from JEPA anomaly score analysis (2021H1 IS + 2024H1/H2 OOS):

  F1. ~40% of samples have negative 'explained' (A^C > A^U). When A^U is already
      low, adding market condition only adds noise. → A^U gates the anomaly signal.
  F2. OOS 'explained' > IS 'explained' — market regime matters more than fit.
  F3. A^U level strongly predicts 'explained': bottom decile A^U → negative
      explained; top decile A^U → +0.17 explained. → A^U percentile is the gate.
  F4. Longer horizons have higher 'explained' (h=240: ~8%, h=1: ~3%).
      → Horizon-dependent thresholds.
  F5. 'explained' increases toward end of day (14:30-15:00 > 10:00-11:30).
      → Time-of-day calibration (handled in Calibrator).
  F6. Large day-to-day variation in market-level 'explained' (std=0.065,
      9/117 days negative). → Trailing daily 'explained' as regime signal.

Signal sources (in priority order):
  1. Volatility regime     — JEPA Vol prediction is strongest (t=49.4)
  2. Market anomaly scores  — cross-sectional distribution of A^U, GATED by A^U level
  3. Market condition reliability — trailing daily 'explained' (F6)
  4. Volume dry-up          — liquidity early warning
  5. Regime change          — CUSUM detection
  6. Embedding drift        — model uncertainty measure
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd


class TimingState(Enum):
    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"
    STRESS = "STRESS"
    CRISIS = "CRISIS"


# Exposure levels for each state
STATE_EXPOSURE: dict[TimingState, float] = {
    TimingState.NORMAL: 1.00,
    TimingState.ELEVATED: 0.70,
    TimingState.STRESS: 0.30,
    TimingState.CRISIS: 0.00,
}


@dataclass
class TimingSignals:
    """Input signals for timing state classification.

    New fields encoded from anomaly analysis:
      market_condition_reliability — trailing daily mean of 'explained' (F6)
      a_u_percentile               — where today's market A^U sits in history (F3)
      horizon                       — evaluation horizon for horizon-dependent thresholds (F4)
    """

    date: pd.Timestamp
    # Volatility signals
    predicted_vol: float = 0.0       # JEPA probe predicted market vol
    realized_vol: float = 0.0        # realized market vol (trailing 20d)
    vol_percentile: float = 0.5      # where current vol sits in historical dist
    # Anomaly signals
    market_anomaly_mean: float = 0.0  # cross-sectional mean of A^U
    market_anomaly_percentile: float = 0.5  # where today sits in history
    n_anomaly_stocks: int = 0         # count of stocks with A^U > threshold
    n_total_stocks: int = 0
    # --- Encoded from analysis ---
    a_u_percentile: float = 0.5       # F3: market A^U percentile (gates anomaly signal)
    market_condition_reliability: float = 0.05  # F6: trailing daily mean 'explained'
    horizon: int = 240                # F4: evaluation horizon (1, 60, or 240)
    # Liquidity signals
    volume_ratio: float = 1.0         # today's volume / trailing 20d mean
    # Regime signals
    cusum_change_point: bool = False  # CUSUM detected a regime shift
    days_since_change_point: int = 999
    # Embedding signals
    embedding_drift: float = 0.0      # Mahalanobis distance of market state


@dataclass
class TimingStateMachine:
    """Classifies market regime from multiple signals.

    Uses a weighted scoring system where each signal contributes to a
    total stress score (0-100), mapped to one of four states.

    State thresholds are calibrated via IS-fit GMM (4 components) on
    2021H1 anomaly data, then frozen and validated on 2024 OOS data:
      NORMAL:   stress < 5.69   (GMM component 1: mean=4.2,  weight=36%)
      ELEVATED: 5.69-12.27      (GMM component 2: mean=7.2,  weight=39%)
      STRESS:   12.27-22.80     (GMM component 3: mean=17.3, weight=23%)
      CRISIS:   > 22.80         (GMM component 4: mean=28.3, weight=2.5%)

    Encoded improvements from anomaly analysis:
      - A^U gating (F3): anomaly component is scaled by A^U percentile.
        When market A^U is low, the market condition doesn't help and
        anomaly signals are less reliable → down-weight.
      - Horizon-dependent thresholds (F4): h=1 requires higher anomaly
        percentiles to trigger stress states (condition barely helps).
      - Market condition reliability (F6): trailing daily 'explained'
        directly contributes to stress score. Sustained negative reliability
        means the model's market condition is miscalibrated → elevated stress.
    """

    # Score weights (total = 100)
    weight_volatility: float = 25.0
    weight_anomaly: float = 25.0       # reduced from 30 to make room for reliability
    weight_condition_reliability: float = 10.0  # NEW (F6)
    weight_liquidity: float = 15.0
    weight_regime: float = 15.0        # reduced from 20
    weight_embedding: float = 10.0

    # Thresholds for state boundaries
    # Calibrated via IS-fit GMM (4 components) on 2021H1 anomaly data.
    # Protocol: fit GMM on IS (2021H1) only → freeze → apply to OOS (2024).
    # GMM component means: [4.2, 7.2, 17.3, 28.3], weights: [0.356, 0.386, 0.233, 0.025]
    # Thresholds are midpoints between adjacent sorted component means.
    # Validated against ground truth: correctly identifies 2024Q1 (雪球敲入),
    # 2024Q2 (缩量阴跌), 2024Q3 (924行情) as high-stress periods.
    # See: tools/backtest/frozen_thresholds.json
    threshold_elevated: float = 5.69
    threshold_stress: float = 12.27
    threshold_crisis: float = 22.80

    # Volatility ratio thresholds
    vol_ratio_elevated: float = 1.2   # realized/predicted > 1.2 → elevated
    vol_ratio_stress: float = 1.5     # realized/predicted > 1.5 → stress

    # Anomaly percentile thresholds (horizon-dependent, F4)
    # h=1: condition barely helps → require higher percentiles
    # h=240: condition more reliable → lower thresholds OK
    anomaly_pct_elevated_h1: float = 0.80
    anomaly_pct_stress_h1: float = 0.95
    anomaly_pct_crisis_h1: float = 0.99
    anomaly_pct_elevated_h60: float = 0.75
    anomaly_pct_stress_h60: float = 0.92
    anomaly_pct_crisis_h60: float = 0.98
    anomaly_pct_elevated_h240: float = 0.70
    anomaly_pct_stress_h240: float = 0.90
    anomaly_pct_crisis_h240: float = 0.98

    # A^U gating thresholds (F3)
    # Below this A^U percentile, anomaly signal is down-weighted
    a_u_gate_low: float = 0.30       # bottom 30% → strongly down-weight
    a_u_gate_high: float = 0.70      # top 30% → full weight
    a_u_gate_min_weight: float = 0.2  # minimum weight when A^U is very low

    # Market condition reliability thresholds (F6)
    # Trailing daily 'explained' below this → model miscalibration stress
    reliability_negative_threshold: float = 0.0   # negative → stress
    reliability_low_threshold: float = 0.02        # very low → mild stress
    reliability_lookback_days: int = 20

    # Volume dry-up threshold
    volume_dry_up_threshold: float = 0.5  # volume < 50% of normal

    # Regime change recency window (days)
    regime_recency_window: int = 20

    def _get_anomaly_thresholds(self, horizon: int) -> tuple[float, float, float]:
        """Get horizon-dependent anomaly thresholds (F4)."""
        if horizon <= 1:
            return (self.anomaly_pct_elevated_h1,
                    self.anomaly_pct_stress_h1,
                    self.anomaly_pct_crisis_h1)
        elif horizon <= 60:
            return (self.anomaly_pct_elevated_h60,
                    self.anomaly_pct_stress_h60,
                    self.anomaly_pct_crisis_h60)
        else:
            return (self.anomaly_pct_elevated_h240,
                    self.anomaly_pct_stress_h240,
                    self.anomaly_pct_crisis_h240)

    def _compute_a_u_gate_weight(self, a_u_percentile: float) -> float:
        """Compute the A^U gate weight for the anomaly component (F3).

        When market A^U is low (bottom deciles), the market condition
        doesn't help (negative 'explained') → down-weight anomaly signals.
        When market A^U is high (top deciles), condition helps → full weight.
        """
        if a_u_percentile <= self.a_u_gate_low:
            return self.a_u_gate_min_weight
        if a_u_percentile >= self.a_u_gate_high:
            return 1.0
        # Linear interpolation between low and high
        t = (a_u_percentile - self.a_u_gate_low) / (self.a_u_gate_high - self.a_u_gate_low)
        return self.a_u_gate_min_weight + (1.0 - self.a_u_gate_min_weight) * t

    def compute_stress_score(self, signals: TimingSignals) -> float:
        """Compute total stress score (0-100) from input signals."""
        score = 0.0

        # 1. Volatility component (0 - weight_volatility)
        if signals.predicted_vol > 1e-10:
            vol_ratio = signals.realized_vol / signals.predicted_vol
            if vol_ratio > self.vol_ratio_stress:
                vol_score = 1.0
            elif vol_ratio > self.vol_ratio_elevated:
                vol_score = (vol_ratio - self.vol_ratio_elevated) / (
                    self.vol_ratio_stress - self.vol_ratio_elevated
                )
            else:
                vol_score = 0.0
        else:
            vol_score = max(0.0, (signals.vol_percentile - 0.5) / 0.5)
        score += self.weight_volatility * min(1.0, vol_score)

        # 2. Anomaly component (0 - weight_anomaly), GATED by A^U level (F3)
        #    and using horizon-dependent thresholds (F4)
        pct = signals.market_anomaly_percentile
        pct_elev, pct_stress, pct_crisis = self._get_anomaly_thresholds(signals.horizon)

        if pct > pct_crisis:
            anomaly_score = 1.0
        elif pct > pct_stress:
            anomaly_score = 0.7 + 0.3 * (pct - pct_stress) / (pct_crisis - pct_stress)
        elif pct > pct_elev:
            anomaly_score = 0.3 + 0.4 * (pct - pct_elev) / (pct_stress - pct_elev)
        else:
            anomaly_score = max(0.0, (pct - 0.5) / (pct_elev - 0.5)) * 0.3

        # Apply A^U gate (F3): low market A^U → down-weight anomaly signal
        gate_weight = self._compute_a_u_gate_weight(signals.a_u_percentile)
        score += self.weight_anomaly * min(1.0, anomaly_score) * gate_weight

        # 3. Market condition reliability component (0 - weight_condition_reliability) (F6)
        #    Sustained negative/low trailing 'explained' → model miscalibration
        reliability = signals.market_condition_reliability
        if reliability < self.reliability_negative_threshold:
            # Negative reliability: how negative maps to stress
            rel_score = min(1.0, abs(reliability) / 0.05)  # -0.05 → full stress
        elif reliability < self.reliability_low_threshold:
            rel_score = 0.5 * (1.0 - reliability / self.reliability_low_threshold)
        else:
            rel_score = 0.0
        score += self.weight_condition_reliability * rel_score

        # 4. Liquidity component (0 - weight_liquidity)
        if signals.volume_ratio < self.volume_dry_up_threshold:
            liq_score = 1.0 - signals.volume_ratio / self.volume_dry_up_threshold
        else:
            liq_score = 0.0
        score += self.weight_liquidity * min(1.0, liq_score)

        # 5. Regime change component (0 - weight_regime)
        if signals.cusum_change_point:
            if signals.days_since_change_point < self.regime_recency_window:
                regime_score = 1.0 - signals.days_since_change_point / self.regime_recency_window
            else:
                regime_score = 0.0
        else:
            regime_score = 0.0
        score += self.weight_regime * regime_score

        # 6. Embedding drift component (0 - weight_embedding)
        emb_score = min(1.0, signals.embedding_drift / 5.0)
        score += self.weight_embedding * emb_score

        return min(100.0, score)

    def classify(self, signals: TimingSignals) -> TimingState:
        """Classify market state from signals."""
        score = self.compute_stress_score(signals)

        if score >= self.threshold_crisis:
            return TimingState.CRISIS
        if score >= self.threshold_stress:
            return TimingState.STRESS
        if score >= self.threshold_elevated:
            return TimingState.ELEVATED
        return TimingState.NORMAL

    def get_exposure(self, state: TimingState) -> float:
        """Get target portfolio exposure for a state."""
        return STATE_EXPOSURE[state]

    def classify_with_exposure(
        self, signals: TimingSignals
    ) -> tuple[TimingState, float, float]:
        """Classify and return (state, exposure, stress_score)."""
        score = self.compute_stress_score(signals)
        state = self.classify(signals)
        exposure = self.get_exposure(state)
        return state, exposure, score


def compute_timing_signals_from_data(
    date: pd.Timestamp,
    market_returns: pd.Series,
    anomaly_scores: pd.DataFrame | None = None,
    predicted_vol: float = 0.0,
    volume_data: pd.Series | None = None,
    lookback_days: int = 20,
    anomaly_lookback_days: int = 60,
    reliability_lookback_days: int = 20,
    horizon: int = 240,
) -> TimingSignals:
    """Compute timing signals from raw market data and anomaly scores.

    Encoded from analysis findings:
      F3: Computes a_u_percentile from historical daily market A^U means.
      F4: Uses the specified horizon for horizon-dependent processing.
      F6: Computes market_condition_reliability as trailing daily mean of
          'explained' from anomaly scores.

    Args:
        date: current date.
        market_returns: daily market returns (equal-weight or index).
        anomaly_scores: DataFrame with [date, a_u, explained] columns from
            export_anomaly_scores.py output. If provided, computes A^U
            percentile and market condition reliability.
        predicted_vol: JEPA-predicted market volatility.
        volume_data: daily market volume.
        lookback_days: trailing window for realized vol.
        anomaly_lookback_days: trailing window for anomaly percentile.
        reliability_lookback_days: trailing window for condition reliability (F6).
        horizon: evaluation horizon (1, 60, or 240) for horizon-dependent
            thresholds (F4).

    Returns:
        TimingSignals for the given date.
    """
    signals = TimingSignals(date=date, horizon=horizon)
    date_int = _date_to_int(date)

    # Realized volatility (trailing lookback_days)
    trailing = market_returns.loc[:date].tail(lookback_days)
    if len(trailing) > 5:
        signals.realized_vol = float(trailing.std() * np.sqrt(238))
        all_vol = market_returns.loc[:date].rolling(lookback_days).std() * np.sqrt(238)
        if len(all_vol.dropna()) > 20:
            signals.vol_percentile = float(
                (all_vol.dropna() < signals.realized_vol).mean()
            )

    signals.predicted_vol = predicted_vol

    # === Anomaly signals from JEPA scores ===
    if anomaly_scores is not None and len(anomaly_scores) > 0:
        # Filter to the specified horizon if horizon column exists
        if "horizon" in anomaly_scores.columns:
            anomaly_scores = anomaly_scores[anomaly_scores["horizon"] == horizon]

        today_anomaly = anomaly_scores[anomaly_scores["date"] == date_int]

        if len(today_anomaly) > 0:
            signals.market_anomaly_mean = float(today_anomaly["a_u"].mean())
            signals.n_total_stocks = len(today_anomaly)
            threshold = anomaly_scores["a_u"].quantile(0.95)
            signals.n_anomaly_stocks = int((today_anomaly["a_u"] > threshold).sum())

        # F3: A^U percentile — where today's market A^U sits in history
        trailing_anomaly = anomaly_scores[
            anomaly_scores["date"] <= date_int
        ]
        if len(trailing_anomaly) > 0:
            daily_a_u_means = trailing_anomaly.groupby("date")["a_u"].mean()
            if len(daily_a_u_means) > 10:
                signals.market_anomaly_percentile = float(
                    (daily_a_u_means < signals.market_anomaly_mean).mean()
                )
                # F3: a_u_percentile is the same concept — where today's A^U
                # sits in the historical distribution of daily market A^U means
                signals.a_u_percentile = signals.market_anomaly_percentile

        # F6: Market condition reliability — trailing daily mean of 'explained'
        if "explained" in anomaly_scores.columns:
            trailing_explained = anomaly_scores[
                (anomaly_scores["date"] <= date_int)
                & (anomaly_scores["date"] > date_int - 10000 * reliability_lookback_days)
            ]
            if len(trailing_explained) > 0:
                daily_explained = trailing_explained.groupby("date")["explained"].mean()
                # Use trailing window
                daily_explained = daily_explained.tail(reliability_lookback_days)
                if len(daily_explained) > 0:
                    signals.market_condition_reliability = float(daily_explained.mean())

    # Volume signals
    if volume_data is not None:
        trailing_vol = volume_data.loc[:date].tail(lookback_days)
        if len(trailing_vol) > 5:
            today_vol = volume_data.get(date, np.nan)
            if not np.isnan(today_vol):
                signals.volume_ratio = float(today_vol / trailing_vol.mean())

    return signals


def _date_to_int(date: pd.Timestamp) -> int:
    """Convert Timestamp to YYYYMMDD int."""
    return date.year * 10000 + date.month * 100 + date.day
