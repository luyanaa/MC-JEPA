#!/usr/bin/env python3
"""Historical Market Event Archive — systematic event labeling framework.

Addresses hindsight bias concern: instead of validating against "known events"
(ad-hoc, post-hoc), this module provides:

1. QUANTITATIVE event definitions (pre-registered, not subjective)
2. MULTI-SIGNAL event detection (independent of JEPA model)
3. BLIND validation protocol (thresholds fixed before seeing event labels)
4. EVENT DATABASE with provenance and severity ratings

Design principles:
  - Events are defined by QUANTITATIVE markers, not narrative descriptions
  - Event labels are generated INDEPENDENTLY of the JEPA anomaly scores
  - The timing model is evaluated on its ability to detect events it wasn't tuned on
  - All event definitions are versioned and pre-registered

Usage:
    python tools/backtest/event_archive.py build   # Build event database
    python tools/backtest/event_archive.py validate  # Blind validation
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


# ============================================================
# Event taxonomy — quantitative, pre-registered definitions
# ============================================================

class EventType(Enum):
    """Market event types with quantitative definitions."""
    CRASH = "crash"              # Sharp drawdown: max DD > threshold within window
    RALLY = "rally"              # Sharp run-up: max gain > threshold within window
    VOL_SPIKE = "vol_spike"      # Volatility regime shift: RV > percentile
    LIQUIDITY_DRY = "liq_dry"    # Volume dry-up: volume < percentile
    CORRELATION_BREAK = "corr_break"  # Cross-sectional dispersion spike
    REGIME_SHIFT = "regime_shift"     # CUSUM-detected mean shift
    SQUEEZE = "squeeze"          # Short squeeze: rapid gain + volume spike
    Capitulation = "capitulation"     # Volume climax + reversal


@dataclass
class EventDefinition:
    """Pre-registered quantitative event definition.

    All thresholds are fixed BEFORE looking at model outputs.
    Version is incremented when definitions change.
    """
    event_type: EventType
    version: str                    # e.g., "v1.0.0"
    description: str

    # Quantitative markers (all must be satisfiable from raw market data,
    # INDEPENDENT of JEPA model outputs)
    markers: dict[str, dict] = field(default_factory=dict)

    # Severity rating rules
    severity_rules: dict[str, dict] = field(default_factory=dict)

    # Minimum separation between events of same type (days)
    min_separation_days: int = 20

    # Detection window (days)
    detection_window_days: int = 60


# Pre-registered event definitions (v1.0.0)
# These are defined based on GENERAL market microstructure knowledge,
# NOT on specific historical episodes.
EVENT_DEFINITIONS: dict[EventType, EventDefinition] = {
    EventType.CRASH: EventDefinition(
        event_type=EventType.CRASH,
        version="v1.0.0",
        description="Sharp market drawdown within a short window",
        markers={
            "max_drawdown_pct": {"op": ">", "value": 0.08, "window_days": 20},
            "decline_days_ratio": {"op": ">", "value": 0.6, "window_days": 20},
        },
        severity_rules={
            "severe": {"max_drawdown_pct": 0.15},
            "moderate": {"max_drawdown_pct": 0.10},
            "mild": {"max_drawdown_pct": 0.08},
        },
        min_separation_days=30,
        detection_window_days=20,
    ),
    EventType.RALLY: EventDefinition(
        event_type=EventType.RALLY,
        version="v1.0.0",
        description="Sharp market run-up within a short window",
        markers={
            "max_gain_pct": {"op": ">", "value": 0.10, "window_days": 20},
            "advance_days_ratio": {"op": ">", "value": 0.6, "window_days": 20},
        },
        severity_rules={
            "severe": {"max_gain_pct": 0.20},
            "moderate": {"max_gain_pct": 0.15},
            "mild": {"max_gain_pct": 0.10},
        },
        min_separation_days=30,
        detection_window_days=20,
    ),
    EventType.VOL_SPIKE: EventDefinition(
        event_type=EventType.VOL_SPIKE,
        version="v1.0.0",
        description="Volatility regime shift — realized vol significantly above baseline",
        markers={
            "rv_percentile": {"op": ">", "value": 0.95, "lookback_days": 252},
            "rv_ratio": {"op": ">", "value": 2.0, "baseline_days": 60},
        },
        severity_rules={
            "severe": {"rv_percentile": 0.99},
            "moderate": {"rv_percentile": 0.97},
            "mild": {"rv_percentile": 0.95},
        },
        min_separation_days=20,
        detection_window_days=60,
    ),
    EventType.LIQUIDITY_DRY: EventDefinition(
        event_type=EventType.LIQUIDITY_DRY,
        version="v1.0.0",
        description="Sustained volume dry-up relative to baseline",
        markers={
            "volume_percentile": {"op": "<", "value": 0.10, "lookback_days": 252},
            "volume_ratio": {"op": "<", "value": 0.5, "baseline_days": 60},
            "sustained_days": {"op": ">=", "value": 10},
        },
        severity_rules={
            "severe": {"volume_percentile": 0.05},
            "moderate": {"volume_percentile": 0.08},
            "mild": {"volume_percentile": 0.10},
        },
        min_separation_days=30,
        detection_window_days=60,
    ),
    EventType.REGIME_SHIFT: EventDefinition(
        event_type=EventType.REGIME_SHIFT,
        version="v1.0.0",
        description="CUSUM-detected persistent shift in return mean",
        markers={
            "cusum_signal": {"op": ">", "value": 5.0},
            "shift_magnitude": {"op": ">", "value": 0.005},  # 50bp daily mean shift
        },
        severity_rules={
            "severe": {"shift_magnitude": 0.015},
            "moderate": {"shift_magnitude": 0.010},
            "mild": {"shift_magnitude": 0.005},
        },
        min_separation_days=60,
        detection_window_days=120,
    ),
}


@dataclass
class DetectedEvent:
    """A detected market event with full provenance."""
    event_id: str
    event_type: EventType
    definition_version: str
    start_date: str               # YYYYMMDD
    end_date: str                 # YYYYMMDD
    peak_date: str                # YYYYMMDD
    severity: str                 # "mild" | "moderate" | "severe"
    markers_triggered: dict[str, float]  # marker name → observed value
    detection_source: str         # which data source detected this
    # NOT included: any JEPA model output — events are model-independent

    def to_dict(self) -> dict:
        d = asdict(self)
        d["event_type"] = self.event_type.value
        return d


# ============================================================
# Event detection — INDEPENDENT of JEPA model
# ============================================================

class EventDetector:
    """Detects market events from raw market data, independent of JEPA.

    Uses only: daily market returns, volume, and cross-sectional statistics.
    Does NOT use: JEPA embeddings, anomaly scores, or any model output.
    """

    def __init__(self, definitions: dict[EventType, EventDefinition] | None = None):
        self.definitions = definitions or EVENT_DEFINITIONS

    def detect_all(
        self,
        market_returns: pd.Series,
        market_volume: pd.Series | None = None,
        cross_sectional_dispersion: pd.Series | None = None,
    ) -> list[DetectedEvent]:
        """Detect all events from raw market data.

        Args:
            market_returns: daily market returns (equal-weight or index).
            market_volume: daily market volume (optional).
            cross_sectional_dispersion: daily cross-sectional return dispersion (optional).

        Returns:
            List of detected events, sorted by date.
        """
        events = []

        for event_type, definition in self.definitions.items():
            detected = self._detect_event_type(
                event_type, definition, market_returns, market_volume,
                cross_sectional_dispersion,
            )
            events.extend(detected)

        # Sort by start date
        events.sort(key=lambda e: e.start_date)
        return events

    def _detect_event_type(
        self,
        event_type: EventType,
        definition: EventDefinition,
        returns: pd.Series,
        volume: pd.Series | None,
        dispersion: pd.Series | None,
    ) -> list[DetectedEvent]:
        """Detect events of a specific type."""
        if event_type == EventType.CRASH:
            return self._detect_crash(definition, returns)
        elif event_type == EventType.RALLY:
            return self._detect_rally(definition, returns)
        elif event_type == EventType.VOL_SPIKE:
            return self._detect_vol_spike(definition, returns)
        elif event_type == EventType.LIQUIDITY_DRY:
            return self._detect_liquidity_dry(definition, returns, volume)
        elif event_type == EventType.REGIME_SHIFT:
            return self._detect_regime_shift(definition, returns)
        return []

    def _detect_crash(self, definition: EventDefinition, returns: pd.Series) -> list[DetectedEvent]:
        """Detect crash events using ROLLING window drawdown (v1.1.0).

        Fix from v1.0.0: cumulative drawdown from all-time high created
        multi-year events in sustained bear markets. Now uses rolling
        N-day max drawdown with maximum event duration cap.
        """
        events = []
        window = definition.detection_window_days  # rolling window for DD calc
        dd_threshold = definition.markers["max_drawdown_pct"]["value"]
        max_duration = 60  # maximum event duration in days (NEW in v1.1.0)
        recovery_days = 5  # consecutive recovery days needed to end event (NEW)

        returns = returns.dropna()
        n = len(returns)

        # Rolling max drawdown: max peak-to-trough decline within trailing window
        rolling_max_dd = pd.Series(0.0, index=returns.index)
        for i in range(window, n):
            window_returns = returns.iloc[i - window:i]
            cum = (1 + window_returns).cumprod()
            run_max = cum.cummax()
            dd = ((cum - run_max) / run_max).min()
            rolling_max_dd.iloc[i] = dd

        in_event = False
        event_start = None
        event_peak_dd = 0.0
        event_peak_date = None
        recovery_counter = 0
        event_start_idx = 0

        for i, (date, dd) in enumerate(rolling_max_dd.items()):
            if dd < -dd_threshold and not in_event:
                in_event = True
                event_start = date
                event_start_idx = i
                event_peak_dd = dd
                event_peak_date = date
                recovery_counter = 0
            elif in_event:
                if dd < event_peak_dd:
                    event_peak_dd = dd
                    event_peak_date = date

                # Recovery: DD above half threshold
                if dd > -dd_threshold * 0.5:
                    recovery_counter += 1
                else:
                    recovery_counter = 0

                # End event if: recovered for N days OR max duration reached
                duration = i - event_start_idx
                if recovery_counter >= recovery_days or duration >= max_duration:
                    severity = self._rate_severity(
                        definition, "max_drawdown_pct", abs(event_peak_dd)
                    )
                    events.append(DetectedEvent(
                        event_id=f"CRASH_{event_start.strftime('%Y%m%d')}",
                        event_type=EventType.CRASH,
                        definition_version="v1.1.0",
                        start_date=event_start.strftime("%Y%m%d"),
                        end_date=date.strftime("%Y%m%d"),
                        peak_date=event_peak_date.strftime("%Y%m%d"),
                        severity=severity,
                        markers_triggered={"max_drawdown_pct": abs(event_peak_dd)},
                        detection_source="rolling_window_drawdown_v1.1.0",
                    ))
                    in_event = False
                    recovery_counter = 0

        # Close any open event at end of data
        if in_event and event_start is not None:
            severity = self._rate_severity(
                definition, "max_drawdown_pct", abs(event_peak_dd)
            )
            events.append(DetectedEvent(
                event_id=f"CRASH_{event_start.strftime('%Y%m%d')}",
                event_type=EventType.CRASH,
                definition_version="v1.1.0",
                start_date=event_start.strftime("%Y%m%d"),
                end_date=returns.index[-1].strftime("%Y%m%d"),
                peak_date=event_peak_date.strftime("%Y%m%d"),
                severity=severity,
                markers_triggered={"max_drawdown_pct": abs(event_peak_dd)},
                detection_source="rolling_window_drawdown_v1.1.0",
            ))

        return events

    def _detect_rally(self, definition: EventDefinition, returns: pd.Series) -> list[DetectedEvent]:
        """Detect rally events using ROLLING window gain (v1.1.0).

        Fix from v1.0.0: cumulative gain from all-time low created
        multi-year events in sustained bull markets.
        """
        events = []
        window = definition.detection_window_days
        gain_threshold = definition.markers["max_gain_pct"]["value"]
        max_duration = 60  # NEW in v1.1.0
        recovery_days = 5  # NEW in v1.1.0

        returns = returns.dropna()
        n = len(returns)

        # Rolling max gain within trailing window
        rolling_max_gain = pd.Series(0.0, index=returns.index)
        for i in range(window, n):
            window_returns = returns.iloc[i - window:i]
            cum = (1 + window_returns).cumprod()
            run_min = cum.cummin()
            gain = ((cum - run_min) / run_min).max()
            rolling_max_gain.iloc[i] = gain

        in_event = False
        event_start = None
        event_peak_gain = 0.0
        event_peak_date = None
        recovery_counter = 0
        event_start_idx = 0

        for i, (date, g) in enumerate(rolling_max_gain.items()):
            if g > gain_threshold and not in_event:
                in_event = True
                event_start = date
                event_start_idx = i
                event_peak_gain = g
                event_peak_date = date
                recovery_counter = 0
            elif in_event:
                if g > event_peak_gain:
                    event_peak_gain = g
                    event_peak_date = date

                if g < gain_threshold * 0.5:
                    recovery_counter += 1
                else:
                    recovery_counter = 0

                duration = i - event_start_idx
                if recovery_counter >= recovery_days or duration >= max_duration:
                    severity = self._rate_severity(
                        definition, "max_gain_pct", event_peak_gain
                    )
                    events.append(DetectedEvent(
                        event_id=f"RALLY_{event_start.strftime('%Y%m%d')}",
                        event_type=EventType.RALLY,
                        definition_version="v1.1.0",
                        start_date=event_start.strftime("%Y%m%d"),
                        end_date=date.strftime("%Y%m%d"),
                        peak_date=event_peak_date.strftime("%Y%m%d"),
                        severity=severity,
                        markers_triggered={"max_gain_pct": event_peak_gain},
                        detection_source="rolling_window_gain_v1.1.0",
                    ))
                    in_event = False
                    recovery_counter = 0

        if in_event and event_start is not None:
            severity = self._rate_severity(
                definition, "max_gain_pct", event_peak_gain
            )
            events.append(DetectedEvent(
                event_id=f"RALLY_{event_start.strftime('%Y%m%d')}",
                event_type=EventType.RALLY,
                definition_version="v1.1.0",
                start_date=event_start.strftime("%Y%m%d"),
                end_date=returns.index[-1].strftime("%Y%m%d"),
                peak_date=event_peak_date.strftime("%Y%m%d"),
                severity=severity,
                markers_triggered={"max_gain_pct": event_peak_gain},
                detection_source="rolling_window_gain_v1.1.0",
            ))

        return events

    def _detect_vol_spike(self, definition: EventDefinition, returns: pd.Series) -> list[DetectedEvent]:
        """Detect volatility spikes: RV significantly above baseline (v1.1.0).

        Added max duration cap and recovery counter.
        """
        events = []
        lookback = definition.markers["rv_percentile"]["lookback_days"]
        percentile_threshold = definition.markers["rv_percentile"]["value"]
        max_duration = 40  # NEW in v1.1.0
        recovery_days = 5   # NEW in v1.1.0

        returns = returns.dropna()
        rv = returns.rolling(20).std() * np.sqrt(238)
        rv_percentile = rv.rolling(lookback).apply(
            lambda x: (x < x.iloc[-1]).mean(), raw=False
        )

        in_event = False
        event_start = None
        event_peak_pct = 0.0
        event_peak_date = None
        recovery_counter = 0
        event_start_idx = 0

        for i, (date, pct) in enumerate(rv_percentile.items()):
            if not np.isnan(pct) and pct > percentile_threshold and not in_event:
                in_event = True
                event_start = date
                event_start_idx = i
                event_peak_pct = pct
                event_peak_date = date
                recovery_counter = 0
            elif in_event:
                if not np.isnan(pct) and pct > event_peak_pct:
                    event_peak_pct = pct
                    event_peak_date = date

                # Recovery: percentile drops below threshold - 0.05
                if np.isnan(pct) or pct < percentile_threshold - 0.05:
                    recovery_counter += 1
                else:
                    recovery_counter = 0

                duration = i - event_start_idx
                if recovery_counter >= recovery_days or duration >= max_duration:
                    severity = self._rate_severity(
                        definition, "rv_percentile", event_peak_pct
                    )
                    events.append(DetectedEvent(
                        event_id=f"VOLSPIKE_{event_start.strftime('%Y%m%d')}",
                        event_type=EventType.VOL_SPIKE,
                        definition_version=definition.version,
                        start_date=event_start.strftime("%Y%m%d"),
                        end_date=date.strftime("%Y%m%d"),
                        peak_date=event_peak_date.strftime("%Y%m%d"),
                        severity=severity,
                        markers_triggered={"rv_percentile": event_peak_pct},
                        detection_source="realized_volatility_percentile",
                    ))
                    in_event = False

        return events

    def _detect_liquidity_dry(
        self, definition: EventDefinition, returns: pd.Series, volume: pd.Series | None
    ) -> list[DetectedEvent]:
        """Detect liquidity dry-up: sustained low volume."""
        if volume is None:
            return []

        events = []
        lookback = definition.markers["volume_percentile"]["lookback_days"]
        percentile_threshold = definition.markers["volume_percentile"]["value"]
        sustained_days = definition.markers["sustained_days"]["value"]

        vol_percentile = volume.rolling(lookback).apply(
            lambda x: (x < x.iloc[-1]).mean(), raw=False
        )

        in_event = False
        event_start = None
        event_peak_pct = 1.0
        event_peak_date = None
        consecutive_low = 0

        for date, pct in vol_percentile.items():
            if not np.isnan(pct) and pct < percentile_threshold:
                consecutive_low += 1
                if consecutive_low >= sustained_days and not in_event:
                    in_event = True
                    event_start = date - pd.Timedelta(days=sustained_days)
                    event_peak_pct = pct
                    event_peak_date = date
                elif in_event:
                    if pct < event_peak_pct:
                        event_peak_pct = pct
                        event_peak_date = date
            else:
                consecutive_low = 0
                if in_event:
                    severity = self._rate_severity(
                        definition, "volume_percentile", event_peak_pct, invert=True
                    )
                    events.append(DetectedEvent(
                        event_id=f"LIQDRY_{event_start.strftime('%Y%m%d')}",
                        event_type=EventType.LIQUIDITY_DRY,
                        definition_version=definition.version,
                        start_date=event_start.strftime("%Y%m%d"),
                        end_date=date.strftime("%Y%m%d"),
                        peak_date=event_peak_date.strftime("%Y%m%d"),
                        severity=severity,
                        markers_triggered={"volume_percentile": event_peak_pct},
                        detection_source="volume_percentile",
                    ))
                    in_event = False

        return events

    def _detect_regime_shift(self, definition: EventDefinition, returns: pd.Series) -> list[DetectedEvent]:
        """Detect regime shifts using CUSUM."""
        events = []
        threshold = definition.markers["cusum_signal"]["value"]

        returns = returns.dropna()
        n = len(returns)
        cusum_pos = np.zeros(n)
        cusum_neg = np.zeros(n)
        mean_so_far = returns.expanding().mean()

        for i in range(1, n):
            deviation = returns.iloc[i] - mean_so_far.iloc[i]
            cusum_pos[i] = max(0, cusum_pos[i - 1] + deviation - 0.001)
            cusum_neg[i] = max(0, cusum_neg[i - 1] - deviation - 0.001)

            if cusum_pos[i] > threshold or cusum_neg[i] > threshold:
                date = returns.index[i]
                direction = "up" if cusum_pos[i] > cusum_neg[i] else "down"
                shift_mag = abs(mean_so_far.iloc[i] - mean_so_far.iloc[max(0, i - 60)])

                severity = self._rate_severity(
                    definition, "shift_magnitude", shift_mag
                )
                events.append(DetectedEvent(
                    event_id=f"REGIME_{date.strftime('%Y%m%d')}_{direction}",
                    event_type=EventType.REGIME_SHIFT,
                    definition_version=definition.version,
                    start_date=date.strftime("%Y%m%d"),
                    end_date=date.strftime("%Y%m%d"),
                    peak_date=date.strftime("%Y%m%d"),
                    severity=severity,
                    markers_triggered={
                        "cusum_signal": max(cusum_pos[i], cusum_neg[i]),
                        "shift_magnitude": shift_mag,
                        "direction": direction,
                    },
                    detection_source="cusum_regime_shift",
                ))
                # Reset CUSUM after detection
                cusum_pos[i] = 0
                cusum_neg[i] = 0

        return events

    def _rate_severity(
        self, definition: EventDefinition, marker: str, value: float, invert: bool = False
    ) -> str:
        """Rate event severity based on pre-registered rules."""
        rules = definition.severity_rules
        for severity in ["severe", "moderate", "mild"]:
            if severity in rules and marker in rules[severity]:
                threshold = rules[severity][marker]
                if invert:
                    if value < threshold:
                        return severity
                else:
                    if value > threshold:
                        return severity
        return "mild"


# ============================================================
# Blind validation protocol
# ============================================================

@dataclass
class BlindValidationResult:
    """Result of blind validation: model detections vs independent events."""

    event_id: str
    event_type: str
    event_severity: str
    event_start: str
    event_end: str

    # Model detection during event window
    model_max_stress: float
    model_max_state: str
    model_days_stress_or_crisis: int
    model_days_total: int

    # Detection metrics
    detected: bool               # Did model flag STRESS/CRISIS during event?
    detection_delay_days: int    # Days from event start to first model flag
    false_positive_days: int     # STRESS/CRISIS days OUTSIDE event windows

    def to_dict(self) -> dict:
        return asdict(self)


def run_blind_validation(
    detected_events: list[DetectedEvent],
    model_results: pd.DataFrame,
    stress_threshold_state: str = "STRESS",
) -> list[BlindValidationResult]:
    """Run blind validation: compare model outputs vs independent event detections.

    Args:
        detected_events: Events detected INDEPENDENTLY from raw market data.
        model_results: DataFrame with [date, state, stress_score] from timing model.
        stress_threshold_state: minimum state considered "detected" (STRESS or CRISIS).

    Returns:
        List of BlindValidationResult, one per event.
    """
    results = []
    model_results = model_results.copy()
    model_results["date_int"] = model_results["date"].astype(int)

    # Build event window mask
    event_windows = set()
    for event in detected_events:
        start = int(event.start_date)
        end = int(event.end_date)
        for d in model_results["date_int"]:
            if start <= d <= end:
                event_windows.add(d)

    for event in detected_events:
        start = int(event.start_date)
        end = int(event.end_date)

        window_data = model_results[
            (model_results["date_int"] >= start) & (model_results["date_int"] <= end)
        ]

        if len(window_data) == 0:
            continue

        stress_states = ["STRESS", "CRISIS"]
        detected_days = window_data[window_data["state"].isin(stress_states)]
        detected = len(detected_days) > 0

        # Detection delay
        delay = -1
        if detected:
            first_detect = detected_days.iloc[0]["date_int"]
            delay = first_detect - start

        # False positives outside event windows
        outside_data = model_results[~model_results["date_int"].isin(event_windows)]
        false_positives = len(outside_data[outside_data["state"].isin(stress_states)])

        results.append(BlindValidationResult(
            event_id=event.event_id,
            event_type=event.event_type.value,
            event_severity=event.severity,
            event_start=event.start_date,
            event_end=event.end_date,
            model_max_stress=float(window_data["stress_score"].max()),
            model_max_state=window_data.loc[window_data["stress_score"].idxmax(), "state"],
            model_days_stress_or_crisis=len(detected_days),
            model_days_total=len(window_data),
            detected=detected,
            detection_delay_days=delay,
            false_positive_days=false_positives,
        ))

    return results


# ============================================================
# CLI
# ============================================================

def build_event_archive(
    returns_path: str,
    volume_path: str | None = None,
    output_path: str = "event_archive.json",
) -> list[DetectedEvent]:
    """Build event archive from raw market data."""
    returns_df = pd.read_parquet(returns_path)
    returns = returns_df.set_index("date")["return"]
    returns.index = pd.to_datetime(returns.index.astype(str), format="%Y%m%d")

    volume = None
    if volume_path:
        vol_df = pd.read_parquet(volume_path)
        volume = vol_df.set_index("date")["volume"]
        volume.index = pd.to_datetime(volume.index.astype(str), format="%Y%m%d")

    detector = EventDetector()
    events = detector.detect_all(returns, volume)

    # Save archive
    archive = {
        "version": "v1.0.0",
        "created": datetime.now().isoformat(),
        "definitions_version": "v1.0.0",
        "n_events": len(events),
        "events": [e.to_dict() for e in events],
    }
    with open(output_path, "w") as f:
        json.dump(archive, f, indent=2, default=str)

    print(f"Built event archive: {len(events)} events → {output_path}")
    for e in events:
        print(f"  {e.event_id}: {e.severity} ({e.start_date} to {e.end_date})")

    return events


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "validate", "list-definitions"])
    parser.add_argument("--returns", type=str, help="Path to returns parquet")
    parser.add_argument("--volume", type=str, help="Path to volume parquet")
    parser.add_argument("--output", type=str, default="event_archive.json")
    args = parser.parse_args()

    if args.command == "list-definitions":
        print("Pre-registered Event Definitions (v1.0.0):")
        print("=" * 60)
        for et, defn in EVENT_DEFINITIONS.items():
            print(f"\n  {et.value.upper()} ({defn.version})")
            print(f"    {defn.description}")
            print(f"    Markers: {json.dumps(defn.markers, indent=6)}")
            print(f"    Severity: {json.dumps(defn.severity_rules, indent=6)}")

    elif args.command == "build":
        if not args.returns:
            print("Error: --returns required for build")
            return
        build_event_archive(args.returns, args.volume, args.output)

    elif args.command == "validate":
        print("Blind validation requires:")
        print("  1. Event archive (from 'build' command)")
        print("  2. Model results (from timing experiment)")
        print("  Run experiment_is_fit_gmm.py first, then validate.")


if __name__ == "__main__":
    main()
