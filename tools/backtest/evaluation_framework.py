#!/usr/bin/env python3
"""Rigorous event detection evaluation framework.

Addresses P0-6 (inconsistent metrics) and P0-7 (missing random baselines).

P0-6 fixes:
  - Reports Recall, FPR, Precision, Delay, Alert Frequency separately for
    each detection strategy: Compound, HMM, Compound OR HMM, Compound AND HMM.
  - Delay uses the EARLIEST detection time across all triggered strategies.
  - Union FPR is explicitly computed (not bounded).

P0-7 fixes:
  - Random baseline: same daily alert probability, i.i.d. Bernoulli.
  - Block permutation: preserves alert clustering by permuting blocks.
  - Circular shift: rotates the entire alert sequence by a random offset.
  - Event clustering: merges overlapping events into clusters.
  - Multi-window evaluation: 1, 3, 5, 10, 20 day detection windows.

Usage:
    from tools.backtest.evaluation_framework import (
        evaluate_strategy,
        evaluate_all_strategies,
        run_random_baselines,
        cluster_events,
    )
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Event clustering (P0-7)
# ============================================================

@dataclass
class EventCluster:
    """A cluster of overlapping or adjacent events."""
    cluster_id: str
    event_ids: list[str]
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    event_types: list[str]


def cluster_events(
    events: list,
    max_gap_days: int = 5,
) -> list[EventCluster]:
    """Merge overlapping or nearby events into clusters.

    Events within max_gap_days of each other are merged. This prevents
    a single alert from counting as multiple "detections" when events
    are highly correlated (e.g., 2024-09-27 Rally + VolSpike).

    Args:
        events: list of DetectedEvent objects with start_date, end_date, event_id.
        max_gap_days: maximum gap between events to merge into one cluster.

    Returns:
        List of EventCluster objects.
    """
    if not events:
        return []

    # Sort by start date
    sorted_events = sorted(events, key=lambda e: pd.Timestamp(e.start_date))

    clusters = []
    current_cluster_events = [sorted_events[0]]
    current_start = pd.Timestamp(sorted_events[0].start_date)
    current_end = pd.Timestamp(sorted_events[0].end_date)

    for event in sorted_events[1:]:
        event_start = pd.Timestamp(event.start_date)
        event_end = pd.Timestamp(event.end_date)

        gap = (event_start - current_end).days

        if gap <= max_gap_days:
            # Merge into current cluster
            current_cluster_events.append(event)
            current_end = max(current_end, event_end)
        else:
            # Start new cluster
            clusters.append(EventCluster(
                cluster_id=f"CLUSTER_{len(clusters):03d}",
                event_ids=[e.event_id for e in current_cluster_events],
                start_date=current_start,
                end_date=current_end,
                event_types=[e.event_type.value for e in current_cluster_events],
            ))
            current_cluster_events = [event]
            current_start = event_start
            current_end = event_end

    # Don't forget the last cluster
    clusters.append(EventCluster(
        cluster_id=f"CLUSTER_{len(clusters):03d}",
        event_ids=[e.event_id for e in current_cluster_events],
        start_date=current_start,
        end_date=current_end,
        event_types=[e.event_type.value for e in current_cluster_events],
    ))

    return clusters


# ============================================================
# Strategy evaluation (P0-6)
# ============================================================

@dataclass
class StrategyMetrics:
    """Metrics for a single detection strategy."""
    strategy_name: str
    recall: float
    fpr: float
    precision: float
    avg_delay_days: float | None
    max_delay_days: int | None
    alert_frequency: float
    n_events: int
    n_detected: int
    n_alerts: int
    n_outside_days: int
    n_false_positives: int
    window_days: int

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "window_days": self.window_days,
            "recall": round(self.recall, 4),
            "fpr": round(self.fpr, 4),
            "precision": round(self.precision, 4),
            "avg_delay_days": round(self.avg_delay_days, 2) if self.avg_delay_days is not None else None,
            "max_delay_days": self.max_delay_days,
            "alert_frequency": round(self.alert_frequency, 4),
            "n_events": self.n_events,
            "n_detected": self.n_detected,
            "n_alerts": self.n_alerts,
            "n_false_positives": self.n_false_positives,
            "n_outside_days": self.n_outside_days,
        }


def _compute_event_windows(
    events: list,
    all_dates: pd.DatetimeIndex,
    window_days: int,
) -> tuple[list[tuple[pd.Timestamp, pd.Timestamp]], set[pd.Timestamp]]:
    """Compute detection windows and protected (event) dates.

    Returns:
        windows: list of (start, monitor_end) tuples for each event.
        protected_dates: set of all dates within any event window.
    """
    windows = []
    protected = set()

    for event in events:
        start = pd.Timestamp(event.start_date)
        end = pd.Timestamp(event.end_date)
        monitor_end = start + pd.Timedelta(days=window_days)

        # Only include events that overlap with available data
        if end < all_dates.min() or start > all_dates.max():
            continue

        windows.append((start, monitor_end))

        # Mark all dates in [start, max(end, monitor_end)] as protected
        protected_start = max(start, all_dates.min())
        protected_end = min(max(end, monitor_end), all_dates.max())
        mask = (all_dates >= protected_start) & (all_dates <= protected_end)
        protected.update(all_dates[mask])

    return windows, protected


def evaluate_strategy(
    dates: pd.DatetimeIndex,
    alerts: np.ndarray,
    events: list,
    strategy_name: str,
    window_days: int = 20,
) -> StrategyMetrics:
    """Evaluate a single detection strategy against events.

    Args:
        dates: DatetimeIndex of observation dates.
        alerts: boolean array of alerts (True = alert on that day).
        events: list of DetectedEvent objects.
        strategy_name: name for reporting.
        window_days: detection window in calendar days from event start.

    Returns:
        StrategyMetrics with recall, FPR, precision, delay, alert frequency.
    """
    alerts = np.asarray(alerts, dtype=bool)
    n_days = len(dates)
    alert_frequency = alerts.mean()

    windows, protected = _compute_event_windows(events, dates, window_days)
    n_events = len(windows)

    if n_events == 0:
        return StrategyMetrics(
            strategy_name=strategy_name,
            recall=0.0, fpr=0.0, precision=0.0,
            avg_delay_days=None, max_delay_days=None,
            alert_frequency=alert_frequency,
            n_events=0, n_detected=0, n_alerts=int(alerts.sum()),
            n_outside_days=n_days, n_false_positives=int(alerts.sum()),
            window_days=window_days,
        )

    # Detection: for each event, check if any alert fires within window
    detected = 0
    delays = []

    for start, monitor_end in windows:
        mask = (dates >= start) & (dates <= monitor_end)
        window_alerts = alerts[mask]
        window_dates = dates[mask]

        if window_alerts.any():
            detected += 1
            first_alert_idx = np.argmax(window_alerts)
            first_alert_date = window_dates[first_alert_idx]
            delays.append((first_alert_date - start).days)

    recall = detected / n_events

    # False positives: alerts outside all protected windows
    outside_mask = ~dates.isin(protected)
    outside_alerts = alerts[outside_mask]
    n_outside = int(outside_mask.sum())
    n_fp = int(outside_alerts.sum())
    fpr = n_fp / n_outside if n_outside > 0 else 0.0

    # Precision: of all alerts, how many fall within event windows
    n_alerts = int(alerts.sum())
    n_tp_alerts = int((alerts & dates.isin(protected)).sum())
    precision = n_tp_alerts / n_alerts if n_alerts > 0 else 0.0

    avg_delay = float(np.mean(delays)) if delays else None
    max_delay = int(max(delays)) if delays else None

    return StrategyMetrics(
        strategy_name=strategy_name,
        recall=recall,
        fpr=fpr,
        precision=precision,
        avg_delay_days=avg_delay,
        max_delay_days=max_delay,
        alert_frequency=alert_frequency,
        n_events=n_events,
        n_detected=detected,
        n_alerts=n_alerts,
        n_outside_days=n_outside,
        n_false_positives=n_fp,
        window_days=window_days,
    )


def evaluate_all_strategies(
    dates: pd.DatetimeIndex,
    compound_alerts: np.ndarray,
    hmm_alerts: np.ndarray,
    events: list,
    window_days: int = 20,
) -> dict[str, StrategyMetrics]:
    """Evaluate all four strategy combinations (P0-6).

    Reports separately:
      - Compound only
      - HMM only
      - Compound OR HMM (union)
      - Compound AND HMM (intersection)

    Each with Recall, FPR, Precision, Delay, Alert Frequency.
    """
    compound_alerts = np.asarray(compound_alerts, dtype=bool)
    hmm_alerts = np.asarray(hmm_alerts, dtype=bool)

    strategies = {
        "Compound": compound_alerts,
        "HMM": hmm_alerts,
        "Compound_OR_HMM": compound_alerts | hmm_alerts,
        "Compound_AND_HMM": compound_alerts & hmm_alerts,
    }

    results = {}
    for name, alerts in strategies.items():
        results[name] = evaluate_strategy(
            dates, alerts, events, name, window_days
        )

    return results


# ============================================================
# Random baselines (P0-7)
# ============================================================

def random_bernoulli_baseline(
    dates: pd.DatetimeIndex,
    alert_probability: float,
    events: list,
    window_days: int,
    n_simulations: int = 1000,
    random_state: int = 42,
) -> dict:
    """i.i.d. Bernoulli random baseline with matched alert rate.

    Simulates a random detector that alerts each day independently with
    probability = observed alert frequency. Reports the distribution of
    recall across simulations.

    This answers: "Could a random detector with the same alert rate
    achieve similar recall by chance alone?"
    """
    rng = np.random.default_rng(random_state)
    n_days = len(dates)

    recalls = []
    fprs = []

    for _ in range(n_simulations):
        random_alerts = rng.random(n_days) < alert_probability
        metrics = evaluate_strategy(
            dates, random_alerts, events, "random", window_days
        )
        recalls.append(metrics.recall)
        fprs.append(metrics.fpr)

    recalls = np.array(recalls)
    fprs = np.array(fprs)

    return {
        "baseline": "random_bernoulli",
        "alert_probability": alert_probability,
        "n_simulations": n_simulations,
        "window_days": window_days,
        "recall_mean": float(recalls.mean()),
        "recall_std": float(recalls.std()),
        "recall_p05": float(np.percentile(recalls, 5)),
        "recall_p50": float(np.percentile(recalls, 50)),
        "recall_p95": float(np.percentile(recalls, 95)),
        "fpr_mean": float(fprs.mean()),
        "fpr_p95": float(np.percentile(fprs, 95)),
    }


def block_permutation_baseline(
    dates: pd.DatetimeIndex,
    alerts: np.ndarray,
    events: list,
    window_days: int,
    block_size: int = 5,
    n_simulations: int = 1000,
    random_state: int = 42,
) -> dict:
    """Block permutation baseline — preserves alert clustering.

    Divides the alert sequence into blocks of block_size days, then
    randomly permutes the blocks. This preserves the autocorrelation
    structure of alerts (clustering) while destroying the alignment
    with events.

    Answers: "Could randomly re-arranged alert clusters (preserving
    their internal structure) achieve similar recall?"
    """
    rng = np.random.default_rng(random_state)
    alerts = np.asarray(alerts, dtype=bool)
    n_days = len(alerts)

    # Divide into blocks
    n_blocks = (n_days + block_size - 1) // block_size
    blocks = []
    for i in range(n_blocks):
        start = i * block_size
        end = min((i + 1) * block_size, n_days)
        blocks.append(alerts[start:end])

    recalls = []
    for _ in range(n_simulations):
        # Randomly permute blocks
        perm = rng.permutation(n_blocks)
        permuted = np.concatenate([blocks[i] for i in perm])
        permuted = permuted[:n_days]  # trim to original length

        metrics = evaluate_strategy(
            dates, permuted, events, "block_perm", window_days
        )
        recalls.append(metrics.recall)

    recalls = np.array(recalls)
    return {
        "baseline": "block_permutation",
        "block_size": block_size,
        "n_simulations": n_simulations,
        "window_days": window_days,
        "recall_mean": float(recalls.mean()),
        "recall_std": float(recalls.std()),
        "recall_p05": float(np.percentile(recalls, 5)),
        "recall_p50": float(np.percentile(recalls, 50)),
        "recall_p95": float(np.percentile(recalls, 95)),
    }


def circular_shift_baseline(
    dates: pd.DatetimeIndex,
    alerts: np.ndarray,
    events: list,
    window_days: int,
    n_simulations: int = 1000,
    random_state: int = 42,
) -> dict:
    """Circular shift baseline — rotates entire alert sequence.

    Randomly rotates the alert sequence by a random offset. Preserves
    the exact alert pattern and clustering but destroys temporal
    alignment with events.

    Answers: "If the alert pattern occurred at a different time,
    would it still 'detect' events?"
    """
    rng = np.random.default_rng(random_state)
    alerts = np.asarray(alerts, dtype=bool)
    n_days = len(alerts)

    recalls = []
    for _ in range(n_simulations):
        shift = rng.integers(1, n_days)
        shifted = np.roll(alerts, shift)

        metrics = evaluate_strategy(
            dates, shifted, events, "circular_shift", window_days
        )
        recalls.append(metrics.recall)

    recalls = np.array(recalls)
    return {
        "baseline": "circular_shift",
        "n_simulations": n_simulations,
        "window_days": window_days,
        "recall_mean": float(recalls.mean()),
        "recall_std": float(recalls.std()),
        "recall_p05": float(np.percentile(recalls, 5)),
        "recall_p50": float(np.percentile(recalls, 50)),
        "recall_p95": float(np.percentile(recalls, 95)),
    }


def run_all_baselines(
    dates: pd.DatetimeIndex,
    alerts: np.ndarray,
    events: list,
    window_days: int,
    n_simulations: int = 1000,
    random_state: int = 42,
) -> dict:
    """Run all three random baselines for a given alert sequence."""
    alert_prob = float(np.mean(alerts))

    return {
        "random_bernoulli": random_bernoulli_baseline(
            dates, alert_prob, events, window_days, n_simulations, random_state
        ),
        "block_permutation": block_permutation_baseline(
            dates, alerts, events, window_days, block_size=5,
            n_simulations=n_simulations, random_state=random_state,
        ),
        "circular_shift": circular_shift_baseline(
            dates, alerts, events, window_days,
            n_simulations=n_simulations, random_state=random_state,
        ),
    }


# ============================================================
# Multi-window evaluation (P0-7)
# ============================================================

def evaluate_multi_window(
    dates: pd.DatetimeIndex,
    compound_alerts: np.ndarray,
    hmm_alerts: np.ndarray,
    events: list,
    window_sizes: list[int] | None = None,
) -> dict[int, dict[str, StrategyMetrics]]:
    """Evaluate all strategies across multiple detection windows.

    Args:
        window_sizes: list of window sizes in days. Default [1, 3, 5, 10, 20].

    Returns:
        Dict mapping window_size → {strategy_name → StrategyMetrics}.
    """
    if window_sizes is None:
        window_sizes = [1, 3, 5, 10, 20]

    results = {}
    for w in window_sizes:
        results[w] = evaluate_all_strategies(
            dates, compound_alerts, hmm_alerts, events, window_days=w
        )

    return results


def format_metrics_table(
    metrics_dict: dict[str, StrategyMetrics],
) -> str:
    """Format strategy metrics as a printable table."""
    lines = []
    lines.append(
        f"{'Strategy':<20s} {'Recall':>8s} {'FPR':>8s} {'Precision':>10s} "
        f"{'AvgDelay':>9s} {'MaxDelay':>9s} {'AlertFreq':>10s}"
    )
    lines.append("-" * 85)
    for name, m in metrics_dict.items():
        delay_str = f"{m.avg_delay_days:.1f}d" if m.avg_delay_days is not None else "N/A"
        max_delay_str = f"{m.max_delay_days}d" if m.max_delay_days is not None else "N/A"
        lines.append(
            f"{name:<20s} {m.recall:>8.1%} {m.fpr:>8.1%} {m.precision:>10.1%} "
            f"{delay_str:>9s} {max_delay_str:>9s} {m.alert_frequency:>10.1%}"
        )
    return "\n".join(lines)
