#!/usr/bin/env python3
"""Phase 4 (v2): Blind validation — timing model vs independently detected events.

Fixes from v1:
  1. Detection delay: only measured within [event_start, event_start + 20 days]
     (v1 measured across entire event window → meaningless 9691-day "delays")
  2. False positive rate: excludes event windows AND post-event monitoring periods
  3. Event duration is reported for transparency

Protocol:
  1. Load independently detected events (from raw market data, no JEPA)
  2. Load timing model results (with FROZEN IS-fit GMM thresholds)
  3. Compare: did the model flag STRESS/CRISIS within 20 days of event start?
  4. Measure: detection rate, detection delay, false positive rate

Usage:
    python tools/backtest/blind_validation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.backtest.timing import TimingStateMachine, TimingSignals, TimingState
from tools.backtest.experiment_timing import (
    load_anomaly_scores,
    derive_market_signals,
    make_ablated_machine,
    run_timing_experiment,
)
from tools.backtest.event_archive import EventType, DetectedEvent

DATA_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"

DELAY_WINDOW_DAYS = 20  # detection must occur within this many days of event start


def load_detected_events() -> list[DetectedEvent]:
    """Load independently detected events from archive."""
    archive_path = DATA_DIR / "event_archive.json"
    with open(archive_path) as f:
        archive = json.load(f)

    events = []
    for e_dict in archive["events"]:
        event = DetectedEvent(
            event_id=e_dict["event_id"],
            event_type=EventType(e_dict["event_type"]),
            definition_version=e_dict["definition_version"],
            start_date=e_dict["start_date"],
            end_date=e_dict["end_date"],
            peak_date=e_dict["peak_date"],
            severity=e_dict["severity"],
            markers_triggered=e_dict["markers_triggered"],
            detection_source=e_dict["detection_source"],
        )
        events.append(event)
    return events


def run_blind_validation_v2(
    detected_events: list[DetectedEvent],
    model_results: pd.DataFrame,
    delay_window_days: int = DELAY_WINDOW_DAYS,
) -> tuple[list[dict], dict]:
    """Blind validation v2 — fixed delay calculation and false positive measurement.

    Returns:
        (per_event_results, summary_metrics)
    """
    results = []
    model_results = model_results.copy()
    model_results["date_int"] = model_results["date"].astype(int)
    model_results["date_ts"] = pd.to_datetime(model_results["date"].astype(str), format="%Y%m%d")

    stress_states = ["STRESS", "CRISIS"]

    # Build protected date sets
    event_window_dates = set()   # all dates within any event window
    monitoring_dates = set()      # event_start to event_start + delay_window

    for event in detected_events:
        start_dt = pd.Timestamp(event.start_date)
        end_dt = pd.Timestamp(event.end_date)
        monitor_end = start_dt + pd.Timedelta(days=delay_window_days)

        for _, row in model_results.iterrows():
            d_ts = row["date_ts"]
            d_int = row["date_int"]
            if start_dt <= d_ts <= end_dt:
                event_window_dates.add(d_int)
            if start_dt <= d_ts <= monitor_end:
                monitoring_dates.add(d_int)

    # Per-event validation
    for event in detected_events:
        start_dt = pd.Timestamp(event.start_date)
        end_dt = pd.Timestamp(event.end_date)
        monitor_end = start_dt + pd.Timedelta(days=delay_window_days)
        start_int = int(event.start_date)
        end_int = int(event.end_date)

        # Event window data
        window_data = model_results[
            (model_results["date_int"] >= start_int)
            & (model_results["date_int"] <= end_int)
        ]

        if len(window_data) == 0:
            continue

        # Detection: first STRESS/CRISIS within [start, start + delay_window]
        monitor_data = model_results[
            (model_results["date_ts"] >= start_dt)
            & (model_results["date_ts"] <= monitor_end)
        ]
        detected_in_window = monitor_data[monitor_data["state"].isin(stress_states)]
        detected = len(detected_in_window) > 0

        delay = -1
        if detected:
            first_detect_ts = detected_in_window.iloc[0]["date_ts"]
            delay = (first_detect_ts - start_dt).days

        # Event overlap
        overlap_days = len(window_data[window_data["state"].isin(stress_states)])
        event_duration = (end_dt - start_dt).days

        results.append({
            "event_id": event.event_id,
            "event_type": event.event_type.value,
            "event_severity": event.severity,
            "event_start": event.start_date,
            "event_end": event.end_date,
            "event_duration_days": event_duration,
            "model_max_stress": float(window_data["stress_score"].max()),
            "model_max_state": window_data.loc[window_data["stress_score"].idxmax(), "state"],
            "overlap_stress_days": overlap_days,
            "overlap_total_days": len(window_data),
            "detected": detected,
            "detection_delay_days": delay,
        })

    # False positives: STRESS/CRISIS days NOT in any protected period
    all_protected = event_window_dates | monitoring_dates
    outside = model_results[~model_results["date_int"].isin(all_protected)]
    fp_days = len(outside[outside["state"].isin(stress_states)])
    fp_rate = fp_days / len(outside) if len(outside) > 0 else 0.0

    summary = {
        "false_positive_days": fp_days,
        "false_positive_total": len(outside),
        "false_positive_rate": fp_rate,
        "protected_dates": len(all_protected),
        "total_model_days": len(model_results),
        "delay_window_days": delay_window_days,
    }

    return results, summary


def main() -> None:
    print("=" * 80)
    print("  Phase 4 (v2): Blind Validation")
    print("  Model outputs vs Independently Detected Events")
    print(f"  Detection window: {DELAY_WINDOW_DAYS} days from event start")
    print("=" * 80)

    # Load events
    print("\n[1/4] Loading independently detected events...")
    events = load_detected_events()
    print(f"  Loaded {len(events)} events from archive")

    # Show event durations
    print(f"\n  Event durations:")
    for e in events:
        dur = (pd.Timestamp(e.end_date) - pd.Timestamp(e.start_date)).days
        print(f"    {e.event_id:<30s} {dur:4d} days [{e.severity}]")

    # Load anomaly scores and run timing model
    print("\n[2/4] Running timing model with FROZEN thresholds...")
    all_scores = load_anomaly_scores()

    frozen_thresholds = {
        "threshold_elevated": 5.69,
        "threshold_stress": 12.27,
        "threshold_crisis": 22.80,
    }
    print(f"  Frozen thresholds: E={frozen_thresholds['threshold_elevated']}, "
          f"S={frozen_thresholds['threshold_stress']}, C={frozen_thresholds['threshold_crisis']}")

    all_model_results = []
    for period_name, scores_df in all_scores.items():
        daily = derive_market_signals(scores_df, horizon=240)
        machine = make_ablated_machine()
        result = run_timing_experiment(daily, machine, horizon=240)
        result["period"] = period_name
        all_model_results.append(result)
        print(f"  {period_name}: {len(result)} days")

    model_results = pd.concat(all_model_results, ignore_index=True)

    print(f"\n  Model state distribution:")
    counts = model_results["state"].value_counts()
    for state in ["NORMAL", "ELEVATED", "STRESS", "CRISIS"]:
        cnt = counts.get(state, 0)
        print(f"    {state:10s}: {cnt:4d} ({cnt/len(model_results)*100:5.1f}%)")

    # Run blind validation v2
    print("\n[3/4] Running blind validation v2...")
    validation_results, summary = run_blind_validation_v2(events, model_results)

    # Filter to events overlapping with model data
    model_date_set = set(model_results["date"].astype(int))
    overlapping = []
    for vr in validation_results:
        start = int(vr["event_start"])
        end = int(vr["event_end"])
        if any(start <= d <= end for d in model_date_set):
            overlapping.append(vr)

    print(f"  Events overlapping with model data: {len(overlapping)} / {len(validation_results)}")

    # Report
    print("\n[4/4] Blind Validation Results (v2)")
    print("=" * 80)

    print(f"\n  {'Event':<28s} {'Type':<10s} {'Sev':<9s} {'Dur':>5s} {'Det':>4s} {'Delay':>6s} {'MaxStr':>7s} {'State':>8s}")
    print(f"  {'-'*90}")

    detected_count = 0
    delays = []
    for vr in overlapping:
        det_str = "Y" if vr["detected"] else "N"
        delay_str = f"{vr['detection_delay_days']}d" if vr["detection_delay_days"] >= 0 else "-"
        print(f"  {vr['event_id']:<28s} {vr['event_type']:<10s} {vr['event_severity']:<9s} "
              f"{vr['event_duration_days']:>5d} {det_str:>4s} {delay_str:>6s} "
              f"{vr['model_max_stress']:>7.1f} {vr['model_max_state']:>8s}")
        if vr["detected"]:
            detected_count += 1
            if vr["detection_delay_days"] >= 0:
                delays.append(vr["detection_delay_days"])

    # Summary
    print("\n" + "=" * 80)
    print("  Summary Metrics (v2)")
    print("=" * 80)

    n = len(overlapping)
    detection_rate = detected_count / n if n > 0 else 0
    avg_delay = np.mean(delays) if delays else -1
    max_delay = max(delays) if delays else -1

    print(f"\n  Detection Rate:       {detected_count}/{n} ({detection_rate:.1%})")
    print(f"  Avg Detection Delay:  {avg_delay:.1f} days" if avg_delay >= 0 else "  Avg Detection Delay:  N/A")
    print(f"  Max Detection Delay:  {max_delay} days" if max_delay >= 0 else "")
    print(f"  False Positive Rate:  {summary['false_positive_days']}/{summary['false_positive_total']} "
          f"({summary['false_positive_rate']:.1%})")
    print(f"  Protected days:       {summary['protected_dates']}/{summary['total_model_days']} "
          f"({summary['protected_dates']/summary['total_model_days']:.1%})")

    # By severity
    print(f"\n  Detection by Severity:")
    for severity in ["severe", "moderate", "mild"]:
        sev = [vr for vr in overlapping if vr["event_severity"] == severity]
        if sev:
            det = sum(1 for vr in sev if vr["detected"])
            print(f"    {severity:10s}: {det}/{len(sev)} ({det/len(sev):.1%})")

    # By type
    print(f"\n  Detection by Event Type:")
    for et in sorted(set(vr["event_type"] for vr in overlapping)):
        type_evts = [vr for vr in overlapping if vr["event_type"] == et]
        det = sum(1 for vr in type_evts if vr["detected"])
        print(f"    {et:15s}: {det}/{len(type_evts)} ({det/len(type_evts):.1%})")

    # Save
    results_dict = {
        "version": "v2",
        "timestamp": pd.Timestamp.now().isoformat(),
        "frozen_thresholds": frozen_thresholds,
        "delay_window_days": DELAY_WINDOW_DAYS,
        "n_events_total": len(events),
        "n_events_overlapping": n,
        "detection_rate": detection_rate,
        "avg_detection_delay_days": float(avg_delay) if avg_delay >= 0 else None,
        "max_detection_delay_days": int(max_delay) if max_delay >= 0 else None,
        "false_positive_rate": summary["false_positive_rate"],
        "false_positive_days": summary["false_positive_days"],
        "false_positive_total": summary["false_positive_total"],
        "results": overlapping,
    }

    output_path = DATA_DIR / "blind_validation_results_v2.json"
    with open(output_path, "w") as f:
        json.dump(results_dict, f, indent=2, default=str)
    print(f"\n  Results saved: {output_path}")

    print("\n" + "=" * 80)
    print("  Phase 4 (v2) Complete")
    print("=" * 80)


if __name__ == "__main__":
    main()
