#!/usr/bin/env python3
"""Phase 2: Independent event detection from raw market data.

Uses the pre-registered EventDetector to detect market events INDEPENDENTLY
of any JEPA model output. Events are detected from:
  - Daily market returns (CRASH, RALLY, VOL_SPIKE, REGIME_SHIFT)
  - Daily market volume (LIQ_DRY)
  - Cross-index dispersion (additional signal)

Output:
  - event_archive.json: detected events with full provenance
  - event_summary.md: human-readable summary

Usage:
    python tools/backtest/detect_events.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.backtest.event_archive import (
    EventDetector,
    EventType,
    DetectedEvent,
    EVENT_DEFINITIONS,
)

DATA_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"
OUTPUT_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"


def load_market_data() -> tuple[pd.Series, pd.Series, pd.Series]:
    """Load market returns, volume, and dispersion."""
    returns_df = pd.read_parquet(DATA_DIR / "market_daily_returns.parquet")
    returns_df["date"] = pd.to_datetime(returns_df["date"])
    returns_df = returns_df.set_index("date").sort_index()

    volume_df = pd.read_parquet(DATA_DIR / "market_daily_volume.parquet")
    volume_df["date"] = pd.to_datetime(volume_df["date"])
    volume_df = volume_df.set_index("date").sort_index()

    returns = returns_df["market_return"]
    dispersion = returns_df["market_dispersion"]
    volume = volume_df["market_volume"]

    return returns, volume, dispersion


def detect_and_report():
    """Detect events and generate report."""
    print("=" * 70)
    print("  Phase 2: Independent Event Detection")
    print("  (No JEPA model output used — raw market data only)")
    print("=" * 70)

    # Load data
    print("\n[1/3] Loading market data...")
    returns, volume, dispersion = load_market_data()
    print(f"  Returns: {len(returns)} days ({returns.index.min()} to {returns.index.max()})")
    print(f"  Volume:  {len(volume)} days")
    print(f"  Dispersion: {len(dispersion)} days")

    # Detect events
    print("\n[2/3] Detecting events (pre-registered definitions v1.0.0)...")
    detector = EventDetector()
    events = detector.detect_all(returns, volume, dispersion)

    print(f"  Detected {len(events)} events")

    # Group by type
    by_type = {}
    for e in events:
        if e.event_type not in by_type:
            by_type[e.event_type] = []
        by_type[e.event_type].append(e)

    print("\n  Events by type:")
    for et, evts in by_type.items():
        print(f"    {et.value:15s}: {len(evts)} events")
        for e in evts:
            print(f"      {e.start_date} → {e.end_date} [{e.severity}] peak={e.peak_date}")

    # Save archive
    print("\n[3/3] Saving event archive...")
    archive = {
        "version": "v1.0.0",
        "created": pd.Timestamp.now().isoformat(),
        "definitions_version": "v1.0.0",
        "data_period": {
            "start": str(returns.index.min()),
            "end": str(returns.index.max()),
            "n_days": len(returns),
        },
        "n_events": len(events),
        "events": [e.to_dict() for e in events],
        "definitions": {
            et.value: {
                "version": d.version,
                "description": d.description,
                "markers": d.markers,
                "severity_rules": d.severity_rules,
            }
            for et, d in EVENT_DEFINITIONS.items()
        },
    }

    archive_path = OUTPUT_DIR / "event_archive.json"
    with open(archive_path, "w") as f:
        json.dump(archive, f, indent=2, default=str)
    print(f"  Saved: {archive_path}")

    # Generate summary report
    summary_path = OUTPUT_DIR / "event_summary.md"
    with open(summary_path, "w") as f:
        f.write("# Market Event Archive — Independent Detection\n\n")
        f.write(f"**Generated**: {pd.Timestamp.now().isoformat()}\n")
        f.write(f"**Data period**: {returns.index.min()} to {returns.index.max()} ({len(returns)} days)\n")
        f.write(f"**Definitions version**: v1.0.0 (pre-registered)\n")
        f.write(f"**Total events**: {len(events)}\n\n")
        f.write("**Detection method**: Independent of JEPA model — raw market data only\n\n")

        f.write("## Events by Type\n\n")
        for et, evts in sorted(by_type.items(), key=lambda x: x[0].value):
            f.write(f"### {et.value.upper()} ({len(evts)} events)\n\n")
            f.write("| Start | End | Peak | Severity | Markers |\n")
            f.write("|---|---|---|---|---|\n")
            for e in evts:
                markers_str = ", ".join(f"{k}={v:.4f}" for k, v in e.markers_triggered.items() if isinstance(v, (int, float)))
                f.write(f"| {e.start_date} | {e.end_date} | {e.peak_date} | {e.severity} | {markers_str} |\n")
            f.write("\n")

        f.write("## Timeline\n\n")
        f.write("| Date | Event | Severity |\n")
        f.write("|---|---|---|\n")
        for e in sorted(events, key=lambda x: x.start_date):
            f.write(f"| {e.start_date} | {e.event_type.value} | {e.severity} |\n")

    print(f"  Saved: {summary_path}")

    # Print quarterly summary
    print("\n=== Quarterly Event Summary ===")
    events_df = pd.DataFrame([e.to_dict() for e in events])
    if len(events_df) > 0:
        events_df["date"] = pd.to_datetime(events_df["start_date"], format="%Y%m%d")
        events_df["quarter"] = events_df["date"].dt.to_period("Q")
        quarterly = events_df.groupby(["quarter", "event_type"]).size().unstack(fill_value=0)
        print(quarterly.to_string())

    print("\n" + "=" * 70)
    print("  Phase 2 Complete")
    print("=" * 70)

    return events


if __name__ == "__main__":
    detect_and_report()
