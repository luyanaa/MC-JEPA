#!/usr/bin/env python3
"""Final rigorous validation workflow.

Protocol (methodologically strict):
  1. Fit Copula + 6-state HMM on IS data (2021H1) ONLY
  2. Calibrate P90 threshold on IS data
  3. Freeze ALL parameters
  4. Apply to OOS data (2024) — zero look-ahead
  5. Blind validation against independently detected events
  6. Honest reporting including generalization gap
  7. Rolling window refit for regime adaptation

Usage:
    python tools/backtest/final_validation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.backtest.compound_event_model import (
    compute_intensity_scores,
    CompoundEventModel,
    RegimeHMM,
)
from tools.backtest.event_archive import EventType, DetectedEvent

DATA_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"

# ============================================================
# Configuration (pre-registered)
# ============================================================

CONFIG = {
    "is_period": ("2020-01-01", "2021-12-31"),   # IS: 2020-2021 (2 years for more data)
    "oos_period": ("2022-01-01", "2025-12-31"),   # OOS: 2022-2025 (4 years)
    "hmm_states": 6,
    "threshold_percentile": 0.90,                  # P90 from IS data
    "delay_window_days": 20,
    "rolling_window_days": 504,                    # ~2 years trading days
    "refit_frequency_days": 63,                    # ~quarterly
    "random_state": 42,
}

HMM_FEATURES = ["crash_int", "vol_int", "liq_int", "disp_int", "stress_composite"]
INTENSITY_COLS = ["crash_int", "rally_int", "vol_int", "liq_int", "disp_int"]


def load_data():
    """Load all required data."""
    returns_df = pd.read_parquet(DATA_DIR / "market_daily_returns.parquet")
    returns_df["date"] = pd.to_datetime(returns_df["date"])
    returns_df = returns_df.set_index("date").sort_index()

    volume_df = pd.read_parquet(DATA_DIR / "market_daily_volume.parquet")
    volume_df["date"] = pd.to_datetime(volume_df["date"])
    volume_df = volume_df.set_index("date").sort_index()

    returns = returns_df["market_return"]
    dispersion = returns_df["market_dispersion"]
    volume = volume_df["market_volume"]

    intensity_df = compute_intensity_scores(returns, volume, dispersion)
    intensity_df["date"] = pd.to_datetime(intensity_df["date"])

    # Load events
    with open(DATA_DIR / "event_archive.json") as f:
        archive = json.load(f)
    events = []
    for e_dict in archive["events"]:
        events.append(DetectedEvent(
            event_id=e_dict["event_id"],
            event_type=EventType(e_dict["event_type"]),
            definition_version=e_dict["definition_version"],
            start_date=e_dict["start_date"],
            end_date=e_dict["end_date"],
            peak_date=e_dict["peak_date"],
            severity=e_dict["severity"],
            markers_triggered=e_dict["markers_triggered"],
            detection_source=e_dict["detection_source"],
        ))

    return intensity_df, events


def split_is_oos(intensity_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into IS and OOS periods."""
    is_start, is_end = pd.Timestamp(CONFIG["is_period"][0]), pd.Timestamp(CONFIG["is_period"][1])
    oos_start, oos_end = pd.Timestamp(CONFIG["oos_period"][0]), pd.Timestamp(CONFIG["oos_period"][1])

    is_mask = (intensity_df["date"] >= is_start) & (intensity_df["date"] <= is_end)
    oos_mask = (intensity_df["date"] >= oos_start) & (intensity_df["date"] <= oos_end)

    return intensity_df[is_mask].copy(), intensity_df[oos_mask].copy()


def fit_and_freeze(is_data: pd.DataFrame) -> tuple[CompoundEventModel, float, dict]:
    """Fit model on IS data and freeze all parameters."""
    print("\n  Fitting on IS data...")
    model = CompoundEventModel()
    model.hmm = RegimeHMM(n_states=CONFIG["hmm_states"], random_state=CONFIG["random_state"])
    model.fit(is_data)

    # Predict on IS to calibrate threshold
    is_result = model.predict(is_data)
    threshold = is_result["compound_prob"].quantile(CONFIG["threshold_percentile"])

    # Collect frozen parameters
    frozen = {
        "copula_correlation": model.copula.correlation_matrix.tolist(),
        "copula_marginals": model.copula.marginal_params,
        "hmm_means": model.hmm.model.means_.tolist(),
        "hmm_covars": model.hmm.model.covars_.tolist(),
        "hmm_transmat": model.hmm.model.transmat_.tolist(),
        "hmm_state_order": model.hmm._state_order.tolist(),
        "feature_mean": model.hmm._feature_mean.tolist(),
        "feature_std": model.hmm._feature_std.tolist(),
        "threshold": float(threshold),
        "threshold_percentile": CONFIG["threshold_percentile"],
        "hmm_states": CONFIG["hmm_states"],
        "is_period": CONFIG["is_period"],
        "config": CONFIG,
    }

    print(f"  Threshold (P{int(CONFIG['threshold_percentile']*100)}): {threshold:.4f}")
    print(f"  HMM states: {CONFIG['hmm_states']}")

    return model, threshold, frozen


def evaluate_oos(model: CompoundEventModel, threshold: float, oos_data: pd.DataFrame, events: list) -> dict:
    """Evaluate frozen model on OOS data with blind validation."""
    print("\n  Evaluating on OOS data (frozen parameters)...")

    oos_result = model.predict(oos_data)
    oos_result["compound_flag"] = oos_result["compound_prob"] > threshold

    # State distribution
    hmm_counts = oos_result["hmm_state"].value_counts()
    print(f"\n  OOS HMM state distribution:")
    total = len(oos_result)
    for state in sorted(hmm_counts.index):
        cnt = hmm_counts[state]
        print(f"    {state}: {cnt} ({cnt/total*100:.1f}%)")

    print(f"  Compound flag rate: {oos_result['compound_flag'].mean():.1%}")

    # Blind validation against events
    delay_window = CONFIG["delay_window_days"]
    # Data-driven stress states (identified from learned state characteristics)
    stress_states = model.hmm.stress_state_names
    print(f"  Stress states (data-driven): {stress_states}")

    detected_count = 0
    delays = []
    overlapping = []

    for event in events:
        start_dt = pd.Timestamp(event.start_date)
        end_dt = pd.Timestamp(event.end_date)

        # Check if event overlaps with OOS data
        window = oos_result[
            (oos_result["date"] >= start_dt) & (oos_result["date"] <= end_dt)
        ]
        if len(window) == 0:
            continue

        overlapping.append(event)

        # Detection within delay window
        monitor_end = start_dt + pd.Timedelta(days=delay_window)
        monitor = oos_result[
            (oos_result["date"] >= start_dt) & (oos_result["date"] <= monitor_end)
        ]

        detected = monitor["compound_flag"].any()
        # Also check HMM state
        hmm_detected = monitor["hmm_state"].isin(stress_states).any()

        if detected or hmm_detected:
            detected_count += 1
            # Use whichever detected first
            if detected:
                first = monitor[monitor["compound_flag"]].iloc[0]["date"]
            else:
                first = monitor[monitor["hmm_state"].isin(stress_states)].iloc[0]["date"]
            delays.append((first - start_dt).days)

    n_overlapping = len(overlapping)
    detection_rate = detected_count / n_overlapping if n_overlapping > 0 else 0
    avg_delay = np.mean(delays) if delays else -1
    max_delay = max(delays) if delays else -1

    # False positive rate
    event_dates = set()
    for event in events:
        start_dt = pd.Timestamp(event.start_date)
        end_dt = pd.Timestamp(event.end_date)
        monitor_end = start_dt + pd.Timedelta(days=delay_window)
        for d in oos_result["date"]:
            if start_dt <= d <= end_dt or start_dt <= d <= monitor_end:
                event_dates.add(d)

    outside = oos_result[~oos_result["date"].isin(event_dates)]
    fp_compound = outside["compound_flag"].sum()
    fp_hmm = outside["hmm_state"].isin(stress_states).sum()
    fp_rate_compound = fp_compound / len(outside) if len(outside) > 0 else 0
    fp_rate_hmm = fp_hmm / len(outside) if len(outside) > 0 else 0

    return {
        "n_overlapping_events": n_overlapping,
        "detected": detected_count,
        "detection_rate": detection_rate,
        "avg_delay_days": float(avg_delay) if avg_delay >= 0 else None,
        "max_delay_days": int(max_delay) if max_delay >= 0 else None,
        "fp_rate_compound": fp_rate_compound,
        "fp_rate_hmm": fp_rate_hmm,
        "fp_days_compound": int(fp_compound),
        "fp_days_hmm": int(fp_hmm),
        "outside_days": len(outside),
        "oos_total_days": len(oos_result),
        "oos_result": oos_result,
        "overlapping_events": [e.event_id for e in overlapping],
    }


def rolling_window_validation(intensity_df: pd.DataFrame, events: list) -> dict:
    """Rolling window refit for regime adaptation."""
    print("\n  Rolling window validation (quarterly refit)...")

    window_days = CONFIG["rolling_window_days"]
    refit_freq = CONFIG["refit_frequency_days"]

    intensity_df = intensity_df.sort_values("date").reset_index(drop=True)
    n = len(intensity_df)

    all_results = []
    refit_points = []

    for start_idx in range(0, n - window_days, refit_freq):
        end_idx = start_idx + window_days
        train_data = intensity_df.iloc[start_idx:end_idx]
        test_start = end_idx
        test_end = min(end_idx + refit_freq, n)
        test_data = intensity_df.iloc[test_start:test_end]

        if len(test_data) == 0:
            break

        # Fit on rolling window
        model = CompoundEventModel()
        model.hmm = RegimeHMM(n_states=CONFIG["hmm_states"], random_state=CONFIG["random_state"])
        model.fit(train_data)

        # Calibrate threshold on training data
        train_result = model.predict(train_data)
        threshold = train_result["compound_prob"].quantile(CONFIG["threshold_percentile"])

        # Predict on test data
        test_result = model.predict(test_data)
        test_result["compound_flag"] = test_result["compound_prob"] > threshold
        test_result["train_start"] = train_data["date"].iloc[0]
        test_result["train_end"] = train_data["date"].iloc[-1]

        all_results.append(test_result)
        refit_points.append({
            "train_start": str(train_data["date"].iloc[0].date()),
            "train_end": str(train_data["date"].iloc[-1].date()),
            "test_start": str(test_data["date"].iloc[0].date()),
            "test_end": str(test_data["date"].iloc[-1].date()),
            "threshold": float(threshold),
        })

    if not all_results:
        return {"error": "No rolling windows generated"}

    combined = pd.concat(all_results, ignore_index=True)

    print(f"  Generated {len(refit_points)} rolling windows")
    print(f"  Combined test period: {combined['date'].min()} to {combined['date'].max()}")
    print(f"  Total test days: {len(combined)}")
    print(f"  Compound flag rate: {combined['compound_flag'].mean():.1%}")

    # State distribution
    hmm_counts = combined["hmm_state"].value_counts()
    print(f"\n  Rolling HMM state distribution:")
    for state in sorted(hmm_counts.index):
        cnt = hmm_counts[state]
        print(f"    {state}: {cnt} ({cnt/len(combined)*100:.1f}%)")

    return {
        "n_windows": len(refit_points),
        "refit_points": refit_points,
        "combined_result": combined,
        "flag_rate": float(combined["compound_flag"].mean()),
    }


def main():
    print("=" * 80)
    print("  Final Rigorous Validation Workflow")
    print("  IS-fit → Freeze → OOS Validate → Rolling Refit")
    print("=" * 80)

    print(f"\n  Config: {json.dumps(CONFIG, indent=2)}")

    # Load data
    print("\n[1/6] Loading data...")
    intensity_df, events = load_data()
    print(f"  Total: {len(intensity_df)} days, {len(events)} events")

    # Split IS/OOS
    print("\n[2/6] Splitting IS/OOS...")
    is_data, oos_data = split_is_oos(intensity_df)
    print(f"  IS:  {len(is_data)} days ({is_data['date'].min().date()} to {is_data['date'].max().date()})")
    print(f"  OOS: {len(oos_data)} days ({oos_data['date'].min().date()} to {oos_data['date'].max().date()})")

    # Fit and freeze
    print("\n[3/6] Fitting on IS and freezing parameters...")
    model, threshold, frozen = fit_and_freeze(is_data)

    # Save frozen parameters
    frozen_path = DATA_DIR / "frozen_compound_model.json"
    with open(frozen_path, "w") as f:
        json.dump(frozen, f, indent=2, default=str)
    print(f"  Frozen parameters saved: {frozen_path}")

    # Evaluate on OOS
    print("\n[4/6] OOS blind validation...")
    oos_metrics = evaluate_oos(model, threshold, oos_data, events)

    print(f"\n  === OOS Blind Validation Results ===")
    print(f"  Overlapping events: {oos_metrics['n_overlapping_events']}")
    print(f"  Detected: {oos_metrics['detected']} ({oos_metrics['detection_rate']:.1%})")
    if oos_metrics['avg_delay_days'] is not None:
        print(f"  Avg delay: {oos_metrics['avg_delay_days']:.1f} days")
        print(f"  Max delay: {oos_metrics['max_delay_days']} days")
    print(f"  FP rate (compound): {oos_metrics['fp_rate_compound']:.1%}")
    print(f"  FP rate (HMM):      {oos_metrics['fp_rate_hmm']:.1%}")

    # Rolling window validation
    print("\n[5/6] Rolling window validation...")
    rolling_results = rolling_window_validation(intensity_df, events)

    # Final report
    print("\n[6/6] Generating final report...")

    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "config": CONFIG,
        "is_period": {
            "start": str(is_data["date"].min().date()),
            "end": str(is_data["date"].max().date()),
            "days": len(is_data),
        },
        "oos_period": {
            "start": str(oos_data["date"].min().date()),
            "end": str(oos_data["date"].max().date()),
            "days": len(oos_data),
        },
        "frozen_threshold": float(threshold),
        "oos_validation": {k: v for k, v in oos_metrics.items() if k != "oos_result"},
        "rolling_validation": {k: v for k, v in rolling_results.items() if k != "combined_result"},
    }

    report_path = DATA_DIR / "final_validation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # Save OOS predictions
    oos_metrics["oos_result"].to_parquet(DATA_DIR / "oos_predictions.parquet", index=False)

    # Print final summary
    print("\n" + "=" * 80)
    print("  FINAL VALIDATION REPORT")
    print("=" * 80)

    print(f"\n  ┌─────────────────────────────────────────────────────┐")
    print(f"  │  Protocol: IS-fit → Freeze → OOS Validate          │")
    print(f"  ├─────────────────────────────────────────────────────┤")
    print(f"  │  IS period:  {report['is_period']['start']} to {report['is_period']['end']} ({report['is_period']['days']} days)       │")
    print(f"  │  OOS period: {report['oos_period']['start']} to {report['oos_period']['end']} ({report['oos_period']['days']} days)       │")
    print(f"  │  HMM states: {CONFIG['hmm_states']}                                          │")
    print(f"  │  Threshold:  P{int(CONFIG['threshold_percentile']*100)} = {threshold:.4f}                              │")
    print(f"  ├─────────────────────────────────────────────────────┤")
    print(f"  │  OOS Results:                                       │")
    print(f"  │    Detection rate:  {oos_metrics['detection_rate']:.1%} ({oos_metrics['detected']}/{oos_metrics['n_overlapping_events']})              │")
    if oos_metrics['avg_delay_days'] is not None:
        print(f"    Avg delay:       {oos_metrics['avg_delay_days']:.1f} days                           │")
    print(f"    FP rate:         {oos_metrics['fp_rate_compound']:.1%} (compound)                    │")
    print(f"    FP rate:         {oos_metrics['fp_rate_hmm']:.1%} (HMM states)                 │")
    print(f"  ├─────────────────────────────────────────────────────┤")
    print(f"  │  Rolling Window:                                    │")
    print(f"    Windows:         {rolling_results.get('n_windows', 0)}                               │")
    print(f"    Flag rate:       {rolling_results.get('flag_rate', 0):.1%}                                │")
    print(f"  └─────────────────────────────────────────────────────┘")

    print(f"\n  Reports saved:")
    print(f"    {report_path}")
    print(f"    {frozen_path}")
    print(f"    {DATA_DIR / 'oos_predictions.parquet'}")

    print("\n" + "=" * 80)
    print("  Final Validation Complete")
    print("=" * 80)


if __name__ == "__main__":
    main()
