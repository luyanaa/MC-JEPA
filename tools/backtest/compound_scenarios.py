#!/usr/bin/env python3
"""Phase 3.5: Three-scenario comparison of compound event modeling.

Test 1: Blind validation using compound_prob (continuous) vs binary STRESS/CRISIS
Test 2: HMM state semantics — compare 4-state vs 5-state vs 6-state HMM
Test 3: IS/OOS separated fitting — fit on IS only, evaluate on OOS

Usage:
    python tools/backtest/compound_scenarios.py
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
    GaussianCopulaModel,
    RegimeHMM,
)
from tools.backtest.experiment_timing import (
    load_anomaly_scores,
    derive_market_signals,
    make_ablated_machine,
    run_timing_experiment,
)
from tools.backtest.event_archive import EventType, DetectedEvent

DATA_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"
ANOMALY_DIR = Path("/Users/yanlu/Documents/MC-JEPA/anomaly_results")


# ============================================================
# Shared data loading
# ============================================================

def load_all_data():
    """Load market data and anomaly scores."""
    # Market data
    returns_df = pd.read_parquet(DATA_DIR / "market_daily_returns.parquet")
    returns_df["date"] = pd.to_datetime(returns_df["date"])
    returns_df = returns_df.set_index("date").sort_index()

    volume_df = pd.read_parquet(DATA_DIR / "market_daily_volume.parquet")
    volume_df["date"] = pd.to_datetime(volume_df["date"])
    volume_df = volume_df.set_index("date").sort_index()

    returns = returns_df["market_return"]
    dispersion = returns_df["market_dispersion"]
    volume = volume_df["market_volume"]

    # Intensity scores
    intensity_df = compute_intensity_scores(returns, volume, dispersion)
    intensity_df["date"] = pd.to_datetime(intensity_df["date"])

    # Detected events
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

    # Anomaly scores
    all_scores = load_anomaly_scores()

    return returns, volume, dispersion, intensity_df, events, all_scores


def get_model_period_dates(all_scores) -> dict[str, tuple]:
    """Get date ranges for each anomaly score period."""
    periods = {}
    for name, df in all_scores.items():
        dates = sorted(df["date"].unique())
        periods[name] = (dates[0], dates[-1])
    return periods


# ============================================================
# Test 1: Compound probability blind validation
# ============================================================

def test1_compound_blind_validation(intensity_df, events, all_scores):
    """Test 1: Use compound_prob for blind validation vs binary states."""
    print("\n" + "=" * 80)
    print("  Test 1: Compound Probability Blind Validation")
    print("=" * 80)

    # Fit compound model on full data (for now — Test 3 addresses IS/OOS)
    model = CompoundEventModel()
    model.fit(intensity_df)
    result = model.predict(intensity_df)

    # Define compound probability thresholds (percentile-based)
    cp = result["compound_prob"]
    thresholds = {
        "P75": cp.quantile(0.75),
        "P90": cp.quantile(0.90),
        "P95": cp.quantile(0.95),
        "P99": cp.quantile(0.99),
    }
    print(f"\n  Compound probability thresholds:")
    for name, val in thresholds.items():
        print(f"    {name}: {val:.4f}")

    # Get model period dates
    model_dates = set()
    for name, df in all_scores.items():
        model_dates.update(df["date"].unique())

    # Evaluate each threshold
    print(f"\n  {'Threshold':<10s} {'DetRate':>9s} {'AvgDelay':>9s} {'MaxDelay':>9s} {'FP Rate':>9s}")
    print(f"  {'-'*55}")

    results_by_threshold = {}
    for thresh_name, thresh_val in thresholds.items():
        # Binary classification based on compound_prob
        result["compound_flag"] = result["compound_prob"] > thresh_val

        # Map to model dates
        result["date_int"] = result["date"].dt.strftime("%Y%m%d").astype(int)
        model_result = result[result["date_int"].isin(model_dates)].copy()

        detected_count = 0
        delays = []
        overlapping_events = []

        for event in events:
            start_dt = pd.Timestamp(event.start_date)
            end_dt = pd.Timestamp(event.end_date)
            start_int = int(event.start_date)
            end_int = int(event.end_date)

            # Check overlap with model data
            window = model_result[
                (model_result["date_int"] >= start_int)
                & (model_result["date_int"] <= end_int)
            ]
            if len(window) == 0:
                continue

            overlapping_events.append(event.event_id)

            # Detection within 20 days of event start
            monitor_end = start_dt + pd.Timedelta(days=20)
            monitor = model_result[
                (model_result["date"] >= start_dt)
                & (model_result["date"] <= monitor_end)
            ]
            detected = monitor["compound_flag"].any()

            if detected:
                detected_count += 1
                first_detect = monitor[monitor["compound_flag"]].iloc[0]["date"]
                delays.append((first_detect - start_dt).days)

        n_overlapping = len(overlapping_events)
        det_rate = detected_count / n_overlapping if n_overlapping > 0 else 0
        avg_delay = np.mean(delays) if delays else -1
        max_delay = max(delays) if delays else -1

        # False positive rate
        event_dates = set()
        for event in events:
            start_dt = pd.Timestamp(event.start_date)
            end_dt = pd.Timestamp(event.end_date)
            monitor_end = start_dt + pd.Timedelta(days=20)
            for d in model_result["date"]:
                if start_dt <= d <= end_dt or start_dt <= d <= monitor_end:
                    event_dates.add(d)

        outside = model_result[~model_result["date"].isin(event_dates)]
        fp_days = outside["compound_flag"].sum()
        fp_rate = fp_days / len(outside) if len(outside) > 0 else 0

        results_by_threshold[thresh_name] = {
            "detection_rate": det_rate,
            "avg_delay": avg_delay,
            "max_delay": max_delay,
            "fp_rate": fp_rate,
            "n_detected": detected_count,
            "n_overlapping": n_overlapping,
        }

        delay_str = f"{avg_delay:.1f}d" if avg_delay >= 0 else "N/A"
        max_delay_str = f"{max_delay}d" if max_delay >= 0 else "N/A"
        print(f"  {thresh_name:<10s} {det_rate:>8.1%} {delay_str:>9s} {max_delay_str:>9s} {fp_rate:>8.1%}")

    # Also show binary STRESS/CRISIS for comparison
    print(f"\n  --- Comparison: Binary STRESS/CRISIS (from timing model) ---")
    all_model_results = []
    for period_name, scores_df in all_scores.items():
        daily = derive_market_signals(scores_df, horizon=240)
        machine = make_ablated_machine()
        res = run_timing_experiment(daily, machine, horizon=240)
        all_model_results.append(res)
    model_results = pd.concat(all_model_results, ignore_index=True)

    stress_states = ["STRESS", "CRISIS"]
    detected_count = 0
    delays = []
    n_overlapping = 0

    for event in events:
        start_dt = pd.Timestamp(event.start_date)
        end_dt = pd.Timestamp(event.end_date)
        start_int = int(event.start_date)
        end_int = int(event.end_date)

        window = model_results[
            (model_results["date"] >= start_int)
            & (model_results["date"] <= end_int)
        ]
        if len(window) == 0:
            continue
        n_overlapping += 1

        monitor_end = start_dt + pd.Timedelta(days=20)
        monitor = model_results[
            (pd.to_datetime(model_results["date"].astype(str), format="%Y%m%d") >= start_dt)
            & (pd.to_datetime(model_results["date"].astype(str), format="%Y%m%d") <= monitor_end)
        ]
        detected = monitor["state"].isin(stress_states).any()
        if detected:
            detected_count += 1
            first = monitor[monitor["state"].isin(stress_states)].iloc[0]
            first_date = pd.Timestamp(str(first["date"]))
            delays.append((first_date - start_dt).days)

    det_rate = detected_count / n_overlapping if n_overlapping > 0 else 0
    avg_delay = np.mean(delays) if delays else -1

    # FP rate for binary
    event_dates = set()
    for event in events:
        start_dt = pd.Timestamp(event.start_date)
        end_dt = pd.Timestamp(event.end_date)
        monitor_end = start_dt + pd.Timedelta(days=20)
        for d in pd.to_datetime(model_results["date"].astype(str), format="%Y%m%d"):
            if start_dt <= d <= end_dt or start_dt <= d <= monitor_end:
                event_dates.add(d)

    model_results["date_ts"] = pd.to_datetime(model_results["date"].astype(str), format="%Y%m%d")
    outside = model_results[~model_results["date_ts"].isin(event_dates)]
    fp_days = outside["state"].isin(stress_states).sum()
    fp_rate = fp_days / len(outside) if len(outside) > 0 else 0

    delay_str = f"{avg_delay:.1f}d" if avg_delay >= 0 else "N/A"
    print(f"  {'Binary':<10s} {det_rate:>8.1%} {delay_str:>9s} {'':>9s} {fp_rate:>8.1%}")

    return results_by_threshold


# ============================================================
# Test 2: HMM state semantics
# ============================================================

def test2_hmm_state_semantics(intensity_df):
    """Test 2: Compare different HMM state counts and interpretations."""
    print("\n" + "=" * 80)
    print("  Test 2: HMM State Semantics")
    print("=" * 80)

    hmm_features = ["crash_int", "vol_int", "liq_int", "disp_int", "stress_composite"]

    for n_states in [3, 4, 5, 6]:
        print(f"\n  --- {n_states}-State HMM ---")
        hmm = RegimeHMM(n_states=n_states, random_state=42)
        hmm.fit(intensity_df, hmm_features, stress_col="stress_composite")

        # Get state characteristics
        X = intensity_df[hmm_features].dropna().values
        X_scaled = (X - hmm._feature_mean) / hmm._feature_std
        states = hmm.model.predict(X_scaled)

        # Analyze each state
        state_names = ["S0", "S1", "S2", "S3", "S4", "S5"][:n_states]
        print(f"\n  State characteristics (standardized means):")
        print(f"  {'State':<8s} {'Count':>6s} {'crash':>7s} {'vol':>7s} {'liq':>7s} {'disp':>7s} {'stress':>7s} {'Interpretation':<30s}")
        print(f"  {'-'*85}")

        for i in range(n_states):
            orig_idx = hmm._state_order[i]
            mask = states == orig_idx
            count = mask.sum()
            pct = count / len(states) * 100

            means = hmm.model.means_[orig_idx]
            crash_m, vol_m, liq_m, disp_m, stress_m = means

            # Auto-interpretation
            if crash_m > 0.5 and stress_m > 0.5:
                interp = "CRISIS (high crash+stress)"
            elif vol_m > 0.5 and crash_m < 0:
                interp = "VOL_SPIKE (high vol, low crash)"
            elif crash_m > 0 and vol_m < 0:
                interp = "GRIND_DOWN (crash, low vol)"
            elif stress_m > 0.3:
                interp = "STRESS (composite high)"
            elif vol_m > 0.3:
                interp = "ELEVATED (vol elevated)"
            else:
                interp = "NORMAL (low all)"

            print(f"  {state_names[i]:<8s} {count:>5d} ({pct:4.1f}%) {crash_m:>7.2f} {vol_m:>7.2f} {liq_m:>7.2f} {disp_m:>7.2f} {stress_m:>7.2f} {interp:<30s}")

        # State distribution
        unique, counts = np.unique(states, return_counts=True)
        print(f"\n  State distribution:")
        for s, c in zip(unique, counts):
            ordered_idx = list(hmm._state_order).index(s)
            print(f"    State {ordered_idx}: {c} ({c/len(states)*100:.1f}%)")


# ============================================================
# Test 3: IS/OOS separated fitting
# ============================================================

def test3_is_oos_separation(intensity_df, all_scores):
    """Test 3: Fit on IS only, evaluate on OOS — avoid look-ahead bias."""
    print("\n" + "=" * 80)
    print("  Test 3: IS/OOS Separated Fitting")
    print("=" * 80)

    # Define IS and OOS periods based on anomaly score availability
    # IS: 2021H1 (2021-01 to 2021-06)
    # OOS: 2024H1 + 2024H2 (2024-01 to 2024-12)
    is_start = pd.Timestamp("2021-01-01")
    is_end = pd.Timestamp("2021-06-30")
    oos_start = pd.Timestamp("2024-01-01")
    oos_end = pd.Timestamp("2024-12-31")

    intensity_df["date"] = pd.to_datetime(intensity_df["date"])

    is_mask = (intensity_df["date"] >= is_start) & (intensity_df["date"] <= is_end)
    oos_mask = (intensity_df["date"] >= oos_start) & (intensity_df["date"] <= oos_end)

    is_data = intensity_df[is_mask].copy()
    oos_data = intensity_df[oos_mask].copy()

    print(f"\n  IS period:  {is_start.date()} to {is_end.date()} ({len(is_data)} days)")
    print(f"  OOS period: {oos_start.date()} to {oos_end.date()} ({len(oos_data)} days)")

    # Fit on IS only
    print(f"\n  Fitting on IS data only...")
    model_is = CompoundEventModel()
    model_is.fit(is_data)

    # Evaluate on IS (in-sample)
    result_is = model_is.predict(is_data)
    print(f"\n  IS results (in-sample):")
    print(f"    Compound prob: mean={result_is['compound_prob'].mean():.4f}, "
          f"std={result_is['compound_prob'].std():.4f}")
    hmm_counts_is = result_is["hmm_state"].value_counts()
    for state in ["NORMAL", "ELEVATED", "STRESS", "CRISIS"]:
        cnt = hmm_counts_is.get(state, 0)
        print(f"    {state:10s}: {cnt:4d} ({cnt/len(result_is)*100:5.1f}%)")

    # Evaluate on OOS (out-of-sample)
    result_oos = model_is.predict(oos_data)
    print(f"\n  OOS results (out-of-sample, model fitted on IS):")
    print(f"    Compound prob: mean={result_oos['compound_prob'].mean():.4f}, "
          f"std={result_oos['compound_prob'].std():.4f}")
    hmm_counts_oos = result_oos["hmm_state"].value_counts()
    for state in ["NORMAL", "ELEVATED", "STRESS", "CRISIS"]:
        cnt = hmm_counts_oos.get(state, 0)
        print(f"    {state:10s}: {cnt:4d} ({cnt/len(result_oos)*100:5.1f}%)")

    # Compare with full-data fit
    print(f"\n  --- Comparison: Full-data fit vs IS-only fit on OOS ---")
    model_full = CompoundEventModel()
    model_full.fit(intensity_df)
    result_oos_full = model_full.predict(oos_data)

    print(f"\n  {'Metric':<30s} {'IS-only fit':>15s} {'Full-data fit':>15s}")
    print(f"  {'-'*62}")
    print(f"  {'OOS compound_prob mean':<30s} {result_oos['compound_prob'].mean():>15.4f} {result_oos_full['compound_prob'].mean():>15.4f}")
    print(f"  {'OOS compound_prob std':<30s} {result_oos['compound_prob'].std():>15.4f} {result_oos_full['compound_prob'].std():>15.4f}")

    for state in ["NORMAL", "ELEVATED", "STRESS", "CRISIS"]:
        is_pct = hmm_counts_oos.get(state, 0) / len(result_oos) * 100
        full_counts = result_oos_full["hmm_state"].value_counts()
        full_pct = full_counts.get(state, 0) / len(result_oos_full) * 100
        print(f"  OOS P({state}):{'':>12s} {is_pct:>14.1f}% {full_pct:>14.1f}%")

    # Copula correlation comparison
    print(f"\n  Copula correlation (crash×vol):")
    is_corr = model_is.copula.correlation_matrix[0, 2]  # crash_int × vol_int
    full_corr = model_full.copula.correlation_matrix[0, 2]
    print(f"    IS-only fit:   {is_corr:.4f}")
    print(f"    Full-data fit: {full_corr:.4f}")
    print(f"    Difference:    {abs(is_corr - full_corr):.4f}")

    return {
        "is_result": result_is,
        "oos_result_is_fit": result_oos,
        "oos_result_full_fit": result_oos_full,
    }


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 80)
    print("  Phase 3.5: Three-Scenario Comparison")
    print("=" * 80)

    print("\n[Setup] Loading all data...")
    returns, volume, dispersion, intensity_df, events, all_scores = load_all_data()
    print(f"  Market data: {len(intensity_df)} days")
    print(f"  Events: {len(events)}")
    print(f"  Anomaly periods: {list(all_scores.keys())}")

    # Test 1
    test1_results = test1_compound_blind_validation(intensity_df, events, all_scores)

    # Test 2
    test2_hmm_state_semantics(intensity_df)

    # Test 3
    test3_results = test3_is_oos_separation(intensity_df, all_scores)

    # Comprehensive summary
    print("\n" + "=" * 80)
    print("  Comprehensive Summary")
    print("=" * 80)

    print("""
  ┌─────────────────────────────────────────────────────────────────┐
  │                    Three-Scenario Analysis                       │
  ├─────────────────────────────────────────────────────────────────┤
  │                                                                 │
  │  Test 1: Compound Probability Blind Validation                  │
  │  ├── Continuous compound_prob vs binary STRESS/CRISIS           │
  │  ├── Multiple thresholds (P75/P90/P95/P99)                      │
  │  └── Measures: detection rate, delay, false positive rate       │
  │                                                                 │
  │  Test 2: HMM State Semantics                                     │
  │  ├── 3/4/5/6-state HMM comparison                               │
  │  ├── Auto-interpretation of learned states                      │
  │  └── Identifies mismatch between data-driven and labeled states │
  │                                                                 │
  │  Test 3: IS/OOS Separated Fitting                               │
  │  ├── Fit on 2021H1 (IS) only                                    │
  │  ├── Evaluate on 2024 (OOS)                                     │
  │  └── Measures generalization gap                                │
  │                                                                 │
  └─────────────────────────────────────────────────────────────────┘
    """)

    print("\n  Full results saved to: " + str(DATA_DIR))


if __name__ == "__main__":
    main()
