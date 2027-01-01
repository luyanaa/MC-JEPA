#!/usr/bin/env python3
"""IS-fit GMM threshold calibration with OOS validation.

Protocol:
  1. Fit GMM on IS data (2021H1) ONLY → derive thresholds
  2. Freeze thresholds
  3. Apply frozen thresholds to OOS data (2024H1, 2024H2)
  4. Validate against ground truth market history

This avoids look-ahead bias: OOS data never influences threshold calibration.

Usage:
    cd /Users/yanlu/Documents/MC-JEPA/MC-JEPA
    ../../.venv/bin/python tools/backtest/experiment_is_fit_gmm.py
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
    calibrate_thresholds_gmm,
    apply_calibrated_thresholds,
)
from tools.backtest.experiment_quarterly import MARKET_HISTORY, get_quarter


def main() -> None:
    print("=" * 80)
    print("  IS-Fit GMM Threshold Calibration → OOS Validation")
    print("  Protocol: Fit on 2021H1 (IS) → Freeze → Apply to 2024 (OOS)")
    print("=" * 80)

    all_scores = load_anomaly_scores()

    # ============================================================
    # Step 1: Fit GMM on IS data ONLY
    # ============================================================
    print("\n" + "=" * 80)
    print("  Step 1: Fit GMM on IS data (2021H1) ONLY")
    print("=" * 80)

    is_scores = all_scores["IS_2021H1"]
    is_daily = derive_market_signals(is_scores, horizon=240)

    # Compute stress scores on IS data
    is_machine = make_ablated_machine()
    is_result = run_timing_experiment(is_daily, is_machine, horizon=240)
    is_stress = is_result["stress_score"].to_numpy()

    print(f"\n  IS stress scores: n={len(is_stress)}, "
          f"mean={is_stress.mean():.1f}, std={is_stress.std():.1f}, "
          f"min={is_stress.min():.1f}, max={is_stress.max():.1f}")
    print(f"  Percentiles: P50={np.percentile(is_stress, 50):.1f}, "
          f"P75={np.percentile(is_stress, 75):.1f}, "
          f"P90={np.percentile(is_stress, 90):.1f}, "
          f"P95={np.percentile(is_stress, 95):.1f}")

    # Fit GMM on IS data
    print(f"\n  Fitting GMM (4 components) on IS data...")
    gmm_thresholds = calibrate_thresholds_gmm(is_stress, n_components=4, random_state=42)

    print(f"\n  GMM component means: {[f'{m:.1f}' for m in gmm_thresholds['component_means']]}")
    print(f"  GMM component weights: {[f'{w:.3f}' for w in gmm_thresholds['component_weights']]}")
    print(f"\n  Derived thresholds (frozen):")
    print(f"    ELEVATED: {gmm_thresholds['threshold_elevated']:.2f}")
    print(f"    STRESS:   {gmm_thresholds['threshold_stress']:.2f}")
    print(f"    CRISIS:   {gmm_thresholds['threshold_crisis']:.2f}")

    # Also compute percentile-based thresholds on IS for comparison
    is_p75 = float(np.percentile(is_stress, 75))
    is_p90 = float(np.percentile(is_stress, 90))
    is_p97 = float(np.percentile(is_stress, 97))
    print(f"\n  For comparison — IS percentiles:")
    print(f"    P75={is_p75:.2f}, P90={is_p90:.2f}, P97={is_p97:.2f}")

    # Save frozen thresholds
    frozen = {
        "threshold_elevated": gmm_thresholds["threshold_elevated"],
        "threshold_stress": gmm_thresholds["threshold_stress"],
        "threshold_crisis": gmm_thresholds["threshold_crisis"],
        "method": "gmm_is_fit",
        "fit_period": "IS_2021H1",
        "component_means": gmm_thresholds["component_means"],
        "component_weights": gmm_thresholds["component_weights"],
        "is_percentiles": {"p75": is_p75, "p90": is_p90, "p97": is_p97},
    }

    output_path = REPO_ROOT / "tools" / "backtest" / "frozen_thresholds.json"
    with open(output_path, "w") as f:
        json.dump(frozen, f, indent=2)
    print(f"\n  Frozen thresholds saved to: {output_path}")

    # ============================================================
    # Step 2: Apply frozen thresholds to IS (sanity check)
    # ============================================================
    print("\n" + "=" * 80)
    print("  Step 2: Sanity check — apply frozen thresholds to IS data")
    print("=" * 80)

    is_machine_frozen = make_ablated_machine()
    apply_calibrated_thresholds(is_machine_frozen, frozen)
    is_result_frozen = run_timing_experiment(is_daily, is_machine_frozen, horizon=240)

    counts = is_result_frozen["state"].value_counts()
    total = len(is_result_frozen)
    print(f"\n  IS (2021H1) state distribution with frozen GMM thresholds:")
    for state in ["NORMAL", "ELEVATED", "STRESS", "CRISIS"]:
        cnt = counts.get(state, 0)
        print(f"    {state:10s}: {cnt:4d} ({cnt/total*100:5.1f}%)")

    # ============================================================
    # Step 3: Apply frozen thresholds to OOS data
    # ============================================================
    print("\n" + "=" * 80)
    print("  Step 3: Apply FROZEN thresholds to OOS data (2024H1, 2024H2)")
    print("=" * 80)

    oos_results = {}
    for period_name in ["OOS_2024H1", "OOS_2024H2"]:
        scores_df = all_scores[period_name]
        daily = derive_market_signals(scores_df, horizon=240)
        daily["quarter"] = daily["date"].apply(get_quarter)

        machine = make_ablated_machine()
        apply_calibrated_thresholds(machine, frozen)
        result = run_timing_experiment(daily, machine, horizon=240)
        result["quarter"] = result["date"].apply(get_quarter)
        oos_results[period_name] = result

        counts = result["state"].value_counts()
        total = len(result)
        print(f"\n  {period_name} state distribution (frozen IS-fit GMM):")
        for state in ["NORMAL", "ELEVATED", "STRESS", "CRISIS"]:
            cnt = counts.get(state, 0)
            bar = "█" * int(cnt / total * 100 / 2)
            print(f"    {state:10s}: {cnt:4d} ({cnt/total*100:5.1f}%) {bar}")
        print(f"    Mean stress: {result['stress_score'].mean():.1f}")
        print(f"    Mean exposure: {result['exposure'].mean():.3f}")

    # ============================================================
    # Step 4: Quarterly ground truth validation on OOS
    # ============================================================
    print("\n" + "=" * 80)
    print("  Step 4: Quarterly Ground Truth Validation (OOS only)")
    print("=" * 80)

    # Combine OOS results
    all_oos = pd.concat(oos_results.values(), ignore_index=True)

    print(f"\n  {'Quarter':<10s} {'Actual':<25s} {'NORMAL':>8s} {'ELEVATED':>9s} {'STRESS':>7s} {'CRISIS':>7s} {'S+C%':>6s} {'Match?':>8s}")
    print(f"  {'-'*95}")

    for quarter in sorted(all_oos["quarter"].unique()):
        q_data = all_oos[all_oos["quarter"] == quarter]
        info = MARKET_HISTORY.get(quarter, {})
        actual = info.get("actual_stress", "unknown")[:23]
        expected = info.get("expected_state", "")

        counts = q_data["state"].value_counts()
        total = len(q_data)
        n_pct = counts.get("NORMAL", 0) / total * 100
        e_pct = counts.get("ELEVATED", 0) / total * 100
        s_pct = counts.get("STRESS", 0) / total * 100
        c_pct = counts.get("CRISIS", 0) / total * 100
        sc_pct = s_pct + c_pct

        # Judge match
        if "STRESS" in expected or "CRISIS" in expected or "HIGH" in actual or "EXTREME" in actual:
            match = "✅" if sc_pct > 10 else "⚠️"
        elif "LOW" in actual or "NORMAL" in expected:
            match = "✅" if n_pct > 50 else "⚠️"
        else:
            match = "✅" if 5 < sc_pct < 40 else "⚠️"

        print(f"  {quarter:<10s} {actual:<25s} "
              f"{n_pct:>7.1f}% {e_pct:>8.1f}% {s_pct:>6.1f}% {c_pct:>6.1f}% "
              f"{sc_pct:>5.0f}% {match:>8s}")

    # ============================================================
    # Step 5: Detailed weekly timeline for key OOS quarters
    # ============================================================
    print("\n" + "=" * 80)
    print("  Step 5: Weekly Stress Timeline (OOS, frozen GMM thresholds)")
    print("=" * 80)

    for quarter in ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]:
        q_data = all_oos[all_oos["quarter"] == quarter].copy()
        if len(q_data) == 0:
            continue

        info = MARKET_HISTORY.get(quarter, {})
        print(f"\n  {quarter} — {info.get('actual_stress', 'unknown')[:50]}")
        print(f"  Expected: {info.get('expected_state', 'unknown')}")

        q_data["week"] = q_data["date_ts"].dt.isocalendar().week
        weekly = q_data.groupby("week").agg(
            max_stress=("stress_score", "max"),
            mean_stress=("stress_score", "mean"),
            dominant_state=("state", lambda x: x.mode().iloc[0]),
        )

        for week, row in weekly.iterrows():
            state_icon = {"NORMAL": "🟢", "ELEVATED": "🟡", "STRESS": "🟠", "CRISIS": "🔴"}[row["dominant_state"]]
            bar = "█" * int(row["max_stress"] / 2)
            print(f"    W{week:02d} {state_icon} max={row['max_stress']:5.1f} mean={row['mean_stress']:5.1f} {bar}")

    # ============================================================
    # Step 6: Compare IS-fit GMM vs all-data GMM vs Fixed
    # ============================================================
    print("\n" + "=" * 80)
    print("  Step 6: Method Comparison on OOS Data")
    print("=" * 80)

    # Also fit GMM on all data (for comparison — this has look-ahead bias)
    all_stress = []
    for period_name, scores_df in all_scores.items():
        daily = derive_market_signals(scores_df, horizon=240)
        machine = make_ablated_machine()
        result = run_timing_experiment(daily, machine, horizon=240)
        all_stress.extend(result["stress_score"].tolist())
    all_data_gmm = calibrate_thresholds_gmm(np.array(all_stress), n_components=4)

    methods = {
        "Fixed (20/40/65)": {"threshold_elevated": 20.0, "threshold_stress": 40.0, "threshold_crisis": 65.0},
        "IS-fit GMM (frozen)": frozen,
        "All-data GMM (lookahead)": all_data_gmm,
    }

    print(f"\n  {'Method':<30s} {'ELEVATED':>10s} {'STRESS':>10s} {'CRISIS':>10s}")
    print(f"  {'-'*64}")
    for name, t in methods.items():
        print(f"  {name:<30s} {t['threshold_elevated']:>10.2f} "
              f"{t['threshold_stress']:>10.2f} {t['threshold_crisis']:>10.2f}")

    print(f"\n  OOS State distributions (STRESS+CRISIS %):")
    print(f"  {'Quarter':<10s} {'Actual':<25s} {'Fixed':>8s} {'IS-GMM':>8s} {'All-GMM':>9s}")
    print(f"  {'-'*70}")

    for quarter in sorted(all_oos["quarter"].unique()):
        q_data = all_oos[all_oos["quarter"] == quarter]
        info = MARKET_HISTORY.get(quarter, {})
        actual = info.get("actual_stress", "unknown")[:23]

        row = f"  {quarter:<10s} {actual:<25s}"
        for method_name, thresholds in methods.items():
            # Recompute from raw daily data
            period = "OOS_2024H1" if quarter in ["2024Q1", "2024Q2"] else "OOS_2024H2"
            scores_df = all_scores[period]
            daily = derive_market_signals(scores_df, horizon=240)
            daily["quarter"] = daily["date"].apply(get_quarter)
            q_daily = daily[daily["quarter"] == quarter]

            machine = make_ablated_machine()
            apply_calibrated_thresholds(machine, thresholds)
            result = run_timing_experiment(q_daily, machine, horizon=240)
            counts = result["state"].value_counts()
            total = len(result)
            sc_pct = (counts.get("STRESS", 0) + counts.get("CRISIS", 0)) / total * 100
            row += f" {sc_pct:>7.0f}%"
        print(row)

    print(f"\n{'='*80}")
    print("  IS-fit GMM calibration complete")
    print(f"  Frozen thresholds: {output_path}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
