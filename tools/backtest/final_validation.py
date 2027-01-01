#!/usr/bin/env python3
"""Final rigorous validation workflow (v2 — P0 fixes applied).

Protocol (methodologically strict):
  1. Fit Copula + 6-state HMM on IS data (2020-2021) ONLY
  2. Calibrate P90 threshold on IS data
  3. Freeze ALL parameters
  4. Apply to OOS data (2022-2025) with ONLINE filtering (causal, no look-ahead)
  5. Blind validation against independently detected events
  6. Multi-strategy evaluation (Compound / HMM / OR / AND) — P0-6
  7. Random baselines + multi-window evaluation — P0-7
  8. Rolling window refit with online filtering

P0 fixes applied in v2:
  - P0-3: HMM uses forward filtering (filter_online), not forward-backward smoothing
  - P0-4: HMM state mapping uses inverse permutation (bug fix)
  - P0-5: compound_score uses frozen training reference (no test-set ranking)
  - P0-6: Separate metrics for Compound / HMM / OR / AND strategies
  - P0-7: Random baselines (Bernoulli, block permutation, circular shift),
          event clustering, multi-window (1/3/5/10/20 days) evaluation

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
from tools.backtest.evaluation_framework import (
    evaluate_all_strategies,
    evaluate_multi_window,
    run_all_baselines,
    cluster_events,
    format_metrics_table,
    StrategyMetrics,
)

DATA_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"

# ============================================================
# Configuration (pre-registered)
# ============================================================

CONFIG = {
    "is_period": ("2020-01-01", "2021-12-31"),
    "oos_period": ("2022-01-01", "2025-12-31"),
    "hmm_states": 6,
    "threshold_percentile": 0.90,
    "hmm_mode": "online",           # P0-3: causal forward filtering
    "delay_window_days": 20,         # Primary window (auxiliary)
    "primary_windows": [3, 5],       # P0-7: primary research windows
    "all_windows": [1, 3, 5, 10, 20],
    "rolling_window_days": 504,
    "refit_frequency_days": 63,
    "random_state": 42,
    "n_baseline_simulations": 500,
    "event_cluster_gap_days": 5,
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
    model = CompoundEventModel(hmm_mode=CONFIG["hmm_mode"])
    model.hmm = RegimeHMM(n_states=CONFIG["hmm_states"], random_state=CONFIG["random_state"])
    model.fit(is_data)

    # Predict on IS to calibrate threshold (uses online filtering)
    is_result = model.predict(is_data)
    threshold = is_result["compound_score"].quantile(CONFIG["threshold_percentile"])

    # Collect frozen parameters
    frozen = {
        "copula_correlation": model.copula.correlation_matrix.tolist(),
        "copula_marginals": model.copula.marginal_params,
        "hmm_means": model.hmm.model.means_.tolist(),
        "hmm_covars": model.hmm.model.covars_.tolist(),
        "hmm_transmat": model.hmm.model.transmat_.tolist(),
        "hmm_state_order": model.hmm._state_order.tolist(),
        "hmm_inverse_state_order": model.hmm._inverse_state_order.tolist(),
        "hmm_stress_state_names": model.hmm.stress_state_names,
        "feature_mean": model.hmm._feature_mean.tolist(),
        "feature_std": model.hmm._feature_std.tolist(),
        "threshold": float(threshold),
        "threshold_percentile": CONFIG["threshold_percentile"],
        "hmm_states": CONFIG["hmm_states"],
        "hmm_mode": CONFIG["hmm_mode"],
        "is_period": CONFIG["is_period"],
        "config": CONFIG,
    }

    print(f"  Threshold (P{int(CONFIG['threshold_percentile']*100)}): {threshold:.4f}")
    print(f"  HMM states: {CONFIG['hmm_states']}, mode: {CONFIG['hmm_mode']}")
    print(f"  Stress states: {model.hmm.stress_state_names}")
    print(f"  State order: {model.hmm._state_order.tolist()}")
    print(f"  Inverse order: {model.hmm._inverse_state_order.tolist()}")

    return model, threshold, frozen


def evaluate_oos_v2(
    model: CompoundEventModel,
    threshold: float,
    oos_data: pd.DataFrame,
    events: list,
) -> dict:
    """Evaluate frozen model on OOS data with full P0-6/P0-7 framework."""
    print("\n  Evaluating on OOS data (frozen parameters, online filtering)...")

    oos_result = model.predict(oos_data)
    oos_result["compound_flag"] = oos_result["compound_score"] > threshold

    # HMM alerts: days where filtered state is a stress state
    stress_states = model.hmm.stress_state_names
    oos_result["hmm_flag"] = oos_result["hmm_state"].isin(stress_states)

    dates = pd.DatetimeIndex(oos_result["date"])
    compound_alerts = oos_result["compound_flag"].values
    hmm_alerts = oos_result["hmm_flag"].values

    print(f"\n  OOS HMM state distribution (online filtered):")
    hmm_counts = oos_result["hmm_state"].value_counts()
    total = len(oos_result)
    for state in sorted(hmm_counts.index):
        cnt = hmm_counts[state]
        marker = " [STRESS]" if state in stress_states else ""
        print(f"    {state}: {cnt} ({cnt/total*100:.1f}%){marker}")

    print(f"\n  Compound alert rate: {compound_alerts.mean():.1%}")
    print(f"  HMM alert rate:      {hmm_alerts.mean():.1%}")
    print(f"  Stress states: {stress_states}")

    # Filter events to OOS period
    oos_start = dates.min()
    oos_end = dates.max()
    oos_events = [
        e for e in events
        if pd.Timestamp(e.end_date) >= oos_start and pd.Timestamp(e.start_date) <= oos_end
    ]
    print(f"\n  OOS events: {len(oos_events)} (of {len(events)} total)")

    # === Event clustering (P0-7) ===
    clusters = cluster_events(oos_events, max_gap_days=CONFIG["event_cluster_gap_days"])
    print(f"  Event clusters (gap<={CONFIG['event_cluster_gap_days']}d): {len(clusters)}")
    for c in clusters:
        print(f"    {c.cluster_id}: {c.start_date.date()} to {c.end_date.date()} — {c.event_types}")

    # === Multi-window strategy evaluation (P0-6 + P0-7) ===
    print("\n  === Multi-Window Strategy Evaluation ===")
    multi_window = evaluate_multi_window(
        dates, compound_alerts, hmm_alerts, oos_events,
        window_sizes=CONFIG["all_windows"],
    )

    for w in CONFIG["all_windows"]:
        print(f"\n  --- Window: {w} days ---")
        print(format_metrics_table(multi_window[w]))

    # === Cluster-level evaluation (primary windows) ===
    print("\n  === Cluster-Level Evaluation (merged events) ===")
    # Convert clusters to event-like objects for evaluation
    cluster_as_events = []
    for c in clusters:
        class ClusterEvent:
            def __init__(self, cluster):
                self.event_id = cluster.cluster_id
                self.start_date = str(cluster.start_date.date())
                self.end_date = str(cluster.end_date.date())
                self.event_type = None
        cluster_as_events.append(ClusterEvent(c))

    cluster_metrics = {}
    for w in CONFIG["primary_windows"]:
        cluster_metrics[w] = evaluate_all_strategies(
            dates, compound_alerts, hmm_alerts, cluster_as_events, window_days=w
        )
        print(f"\n  --- Cluster window: {w} days ---")
        print(format_metrics_table(cluster_metrics[w]))

    # === Random baselines (P0-7) ===
    print("\n  === Random Baselines (P0-7) ===")
    baselines = {}
    for w in CONFIG["primary_windows"]:
        print(f"\n  --- Window: {w} days ---")
        # Use Compound_OR_HMM alerts for baseline comparison
        union_alerts = compound_alerts | hmm_alerts
        baselines[w] = run_all_baselines(
            dates, union_alerts, oos_events, w,
            n_simulations=CONFIG["n_baseline_simulations"],
            random_state=CONFIG["random_state"],
        )
        for bname, bresult in baselines[w].items():
            print(f"    {bname}:")
            print(f"      Recall: mean={bresult['recall_mean']:.1%} "
                  f"p05={bresult['recall_p05']:.1%} p50={bresult['recall_p50']:.1%} "
                  f"p95={bresult['recall_p95']:.1%}")

    # === Compare actual vs baseline ===
    print("\n  === Actual vs Random Baseline (Compound_OR_HMM) ===")
    for w in CONFIG["primary_windows"]:
        actual = multi_window[w]["Compound_OR_HMM"]
        baseline = baselines[w]["random_bernoulli"]
        print(f"\n  Window {w}d:")
        print(f"    Actual recall:   {actual.recall:.1%}")
        print(f"    Random recall:   {baseline['recall_mean']:.1%} "
              f"(p95={baseline['recall_p95']:.1%})")
        print(f"    Actual FPR:      {actual.fpr:.1%}")
        print(f"    Random FPR:      {baseline['fpr_mean']:.1%}")
        excess = actual.recall - baseline["recall_p95"]
        print(f"    Excess over p95: {excess:+.1%} {'✓' if excess > 0 else '✗ NOT significant'}")

    # Build result dict
    result = {
        "oos_result": oos_result,
        "stress_states": stress_states,
        "n_oos_events": len(oos_events),
        "n_clusters": len(clusters),
        "multi_window": {
            w: {name: m.to_dict() for name, m in metrics.items()}
            for w, metrics in multi_window.items()
        },
        "cluster_metrics": {
            w: {name: m.to_dict() for name, m in metrics.items()}
            for w, metrics in cluster_metrics.items()
        },
        "baselines": {
            w: baselines[w] for w in CONFIG["primary_windows"]
        },
        "clusters": [
            {
                "cluster_id": c.cluster_id,
                "event_ids": c.event_ids,
                "start_date": str(c.start_date.date()),
                "end_date": str(c.end_date.date()),
                "event_types": c.event_types,
            }
            for c in clusters
        ],
    }

    return result


def rolling_window_validation_v2(intensity_df: pd.DataFrame, events: list) -> dict:
    """Rolling window refit with ONLINE filtering (P0-3 compliant)."""
    print("\n  Rolling window validation (quarterly refit, online filtering)...")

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

        # Fit on rolling window (online mode)
        model = CompoundEventModel(hmm_mode=CONFIG["hmm_mode"])
        model.hmm = RegimeHMM(n_states=CONFIG["hmm_states"], random_state=CONFIG["random_state"])
        model.fit(train_data)

        # Calibrate threshold on training data
        train_result = model.predict(train_data)
        threshold = train_result["compound_score"].quantile(CONFIG["threshold_percentile"])

        # Predict on test data — CRITICAL: use online filtering, not batch smoothing.
        # The HMM filter_online processes test_data sequentially, which is causal
        # within the test window. However, the filter state is reset at the start
        # of each test window (cold start). For fully causal operation, the filter
        # state should carry over from training. This is a known limitation.
        test_result = model.predict(test_data)
        test_result["compound_flag"] = test_result["compound_score"] > threshold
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

    hmm_counts = combined["hmm_state"].value_counts()
    print(f"\n  Rolling HMM state distribution (online filtered):")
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
    print("  Final Rigorous Validation Workflow v2")
    print("  P0 fixes: online HMM, inverse mapping, frozen reference,")
    print("  multi-strategy metrics, random baselines, multi-window")
    print("=" * 80)

    print(f"\n  Config: {json.dumps(CONFIG, indent=2, default=str)}")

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

    frozen_path = DATA_DIR / "frozen_compound_model_v2.json"
    with open(frozen_path, "w") as f:
        json.dump(frozen, f, indent=2, default=str)
    print(f"  Frozen parameters saved: {frozen_path}")

    # Evaluate on OOS
    print("\n[4/6] OOS blind validation (v2 framework)...")
    oos_metrics = evaluate_oos_v2(model, threshold, oos_data, events)

    # Rolling window validation
    print("\n[5/6] Rolling window validation (online filtering)...")
    rolling_results = rolling_window_validation_v2(intensity_df, events)

    # Final report
    print("\n[6/6] Generating final report...")

    report = {
        "version": "2.0",
        "p0_fixes": ["P0-3", "P0-4", "P0-5", "P0-6", "P0-7"],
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

    report_path = DATA_DIR / "final_validation_report_v2.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # Save OOS predictions
    oos_metrics["oos_result"].to_parquet(DATA_DIR / "oos_predictions_v2.parquet", index=False)

    # Print final summary
    print("\n" + "=" * 80)
    print("  FINAL VALIDATION REPORT v2")
    print("=" * 80)

    print(f"\n  Protocol: IS-fit → Freeze → OOS Validate (online filtering)")
    print(f"  IS:  {report['is_period']['start']} to {report['is_period']['end']} ({report['is_period']['days']} days)")
    print(f"  OOS: {report['oos_period']['start']} to {report['oos_period']['end']} ({report['oos_period']['days']} days)")
    print(f"  HMM: {CONFIG['hmm_states']} states, mode={CONFIG['hmm_mode']}")
    print(f"  Threshold: P{int(CONFIG['threshold_percentile']*100)} = {threshold:.4f}")

    print(f"\n  Primary results (3-day and 5-day windows):")
    for w in CONFIG["primary_windows"]:
        print(f"\n  --- {w}-day window ---")
        mw = oos_metrics["multi_window"][w]
        for name, m in mw.items():
            print(f"    {name:<20s} Recall={m['recall']:.1%}  FPR={m['fpr']:.1%}  "
                  f"Precision={m['precision']:.1%}  "
                  f"Delay={m['avg_delay_days']:.1f}d" if m['avg_delay_days'] is not None else
                  f"    {name:<20s} Recall={m['recall']:.1%}  FPR={m['fpr']:.1%}  "
                  f"Precision={m['precision']:.1%}  Delay=N/A")

    print(f"\n  Reports saved:")
    print(f"    {report_path}")
    print(f"    {frozen_path}")
    print(f"    {DATA_DIR / 'oos_predictions_v2.parquet'}")

    print("\n" + "=" * 80)
    print("  Final Validation v2 Complete")
    print("=" * 80)


if __name__ == "__main__":
    main()
