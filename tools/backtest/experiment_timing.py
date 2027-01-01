#!/usr/bin/env python3
"""End-to-end experiment: TimingStateMachine on real JEPA anomaly scores.

Version 2 — fixes from v1 experiment:
  Fix 1: Clean ablation — zero out weights WITHOUT redistribution.
  Fix 2: Multi-horizon experiment (h=1/60/240) to validate F3/F4.
  Fix 3: Distribution-based threshold calibration (percentile + GMM + KDE).

Usage:
    cd /Users/yanlu/Documents/MC-JEPA/MC-JEPA
    ../../.venv/bin/python tools/backtest/experiment_timing.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.backtest.timing import (
    TimingStateMachine,
    TimingSignals,
    TimingState,
    STATE_EXPOSURE,
)
from tools.backtest.jepa_market_features import (
    add_available_dates,
    load_trading_calendar,
)

# anomaly_results is at the workspace root (parent of MC-JEPA repo)
ANOMALY_DIR = Path("/Users/yanlu/Documents/MC-JEPA/anomaly_results")


# ============================================================
# Data loading and signal derivation
# ============================================================

def load_anomaly_scores() -> dict[str, pd.DataFrame]:
    """Load all anomaly score files."""
    files = {
        "IS_2021H1": ANOMALY_DIR / "scores_is_2021H1.parquet",
        "OOS_2024H1": ANOMALY_DIR / "scores_oos_2024H1.parquet",
        "OOS_2024H2": ANOMALY_DIR / "scores_oos_2024H2.parquet",
    }
    result = {}
    for name, path in files.items():
        if path.exists():
            result[name] = pd.read_parquet(path)
            print(f"  Loaded {name}: {len(result[name]):,} rows")
    return result


def derive_market_signals(df: pd.DataFrame, horizon: int = 240) -> pd.DataFrame:
    """Derive daily market-level signals from anomaly scores for a specific horizon.

    P0 fixes:
      - Aggregates by AVAILABLE_DATE (P0-2), not prediction date. Scores are
        aligned to the trading calendar via add_available_dates().
      - fillna uses TRAILING means only (causal), never full-sample statistics.
      - All percentile/rolling features are computed on the available_date
        time axis in causal (expanding/trailing) order.
    """
    calendar = load_trading_calendar()
    df = add_available_dates(df, calendar)

    h_df = df[df["horizon"] == horizon].copy()

    # Aggregate by AVAILABLE date (P0-2), not prediction date
    daily = h_df.groupby("available_date").agg(
        a_u_mean=("a_u", "mean"),
        a_c_mean=("a_c", "mean"),
        explained_mean=("explained", "mean"),
        a_idio_mean=("a_idio", "mean"),
        u_norm_sq_mean=("u_norm_sq", "mean"),
        n_stocks=("symbol", "nunique"),
    ).reset_index()

    daily = daily.sort_values("available_date").reset_index(drop=True)
    daily["date"] = daily["available_date"]  # downstream code expects "date"

    # A^U percentile in trailing history (causal expanding window)
    daily["a_u_pct"] = np.nan
    for i in range(len(daily)):
        hist = daily.loc[:i, "a_u_mean"]
        if len(hist) > 1:
            daily.loc[i, "a_u_pct"] = (hist < hist.iloc[-1]).mean()
        else:
            daily.loc[i, "a_u_pct"] = 0.5

    daily["market_anomaly_percentile"] = daily["a_u_pct"]

    # Condition reliability: trailing mean of daily explained (causal)
    daily["reliability"] = (
        daily["explained_mean"].rolling(window=20, min_periods=5).mean()
    )
    # P0 fix: fillna with trailing expanding mean (causal), not full-sample mean
    expanding_mean = daily["explained_mean"].expanding(min_periods=1).mean()
    daily["reliability"] = daily["reliability"].fillna(expanding_mean)

    # Count anomaly stocks (cross-sectional within available date)
    daily["n_anomaly_stocks"] = 0
    for i, row in daily.iterrows():
        day_data = h_df[h_df["available_date"] == row["available_date"]]
        if len(day_data) > 0:
            threshold = day_data["a_u"].quantile(0.95)
            daily.loc[i, "n_anomaly_stocks"] = int((day_data["a_u"] > threshold).sum())

    # Volume ratio proxy (causal trailing)
    daily["volume_ratio"] = (
        daily["u_norm_sq_mean"] / daily["u_norm_sq_mean"].rolling(20, min_periods=5).mean()
    )
    daily["volume_ratio"] = daily["volume_ratio"].fillna(1.0)

    # Realized vol proxy (causal trailing std)
    daily["realized_vol"] = (
        daily["a_u_mean"].rolling(20, min_periods=5).std() * np.sqrt(238)
    )
    # P0 fix: fillna with trailing expanding std (causal), not full-sample mean
    expanding_std = daily["a_u_mean"].expanding(min_periods=5).std() * np.sqrt(238)
    daily["realized_vol"] = daily["realized_vol"].fillna(expanding_std)
    daily["realized_vol"] = daily["realized_vol"].fillna(0.0)

    # Vol percentile (causal expanding)
    daily["vol_percentile"] = np.nan
    for i in range(len(daily)):
        hist = daily.loc[:i, "realized_vol"].dropna()
        if len(hist) > 1:
            daily.loc[i, "vol_percentile"] = (hist < hist.iloc[-1]).mean()
        else:
            daily.loc[i, "vol_percentile"] = 0.5

    daily["date_ts"] = pd.to_datetime(daily["available_date"])

    return daily


# ============================================================
# Clean ablation: zero out WITHOUT redistribution (Fix 1)
# ============================================================

def make_ablated_machine(
    use_a_u_gate: bool = True,
    use_horizon_thresholds: bool = True,
    use_reliability: bool = True,
) -> TimingStateMachine:
    """Create an ablated TimingStateMachine.

    Fix 1: Clean ablation — zero out the component's weight WITHOUT
    redistributing to other components. This isolates each finding's
    contribution cleanly.
    """
    machine = TimingStateMachine()

    if not use_a_u_gate:
        # Disable gating: always full weight
        machine.a_u_gate_low = 0.0
        machine.a_u_gate_high = 0.0
        machine.a_u_gate_min_weight = 1.0

    if not use_horizon_thresholds:
        # Use h=240 thresholds for all horizons
        machine.anomaly_pct_elevated_h1 = machine.anomaly_pct_elevated_h240
        machine.anomaly_pct_stress_h1 = machine.anomaly_pct_stress_h240
        machine.anomaly_pct_crisis_h1 = machine.anomaly_pct_crisis_h240
        machine.anomaly_pct_elevated_h60 = machine.anomaly_pct_elevated_h240
        machine.anomaly_pct_stress_h60 = machine.anomaly_pct_stress_h240
        machine.anomaly_pct_crisis_h60 = machine.anomaly_pct_crisis_h240

    if not use_reliability:
        # Clean zero-out: NO redistribution (Fix 1)
        machine.weight_condition_reliability = 0.0

    return machine


def run_timing_experiment(
    daily_signals: pd.DataFrame,
    machine: TimingStateMachine,
    horizon: int = 240,
) -> pd.DataFrame:
    """Run timing state machine on daily signals."""
    results = []
    for _, row in daily_signals.iterrows():
        signals = TimingSignals(
            date=row["date_ts"],
            # P0 fix: NO fake predicted_vol. The old code used
            # predicted_vol = realized_vol * 0.8, making vol_ratio a constant
            # 1.25 → volatility module fired ELEVATED every single day.
            # With predicted_vol=0.0 the machine falls back to the honest
            # vol_percentile-based scoring path.
            predicted_vol=0.0,
            realized_vol=row["realized_vol"],
            vol_percentile=row["vol_percentile"],
            market_anomaly_mean=row["a_u_mean"],
            market_anomaly_percentile=row["market_anomaly_percentile"],
            a_u_percentile=row["a_u_pct"],
            market_condition_reliability=row["reliability"],
            horizon=horizon,
            volume_ratio=row["volume_ratio"],
            n_anomaly_stocks=int(row["n_anomaly_stocks"]),
            n_total_stocks=int(row["n_stocks"]),
        )

        state, exposure, stress_score = machine.classify_with_exposure(signals)

        results.append({
            "date": row["date"],
            "date_ts": row["date_ts"],
            "state": state.value,
            "exposure": exposure,
            "stress_score": stress_score,
            "a_u_mean": row["a_u_mean"],
            "a_u_pct": row["a_u_pct"],
            "explained_mean": row["explained_mean"],
            "reliability": row["reliability"],
        })

    return pd.DataFrame(results)


# ============================================================
# Distribution-based threshold calibration (Fix 3)
# ============================================================

def calibrate_thresholds_percentile(
    stress_scores: np.ndarray,
    elevated_pct: float = 0.75,
    stress_pct: float = 0.90,
    crisis_pct: float = 0.97,
) -> dict[str, float]:
    """Calibrate thresholds using percentile method.

    Simple, robust, interpretable. Maps states to percentiles of the
    observed stress score distribution.
    """
    return {
        "threshold_elevated": float(np.quantile(stress_scores, elevated_pct)),
        "threshold_stress": float(np.quantile(stress_scores, stress_pct)),
        "threshold_crisis": float(np.quantile(stress_scores, crisis_pct)),
        "method": "percentile",
        "elevated_pct": elevated_pct,
        "stress_pct": stress_pct,
        "crisis_pct": crisis_pct,
    }


def calibrate_thresholds_gmm(
    stress_scores: np.ndarray,
    n_components: int = 4,
    random_state: int = 42,
) -> dict[str, float]:
    """Calibrate thresholds using Gaussian Mixture Model.

    Fits a GMM to the stress score distribution and uses the means of
    adjacent components (sorted) as threshold boundaries. This finds
    natural clusters in the data without assuming percentiles.
    """
    from sklearn.mixture import GaussianMixture

    X = stress_scores.reshape(-1, 1)
    gmm = GaussianMixture(n_components=n_components, random_state=random_state, n_init=10)
    gmm.fit(X)

    # Sort component means
    means = np.sort(gmm.means_.flatten())

    # Thresholds are midpoints between adjacent component means
    thresholds = {}
    if len(means) >= 2:
        thresholds["threshold_elevated"] = float((means[0] + means[1]) / 2)
    if len(means) >= 3:
        thresholds["threshold_stress"] = float((means[1] + means[2]) / 2)
    if len(means) >= 4:
        thresholds["threshold_crisis"] = float((means[2] + means[3]) / 2)

    thresholds["method"] = "gmm"
    thresholds["component_means"] = means.tolist()
    thresholds["component_weights"] = gmm.weights_[np.argsort(gmm.means_.flatten())].tolist()

    return thresholds


def calibrate_thresholds_kde(
    stress_scores: np.ndarray,
    elevated_pct: float = 0.75,
    stress_pct: float = 0.90,
    crisis_pct: float = 0.97,
) -> dict[str, float]:
    """Calibrate thresholds using Kernel Density Estimation.

    Uses KDE to estimate the probability density, then finds thresholds
    at specified probability masses. More flexible than raw percentiles
    for multi-modal distributions.
    """
    from scipy import stats

    kde = stats.gaussian_kde(stress_scores)
    x_range = np.linspace(stress_scores.min(), stress_scores.max(), 1000)
    density = kde(x_range)
    cdf = np.cumsum(density) / np.sum(density)

    def find_threshold(pct: float) -> float:
        idx = np.searchsorted(cdf, pct)
        return float(x_range[min(idx, len(x_range) - 1)])

    return {
        "threshold_elevated": find_threshold(elevated_pct),
        "threshold_stress": find_threshold(stress_pct),
        "threshold_crisis": find_threshold(crisis_pct),
        "method": "kde",
        "elevated_pct": elevated_pct,
        "stress_pct": stress_pct,
        "crisis_pct": crisis_pct,
    }


def calibrate_thresholds_evt(
    stress_scores: np.ndarray,
    elevated_pct: float = 0.75,
    stress_pct: float = 0.90,
    crisis_pct: float = 0.99,
) -> dict[str, float]:
    """Calibrate thresholds using Extreme Value Theory (GPD tail fit).

    Fits a Generalized Pareto Distribution to the upper tail of stress
    scores. More principled for rare events (CRISIS) than raw percentiles.
    """
    from scipy import stats

    # Use percentile for elevated/stress, EVT for crisis
    elevated = float(np.quantile(stress_scores, elevated_pct))
    stress = float(np.quantile(stress_scores, stress_pct))

    # Fit GPD to tail above stress threshold
    tail = stress_scores[stress_scores > stress] - stress
    if len(tail) > 10:
        try:
            c, loc, scale = stats.genpareto.fit(tail, floc=0)
            # CRISIS threshold: return level for 1/(n*0.01) probability
            n = len(stress_scores)
            target_prob = 0.01  # top 1%
            exceedance_prob = len(tail) / n
            gpd_prob = target_prob / exceedance_prob
            if gpd_prob < 1.0:
                crisis = stress + stats.genpareto.ppf(1 - gpd_prob, c, loc=loc, scale=scale)
            else:
                crisis = float(np.quantile(stress_scores, crisis_pct))
        except Exception:
            crisis = float(np.quantile(stress_scores, crisis_pct))
    else:
        crisis = float(np.quantile(stress_scores, crisis_pct))

    return {
        "threshold_elevated": elevated,
        "threshold_stress": stress,
        "threshold_crisis": float(crisis),
        "method": "evt",
        "elevated_pct": elevated_pct,
        "stress_pct": stress_pct,
        "crisis_pct": crisis_pct,
    }


def apply_calibrated_thresholds(
    machine: TimingStateMachine,
    thresholds: dict[str, float],
) -> TimingStateMachine:
    """Apply calibrated thresholds to a TimingStateMachine."""
    machine.threshold_elevated = thresholds["threshold_elevated"]
    machine.threshold_stress = thresholds["threshold_stress"]
    machine.threshold_crisis = thresholds["threshold_crisis"]
    return machine


# ============================================================
# Reporting
# ============================================================

def print_state_distribution(df: pd.DataFrame, title: str) -> None:
    """Print state distribution summary."""
    print(f"\n  {title}")
    print(f"  {'-'*60}")
    counts = df["state"].value_counts()
    total = len(df)
    for state in ["NORMAL", "ELEVATED", "STRESS", "CRISIS"]:
        cnt = counts.get(state, 0)
        pct = cnt / total * 100
        bar = "█" * int(pct / 2)
        print(f"  {state:10s}: {cnt:4d} days ({pct:5.1f}%) {bar}")
    print(f"  Mean exposure: {df['exposure'].mean():.3f}")
    print(f"  Mean stress:   {df['stress_score'].mean():.1f}")
    print(f"  Max stress:    {df['stress_score'].max():.1f}")


def print_ablation_table(results: dict[str, pd.DataFrame]) -> None:
    """Print clean ablation comparison."""
    print(f"\n{'Configuration':<40s} {'NORMAL':>8s} {'ELEVATED':>9s} {'STRESS':>7s} {'CRISIS':>7s} {'MeanExp':>8s} {'MeanStress':>11s}")
    print("-" * 100)
    for name, df in results.items():
        counts = df["state"].value_counts()
        total = len(df)
        print(f"{name:<40s} "
              f"{counts.get('NORMAL',0)/total*100:>7.1f}% "
              f"{counts.get('ELEVATED',0)/total*100:>8.1f}% "
              f"{counts.get('STRESS',0)/total*100:>6.1f}% "
              f"{counts.get('CRISIS',0)/total*100:>6.1f}% "
              f"{df['exposure'].mean():>8.3f} "
              f"{df['stress_score'].mean():>11.1f}")


# ============================================================
# Main experiment
# ============================================================

def main() -> None:
    print("=" * 70)
    print("  JEPA Anomaly → Timing State Machine — Experiment v2")
    print("  Fix 1: Clean ablation | Fix 2: Multi-horizon | Fix 3: Distribution thresholds")
    print("=" * 70)

    # Load data
    print("\n[1/6] Loading anomaly scores...")
    all_scores = load_anomaly_scores()

    # ============================================================
    # Fix 2: Multi-horizon experiment
    # ============================================================
    print("\n" + "=" * 70)
    print("  Fix 2: Multi-Horizon Experiment (h=1, 60, 240)")
    print("=" * 70)

    for period_name, scores_df in all_scores.items():
        print(f"\n--- Period: {period_name} ---")

        for horizon in [1, 60, 240]:
            daily = derive_market_signals(scores_df, horizon=horizon)

            # Full model
            machine_full = make_ablated_machine()
            result_full = run_timing_experiment(daily, machine_full, horizon=horizon)

            # No horizon thresholds (F4 off)
            machine_no_h = make_ablated_machine(use_horizon_thresholds=False)
            result_no_h = run_timing_experiment(daily, machine_no_h, horizon=horizon)

            # No A^U gate (F3 off)
            machine_no_g = make_ablated_machine(use_a_u_gate=False)
            result_no_g = run_timing_experiment(daily, machine_no_g, horizon=horizon)

            counts_full = result_full["state"].value_counts()
            counts_no_h = result_no_h["state"].value_counts()
            counts_no_g = result_no_g["state"].value_counts()
            total = len(result_full)

            print(f"\n  h={horizon}:")
            print(f"    Full:       N={counts_full.get('NORMAL',0)/total*100:.1f}% "
                  f"E={counts_full.get('ELEVATED',0)/total*100:.1f}% "
                  f"S={counts_full.get('STRESS',0)/total*100:.1f}% "
                  f"C={counts_full.get('CRISIS',0)/total*100:.1f}% "
                  f"stress={result_full['stress_score'].mean():.1f}")
            print(f"    F4 off:     N={counts_no_h.get('NORMAL',0)/total*100:.1f}% "
                  f"E={counts_no_h.get('ELEVATED',0)/total*100:.1f}% "
                  f"S={counts_no_h.get('STRESS',0)/total*100:.1f}% "
                  f"C={counts_no_h.get('CRISIS',0)/total*100:.1f}% "
                  f"stress={result_no_h['stress_score'].mean():.1f}")
            print(f"    F3 off:     N={counts_no_g.get('NORMAL',0)/total*100:.1f}% "
                  f"E={counts_no_g.get('ELEVATED',0)/total*100:.1f}% "
                  f"S={counts_no_g.get('STRESS',0)/total*100:.1f}% "
                  f"C={counts_no_g.get('CRISIS',0)/total*100:.1f}% "
                  f"stress={result_no_g['stress_score'].mean():.1f}")

    # ============================================================
    # Fix 1: Clean ablation at h=240
    # ============================================================
    print("\n" + "=" * 70)
    print("  Fix 1: Clean Ablation (h=240, no weight redistribution)")
    print("=" * 70)

    for period_name, scores_df in all_scores.items():
        print(f"\n--- Period: {period_name} ---")
        daily = derive_market_signals(scores_df, horizon=240)

        ablation_configs = {
            "Full (F3+F4+F6)": make_ablated_machine(),
            "F3 off (no A^U gate)": make_ablated_machine(use_a_u_gate=False),
            "F4 off (no horizon thresh)": make_ablated_machine(use_horizon_thresholds=False),
            "F6 off (no reliability)": make_ablated_machine(use_reliability=False),
            "F3+F6 off": make_ablated_machine(use_a_u_gate=False, use_reliability=False),
            "All off (baseline)": make_ablated_machine(
                use_a_u_gate=False, use_horizon_thresholds=False, use_reliability=False,
            ),
        }

        results = {}
        for name, machine in ablation_configs.items():
            results[name] = run_timing_experiment(daily, machine, horizon=240)

        print_ablation_table(results)

    # ============================================================
    # Fix 3: Distribution-based threshold calibration
    # ============================================================
    print("\n" + "=" * 70)
    print("  Fix 3: Distribution-Based Threshold Calibration")
    print("=" * 70)

    # Collect all stress scores across all periods (h=240, full model)
    all_stress_scores = []
    period_stress = {}
    for period_name, scores_df in all_scores.items():
        daily = derive_market_signals(scores_df, horizon=240)
        machine = make_ablated_machine()
        result = run_timing_experiment(daily, machine, horizon=240)
        all_stress_scores.extend(result["stress_score"].tolist())
        period_stress[period_name] = result["stress_score"].to_numpy()

    all_stress = np.array(all_stress_scores)
    print(f"\n  Collected {len(all_stress)} stress scores from {len(all_scores)} periods")
    print(f"  Distribution: mean={all_stress.mean():.1f}, std={all_stress.std():.1f}, "
          f"min={all_stress.min():.1f}, max={all_stress.max():.1f}")
    print(f"  Percentiles: P50={np.percentile(all_stress, 50):.1f}, "
          f"P75={np.percentile(all_stress, 75):.1f}, "
          f"P90={np.percentile(all_stress, 90):.1f}, "
          f"P95={np.percentile(all_stress, 95):.1f}, "
          f"P99={np.percentile(all_stress, 99):.1f}")

    # Compare calibration methods
    print(f"\n  --- Threshold Calibration Methods ---")
    methods = {
        "Current (fixed)": {
            "threshold_elevated": 20.0,
            "threshold_stress": 40.0,
            "threshold_crisis": 65.0,
            "method": "fixed",
        },
        "Percentile (P75/P90/P97)": calibrate_thresholds_percentile(all_stress, 0.75, 0.90, 0.97),
        "Percentile (P80/P93/P98)": calibrate_thresholds_percentile(all_stress, 0.80, 0.93, 0.98),
        "GMM (4 components)": calibrate_thresholds_gmm(all_stress, n_components=4),
        "KDE (P75/P90/P97)": calibrate_thresholds_kde(all_stress, 0.75, 0.90, 0.97),
        "EVT (P75/P90/tail)": calibrate_thresholds_evt(all_stress, 0.75, 0.90, 0.99),
    }

    print(f"\n  {'Method':<30s} {'ELEVATED':>10s} {'STRESS':>10s} {'CRISIS':>10s}")
    print(f"  {'-'*64}")
    for name, t in methods.items():
        print(f"  {name:<30s} {t['threshold_elevated']:>10.1f} "
              f"{t['threshold_stress']:>10.1f} {t['threshold_crisis']:>10.1f}")

    # Apply each method and show resulting state distributions
    print(f"\n  --- State Distributions Under Each Calibration ---")
    for period_name, scores_df in all_scores.items():
        print(f"\n  Period: {period_name}")
        daily = derive_market_signals(scores_df, horizon=240)

        print(f"  {'Method':<30s} {'NORMAL':>8s} {'ELEVATED':>9s} {'STRESS':>7s} {'CRISIS':>7s} {'MeanExp':>8s}")
        print(f"  {'-'*80}")
        for method_name, thresholds in methods.items():
            machine = make_ablated_machine()
            apply_calibrated_thresholds(machine, thresholds)
            result = run_timing_experiment(daily, machine, horizon=240)
            counts = result["state"].value_counts()
            total = len(result)
            print(f"  {method_name:<30s} "
                  f"{counts.get('NORMAL',0)/total*100:>7.1f}% "
                  f"{counts.get('ELEVATED',0)/total*100:>8.1f}% "
                  f"{counts.get('STRESS',0)/total*100:>6.1f}% "
                  f"{counts.get('CRISIS',0)/total*100:>6.1f}% "
                  f"{result['exposure'].mean():>8.3f}")

    # GMM details
    print(f"\n  --- GMM Component Analysis ---")
    gmm_result = calibrate_thresholds_gmm(all_stress, n_components=4)
    print(f"  Component means: {[f'{m:.1f}' for m in gmm_result['component_means']]}")
    print(f"  Component weights: {[f'{w:.3f}' for w in gmm_result['component_weights']]}")

    print(f"\n{'='*70}")
    print("  Experiment v2 Complete")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
