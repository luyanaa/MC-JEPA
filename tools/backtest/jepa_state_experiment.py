#!/usr/bin/env python3
"""JEPA prediction-error features as market state variables — feasibility study.

Research questions (from user):
  1. Does the daily condition failure rate (share of stocks with explained<0)
     vary meaningfully over time and relate to market stress?
  2. Do JEPA prediction-error features add value to the compound event model
     (Copula + HMM) beyond traditional market statistics?

Design:
  Part 1 — Univariate analysis (direct test of the state-variable hypothesis)
    - Contemporaneous and lagged correlation: JEPA feature(D) vs stress(D), stress(D+1)
    - Single-feature AUC: fail_rate(D) classifying stress(D+1) > P90
      vs market-only baseline predictors (crash_int, vol_int)
    - Feature(D) is complete at close of day D (available_date alignment
      from jepa_market_features.py), so predicting D+1 is causal.

  Part 2 — HMM integration (Model A vs Model B)
    - Model A: market intensities only [crash_int, vol_int, liq_int, disp_int, stress_composite]
    - Model B: Model A + JEPA features [h1_fail_rate, h1_a_u_mean, h240_fail_rate, h240_a_u_mean]
    - Fit on 2021H1 (JEPA IS coverage), validate on 2024 (JEPA OOS coverage)
    - Online filtering (P0-3), inverse mapping (P0-4), v2 evaluation framework
    - Supplementary: next-day stress classification AUC (event count in 2024
      is too small for powered detection-rate comparison)

Limitations (stated honestly):
  - Checkpoint training cutoff cannot be verified locally; OOS claim is
    conditional on the checkpoint having been trained only on pre-2021 data.
  - condition_magnitude/alignment unavailable (v1 export); requires re-export.
  - 2024 contains few independent events (~6 events in 2 clusters);
    detection-rate comparison is underpowered.
  - Fit period is short (~118 days); HMM state count reduced to 4.

Usage:
    python tools/backtest/jepa_state_experiment.py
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
    RegimeHMM,
)
from tools.backtest.event_archive import EventType, DetectedEvent
from tools.backtest.evaluation_framework import (
    evaluate_strategy,
    run_all_baselines,
    format_metrics_table,
)

DATA_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"

MARKET_FEATURES = ["crash_int", "vol_int", "liq_int", "disp_int", "stress_composite"]
JEPA_FEATURES = ["h1_fail_rate", "h1_a_u_mean", "h240_fail_rate", "h240_a_u_mean"]

FIT_START, FIT_END = "2021-01-01", "2021-12-31"
VAL_START, VAL_END = "2024-01-01", "2025-01-31"
N_STATES = 4
RANDOM_STATE = 42


# ============================================================
# Data loading
# ============================================================

def load_merged_data() -> pd.DataFrame:
    """Merge market intensity data with JEPA daily features on available_date."""
    # Market intensities
    returns_df = pd.read_parquet(DATA_DIR / "market_daily_returns.parquet")
    returns_df["date"] = pd.to_datetime(returns_df["date"])
    returns_df = returns_df.set_index("date").sort_index()
    volume_df = pd.read_parquet(DATA_DIR / "market_daily_volume.parquet")
    volume_df["date"] = pd.to_datetime(volume_df["date"])
    volume_df = volume_df.set_index("date").sort_index()

    intensity_df = compute_intensity_scores(
        returns_df["market_return"],
        volume_df["market_volume"],
        returns_df["market_dispersion"],
    )
    intensity_df["date"] = pd.to_datetime(intensity_df["date"])

    # JEPA daily features (indexed by available_date)
    jepa_df = pd.read_parquet(DATA_DIR / "jepa_daily_features.parquet")
    jepa_df["available_date"] = pd.to_datetime(jepa_df["available_date"])
    jepa_df = jepa_df.rename(columns={"available_date": "date"})

    # Inner join: only dates where BOTH exist
    merged = intensity_df.merge(jepa_df, on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)
    return merged


def load_events() -> list[DetectedEvent]:
    with open(DATA_DIR / "event_archive.json") as f:
        archive = json.load(f)
    events = []
    for e in archive["events"]:
        events.append(DetectedEvent(
            event_id=e["event_id"],
            event_type=EventType(e["event_type"]),
            definition_version=e["definition_version"],
            start_date=e["start_date"],
            end_date=e["end_date"],
            peak_date=e["peak_date"],
            severity=e["severity"],
            markers_triggered=e["markers_triggered"],
            detection_source=e["detection_source"],
        ))
    return events


# ============================================================
# Part 1: Univariate analysis
# ============================================================

def auc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute AUC via rank-based (Mann-Whitney) statistic."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    # Handle ties by averaging (simple approach: use scipy if available)
    try:
        from scipy.stats import rankdata
        ranks = rankdata(scores)
    except ImportError:
        pass
    rank_sum_pos = ranks[labels].sum()
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def part1_univariate(merged: pd.DataFrame) -> dict:
    """Direct test: do JEPA daily features carry market-state information?"""
    print("\n" + "=" * 80)
    print("  Part 1: Univariate Analysis — JEPA features as state variables")
    print("=" * 80)

    df = merged.dropna(subset=JEPA_FEATURES + ["stress_composite"]).reset_index(drop=True)
    print(f"\n  Common coverage: {len(df)} days, {df['date'].min().date()} to {df['date'].max().date()}")

    results = {}

    # --- 1a. Time variation of the condition failure rate ---
    print("\n  [1a] Condition failure rate (explained<0 share) — time variation:")
    for col in ["h1_fail_rate", "h60_fail_rate", "h240_fail_rate"]:
        if col in df.columns:
            s = df[col].dropna()
            # Split by period
            is_mask = df["date"] <= pd.Timestamp(FIT_END)
            is_s = df.loc[is_mask, col].dropna()
            oos_s = df.loc[~is_mask, col].dropna()
            print(f"    {col}: overall mean={s.mean():.3f} std={s.std():.3f} | "
                  f"2021H1 mean={is_s.mean():.3f} | 2024 mean={oos_s.mean():.3f}")
            results[f"{col}_mean"] = float(s.mean())
            results[f"{col}_std"] = float(s.std())

    # --- 1b. Contemporaneous correlation with stress ---
    print("\n  [1b] Contemporaneous correlation with stress_composite (same day):")
    for col in JEPA_FEATURES:
        if col in df.columns:
            r = df[[col, "stress_composite"]].corr().iloc[0, 1]
            print(f"    {col}: r={r:+.3f}")
            results[f"corr_contemp_{col}"] = float(r)

    # --- 1c. Lagged (predictive) correlation: feature(D) vs stress(D+1) ---
    print("\n  [1c] Predictive correlation: feature(D) vs stress_composite(D+1):")
    df["stress_next"] = df["stress_composite"].shift(-1)
    for col in JEPA_FEATURES + ["crash_int", "vol_int"]:
        if col in df.columns:
            r = df[[col, "stress_next"]].dropna().corr().iloc[0, 1]
            print(f"    {col}: r={r:+.3f}")
            results[f"corr_predictive_{col}"] = float(r)

    # --- 1d. Single-feature AUC for next-day stress classification ---
    print("\n  [1d] Single-feature AUC: classifying stress(D+1) > P90 (fit-period threshold):")
    fit_mask = df["date"] <= pd.Timestamp(FIT_END)
    stress_p90 = df.loc[fit_mask, "stress_composite"].quantile(0.90)
    df["stress_next_high"] = (df["stress_next"] > stress_p90).astype(float)

    eval_df = df.dropna(subset=["stress_next", "stress_next_high"])
    n_high = int(eval_df["stress_next_high"].sum())
    print(f"    Threshold: stress_composite > {stress_p90:.3f} (fit P90); "
          f"{n_high}/{len(eval_df)} next-days are high-stress")

    for col in JEPA_FEATURES + ["crash_int", "vol_int", "liq_int"]:
        if col in eval_df.columns:
            sub = eval_df.dropna(subset=[col])
            auc = auc_score(sub[col].values, sub["stress_next_high"].values)
            print(f"    {col}: AUC={auc:.3f}")
            results[f"auc_{col}"] = auc

    # --- 1e. Behavior around known 2024 events ---
    print("\n  [1e] Failure rate around known 2024 events:")
    events_2024 = [
        ("雪球敲入", "2024-01-17"),
        ("924行情", "2024-09-27"),
        ("2024Q2 缩量阴跌", "2024-04-01"),
    ]
    for name, dstr in events_2024:
        d = pd.Timestamp(dstr)
        window = df[(df["date"] >= d - pd.Timedelta(days=10)) &
                    (df["date"] <= d + pd.Timedelta(days=10))]
        if len(window) > 0 and "h240_fail_rate" in window.columns:
            pre = window[window["date"] < d]["h240_fail_rate"].mean()
            post = window[window["date"] >= d]["h240_fail_rate"].mean()
            print(f"    {name} ({dstr}): h240_fail_rate pre={pre:.3f} post={post:.3f} "
                  f"(delta={post-pre:+.3f})")

    # --- 1f. Coherence hypothesis test ---
    # H0 (stress indicator): fail_rate should be HIGH during stress.
    # H1 (coherence indicator): fail_rate should be LOW when the market moves
    #   systemically (high |return|, high A^U) because the common condition
    #   explains individual moves well; HIGH when idiosyncratic moves dominate.
    print("\n  [1f] Coherence hypothesis test (fail_rate as common-vs-idiosyncratic regime variable):")
    returns_df = pd.read_parquet(DATA_DIR / "market_daily_returns.parquet")
    returns_df["date"] = pd.to_datetime(returns_df["date"])
    returns_df = returns_df.set_index("date").sort_index()
    df["abs_market_return"] = df["date"].map(returns_df["market_return"].abs())

    coherence = {}
    for col in ["abs_market_return", "disp_int", "vol_int", "h1_a_u_mean", "h240_a_u_mean"]:
        if col in df.columns:
            r1 = df[[col, "h1_fail_rate"]].dropna().corr().iloc[0, 1]
            r2 = df[[col, "h240_fail_rate"]].dropna().corr().iloc[0, 1]
            coherence[f"r_{col}_vs_h1_fail"] = float(r1)
            coherence[f"r_{col}_vs_h240_fail"] = float(r2)
            print(f"    {col}: r_vs_h1_fail={r1:+.3f}  r_vs_h240_fail={r2:+.3f}")

    # Quintile analysis: fail_rate by |market return| quintile
    df["abs_ret_quintile"] = pd.qcut(df["abs_market_return"], 5, labels=False)
    print("    fail_rate by |market return| quintile (Q4 = largest moves):")
    for q in range(5):
        sub = df[df["abs_ret_quintile"] == q]
        print(f"      Q{q}: h1_fail={sub['h1_fail_rate'].mean():.3f}  "
              f"h240_fail={sub['h240_fail_rate'].mean():.3f}")
        coherence[f"h240_fail_q{q}"] = float(sub["h240_fail_rate"].mean())

    results["coherence"] = coherence
    return results


# ============================================================
# Part 2: HMM integration — Model A vs Model B
# ============================================================

def fit_hmm(df: pd.DataFrame, features: list[str], n_states: int) -> RegimeHMM:
    """Fit an HMM on the given features (fit-period data only).

    stress_col is passed explicitly by NAME — never inferred from position —
    so appending JEPA features after stress_composite cannot silently change
    which column drives stress-state identification.
    """
    hmm = RegimeHMM(n_states=n_states, random_state=RANDOM_STATE)
    hmm.fit(df, features, stress_col="stress_composite")
    return hmm


def part2_hmm_comparison(merged: pd.DataFrame, events: list[DetectedEvent]) -> dict:
    """Model A (market only) vs Model B (market + JEPA), fit on 2021H1, validate on 2024."""
    print("\n" + "=" * 80)
    print("  Part 2: HMM Integration — Model A (market) vs Model B (market+JEPA)")
    print("=" * 80)

    df = merged.dropna(subset=MARKET_FEATURES + JEPA_FEATURES).reset_index(drop=True)

    fit_mask = (df["date"] >= pd.Timestamp(FIT_START)) & (df["date"] <= pd.Timestamp(FIT_END))
    val_mask = (df["date"] >= pd.Timestamp(VAL_START)) & (df["date"] <= pd.Timestamp(VAL_END))
    fit_df = df[fit_mask].reset_index(drop=True)
    val_df = df[val_mask].reset_index(drop=True)

    print(f"\n  Fit: {len(fit_df)} days ({fit_df['date'].min().date()} to {fit_df['date'].max().date()})")
    print(f"  Val: {len(val_df)} days ({val_df['date'].min().date()} to {val_df['date'].max().date()})")

    # Validation events
    val_start, val_end = val_df["date"].min(), val_df["date"].max()
    val_events = [e for e in events
                  if pd.Timestamp(e.end_date) >= val_start and pd.Timestamp(e.start_date) <= val_end]
    print(f"  Validation events: {len(val_events)}")
    for e in val_events:
        print(f"    {e.event_id}: {e.start_date} to {e.end_date}")

    results = {"n_fit": len(fit_df), "n_val": len(val_df), "n_val_events": len(val_events)}

    models = {
        "A_market_only": MARKET_FEATURES,
        "B_market_plus_JEPA": MARKET_FEATURES + JEPA_FEATURES,
    }

    # Independent stress-day definition for AUC evaluation
    stress_p90 = fit_df["stress_composite"].quantile(0.90)
    val_df = val_df.copy()
    val_df["stress_next"] = val_df["stress_composite"].shift(-1)
    val_df["stress_next_high"] = (val_df["stress_next"] > stress_p90).astype(float)

    for name, features in models.items():
        print(f"\n  --- Model {name} ---")
        print(f"    Features: {features}")

        hmm = fit_hmm(fit_df, features, N_STATES)
        print(f"    Stress states: {hmm.stress_state_names}")
        print(f"    State order: {hmm._state_order.tolist()}, inverse: {hmm._inverse_state_order.tolist()}")

        # Online filtering on validation data (causal)
        proba = hmm.filter_online(val_df)
        states = hmm.predict_online(val_df)

        stress_prob = proba[hmm.stress_state_names].sum(axis=1)
        val_df[f"{name}_stress_prob"] = stress_prob.values
        val_df[f"{name}_state"] = states.values

        # State distribution
        counts = states.value_counts()
        dist = {s: f"{counts.get(s, 0)} ({counts.get(s, 0)/len(states)*100:.1f}%)"
                for s in hmm.STATE_NAMES}
        print(f"    Val state distribution: {dist}")

        # AUC: filtered stress prob(D) -> high stress(D+1)
        sub = val_df.dropna(subset=["stress_next_high"])
        auc = auc_score(sub[f"{name}_stress_prob"].values, sub["stress_next_high"].values)
        print(f"    Next-day stress AUC (filtered P(stress)): {auc:.3f}")
        results[f"{name}_auc"] = auc
        results[f"{name}_stress_states"] = hmm.stress_state_names

        # Event detection evaluation (alert = filtered stress prob > fit P90)
        fit_proba = hmm.filter_online(fit_df)
        fit_stress_prob = fit_proba[hmm.stress_state_names].sum(axis=1)
        alert_thresh = fit_stress_prob.quantile(0.90)
        alerts = (stress_prob.values > alert_thresh)
        print(f"    Alert threshold (fit P90 of stress prob): {alert_thresh:.3f}, "
              f"val alert rate: {alerts.mean():.1%}")

        dates_idx = pd.DatetimeIndex(val_df["date"])
        for w in (3, 5, 20):
            m = evaluate_strategy(dates_idx, alerts, val_events, name, window_days=w)
            print(f"    [{w}d window] Recall={m.recall:.1%} FPR={m.fpr:.1%} "
                  f"Precision={m.precision:.1%} Delay={m.avg_delay_days}")
            results[f"{name}_recall_{w}d"] = m.recall
            results[f"{name}_fpr_{w}d"] = m.fpr

        # Random baseline for the 5-day window
        if len(val_events) > 0:
            baselines = run_all_baselines(
                dates_idx, alerts, val_events, window_days=5,
                n_simulations=300, random_state=RANDOM_STATE,
            )
            rb = baselines["random_bernoulli"]
            print(f"    [5d random baseline] recall mean={rb['recall_mean']:.1%} "
                  f"p95={rb['recall_p95']:.1%}")
            results[f"{name}_baseline_recall_mean_5d"] = rb["recall_mean"]
            results[f"{name}_baseline_recall_p95_5d"] = rb["recall_p95"]

    # --- Head-to-head comparison ---
    print("\n  === Head-to-head: Model B vs Model A ===")
    auc_a = results.get("A_market_only_auc", float("nan"))
    auc_b = results.get("B_market_plus_JEPA_auc", float("nan"))
    print(f"  Next-day stress AUC: A={auc_a:.3f}  B={auc_b:.3f}  delta={auc_b - auc_a:+.3f}")
    for w in (3, 5, 20):
        ra = results.get(f"A_market_only_recall_{w}d", float("nan"))
        rb_ = results.get(f"B_market_plus_JEPA_recall_{w}d", float("nan"))
        fa = results.get(f"A_market_only_fpr_{w}d", float("nan"))
        fb = results.get(f"B_market_plus_JEPA_fpr_{w}d", float("nan"))
        print(f"  [{w}d] Recall: A={ra:.1%} B={rb_:.1%} | FPR: A={fa:.1%} B={fb:.1%}")

    return results


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("=" * 80)
    print("  JEPA Prediction Errors as Market State Variables — Feasibility Study")
    print("=" * 80)

    print("\n[1/3] Loading merged data...")
    merged = load_merged_data()
    print(f"  Merged: {len(merged)} days with both market + JEPA features")

    print("\n[2/3] Loading events...")
    events = load_events()
    print(f"  Events: {len(events)}")

    print("\n[3/3] Running analyses...")
    results = {}
    results["part1"] = part1_univariate(merged)
    results["part2"] = part2_hmm_comparison(merged, events)

    # Save results
    out_path = DATA_DIR / "jepa_state_experiment_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved: {out_path}")

    print("\n" + "=" * 80)
    print("  Experiment Complete")
    print("=" * 80)


if __name__ == "__main__":
    main()
