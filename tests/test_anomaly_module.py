"""Tests for the anomaly detection package.

These tests verify that the new anomaly modules work correctly and do NOT
interfere with existing MC-JEPA code. Run with:
    python -m pytest tests/test_anomaly_module.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================
# Taxonomy tests
# ============================================================

class TestTaxonomy:
    def test_nine_anomaly_types(self):
        from mc_jepa.anomaly.taxonomy import AnomalyType, ANOMALY_TAXONOMY
        assert len(ANOMALY_TAXONOMY) == 9
        assert set(ANOMALY_TAXONOMY.keys()) == set(AnomalyType)

    def test_separate_module_types(self):
        from mc_jepa.anomaly.taxonomy import get_separate_module_types, AnomalyType
        separate = get_separate_module_types()
        assert AnomalyType.DATA in separate
        assert AnomalyType.EXECUTION in separate
        assert len(separate) == 2

    def test_microstructure_types_jepa_detectable(self):
        from mc_jepa.anomaly.taxonomy import get_microstructure_types, ANOMALY_TAXONOMY
        micro = get_microstructure_types()
        assert len(micro) == 7  # all except DATA and EXECUTION
        for t in micro:
            spec = ANOMALY_TAXONOMY[t]
            assert spec.group == "microstructure"


# ============================================================
# Data quality tests
# ============================================================

class TestDataQuality:
    def _make_clean_df(self, n=240):
        rng = np.random.default_rng(42)
        returns = rng.normal(0, 0.001, n)
        close = 100 * np.cumprod(1 + returns)
        return pd.DataFrame({
            "open": close * (1 + rng.normal(0, 0.0005, n)),
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": rng.integers(1000, 100000, n).astype(float),
        })

    def test_clean_data_passes(self):
        from mc_jepa.anomaly.data_quality import assess_data_quality
        df = self._make_clean_df()
        report = assess_data_quality(df, symbol="TEST", date_int=20240101)
        assert report.is_usable
        assert report.overall_score < 0.3

    def test_price_spike_detected(self):
        from mc_jepa.anomaly.data_quality import assess_data_quality
        df = self._make_clean_df()
        # Inject a massive spike
        df.loc[100, "close"] = df.loc[99, "close"] * 1.30  # +30% in 1 min
        df.loc[100, "high"] = df.loc[100, "close"]
        report = assess_data_quality(df, symbol="TEST", date_int=20240101)
        assert report.flags["price_spikes"] > 0
        assert not report.is_usable

    def test_ohlc_inconsistency_detected(self):
        from mc_jepa.anomaly.data_quality import assess_data_quality
        df = self._make_clean_df()
        df.loc[50, "high"] = df.loc[50, "low"] * 0.9  # high < low
        report = assess_data_quality(df, symbol="TEST", date_int=20240101)
        assert report.flags["ohlc_consistency"] > 0

    def test_missing_bars_detected(self):
        from mc_jepa.anomaly.data_quality import assess_data_quality
        df = self._make_clean_df(n=120)  # only half the expected bars
        report = assess_data_quality(df, symbol="TEST", date_int=20240101,
                                     expected_bars_per_day=240)
        assert report.flags["bar_count"] > 0.3

    def test_stale_prices_detected(self):
        from mc_jepa.anomaly.data_quality import assess_data_quality
        df = self._make_clean_df()
        # Make 10 consecutive bars have identical close with volume
        df.loc[50:60, "close"] = df.loc[50, "close"]
        df.loc[50:60, "open"] = df.loc[50, "close"]
        df.loc[50:60, "high"] = df.loc[50, "close"]
        df.loc[50:60, "low"] = df.loc[50, "close"]
        report = assess_data_quality(df, symbol="TEST", date_int=20240101)
        assert report.flags["stale_prices"] > 0


# ============================================================
# Statistical baselines tests
# ============================================================

class TestStatistical:
    def test_rolling_median_mad(self):
        from mc_jepa.anomaly.statistical import rolling_median_mad
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 500)
        # Inject anomalies
        x[100] = 10.0
        x[200] = -10.0
        stats = rolling_median_mad(x, window=100, min_periods=30)
        z = stats.robust_zscore(x)
        assert abs(z[100]) > 5  # anomaly detected
        assert abs(z[200]) > 5
        assert abs(z[300]) < 3  # normal point not flagged

    def test_mahalanobis_distance(self):
        from mc_jepa.anomaly.statistical import mahalanobis_distance
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, (500, 10))
        normal_point = rng.normal(0, 1, (1, 10))
        anomalous_point = rng.normal(5, 1, (1, 10))
        d_normal = mahalanobis_distance(normal_point, ref)
        d_anomalous = mahalanobis_distance(anomalous_point, ref)
        assert d_anomalous[0] > d_normal[0]

    def test_pca_residual(self):
        from mc_jepa.anomaly.statistical import pca_residual
        rng = np.random.default_rng(42)
        # Reference: low-rank structure
        factors = rng.normal(0, 1, (500, 3))
        loadings = rng.normal(0, 1, (3, 20))
        ref = factors @ loadings + rng.normal(0, 0.1, (500, 20))
        # Normal point follows the factor structure
        normal = rng.normal(0, 1, (1, 3)) @ loadings
        # Anomalous point is orthogonal to factors
        anomalous = rng.normal(0, 5, (1, 20))
        r_normal, _ = pca_residual(normal, ref, n_components=3)
        r_anomalous, _ = pca_residual(anomalous, ref, n_components=3)
        assert r_anomalous[0] > r_normal[0]

    def test_cusum_change_point(self):
        from mc_jepa.anomaly.statistical import cusum_change_point
        rng = np.random.default_rng(42)
        x = np.concatenate([
            rng.normal(0, 1, 200),
            rng.normal(3, 1, 200),  # regime shift at bar 200
        ])
        cusum, change_points = cusum_change_point(x, threshold=5.0, drift=0.5)
        assert len(change_points) > 0
        # First change point should be near bar 200
        assert any(180 < cp < 230 for cp in change_points)

    def test_extreme_value_threshold(self):
        from mc_jepa.anomaly.statistical import extreme_value_threshold
        rng = np.random.default_rng(42)
        # Heavy-tailed data
        x = rng.standard_t(df=3, size=1000)
        threshold = extreme_value_threshold(np.abs(x), quantile=0.90, threshold_percentile=0.99)
        assert threshold > np.quantile(np.abs(x), 0.90)


# ============================================================
# Anomaly vector tests
# ============================================================

class TestAnomalyVector:
    def test_compute_basic_vector(self):
        from mc_jepa.anomaly.scores import compute_anomaly_vector
        rng = np.random.default_rng(42)
        returns = rng.normal(0, 0.01, 240)
        volumes = rng.integers(1000, 100000, 240).astype(float)
        vec = compute_anomaly_vector(
            jepa_a_u=2.5,
            jepa_a_c=0.5,
            returns=returns,
            volumes=volumes,
            symbol="TEST",
            timestamp=20240101100000,
            session="morning",
        )
        # v2 corrected semantics
        assert vec.unconditional_error == 2.5       # A^U
        assert vec.conditional_error == 0.5          # A^C (residual, NOT market_surprise)
        assert vec.condition_gain == 2.0             # A^U - A^C (condition HELPED)
        assert vec.positive_condition_gain == 2.0
        assert vec.condition_degradation == 0.0
        assert vec.condition_explained == 0.8        # (2.5-0.5)/2.5
        assert vec.symbol == "TEST"

        # Legacy aliases still work
        assert vec.price_surprise == 2.5

    def test_compute_vector_condition_degradation(self):
        """Test the case where condition makes things WORSE (A^C > A^U)."""
        from mc_jepa.anomaly.scores import compute_anomaly_vector
        vec = compute_anomaly_vector(
            jepa_a_u=2.0,
            jepa_a_c=5.0,  # condition DEGRADED performance
            symbol="TEST",
            timestamp=20240101100000,
        )
        assert vec.unconditional_error == 2.0
        assert vec.conditional_error == 5.0
        assert vec.condition_gain == -3.0            # negative: condition hurt
        assert vec.positive_condition_gain == 0.0
        assert vec.condition_degradation == 3.0      # max(A^C - A^U, 0)
        assert vec.condition_explained == -1.5       # (2-5)/2 = -1.5 (negative!)

    def test_compute_vector_with_condition_decomposition(self):
        """Test M and Alignment fields from export tool."""
        from mc_jepa.anomaly.scores import compute_anomaly_vector
        vec = compute_anomaly_vector(
            jepa_a_u=2.5,
            jepa_a_c=0.5,
            jepa_condition_magnitude=1.2,
            jepa_condition_alignment=0.85,
            symbol="TEST",
            timestamp=20240101100000,
        )
        assert vec.condition_magnitude == 1.2
        assert vec.condition_alignment == 0.85

    def test_vector_to_dict(self):
        from mc_jepa.anomaly.scores import AnomalyVector
        vec = AnomalyVector(
            price_surprise=1.0,
            volume_surprise=2.0,
            symbol="TEST",
        )
        d = vec.to_dict()
        assert d["price_surprise"] == 1.0
        assert d["volume_surprise"] == 2.0
        assert d["symbol"] == "TEST"

    def test_microstructure_scores_excludes_data_quality(self):
        from mc_jepa.anomaly.scores import AnomalyVector
        vec = AnomalyVector(
            unconditional_error=1.0,
            data_quality=0.9,
            execution_surprise=0.8,
        )
        micro = vec.microstructure_scores()
        assert "data_quality" not in micro
        assert "execution_surprise" not in micro
        assert "unconditional_error" in micro
        assert "conditional_error" in micro
        assert "condition_gain" in micro

    def test_is_data_usable(self):
        from mc_jepa.anomaly.scores import AnomalyVector
        vec_good = AnomalyVector(data_quality=0.1)
        vec_bad = AnomalyVector(data_quality=0.5)
        assert vec_good.is_data_usable(threshold=0.3)
        assert not vec_bad.is_data_usable(threshold=0.3)


# ============================================================
# Calibration tests
# ============================================================

class TestCalibration:
    def test_session_classification(self):
        from mc_jepa.anomaly.calibration import session_of_time
        assert session_of_time(93500) == "morning"
        assert session_of_time(100000) == "morning"
        assert session_of_time(113000) == "morning"
        assert session_of_time(130100) == "afternoon"
        assert session_of_time(140000) == "afternoon"
        assert session_of_time(150000) == "afternoon"

    def test_time_of_day_bucket(self):
        from mc_jepa.anomaly.calibration import time_of_day_bucket
        assert time_of_day_bucket(93500, bucket_minutes=30) == "09:30-10:00"
        assert time_of_day_bucket(100000, bucket_minutes=30) == "10:00-10:30"
        assert time_of_day_bucket(143000, bucket_minutes=30) == "14:30-15:00"

    def test_calibrator_fit_transform(self):
        from mc_jepa.anomaly.calibration import Calibrator
        rng = np.random.default_rng(42)
        # Morning has higher volatility than afternoon
        n = 500
        df = pd.DataFrame({
            "session": ["morning"] * (n // 2) + ["afternoon"] * (n // 2),
            "score": np.concatenate([
                rng.normal(2.0, 0.5, n // 2),   # morning: higher baseline
                rng.normal(0.5, 0.3, n // 2),   # afternoon: lower baseline
            ]),
        })
        cal = Calibrator()
        cal.fit(df, group_cols=["session"], score_cols=["score"])
        result = cal.transform(df)

        # After normalization, both groups should have similar distributions
        morning_norm = result[result["session"] == "morning"]["score_norm"]
        afternoon_norm = result[result["session"] == "afternoon"]["score_norm"]
        assert abs(morning_norm.median()) < 0.5
        assert abs(afternoon_norm.median()) < 0.5

    def test_adaptive_conformal(self):
        from mc_jepa.anomaly.calibration import AdaptiveConformalCalibrator
        cal = AdaptiveConformalCalibrator(alpha=0.05, gamma=0.1, initial_threshold=1.0)
        # Feed normal scores — threshold should decrease
        for _ in range(50):
            cal.update(0.5)
        assert cal.get_threshold() < 1.0
        # Feed anomalous scores — threshold should increase
        for _ in range(50):
            cal.update(5.0)
        assert cal.get_threshold() > 0.5

    # === Tests for encoded analysis findings (F4, F5, F6) ===

    def test_horizon_group(self):
        """F4: Horizon classification for calibration groups."""
        from mc_jepa.anomaly.calibration import horizon_group
        assert horizon_group(1) == "h1"
        assert horizon_group(60) == "h60"
        assert horizon_group(240) == "h240"

    def test_fine_time_of_day_bucket(self):
        """F5: Fine-grained time-of-day buckets."""
        from mc_jepa.anomaly.calibration import fine_time_of_day_bucket
        assert fine_time_of_day_bucket(100000) == "morning_early"
        assert fine_time_of_day_bucket(103000) == "morning_early"
        assert fine_time_of_day_bucket(110000) == "morning_late"
        assert fine_time_of_day_bucket(113000) == "morning_late"
        assert fine_time_of_day_bucket(133000) == "afternoon_early"
        assert fine_time_of_day_bucket(140000) == "afternoon_early"
        assert fine_time_of_day_bucket(143000) == "afternoon_late"
        assert fine_time_of_day_bucket(150000) == "afternoon_late"

    def test_prepare_calibration_groups(self):
        """Test that calibration group columns are added correctly."""
        from mc_jepa.anomaly.calibration import prepare_calibration_groups
        df = pd.DataFrame({
            "symbol": ["A", "B", "C"],
            "date": [20240101, 20240101, 20240101],
            "time": [100000, 140000, 150000],
            "horizon": [1, 60, 240],
            "a_u": [0.5, 0.6, 0.7],
        })
        result = prepare_calibration_groups(df)
        assert "session" in result.columns
        assert "time_bucket" in result.columns
        assert "horizon_group" in result.columns
        assert result["horizon_group"].tolist() == ["h1", "h60", "h240"]

    def test_recommended_group_cols(self):
        from mc_jepa.anomaly.calibration import recommended_group_cols
        cols = recommended_group_cols(has_liquidity=False)
        assert "horizon_group" in cols
        assert "time_bucket" in cols
        assert "session" in cols
        assert "liquidity_tier" not in cols

        cols_liq = recommended_group_cols(has_liquidity=True)
        assert "liquidity_tier" in cols_liq

    def test_calibrate_anomaly_scores(self):
        """Test the full calibration pipeline."""
        from mc_jepa.anomaly.calibration import calibrate_anomaly_scores
        rng = np.random.default_rng(42)
        n = 200
        df = pd.DataFrame({
            "symbol": [f"S{i:04d}" for i in range(n)],
            "date": [20240101] * n,
            "time": rng.choice([100000, 110000, 140000, 150000], n),
            "horizon": rng.choice([1, 60, 240], n),
            "a_u": rng.normal(0.5, 0.2, n),
            "a_c": rng.normal(0.45, 0.18, n),
            "a_idio": rng.normal(0.05, 0.03, n),
            "explained": rng.normal(0.05, 0.1, n),
        })
        calibrated, cal = calibrate_anomaly_scores(df)
        assert "a_u_norm" in calibrated.columns
        assert "explained_norm" in calibrated.columns
        assert cal._fitted

    def test_compute_daily_condition_reliability(self):
        """F6: Daily condition reliability computation."""
        from mc_jepa.anomaly.calibration import compute_daily_condition_reliability
        df = pd.DataFrame({
            "date": [20240101, 20240101, 20240102, 20240102],
            "horizon": [1, 240, 1, 240],
            "explained": [0.01, 0.08, 0.02, 0.10],
        })
        daily = compute_daily_condition_reliability(df)
        assert len(daily) == 2
        assert abs(daily.loc[20240101] - 0.045) < 1e-10  # (0.01+0.08)/2
        assert abs(daily.loc[20240102] - 0.06) < 1e-10   # (0.02+0.10)/2

        # Filter by horizon
        daily_h240 = compute_daily_condition_reliability(df, horizon=240)
        assert abs(daily_h240.loc[20240101] - 0.08) < 1e-10

    def test_compute_trailing_reliability(self):
        """F6: Trailing reliability with rolling window."""
        from mc_jepa.anomaly.calibration import compute_trailing_reliability
        dates = list(range(20240101, 20240111))
        df = pd.DataFrame({
            "date": dates,
            "explained": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
        })
        trailing = compute_trailing_reliability(df, lookback_days=5)
        assert len(trailing) == 10
        # First 4 should be NaN (min_periods=5)
        assert trailing.iloc[:4].isna().all()
        # 5th value should be mean of first 5
        assert abs(trailing.iloc[4] - 0.03) < 1e-10


# ============================================================
# Event detection tests
# ============================================================

class TestEvents:
    def _make_bars_with_anomaly(self, n_days=10, bars_per_day=240):
        """Create synthetic bars with an injected price jump."""
        rng = np.random.default_rng(42)
        rows = []
        for day in range(n_days):
            date_int = 20240101 + day
            returns = rng.normal(0, 0.001, bars_per_day)
            # Inject a price jump on day 5 at bar 100
            if day == 5:
                returns[100] = 0.05  # +5% in 1 min
                returns[101] = 0.03
                returns[102] = 0.02
            close = 100 * np.cumprod(1 + returns)
            for i in range(bars_per_day):
                hh = 9 + (30 + i) // 60
                mm = (30 + i) % 60
                if hh >= 12:
                    hh += 1  # skip lunch break
                    mm = mm
                time_int = hh * 10000 + mm * 100
                rows.append({
                    "symbol": "TEST",
                    "date_int": date_int,
                    "time_int": time_int,
                    "open": close[i] * 0.999,
                    "high": close[i] * 1.001,
                    "low": close[i] * 0.999,
                    "close": close[i],
                    "volume": float(rng.integers(10000, 50000)),
                })
        return pd.DataFrame(rows)

    def test_detect_point_anomalies(self):
        from mc_jepa.anomaly.events import detect_point_anomalies, EventClusterConfig
        df = self._make_bars_with_anomaly()
        config = EventClusterConfig(price_jump_robust_std_mult=3.0)
        result = detect_point_anomalies(df, config)
        assert "is_price_jump" in result.columns
        assert result["is_price_jump"].any()

    def test_cluster_events(self):
        from mc_jepa.anomaly.events import (
            detect_point_anomalies, cluster_events, EventClusterConfig,
        )
        df = self._make_bars_with_anomaly()
        config = EventClusterConfig(price_jump_robust_std_mult=3.0)
        labeled = detect_point_anomalies(df, config)
        events = cluster_events(labeled, config)
        assert len(events) > 0
        # The injected anomaly should produce at least one event
        assert any(e.symbol == "TEST" for e in events)

    def test_event_path_labeling(self):
        from mc_jepa.anomaly.events import (
            detect_point_anomalies, cluster_events, label_event_paths,
            EventClusterConfig, EventPath,
        )
        df = self._make_bars_with_anomaly()
        config = EventClusterConfig(price_jump_robust_std_mult=3.0)
        labeled = detect_point_anomalies(df, config)
        events = cluster_events(labeled, config)
        events = label_event_paths(events, df, config)
        assert all(e.path_label is not None for e in events)
        assert all(isinstance(e.path_label, EventPath) for e in events)

    def test_events_to_dataframe(self):
        from mc_jepa.anomaly.events import (
            detect_point_anomalies, cluster_events, label_event_paths,
            events_to_dataframe, EventClusterConfig,
        )
        df = self._make_bars_with_anomaly()
        config = EventClusterConfig(price_jump_robust_std_mult=3.0)
        labeled = detect_point_anomalies(df, config)
        events = cluster_events(labeled, config)
        events = label_event_paths(events, df, config)
        events_df = events_to_dataframe(events)
        assert len(events_df) == len(events)
        assert "event_type" in events_df.columns
        assert "path_label" in events_df.columns


# ============================================================
# P0 regression tests (bug fixes from code audit)
# ============================================================

class TestP0Regression:
    """Regression tests for P0 bugs identified in the code audit."""

    def test_cluster_gap_bars_merges_interspersed_normal_bars(self):
        """P0 Bug 3a: cluster_gap_bars must merge anomaly bars separated by
        a few normal bars (old code closed cluster on ANY normal bar)."""
        from mc_jepa.anomaly.events import cluster_events, EventClusterConfig

        # Build a minimal labeled df: anomaly at bars 0,1,2 then normal 3-7
        # then anomaly at 8,9 — gap of 6 bars between anomaly bars 2 and 8.
        # With cluster_gap_bars=10 these must merge into ONE cluster.
        rows = []
        for i in range(20):
            is_anom = i in (0, 1, 2, 8, 9)
            rows.append({
                "symbol": "TEST",
                "date_int": 20240101,
                "time_int": 93000 + i * 100,
                "close": 100.0 + i * 0.01,
                "volume": 10000.0,
                "is_price_jump": is_anom,
                "is_volume_shock": False,
                "is_volatility_burst": False,
                "is_liquidity_shock": False,
                "_return_robust_z": 5.0 if is_anom else 0.0,
                "_direction": 1 if is_anom else 0,
            })
        df = pd.DataFrame(rows)

        config = EventClusterConfig(cluster_gap_bars=10, cluster_max_duration_bars=60)
        events = cluster_events(df, config)

        # All 5 anomaly bars (0,1,2,8,9) span 9 bars <= gap 10 → ONE cluster
        assert len(events) == 1, f"expected 1 cluster, got {len(events)}"
        assert events[0].n_bars == 5

        # With cluster_gap_bars=3, the gap of 6 between bar 2 and bar 8
        # must SPLIT into two clusters.
        config_tight = EventClusterConfig(cluster_gap_bars=3, cluster_max_duration_bars=60)
        events_tight = cluster_events(df, config_tight)
        assert len(events_tight) == 2, f"expected 2 clusters, got {len(events_tight)}"

    def test_classify_path_covers_all_five_labels(self):
        """P0 Bug 3b: path classification must cover all 5 labels at normal
        A-share amplitudes (1-5% initial moves), not just UNRESOLVED."""
        from mc_jepa.anomaly.events import (
            Event, EventPath, EventType, EventClusterConfig, _classify_path,
        )

        config = EventClusterConfig()
        initial_move = 0.03  # 3% initial move (normal A-share)

        def make_event(final_ret, r5=0.001):
            e = Event(
                event_id="T_0", symbol="T", event_type=EventType.PRICE_JUMP,
                start_timestamp=0, end_timestamp=0, peak_timestamp=0,
                peak_score=5.0, direction=1,
            )
            e.metadata["initial_move"] = initial_move
            e.forward_return_5m = r5
            e.forward_return_30m = final_ret
            e.forward_return_60m = final_ret
            e.forward_return_240m = final_ret
            return e

        # CONTINUATION: r = final/initial > 0.3 → final > 0.009 (0.9%)
        e = make_event(final_ret=0.015, r5=0.002)  # r = 0.5
        assert _classify_path(e, config) == EventPath.CONTINUATION

        # REPRICING: 0 < r <= 0.3 → 0 < final <= 0.009
        e = make_event(final_ret=0.005)  # r ≈ 0.167
        assert _classify_path(e, config) == EventPath.REPRICING

        # RECOVERY: -1 < r <= -0.5 → -0.03 < final <= -0.015
        e = make_event(final_ret=-0.020)  # r ≈ -0.67
        assert _classify_path(e, config) == EventPath.RECOVERY

        # REVERSAL: r <= -1 → final <= -0.03 (crossed pre-event level)
        e = make_event(final_ret=-0.035)  # r ≈ -1.17
        assert _classify_path(e, config) == EventPath.REVERSAL

        # UNRESOLVED: -0.5 < r <= 0 (indecisive small give-back)
        e = make_event(final_ret=-0.005)  # r ≈ -0.167
        assert _classify_path(e, config) == EventPath.UNRESOLVED

    def test_data_quality_limit_up_not_falsely_flagged(self):
        """P0 fix: limit-sealed bars (O=H=L=C, vol>0) must NOT make a day
        unusable. Hard violations still do."""
        from mc_jepa.anomaly.data_quality import assess_data_quality

        # Simulate a limit-up day: all bars sealed at the limit price
        n = 240
        limit_price = 11.0
        df_limit = pd.DataFrame({
            "open": [limit_price] * n,
            "high": [limit_price] * n,
            "low": [limit_price] * n,
            "close": [limit_price] * n,
            "volume": [50000.0] * n,
        })
        report = assess_data_quality(df_limit, symbol="TEST", date_int=20240101)
        assert report.is_usable, "limit-sealed day must be usable (not a data error)"
        # Soft warning may be present but must not block usability
        assert report.flags.get("ohlc_consistency", 0.0) == 0.0  # no HARD violations

        # Hard violation: high < low must still be caught
        df_bad = pd.DataFrame({
            "open": [10.0, 10.0],
            "high": [10.0, 9.0],   # high < low on bar 1
            "low": [10.0, 10.0],
            "close": [10.0, 10.0],
            "volume": [1000.0, 1000.0],
        })
        report_bad = assess_data_quality(df_bad, symbol="TEST", date_int=20240101,
                                         expected_bars_per_day=2)
        assert not report_bad.is_usable, "high<low must be a hard violation"
        assert report_bad.flags.get("ohlc_consistency", 0.0) > 0.0

    def test_data_quality_limit_price_exemption(self):
        """P0 fix: limit_prices exempts limit-sealed bars from soft warning."""
        from mc_jepa.anomaly.data_quality import assess_data_quality

        n = 240
        limit_price = 11.0
        df_limit = pd.DataFrame({
            "open": [limit_price] * n,
            "high": [limit_price] * n,
            "low": [limit_price] * n,
            "close": [limit_price] * n,
            "volume": [50000.0] * n,
        })
        # Without exemption: soft warning present
        r1 = assess_data_quality(df_limit, symbol="T", date_int=20240101)
        # With exemption: soft warning gone
        r2 = assess_data_quality(df_limit, symbol="T", date_int=20240101,
                                 limit_prices=(9.0, limit_price))
        assert r2.flags.get("ohlc_all_equal_soft", 0.0) == 0.0, (
            "limit-price exemption should clear the soft warning"
        )
        assert r2.is_usable


# ============================================================
# Isolation test: verify existing MC-JEPA code is untouched
# ============================================================

class TestNoInterference:
    """Verify that importing anomaly modules does not affect MC-JEPA."""

    def test_import_anomaly_does_not_break_model_import(self):
        # Import anomaly first
        import mc_jepa.anomaly  # noqa: F401
        # Then verify model still imports fine
        from mc_jepa.models.qtsmfjepa.modeling_qtsmfjepa import QTSMFJepaModel  # noqa: F401
        from mc_jepa.models.qtsmfjepa.configuration_qtsmfjepa import QTSMFJepaConfig  # noqa: F401

    def test_model_config_unchanged(self):
        from mc_jepa.models.qtsmfjepa.configuration_qtsmfjepa import QTSMFJepaConfig
        config = QTSMFJepaConfig()
        # Verify no anomaly-related fields were added to the model config
        assert not hasattr(config, "anomaly_block_lens")
        assert not hasattr(config, "anomaly_export_per_sample")
        # Verify original fields are intact
        assert config.target_block_len == 30
        assert config.market_condition == "none"
        assert config.condition_predictor == "shared"

    def test_anomaly_package_is_separate(self):
        import mc_jepa.anomaly as anomaly_pkg
        import os
        pkg_path = os.path.dirname(anomaly_pkg.__file__)
        # Verify it's a new directory, not inside models/
        assert "anomaly" in pkg_path
        assert "models" not in pkg_path
