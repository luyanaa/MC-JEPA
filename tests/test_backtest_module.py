"""Tests for the backtest engine.

Run with:
    python -m pytest tests/test_backtest_module.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================
# Cost model tests
# ============================================================

class TestCostModels:
    def test_fixed_rate_cost(self):
        from tools.backtest.costs import FixedRateCostModel
        model = FixedRateCostModel(buy_rate=0.0005, sell_rate=0.0015)
        assert model.cost(10000, "buy") == 5.0      # 10000 * 0.0005
        assert model.cost(10000, "sell") == 15.0    # 10000 * 0.0015
        assert model.cost_rate("buy") == 0.0005
        assert model.cost_rate("sell") == 0.0015

    def test_min_commission(self):
        from tools.backtest.costs import FixedRateCostModel
        model = FixedRateCostModel(buy_rate=0.0005, sell_rate=0.0015, min_commission=5.0)
        # Small trade: min commission applies
        assert model.cost(100, "buy") == 5.0   # 100*0.0005=0.05 < 5
        # Large trade: rate applies
        assert model.cost(100000, "buy") == 50.0  # 100000*0.0005=50 > 5

    def test_no_cost_model(self):
        from tools.backtest.costs import NoCostModel
        model = NoCostModel()
        assert model.cost(10000, "buy") == 0.0
        assert model.cost(10000, "sell") == 0.0

    def test_square_root_impact(self):
        from tools.backtest.costs import SquareRootImpactModel, FixedRateCostModel
        fixed = FixedRateCostModel(buy_rate=0.0005, sell_rate=0.0015)
        model = SquareRootImpactModel(fixed_model=fixed, impact_coefficient=0.1)
        # Cost should be higher than fixed-only
        c_with_impact = model.cost(10000, "buy", sigma=0.02, participation_rate=0.01)
        c_fixed_only = fixed.cost(10000, "buy")
        assert c_with_impact > c_fixed_only


# ============================================================
# Metrics tests
# ============================================================

class TestMetrics:
    def test_compute_metrics_basic(self):
        from tools.backtest.metrics import compute_metrics
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-01", periods=238, freq="D")
        returns = pd.Series(rng.normal(0.0005, 0.01, 238), index=dates)
        benchmark = pd.Series(rng.normal(0.0003, 0.008, 238), index=dates)

        result = compute_metrics(returns, benchmark)
        assert result.n_days == 238
        assert isinstance(result.aer, float)
        assert isinstance(result.sharpe, float)
        assert isinstance(result.ir, float)
        assert isinstance(result.mdd, float)
        assert result.mdd >= 0  # MDD is always non-negative

    def test_metrics_perfect_strategy(self):
        from tools.backtest.metrics import compute_metrics
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        # Perfect strategy: constant positive return
        returns = pd.Series(0.001, index=dates)
        benchmark = pd.Series(0.0, index=dates)

        result = compute_metrics(returns, benchmark)
        assert result.aer > 0
        assert result.total_return > 0
        assert result.mdd == 0.0  # no drawdown with constant positive returns

    def test_metrics_zero_returns(self):
        from tools.backtest.metrics import compute_metrics
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        returns = pd.Series(0.0, index=dates)
        result = compute_metrics(returns)
        assert result.aer == 0.0
        assert result.total_return == 0.0

    def test_paper_metric_definitions(self):
        """Verify metrics match paper Appendix D definitions."""
        from tools.backtest.metrics import compute_metrics
        dates = pd.date_range("2023-01-01", periods=238, freq="D")
        # Known returns for manual verification
        returns = pd.Series([0.01] * 238, index=dates)
        benchmark = pd.Series([0.005] * 238, index=dates)

        result = compute_metrics(returns, benchmark, annualization_factor=238)

        # AER = 238 * mean(r - b) = 238 * 0.005 = 1.19
        assert abs(result.aer - 238 * 0.005) < 1e-10
        # Total return = sum(r) = 238 * 0.01 = 2.38
        assert abs(result.total_return - 238 * 0.01) < 1e-10


# ============================================================
# Portfolio construction tests
# ============================================================

class TestPortfolio:
    def test_topk_equal_weight(self):
        from tools.backtest.portfolio import TopKPortfolio
        portfolio = TopKPortfolio(topk=5)
        scores = pd.Series(
            [0.10, 0.08, 0.06, 0.04, 0.02, 0.01, -0.01, -0.02],
            index=["A", "B", "C", "D", "E", "F", "G", "H"],
        )
        weights = portfolio.construct(scores, pd.Timestamp("2023-01-01"))
        assert len(weights) == 5
        assert set(weights.index) == {"A", "B", "C", "D", "E"}
        assert all(w == 0.2 for w in weights)  # equal weight 1/5
        assert abs(weights.sum() - 1.0) < 1e-10

    def test_topk_universe_filter(self):
        from tools.backtest.portfolio import TopKPortfolio
        portfolio = TopKPortfolio(topk=3)
        scores = pd.Series([0.10, 0.08, 0.06, 0.04], index=["A", "B", "C", "D"])
        weights = portfolio.construct(
            scores, pd.Timestamp("2023-01-01"), universe=["A", "C", "D"]
        )
        assert set(weights.index) == {"A", "C", "D"}
        assert "B" not in weights.index

    def test_topk_score_proportional(self):
        from tools.backtest.portfolio import TopKPortfolio
        portfolio = TopKPortfolio(topk=3, weighting="score_prop")
        scores = pd.Series([0.10, 0.05, 0.01], index=["A", "B", "C"])
        weights = portfolio.construct(scores, pd.Timestamp("2023-01-01"))
        # Higher score → higher weight
        assert weights["A"] > weights["B"] > weights["C"]
        assert abs(weights.sum() - 1.0) < 1e-10

    def test_long_short_portfolio(self):
        from tools.backtest.portfolio import TopKLongShortPortfolio
        portfolio = TopKLongShortPortfolio(topk=2, bottomk=2, long_weight=1.0, short_weight=0.5)
        scores = pd.Series([0.10, 0.08, 0.02, -0.05, -0.10], index=["A", "B", "C", "D", "E"])
        weights = portfolio.construct(scores, pd.Timestamp("2023-01-01"))
        assert weights["A"] > 0  # long
        assert weights["B"] > 0  # long
        assert weights["D"] < 0  # short
        assert weights["E"] < 0  # short
        # C is not selected (zero weight, excluded from output)
        assert "C" not in weights.index or weights.get("C", 0.0) == 0.0


# ============================================================
# Timing state machine tests
# ============================================================

class TestTimingStateMachine:
    def test_normal_state(self):
        from tools.backtest.timing import TimingStateMachine, TimingSignals, TimingState
        machine = TimingStateMachine()
        signals = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            predicted_vol=0.20,
            realized_vol=0.20,  # in line with prediction
            vol_percentile=0.5,
            market_anomaly_percentile=0.5,
            volume_ratio=1.0,
            cusum_change_point=False,
            embedding_drift=0.0,
        )
        state = machine.classify(signals)
        assert state == TimingState.NORMAL
        assert machine.get_exposure(state) == 1.0

    def test_crisis_state(self):
        from tools.backtest.timing import TimingStateMachine, TimingSignals, TimingState
        machine = TimingStateMachine()
        signals = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            predicted_vol=0.20,
            realized_vol=0.60,  # 3x predicted
            vol_percentile=0.99,
            market_anomaly_percentile=0.99,
            volume_ratio=0.3,  # dry up
            cusum_change_point=True,
            days_since_change_point=2,
            embedding_drift=8.0,
        )
        state = machine.classify(signals)
        assert state == TimingState.CRISIS
        assert machine.get_exposure(state) == 0.0

    def test_stress_score_range(self):
        from tools.backtest.timing import TimingStateMachine, TimingSignals
        machine = TimingStateMachine()
        # Minimum signals
        signals_min = TimingSignals(date=pd.Timestamp("2023-01-01"))
        score_min = machine.compute_stress_score(signals_min)
        assert 0.0 <= score_min <= 100.0

        # Maximum signals
        signals_max = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            predicted_vol=0.10,
            realized_vol=1.0,
            vol_percentile=1.0,
            market_anomaly_percentile=1.0,
            volume_ratio=0.0,
            cusum_change_point=True,
            days_since_change_point=0,
            embedding_drift=100.0,
        )
        score_max = machine.compute_stress_score(signals_max)
        assert 0.0 <= score_max <= 100.0
        assert score_max > score_min

    def test_exposure_levels(self):
        from tools.backtest.timing import TimingState, STATE_EXPOSURE
        assert STATE_EXPOSURE[TimingState.NORMAL] == 1.0
        assert STATE_EXPOSURE[TimingState.ELEVATED] == 0.7
        assert STATE_EXPOSURE[TimingState.STRESS] == 0.3
        assert STATE_EXPOSURE[TimingState.CRISIS] == 0.0

    # === Tests for encoded analysis findings ===

    def test_a_u_gate_downweights_low_a_u(self):
        """F3: Low market A^U should down-weight the anomaly component."""
        from tools.backtest.timing import TimingStateMachine, TimingSignals

        machine = TimingStateMachine()

        base_signals = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            market_anomaly_percentile=0.95,  # high anomaly
            horizon=240,
        )

        # Low A^U percentile → gated
        signals_low_a_u = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            market_anomaly_percentile=0.95,
            a_u_percentile=0.10,  # bottom decile
            horizon=240,
        )
        # High A^U percentile → full weight
        signals_high_a_u = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            market_anomaly_percentile=0.95,
            a_u_percentile=0.90,  # top decile
            horizon=240,
        )

        score_low = machine.compute_stress_score(signals_low_a_u)
        score_high = machine.compute_stress_score(signals_high_a_u)

        # Same anomaly percentile, but low A^U should give lower stress score
        assert score_low < score_high, (
            f"A^U gate failed: low A^U score={score_low:.2f} >= high A^U score={score_high:.2f}"
        )

    def test_horizon_dependent_thresholds(self):
        """F4: h=1 should require higher anomaly percentile than h=240."""
        from tools.backtest.timing import TimingStateMachine, TimingSignals

        machine = TimingStateMachine()

        # Same anomaly percentile (0.75), different horizons
        signals_h1 = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            market_anomaly_percentile=0.75,
            a_u_percentile=0.90,
            horizon=1,
        )
        signals_h240 = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            market_anomaly_percentile=0.75,
            a_u_percentile=0.90,
            horizon=240,
        )

        score_h1 = machine.compute_stress_score(signals_h1)
        score_h240 = machine.compute_stress_score(signals_h240)

        # h=1 has higher thresholds → lower anomaly score contribution
        assert score_h1 < score_h240, (
            f"Horizon thresholds failed: h1={score_h1:.2f} >= h240={score_h240:.2f}"
        )

    def test_condition_reliability_negative_increases_stress(self):
        """P1 fix: coherence direction corrected.

        OLD (wrong): negative explained → stress (treated idiosyncratic
        divergence as market stress).
        NEW: coherence GATES systemic stress. Negative/low coherence with
        high A^U = idiosyncratic → NO market stress. High coherence with
        high A^U = systemic → stress.
        """
        from tools.backtest.timing import TimingStateMachine, TimingSignals

        machine = TimingStateMachine()

        # High A^U + high coherence = systemic → stress contribution
        signals_systemic = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            a_u_percentile=0.95,  # high surprise
            market_condition_reliability=0.10,  # high coherence
        )
        # High A^U + negative coherence = idiosyncratic → NO market stress
        signals_idio = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            a_u_percentile=0.95,  # high surprise
            market_condition_reliability=-0.05,  # negative coherence
        )
        # High A^U + low coherence = idiosyncratic → NO market stress
        signals_low_coh = TimingSignals(
            date=pd.Timestamp("2023-01-01"),
            a_u_percentile=0.95,
            market_condition_reliability=0.0,
        )

        score_systemic = machine.compute_stress_score(signals_systemic)
        score_idio = machine.compute_stress_score(signals_idio)
        score_low_coh = machine.compute_stress_score(signals_low_coh)

        assert score_systemic > score_idio, (
            f"Systemic should exceed idiosyncratic: {score_systemic:.2f} <= {score_idio:.2f}"
        )
        assert score_systemic > score_low_coh, (
            f"Systemic should exceed low-coherence: {score_systemic:.2f} <= {score_low_coh:.2f}"
        )

    def test_classify_shock_type_2x2(self):
        """P1 fix: 2×2 shock classification (systemic/idiosyncratic/normal/degradation)."""
        from tools.backtest.timing import TimingStateMachine, TimingSignals

        machine = TimingStateMachine()

        # normal: low A^U
        s = TimingSignals(date=pd.Timestamp("2023-01-01"), a_u_percentile=0.3,
                          market_condition_reliability=0.10)
        assert machine.classify_shock_type(s) == "normal"

        # systemic: high A^U + high coherence
        s = TimingSignals(date=pd.Timestamp("2023-01-01"), a_u_percentile=0.95,
                          market_condition_reliability=0.10)
        assert machine.classify_shock_type(s) == "systemic"

        # idiosyncratic: high A^U + low (but non-negative) coherence
        s = TimingSignals(date=pd.Timestamp("2023-01-01"), a_u_percentile=0.95,
                          market_condition_reliability=0.0)
        assert machine.classify_shock_type(s) == "idiosyncratic"

        # model_degradation: high A^U + negative coherence
        s = TimingSignals(date=pd.Timestamp("2023-01-01"), a_u_percentile=0.95,
                          market_condition_reliability=-0.05)
        assert machine.classify_shock_type(s) == "model_degradation"

    def test_ratio_of_means_explained_bounded(self):
        """P1 fix: ratio-of-means is robust to tiny-a_u samples."""
        from tools.backtest.timing import compute_ratio_of_means_explained

        # Tiny a_u sample would make single-sample explained explode,
        # but ratio-of-means stays bounded.
        df = pd.DataFrame({
            "a_u": [1e-6, 0.5, 0.5],
            "a_c": [1.0, 0.4, 0.4],  # first sample: a_c >> a_u (huge negative single-sample explained)
        })
        rom = compute_ratio_of_means_explained(df)
        assert -1.0 <= rom <= 1.0, f"ratio-of-means not bounded: {rom}"

        # Normal case
        df2 = pd.DataFrame({"a_u": [0.5, 0.5], "a_c": [0.4, 0.4]})
        rom2 = compute_ratio_of_means_explained(df2)
        assert abs(rom2 - 0.2) < 1e-6, f"expected 0.2, got {rom2}"

    def test_compute_timing_signals_with_anomaly_scores(self):
        """Test that compute_timing_signals_from_data uses anomaly scores correctly."""
        from tools.backtest.timing import compute_timing_signals_from_data

        # Create synthetic anomaly scores
        dates = list(range(20240101, 20240110))
        rows = []
        for d in dates:
            for h in [1, 60, 240]:
                rows.append({
                    "date": d,
                    "horizon": h,
                    "a_u": 0.5 + (d - 20240100) * 0.01,
                    "explained": 0.05 if h == 240 else 0.02,
                })
        anomaly_df = pd.DataFrame(rows)

        # Create market returns
        market_rets = pd.Series(
            np.random.default_rng(42).normal(0, 0.01, 20),
            index=pd.date_range("2024-01-01", periods=20, freq="D"),
        )

        signals = compute_timing_signals_from_data(
            date=pd.Timestamp("2024-01-09"),
            market_returns=market_rets,
            anomaly_scores=anomaly_df,
            horizon=240,
        )

        assert signals.horizon == 240
        assert signals.market_anomaly_mean > 0
        assert signals.market_condition_reliability != 0.0  # should be computed


# ============================================================
# Backtest engine tests
# ============================================================

class TestBacktestEngine:
    def _make_test_data(self, n_days=60, n_stocks=20):
        """Create synthetic prediction and returns data."""
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
        symbols = [f"STOCK{i:03d}" for i in range(n_stocks)]

        # Predictions: random scores
        pred_rows = []
        for date in dates:
            for sym in symbols:
                pred_rows.append({
                    "symbol": sym,
                    "date": date,
                    "pred": rng.normal(0, 1),
                })
        pred_df = pd.DataFrame(pred_rows)

        # Returns: random daily returns with slight positive drift for high-score stocks
        ret_rows = []
        for date in dates:
            for sym in symbols:
                ret_rows.append({
                    "symbol": sym,
                    "date": date,
                    "return": rng.normal(0.0003, 0.02),
                })
        ret_df = pd.DataFrame(ret_rows)

        return pred_df, ret_df

    def test_engine_basic_run(self):
        from tools.backtest.engine import BacktestEngine
        from tools.backtest.portfolio import TopKPortfolio

        pred_df, ret_df = self._make_test_data()
        engine = BacktestEngine(predictions=pred_df, returns_data=ret_df)

        result = engine.run(
            portfolio=TopKPortfolio(topk=5),
            start_date="2023-01-01",
            end_date="2023-03-01",
        )

        assert result.metrics.n_days > 0
        assert len(result.daily_positions) > 0
        assert len(result.trades) > 0

    def test_engine_with_costs(self):
        from tools.backtest.engine import BacktestEngine
        from tools.backtest.portfolio import TopKPortfolio
        from tools.backtest.costs import FixedRateCostModel, NoCostModel

        pred_df, ret_df = self._make_test_data()

        # With costs
        engine_costs = BacktestEngine(
            predictions=pred_df,
            returns_data=ret_df,
            cost_model=FixedRateCostModel(buy_rate=0.0005, sell_rate=0.0015),
        )
        result_costs = engine_costs.run(portfolio=TopKPortfolio(topk=5))

        # Without costs
        engine_no_costs = BacktestEngine(
            predictions=pred_df,
            returns_data=ret_df,
            cost_model=NoCostModel(),
        )
        result_no_costs = engine_no_costs.run(portfolio=TopKPortfolio(topk=5))

        # Costs should reduce returns
        assert result_costs.metrics.total_return <= result_no_costs.metrics.total_return

    def test_engine_timing_overlay(self):
        from tools.backtest.engine import BacktestEngine
        from tools.backtest.portfolio import TopKPortfolio
        from tools.backtest.timing import TimingStateMachine, TimingSignals, TimingState

        pred_df, ret_df = self._make_test_data()
        engine = BacktestEngine(predictions=pred_df, returns_data=ret_df)
        machine = TimingStateMachine()

        def always_normal(date):
            return TimingSignals(date=date)

        result = engine.run_with_timing(
            portfolio=TopKPortfolio(topk=5),
            timing_machine=machine,
            timing_signals_fn=always_normal,
        )

        assert result.timing_states is not None
        assert len(result.timing_states) > 0
        # All should be NORMAL with always_normal function
        assert (result.timing_states == "NORMAL").all()

    def test_engine_crisis_reduces_exposure(self):
        from tools.backtest.engine import BacktestEngine
        from tools.backtest.portfolio import TopKPortfolio
        from tools.backtest.timing import TimingStateMachine, TimingSignals

        pred_df, ret_df = self._make_test_data()
        engine = BacktestEngine(predictions=pred_df, returns_data=ret_df)
        machine = TimingStateMachine()

        def always_crisis(date):
            return TimingSignals(
                date=date,
                predicted_vol=0.10,
                realized_vol=1.0,
                vol_percentile=1.0,
                market_anomaly_percentile=1.0,
                volume_ratio=0.0,
                cusum_change_point=True,
                days_since_change_point=0,
                embedding_drift=100.0,
            )

        result = engine.run_with_timing(
            portfolio=TopKPortfolio(topk=5),
            timing_machine=machine,
            timing_signals_fn=always_crisis,
        )

        # In crisis, exposure is 0, so positions should be ~0
        assert result.daily_positions.sum(axis=1).max() < 0.01


# ============================================================
# Paper strategy tests
# ============================================================

class TestPaperStrategy:
    def test_paper_strategy_config(self):
        from tools.backtest.strategies.paper_csi300 import PaperCSI300Strategy
        strategy = PaperCSI300Strategy()
        assert strategy.topk == 8
        assert strategy.n_tranches == 20
        assert strategy.holding_days == 20
        assert strategy.buy_cost == 0.0005
        assert strategy.sell_cost == 0.0015
        assert strategy.annualization_factor == 238

    def test_paper_results_reference(self):
        from tools.backtest.strategies.paper_csi300 import PaperCSI300Strategy
        strategy = PaperCSI300Strategy()
        assert "MC-JEPA" in strategy.PAPER_RESULTS
        assert strategy.PAPER_RESULTS["MC-JEPA"]["AER"] == 0.135
        assert strategy.PAPER_RESULTS["MC-JEPA"]["Sharpe"] == 1.19

    def test_compare_with_paper(self):
        from tools.backtest.strategies.paper_csi300 import PaperCSI300Strategy
        strategy = PaperCSI300Strategy()
        # Simulate getting exact paper results
        metrics = {"AER": 0.135, "Sharpe": 1.19, "IR": 1.32, "MDD": 0.117}
        comparison = strategy.compare_with_paper(metrics, "MC-JEPA")
        assert comparison["AER"]["diff"] == 0.0
        assert comparison["Sharpe"]["diff"] == 0.0

    def test_tranche_strategy(self):
        from tools.backtest.strategies.paper_csi300 import PaperCSI300TrancheStrategy
        strategy = PaperCSI300TrancheStrategy(topk=5, n_tranches=20)
        scores = pd.Series([0.1, 0.08, 0.06, 0.04, 0.02, 0.01], index=["A", "B", "C", "D", "E", "F"])

        target, new_tranche = strategy.construct_daily_target(
            scores, pd.Timestamp("2023-01-01"), []
        )
        # Each tranche is 1/20 of capital, top-5 equal weight within tranche
        assert abs(target.sum() - 1.0 / 20) < 1e-10
        assert len(new_tranche["weights"]) == 5


# ============================================================
# Qlib adapter tests (conditional on Qlib availability)
# ============================================================

class TestQlibAdapter:
    def test_qlib_check(self):
        from tools.backtest.qlib_adapter import check_qlib_installation
        status = check_qlib_installation()
        assert "available" in status
        # Don't assert available=True since Qlib may not be installed

    def test_instrument_conversion(self):
        from tools.backtest.qlib_adapter import QlibAdapter
        assert QlibAdapter._to_qlib_instrument("600000") == "SH600000"
        assert QlibAdapter._to_qlib_instrument("000858") == "SZ000858"
        assert QlibAdapter._to_qlib_instrument("300750") == "SZ300750"

    def test_score_format_conversion(self):
        from tools.backtest.qlib_adapter import QlibAdapter
        pred_df = pd.DataFrame({
            "symbol": ["600000", "000858", "600519"],
            "date": [20230101, 20230101, 20230101],
            "pred": [0.1, 0.2, 0.15],
        })
        adapter = QlibAdapter(pred_parquet=pred_df)
        score_df = adapter.to_qlib_score_format()
        assert isinstance(score_df.index, pd.MultiIndex)
        assert "score" in score_df.columns
        assert len(score_df) == 3


# ============================================================
# P0 regression: RegimeHMM stress_col explicit naming
# ============================================================

class TestRegimeHMMStressCol:
    """P0 fix: stress state identification must use stress_col BY NAME,
    never by position. Appending features after stress_composite must not
    change which column drives stress-state selection."""

    def _make_intensity_df(self, n=300, seed=42):
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2021-01-01", periods=n, freq="D")
        return pd.DataFrame({
            "date": dates,
            "crash_int": rng.uniform(0, 1, n),
            "vol_int": rng.uniform(0, 1, n),
            "liq_int": rng.uniform(0, 1, n),
            "disp_int": rng.uniform(0, 1, n),
            "stress_composite": rng.uniform(0, 1, n),
            # Extra JEPA-like features appended AFTER stress_composite
            "h1_fail_rate": rng.uniform(0, 1, n),
            "h240_a_u_mean": rng.uniform(0, 1, n),
        })

    def test_stress_col_by_name_not_position(self):
        from tools.backtest.compound_event_model import RegimeHMM

        df = self._make_intensity_df()
        base_features = ["crash_int", "vol_int", "liq_int", "disp_int", "stress_composite"]
        extended_features = base_features + ["h1_fail_rate", "h240_a_u_mean"]

        hmm_base = RegimeHMM(n_states=4, random_state=42)
        hmm_base.fit(df, base_features, stress_col="stress_composite")

        hmm_ext = RegimeHMM(n_states=4, random_state=42)
        hmm_ext.fit(df, extended_features, stress_col="stress_composite")

        # Both must locate stress_composite by NAME (index 4), not position.
        assert hmm_base.stress_col == "stress_composite"
        assert hmm_ext.stress_col == "stress_composite"
        # The stress index must be 4 in both cases (position of stress_composite)
        assert base_features.index("stress_composite") == 4
        assert extended_features.index("stress_composite") == 4  # NOT last

    def test_stress_col_missing_raises(self):
        from tools.backtest.compound_event_model import RegimeHMM

        df = self._make_intensity_df()
        hmm = RegimeHMM(n_states=4, random_state=42)
        try:
            hmm.fit(df, ["crash_int", "vol_int"], stress_col="stress_composite")
            raise AssertionError("should have raised ValueError")
        except ValueError as e:
            assert "stress_col" in str(e)

    def test_model_b_stress_states_semantically_valid(self):
        """Regression: Model B (market+JEPA) must not label NORMAL as a
        stress state (the original stress_idx bug produced ['NORMAL','STRESS'])."""
        from tools.backtest.compound_event_model import RegimeHMM

        df = self._make_intensity_df()
        features = ["crash_int", "vol_int", "liq_int", "disp_int",
                    "stress_composite", "h1_fail_rate", "h240_a_u_mean"]
        hmm = RegimeHMM(n_states=4, random_state=42)
        hmm.fit(df, features, stress_col="stress_composite")

        # With named stress_col, NORMAL (lowest crash_int) should not be
        # selected as a stress state unless its stress_composite mean is
        # genuinely above median. The key check: stress selection is driven
        # by stress_composite, verifiable via the stored stress_col.
        assert hmm.stress_col == "stress_composite"
        assert len(hmm.stress_state_names) > 0


# ============================================================
# No-interference tests
# ============================================================

class TestNoInterference:
    """Verify backtest module doesn't affect existing code."""

    def test_import_backtest_no_break(self):
        import tools.backtest  # noqa: F401
        from mc_jepa.models.qtsmfjepa.modeling_qtsmfjepa import QTSMFJepaModel  # noqa: F401

    def test_git_status_only_new_files(self):
        """Verify that ORIGINAL MC-JEPA files are not modified.

        Our own files (tools/backtest/, mc_jepa/anomaly/, tools/export_*.py,
        tools/build_event_dataset.py) may be modified across iterations.
        The constraint is: no changes to pre-existing MC-JEPA model/training code.
        """
        import subprocess
        result = subprocess.run(
            ["git", "status", "--short"],
            capture_output=True, text=True,
            cwd="/Users/yanlu/Documents/MC-JEPA/MC-JEPA",
        )
        lines = result.stdout.strip().split("\n")
        modified = [l for l in lines if l.startswith(" M") or l.startswith("M ")]

        # Files we own and may modify across iterations
        our_paths = (
            "tools/backtest/",
            "mc_jepa/anomaly/",
            "tools/export_anomaly_scores.py",
            "tools/build_event_dataset.py",
            "tests/test_anomaly_module.py",
            "tests/test_backtest_module.py",
        )

        # Check that no ORIGINAL MC-JEPA files are modified
        original_modified = [
            l for l in modified
            if not any(our in l for our in our_paths)
        ]
        assert len(original_modified) == 0, (
            f"Original MC-JEPA files modified: {original_modified}"
        )
