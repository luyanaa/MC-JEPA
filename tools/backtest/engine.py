"""Backtest engine — ties together predictions, portfolio construction,
transaction costs, and performance metrics.

The engine operates in two modes:
  1. Daily rebalance: construct target weights daily, trade next day open
  2. Tranche-based: overlapping holding periods (paper Table 2 style)

Usage:
    engine = BacktestEngine(
        predictions="pred-return_20d-online-test.parquet",
        returns_data="daily_returns.parquet",  # symbol, date, return
    )
    result = engine.run(
        portfolio=TopKPortfolio(topk=8),
        cost_model=FixedRateCostModel(buy_rate=0.0005, sell_rate=0.0015),
        start_date="2023-01-01",
        end_date="2026-01-01",
    )
    print(result.metrics.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from tools.backtest.costs import TransactionCostModel, FixedRateCostModel
from tools.backtest.metrics import MetricResult, compute_metrics
from tools.backtest.portfolio import PortfolioConstructor, TopKPortfolio


@dataclass
class BacktestResult:
    """Container for backtest results."""

    metrics: MetricResult
    daily_returns: pd.Series           # portfolio daily returns
    daily_positions: pd.DataFrame      # date × symbol position weights
    trades: pd.DataFrame               # individual trades
    benchmark_returns: pd.Series | None = None
    timing_states: pd.Series | None = None  # date → TimingState

    def summary(self) -> str:
        lines = ["=== Backtest Result ===", self.metrics.summary()]
        if self.timing_states is not None:
            state_counts = self.timing_states.value_counts()
            lines.append("\nTiming State Distribution:")
            for state, count in state_counts.items():
                lines.append(f"  {state}: {count} days ({count/len(self.timing_states)*100:.1f}%)")
        lines.append(f"\nTotal Trades: {len(self.trades)}")
        if len(self.trades) > 0:
            lines.append(f"Avg Daily Turnover: {self._avg_turnover():.4f}")
        return "\n".join(lines)

    def _avg_turnover(self) -> float:
        if len(self.daily_positions) < 2:
            return 0.0
        changes = self.daily_positions.diff().abs().sum(axis=1) / 2
        return float(changes.mean())


@dataclass
class BacktestEngine:
    """Vectorized daily-frequency backtest engine.

    Reads prediction scores and stock returns, simulates daily rebalancing
    with transaction costs, and computes performance metrics.
    """

    predictions: pd.DataFrame | str | Path  # pred parquet or DataFrame
    returns_data: pd.DataFrame | str | Path   # daily returns or path
    benchmark_data: pd.DataFrame | str | Path | None = None

    # Cost model
    cost_model: TransactionCostModel = field(default_factory=FixedRateCostModel)

    # Execution assumptions
    execution_timing: str = "next_open"  # "next_open" | "same_close"
    min_trade_value: float = 0.0          # minimum trade size (CNY)

    def __post_init__(self):
        # Load predictions
        if isinstance(self.predictions, (str, Path)):
            self.predictions = pd.read_parquet(self.predictions)
        # Load returns
        if isinstance(self.returns_data, (str, Path)):
            self.returns_data = pd.read_parquet(self.returns_data)
        # Load benchmark
        if isinstance(self.benchmark_data, (str, Path)):
            self.benchmark_data = pd.read_parquet(self.benchmark_data)

        # Standardize prediction columns
        self._standardize_predictions()
        self._standardize_returns()

    def _standardize_predictions(self) -> None:
        """Ensure predictions have [symbol, date, pred] columns."""
        df = self.predictions
        # Handle different column naming conventions
        rename_map = {}
        if "stock_symbol" in df.columns and "symbol" not in df.columns:
            rename_map["stock_symbol"] = "symbol"
        if "date_int" in df.columns and "date" not in df.columns:
            rename_map["date_int"] = "date"
        if "score" in df.columns and "pred" not in df.columns:
            rename_map["score"] = "pred"
        if rename_map:
            df = df.rename(columns=rename_map)

        # Convert date to datetime if integer
        if df["date"].dtype in (np.int32, np.int64):
            df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")

        self.predictions = df[["symbol", "date", "pred"]].copy()

    def _standardize_returns(self) -> None:
        """Ensure returns have [symbol, date, return] columns."""
        df = self.returns_data
        rename_map = {}
        if "stock_symbol" in df.columns and "symbol" not in df.columns:
            rename_map["stock_symbol"] = "symbol"
        if "date_int" in df.columns and "date" not in df.columns:
            rename_map["date_int"] = "date"
        if "close" in df.columns and "return" not in df.columns:
            # Compute returns from close prices
            df = df.sort_values(["symbol", "date"])
            df["return"] = df.groupby("symbol")["close"].pct_change()
        if rename_map:
            df = df.rename(columns=rename_map)

        if df["date"].dtype in (np.int32, np.int64):
            df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")

        self.returns_data = df[["symbol", "date", "return"]].copy()

    def run(
        self,
        portfolio: PortfolioConstructor,
        start_date: str | None = None,
        end_date: str | None = None,
        universe: list[str] | None = None,
        initial_capital: float = 1e8,
    ) -> BacktestResult:
        """Run the backtest.

        Args:
            portfolio: portfolio constructor (e.g., TopKPortfolio).
            start_date: start date (YYYY-MM-DD).
            end_date: end date (YYYY-MM-DD).
            universe: allowed symbols (None = all).
            initial_capital: starting capital.

        Returns:
            BacktestResult with metrics, positions, trades.
        """
        pred_df = self.predictions
        ret_df = self.returns_data

        # Filter date range
        if start_date:
            pred_df = pred_df[pred_df["date"] >= start_date]
            ret_df = ret_df[ret_df["date"] >= start_date]
        if end_date:
            pred_df = pred_df[pred_df["date"] < end_date]
            ret_df = ret_df[ret_df["date"] < end_date]

        # Get sorted unique dates
        dates = sorted(pred_df["date"].unique())
        if len(dates) == 0:
            raise ValueError("No prediction data in date range")

        # Build returns pivot: date × symbol
        returns_pivot = ret_df.pivot_table(
            index="date", columns="symbol", values="return", aggfunc="first"
        )

        # Storage
        all_positions: list[pd.Series] = []
        all_trades: list[dict] = []
        daily_portfolio_returns: list[float] = []
        position_dates: list[pd.Timestamp] = []

        current_positions = pd.Series(dtype=float)
        cash = initial_capital
        portfolio_value = initial_capital

        for i, date in enumerate(dates):
            # Get today's scores
            today_pred = pred_df[pred_df["date"] == date]
            scores = today_pred.set_index("symbol")["pred"]

            # Construct target weights
            target_weights = portfolio.construct(
                scores, pd.Timestamp(date), current_positions, universe
            )

            # Get next period returns (for execution_timing = "next_open",
            # we use the return from date to next date)
            if i + 1 < len(dates):
                next_date = dates[i + 1]
                period_returns = returns_pivot.loc[next_date] if next_date in returns_pivot.index else pd.Series(dtype=float)
            else:
                period_returns = pd.Series(dtype=float)

            # Compute trades (differences from current positions)
            all_symbols = set(current_positions.index) | set(target_weights.index)
            trades_today = []
            for sym in all_symbols:
                current_w = current_positions.get(sym, 0.0)
                target_w = target_weights.get(sym, 0.0)
                delta_w = target_w - current_w

                if abs(delta_w) > 1e-6:
                    trade_value = delta_w * portfolio_value
                    side = "buy" if delta_w > 0 else "sell"
                    cost = self.cost_model.cost(abs(trade_value), side)

                    trades_today.append({
                        "date": date,
                        "symbol": sym,
                        "side": side,
                        "weight_change": delta_w,
                        "trade_value": trade_value,
                        "cost": cost,
                    })
                    cash -= cost  # costs reduce cash

            all_trades.extend(trades_today)

            # Update positions
            current_positions = target_weights

            # Compute portfolio return for the period
            if len(period_returns) > 0:
                # Weight returns by position weights
                common_symbols = current_positions.index.intersection(period_returns.index)
                if len(common_symbols) > 0:
                    weights = current_positions[common_symbols]
                    rets = period_returns[common_symbols].fillna(0.0)
                    period_ret = float((weights * rets).sum())
                else:
                    period_ret = 0.0

                # Subtract transaction costs as return drag
                total_cost = sum(t["cost"] for t in trades_today)
                cost_drag = total_cost / portfolio_value if portfolio_value > 0 else 0.0
                period_ret -= cost_drag

                daily_portfolio_returns.append(period_ret)
                portfolio_value *= (1 + period_ret)
            else:
                daily_portfolio_returns.append(0.0)

            all_positions.append(current_positions.copy())
            position_dates.append(pd.Timestamp(date))

        # Build result DataFrames
        positions_df = pd.DataFrame(all_positions, index=position_dates).fillna(0.0)
        returns_series = pd.Series(daily_portfolio_returns, index=position_dates)
        trades_df = pd.DataFrame(all_trades)

        # Benchmark returns
        benchmark_returns = None
        if self.benchmark_data is not None:
            bench_df = self.benchmark_data
            if "date" in bench_df.columns and "return" in bench_df.columns:
                bench_df["date"] = pd.to_datetime(bench_df["date"])
                benchmark_returns = bench_df.set_index("date")["return"]
                benchmark_returns = benchmark_returns.reindex(returns_series.index).fillna(0.0)

        # Compute metrics
        metrics = compute_metrics(returns_series, benchmark_returns)

        return BacktestResult(
            metrics=metrics,
            daily_returns=returns_series,
            daily_positions=positions_df,
            trades=trades_df,
            benchmark_returns=benchmark_returns,
        )

    def run_with_timing(
        self,
        portfolio: PortfolioConstructor,
        timing_machine,
        timing_signals_fn,
        start_date: str | None = None,
        end_date: str | None = None,
        universe: list[str] | None = None,
        initial_capital: float = 1e8,
    ) -> BacktestResult:
        """Run backtest with timing overlay.

        Args:
            portfolio: base portfolio constructor.
            timing_machine: TimingStateMachine instance.
            timing_signals_fn: function(date) → TimingSignals.
            Other args same as run().

        Returns:
            BacktestResult with timing_states recorded.
        """
        pred_df = self.predictions
        ret_df = self.returns_data

        if start_date:
            pred_df = pred_df[pred_df["date"] >= start_date]
            ret_df = ret_df[ret_df["date"] >= start_date]
        if end_date:
            pred_df = pred_df[pred_df["date"] < end_date]
            ret_df = ret_df[ret_df["date"] < end_date]

        dates = sorted(pred_df["date"].unique())
        returns_pivot = ret_df.pivot_table(
            index="date", columns="symbol", values="return", aggfunc="first"
        )

        all_positions = []
        all_trades = []
        daily_portfolio_returns = []
        position_dates = []
        timing_state_list = []

        current_positions = pd.Series(dtype=float)
        portfolio_value = initial_capital

        for i, date in enumerate(dates):
            date_ts = pd.Timestamp(date)

            # Classify timing state
            signals = timing_signals_fn(date_ts)
            state, exposure, stress_score = timing_machine.classify_with_exposure(signals)
            timing_state_list.append({
                "date": date_ts,
                "state": state.value,
                "exposure": exposure,
                "stress_score": stress_score,
            })

            # Get scores and construct base weights
            today_pred = pred_df[pred_df["date"] == date]
            scores = today_pred.set_index("symbol")["pred"]
            base_weights = portfolio.construct(
                scores, date_ts, current_positions, universe
            )

            # Apply timing overlay
            target_weights = base_weights * exposure

            # Compute period returns
            if i + 1 < len(dates):
                next_date = dates[i + 1]
                period_returns = returns_pivot.loc[next_date] if next_date in returns_pivot.index else pd.Series(dtype=float)
            else:
                period_returns = pd.Series(dtype=float)

            # Trades
            all_symbols = set(current_positions.index) | set(target_weights.index)
            trades_today = []
            for sym in all_symbols:
                current_w = current_positions.get(sym, 0.0)
                target_w = target_weights.get(sym, 0.0)
                delta_w = target_w - current_w
                if abs(delta_w) > 1e-6:
                    trade_value = delta_w * portfolio_value
                    side = "buy" if delta_w > 0 else "sell"
                    cost = self.cost_model.cost(abs(trade_value), side)
                    trades_today.append({
                        "date": date, "symbol": sym, "side": side,
                        "weight_change": delta_w, "trade_value": trade_value,
                        "cost": cost,
                    })
            all_trades.extend(trades_today)
            current_positions = target_weights

            # Portfolio return
            if len(period_returns) > 0:
                common = current_positions.index.intersection(period_returns.index)
                if len(common) > 0:
                    w = current_positions[common]
                    r = period_returns[common].fillna(0.0)
                    period_ret = float((w * r).sum())
                else:
                    period_ret = 0.0
                total_cost = sum(t["cost"] for t in trades_today)
                period_ret -= total_cost / portfolio_value if portfolio_value > 0 else 0.0
                daily_portfolio_returns.append(period_ret)
                portfolio_value *= (1 + period_ret)
            else:
                daily_portfolio_returns.append(0.0)

            all_positions.append(current_positions.copy())
            position_dates.append(date_ts)

        positions_df = pd.DataFrame(all_positions, index=position_dates).fillna(0.0)
        returns_series = pd.Series(daily_portfolio_returns, index=position_dates)
        trades_df = pd.DataFrame(all_trades)
        timing_df = pd.DataFrame(timing_state_list)
        timing_states = timing_df.set_index("date")["state"] if len(timing_df) > 0 else None

        benchmark_returns = None
        if self.benchmark_data is not None:
            bench_df = self.benchmark_data
            if "date" in bench_df.columns and "return" in bench_df.columns:
                bench_df["date"] = pd.to_datetime(bench_df["date"])
                benchmark_returns = bench_df.set_index("date")["return"]
                benchmark_returns = benchmark_returns.reindex(returns_series.index).fillna(0.0)

        metrics = compute_metrics(returns_series, benchmark_returns)

        return BacktestResult(
            metrics=metrics,
            daily_returns=returns_series,
            daily_positions=positions_df,
            trades=trades_df,
            benchmark_returns=benchmark_returns,
            timing_states=timing_states,
        )
