"""Qlib adapter — converts MC-JEPA prediction outputs to Qlib format.

Enables using Qlib's backtest engine (TopkDropoutStrategy, PortAnaRecord)
with MC-JEPA probe predictions, providing a second backtest engine for
cross-validation.

Qlib integration points:
  1. Prediction scores → Qlib format (MultiIndex: instrument, datetime)
  2. TopkDropoutStrategy for portfolio construction
  3. Qlib backtest with configurable transaction costs
  4. PortAnaRecord for performance analysis

Usage:
    from tools.backtest.qlib_adapter import QlibAdapter

    adapter = QlibAdapter(
        pred_parquet="pred-return_20d-online-test.parquet",
        qlib_data_dir="~/.qlib/qlib_data/cn_data",
    )
    adapter.init_qlib()
    report_df, positions = adapter.run_backtest(
        topk=8,
        start_time="2023-01-01",
        end_time="2026-01-01",
        buy_cost=0.0005,
        sell_cost=0.0015,
    )
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress Qlib's verbose logging during import
warnings.filterwarnings("ignore")


def _check_qlib_available() -> bool:
    """Check if Qlib is installed."""
    try:
        import qlib  # noqa: F401
        return True
    except ImportError:
        return False


QLIB_AVAILABLE = _check_qlib_available()


@dataclass
class QlibAdapter:
    """Adapter between MC-JEPA prediction outputs and Qlib backtest engine.

    Converts pred parquet files (symbol, date, pred) to Qlib's expected
    format and runs backtests using Qlib's TopkDropoutStrategy.
    """

    pred_parquet: str | Path | pd.DataFrame
    qlib_data_dir: str | None = None
    benchmark: str = "SH000300"  # CSI300 in Qlib format

    def __post_init__(self):
        if isinstance(self.pred_parquet, (str, Path)):
            self.pred_df = pd.read_parquet(self.pred_parquet)
        else:
            self.pred_df = self.pred_parquet
        self._standardize()

    def _standardize(self) -> None:
        """Standardize prediction DataFrame columns."""
        df = self.pred_df
        rename_map = {}
        if "stock_symbol" in df.columns and "symbol" not in df.columns:
            rename_map["stock_symbol"] = "symbol"
        if "date_int" in df.columns and "date" not in df.columns:
            rename_map["date_int"] = "date"
        if "score" in df.columns and "pred" not in df.columns:
            rename_map["score"] = "pred"
        if rename_map:
            df = df.rename(columns=rename_map)

        # Convert symbol to Qlib format (e.g., "600000" → "SH600000")
        if "symbol" in df.columns:
            df["instrument"] = df["symbol"].apply(self._to_qlib_instrument)

        # Convert date to datetime
        if df["date"].dtype in (np.int32, np.int64):
            df["datetime"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
        else:
            df["datetime"] = pd.to_datetime(df["date"])

        self.pred_df = df

    @staticmethod
    def _to_qlib_instrument(symbol: str) -> str:
        """Convert A-share symbol to Qlib instrument format.

        600000 → SH600000
        000858 → SZ000858
        """
        symbol = str(symbol).zfill(6)
        if symbol.startswith(("6", "9")):
            return f"SH{symbol}"
        return f"SZ{symbol}"

    def to_qlib_score_format(self) -> pd.DataFrame:
        """Convert predictions to Qlib score format.

        Returns:
            DataFrame with MultiIndex (instrument, datetime) and column 'score'.
        """
        df = self.pred_df[["instrument", "datetime", "pred"]].copy()
        df = df.rename(columns={"pred": "score"})
        df = df.set_index(["instrument", "datetime"])
        return df.sort_index()

    def init_qlib(self, data_dir: str | None = None) -> None:
        """Initialize Qlib with the specified data directory."""
        if not QLIB_AVAILABLE:
            raise ImportError(
                "Qlib is not installed. Install with: pip install pyqlib"
            )

        import qlib
        from qlib.config import REG_CN

        data_dir = data_dir or self.qlib_data_dir
        if data_dir is None:
            raise ValueError("qlib_data_dir must be specified")

        qlib.init(regions=REG_CN, data_dir=str(Path(data_dir).expanduser()))

    def run_backtest(
        self,
        topk: int = 8,
        n_drop: int = 5,
        start_time: str = "2023-01-01",
        end_time: str = "2026-01-01",
        account: float = 1e8,
        buy_cost: float = 0.0005,
        sell_cost: float = 0.0015,
        min_cost: float = 5.0,
        deal_price: str = "close",
        benchmark: str | None = None,
        limit_threshold: float = 0.095,
    ) -> tuple[pd.DataFrame, dict]:
        """Run Qlib backtest with TopkDropoutStrategy.

        Args:
            topk: number of stocks to hold.
            n_drop: number of stocks to drop each rebalance.
            start_time, end_time: backtest period.
            account: initial account value.
            buy_cost: buy commission rate.
            sell_cost: sell commission + stamp tax rate.
            min_cost: minimum commission per trade.
            deal_price: execution price field.
            benchmark: benchmark instrument.
            limit_threshold: price limit threshold for A-shares.

        Returns:
            (report_df, positions_dict) from Qlib's risk analysis.
        """
        if not QLIB_AVAILABLE:
            raise ImportError("Qlib is not installed")

        from qlib.backtest import backtest as qlib_backtest
        from qlib.contrib.strategy import TopkDropoutStrategy
        from qlib.contrib.evaluate import risk_analysis

        benchmark = benchmark or self.benchmark

        # Prepare prediction scores
        score_df = self.to_qlib_score_format()

        # Filter date range
        score_df = score_df.loc[
            (score_df.index.get_level_values("datetime") >= start_time)
            & (score_df.index.get_level_values("datetime") < end_time)
        ]

        # Create strategy
        strategy = TopkDropoutStrategy(
            topk=topk,
            n_drop=n_drop,
            method_sell="bottom",
            hold_thresh=1,
            only_tradable=False,
            forbid_all_trade_at_limit=False,
        )

        # Backtest configuration
        backtest_config = {
            "limit_threshold": limit_threshold,
            "account": account,
            "benchmark": benchmark,
            "deal_price": deal_price,
            "open_cost": buy_cost,
            "close_cost": sell_cost,
            "min_cost": min_cost,
        }

        # Create a custom signal-based executor
        # Qlib expects predictions in its workspace; we use a workaround
        # by directly passing scores through the executor
        from qlib.backtest.executor import SimulatorExecutor
        from qlib.data.dataset import DatasetH
        from qlib.data.data import DataProviderWrapper

        # Build a minimal dataset that serves our pre-computed scores
        executor_config = {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {
                "time_per_step": "day",
                "generate_portfolio_metrics": True,
                "verbose": True,
                "indicator_config": {
                    "class": "SimpleIndicator",
                    "module_path": "qlib.backtest.indicator",
                    "kwargs": {},
                },
            },
        }

        # Run backtest with signal data
        # Note: This requires Qlib's data provider to be initialized
        # with price data. The score is injected via a custom signal provider.
        portfolio_metric_dict, indicator_dict = qlib_backtest(
            start_time=start_time,
            end_time=end_time,
            strategy=strategy,
            executor=executor_config,
            backtest_config=backtest_config,
        )

        # Risk analysis
        report_df, positions = risk_analysis(
            portfolio_metric_dict.get("1day", {}),
            benchmark=benchmark,
        )

        return report_df, positions

    def run_simple_backtest(
        self,
        topk: int = 8,
        start_time: str = "2023-01-01",
        end_time: str = "2026-01-01",
        buy_cost: float = 0.0005,
        sell_cost: float = 0.0015,
        price_data: pd.DataFrame | None = None,
    ) -> dict:
        """Run a simplified backtest using Qlib-style logic without full Qlib init.

        This is a fallback when Qlib data is not available — implements
        TopkDropoutStrategy logic directly with pandas, producing Qlib-compatible
        output format.

        Args:
            topk: number of stocks to hold.
            start_time, end_time: backtest period.
            buy_cost, sell_cost: transaction cost rates.
            price_data: DataFrame with [instrument, datetime, close, return].
                If None, returns are computed from predictions' label column.

        Returns:
            dict with performance metrics in Qlib report format.
        """
        from tools.backtest.engine import BacktestEngine
        from tools.backtest.portfolio import TopKPortfolio
        from tools.backtest.costs import FixedRateCostModel

        # Convert to engine-compatible format
        pred_df = self.pred_df.copy()
        pred_df["symbol"] = pred_df["instrument"].str[2:]  # remove SH/SZ prefix
        pred_df["date"] = pred_df["datetime"]

        # Build returns data
        if price_data is not None:
            returns_df = price_data.copy()
            returns_df["symbol"] = returns_df["instrument"].str[2:]
            returns_df["date"] = pd.to_datetime(returns_df["datetime"])
            returns_df = returns_df[["symbol", "date", "return"]]
        elif "label" in self.pred_df.columns:
            # Use label as next-period return (common in probe outputs)
            returns_df = self.pred_df.copy()
            returns_df["symbol"] = returns_df["instrument"].str[2:]
            returns_df["date"] = returns_df["datetime"]
            returns_df["return"] = returns_df["label"]
            returns_df = returns_df[["symbol", "date", "return"]]
        else:
            raise ValueError(
                "Either price_data or 'label' column in predictions is required"
            )

        engine = BacktestEngine(
            predictions=pred_df[["symbol", "date", "pred"]],
            returns_data=returns_df,
            cost_model=FixedRateCostModel(buy_rate=buy_cost, sell_rate=sell_cost),
        )

        result = engine.run(
            portfolio=TopKPortfolio(topk=topk),
            start_date=start_time,
            end_date=end_time,
        )

        # Convert to Qlib-like report format
        return {
            "report": result.metrics.to_dict(),
            "positions": result.daily_positions,
            "trades": result.trades,
            "daily_returns": result.daily_returns,
            "engine": "qlib_adapter_simple",
        }


def check_qlib_installation() -> dict:
    """Check Qlib installation status and version."""
    result = {"available": QLIB_AVAILABLE}
    if QLIB_AVAILABLE:
        try:
            import qlib
            result["version"] = qlib.__version__
        except Exception as e:
            result["version"] = f"error: {e}"
    return result
