"""Lightweight vectorized backtest engine for MC-JEPA strategies.

Design principles:
  1. Reads prediction parquet files directly (output of eval_jepa_probe.py)
  2. Vectorized daily-frequency computation (pandas/numpy)
  3. Extensible for anomaly-driven and timing-overlay strategies
  4. Zero external dependencies beyond pandas/numpy

Usage:
    from tools.backtest.engine import BacktestEngine
    from tools.backtest.strategies.paper_csi300 import PaperCSI300Strategy

    engine = BacktestEngine(
        predictions="pred-return_20d-online-test.parquet",
        bars_prefix="/path/to/mmap-v4/1min/all-ohlcv",
    )
    result = engine.run(PaperCSI300Strategy(topk=8))
    print(result.summary())
"""

from .engine import BacktestEngine, BacktestResult
from .portfolio import PortfolioConstructor, TopKPortfolio
from .costs import TransactionCostModel, FixedRateCostModel
from .metrics import compute_metrics, MetricResult
from .timing import TimingStateMachine, TimingState

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "PortfolioConstructor",
    "TopKPortfolio",
    "TransactionCostModel",
    "FixedRateCostModel",
    "compute_metrics",
    "MetricResult",
    "TimingStateMachine",
    "TimingState",
]
