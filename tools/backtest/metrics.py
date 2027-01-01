"""Performance metrics for backtest results.

Implements the exact metric definitions from the MC-JEPA paper (Appendix D):
  - AER  = 238 * mean(r - b)           (annualized excess return, arithmetic)
  - Sharpe = sqrt(238) * mean(r) / std(r)
  - IR   = sqrt(238) * mean(r-b) / std(r-b)
  - MDD  = max over s<=d of (-sum_{u=s+1}^{d} r_u)  (arithmetic excess return drawdown)

Note: The paper uses 238 trading days/year and arithmetic (not compounded)
returns. MDD is computed on excess/arithmetic cumulative returns, not on
compounded NAV — this is the paper's definition and differs from the common
NAV-based max drawdown.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MetricResult:
    """Container for backtest performance metrics."""

    aer: float           # Annualized Excess Return
    sharpe: float        # Annualized Sharpe Ratio
    ir: float            # Information Ratio
    mdd: float           # Maximum Drawdown (paper definition)
    total_return: float  # Cumulative total return
    excess_return: float # Cumulative excess return
    n_days: int          # Number of trading days
    annualization_factor: int = 238

    def summary(self) -> str:
        return (
            f"AER:   {self.aer:.4f}\n"
            f"Sharpe: {self.sharpe:.4f}\n"
            f"IR:    {self.ir:.4f}\n"
            f"MDD:   {self.mdd:.4f}\n"
            f"Total Return:   {self.total_return:.4f}\n"
            f"Excess Return:  {self.excess_return:.4f}\n"
            f"Trading Days:   {self.n_days}"
        )

    def to_dict(self) -> dict:
        return {
            "AER": self.aer,
            "Sharpe": self.sharpe,
            "IR": self.ir,
            "MDD": self.mdd,
            "total_return": self.total_return,
            "excess_return": self.excess_return,
            "n_days": self.n_days,
        }


def compute_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    annualization_factor: int = 238,
) -> MetricResult:
    """Compute performance metrics matching the MC-JEPA paper definitions.

    Args:
        portfolio_returns: daily portfolio returns (pd.Series indexed by date).
        benchmark_returns: daily benchmark returns (same index). If None,
            excess metrics are computed vs zero.
        annualization_factor: trading days per year (238 for A-shares per paper).

    Returns:
        MetricResult with AER, Sharpe, IR, MDD.
    """
    r = portfolio_returns.dropna()
    if benchmark_returns is not None:
        b = benchmark_returns.reindex(r.index).dropna()
        # Align indices
        common_idx = r.index.intersection(b.index)
        r = r.loc[common_idx]
        b = b.loc[common_idx]
    else:
        b = pd.Series(0.0, index=r.index)

    n = len(r)
    if n == 0:
        return MetricResult(
            aer=0.0, sharpe=0.0, ir=0.0, mdd=0.0,
            total_return=0.0, excess_return=0.0, n_days=0,
            annualization_factor=annualization_factor,
        )

    excess = r - b

    # AER: annualized excess return (arithmetic)
    aer = annualization_factor * excess.mean()

    # Sharpe: annualized Sharpe ratio
    r_std = r.std(ddof=1)
    sharpe = np.sqrt(annualization_factor) * r.mean() / r_std if r_std > 0 else 0.0

    # IR: information ratio
    excess_std = excess.std(ddof=1)
    ir = np.sqrt(annualization_factor) * excess.mean() / excess_std if excess_std > 0 else 0.0

    # MDD: paper definition — max drawdown of arithmetic excess cumulative returns
    # MDD = max_{s<=d} (-sum_{u=s+1}^{d} r_u)
    # This is computed on excess returns (r - b), cumulative arithmetic
    cum_excess = excess.cumsum()
    running_max = cum_excess.cummax()
    drawdown = running_max - cum_excess
    mdd = drawdown.max()

    # Total and excess returns (cumulative arithmetic)
    total_return = r.sum()
    excess_return = excess.sum()

    return MetricResult(
        aer=float(aer),
        sharpe=float(sharpe),
        ir=float(ir),
        mdd=float(mdd),
        total_return=float(total_return),
        excess_return=float(excess_return),
        n_days=n,
        annualization_factor=annualization_factor,
    )


def compute_turnover(positions: pd.DataFrame) -> pd.Series:
    """Compute daily portfolio turnover.

    Args:
        positions: DataFrame with dates as index and symbols as columns,
            values are position weights.

    Returns:
        Series of daily turnover (sum of |weight changes| / 2).
    """
    weight_changes = positions.diff().abs()
    turnover = weight_changes.sum(axis=1) / 2.0
    return turnover


def compute_cumulative_returns(
    returns: pd.Series,
    compound: bool = False,
) -> pd.Series:
    """Compute cumulative returns.

    Args:
        returns: daily returns.
        compound: if True, compound returns; if False, arithmetic sum.
    """
    if compound:
        return (1 + returns).cumprod() - 1
    return returns.cumsum()
