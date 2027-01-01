"""Transaction cost models for backtesting.

Models the frictions that separate paper predictions from realizable returns:
  - Fixed percentage costs (commission + stamp tax + slippage)
  - Per-side asymmetric costs (A-shares: buy ~5bp, sell ~15bp per paper)
  - Market impact (square-root model for larger orders)
  - Minimum commission (A-shares: 5 CNY minimum)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TransactionCostModel:
    """Base class for transaction cost modeling."""

    def cost(self, trade_value: float, side: str) -> float:
        """Compute cost in currency units for a trade.

        Args:
            trade_value: absolute value of the trade in currency.
            side: "buy" or "sell".

        Returns:
            Cost in currency units (always positive).
        """
        raise NotImplementedError

    def cost_rate(self, side: str) -> float:
        """Return the proportional cost rate for a side."""
        raise NotImplementedError


@dataclass
class FixedRateCostModel(TransactionCostModel):
    """Fixed percentage cost per side, with optional minimum commission.

    Default rates match the MC-JEPA paper (Appendix D):
      buy:  5bp  (0.0005)
      sell: 15bp  (0.0015) — includes stamp tax
    """

    buy_rate: float = 0.0005    # 5bp
    sell_rate: float = 0.0015   # 15bp
    min_commission: float = 0.0  # minimum commission per trade (CNY)

    def cost(self, trade_value: float, side: str) -> float:
        rate = self.buy_rate if side == "buy" else self.sell_rate
        c = abs(trade_value) * rate
        if self.min_commission > 0:
            c = max(c, self.min_commission)
        return c

    def cost_rate(self, side: str) -> float:
        return self.buy_rate if side == "buy" else self.sell_rate


@dataclass
class SquareRootImpactModel(TransactionCostModel):
    """Square-root market impact model for larger orders.

    impact = sigma * sqrt(Q / ADV) * trade_value

    Where:
      sigma: daily volatility of the stock
      Q: order quantity in shares
      ADV: average daily volume in shares

    Combined with fixed commission for a total cost estimate.
    """

    fixed_model: FixedRateCostModel
    impact_coefficient: float = 0.1  # multiplies sigma * sqrt(Q/ADV)

    def cost(self, trade_value: float, side: str, *,
             sigma: float = 0.02,
             participation_rate: float = 0.01) -> float:
        """Compute total cost including market impact.

        Args:
            trade_value: absolute trade value.
            side: "buy" or "sell".
            sigma: daily return volatility of the stock.
            participation_rate: Q / ADV (fraction of daily volume).
        """
        fixed = self.fixed_model.cost(trade_value, side)
        impact = (
            self.impact_coefficient
            * sigma
            * np.sqrt(max(participation_rate, 0.0))
            * abs(trade_value)
        )
        return fixed + impact

    def cost_rate(self, side: str) -> float:
        return self.fixed_model.cost_rate(side)


@dataclass
class NoCostModel(TransactionCostModel):
    """Zero-cost model for frictionless baseline."""

    def cost(self, trade_value: float, side: str) -> float:
        return 0.0

    def cost_rate(self, side: str) -> float:
        return 0.0
