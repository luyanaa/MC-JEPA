"""Paper Table 2 CSI300 backtest strategy reproduction.

Implements the exact strategy from MC-JEPA paper Appendix D (PDF p.16):

  Strategy rules:
    - Each signal day t, select top 7-8 stocks by Ret 20d prediction
      from point-in-time CSI300 constituents
    - Buy at t+1 close, sell at t+21 close
    - Each tranche occupies 1/20 of capital, equal weight within tranche
    - 20 overlapping tranches total
    - Weights reset daily, only trade net weight changes
    - Buy cost: 5bp, Sell cost: 15bp
    - Suspended days: return = 0
    - Benchmark: CSI300 index

  Metrics (paper definitions):
    - AER = 238 * mean(r - b)         (arithmetic annualization)
    - Sharpe = sqrt(238) * mean(r) / std(r)
    - IR = sqrt(238) * mean(r-b) / std(r-b)
    - MDD = max_{s<=d} (-sum_{u=s+1}^{d} r_u)  (excess/arithmetic drawdown)

Paper results (Table 2, PDF p.7):
    MC-JEPA:     AER=0.135, Sharpe=1.19, IR=1.32, MDD=0.117
    Per-asset:   AER=0.117, Sharpe=1.11, IR=1.20, MDD=0.132
    Alpha158:    AER=0.103, Sharpe=1.07, IR=1.16, MDD=0.135

Usage:
    from tools.backtest.strategies.paper_csi300 import PaperCSI300Strategy
    strategy = PaperCSI300Strategy(topk=8, n_tranches=20, holding_days=20)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tools.backtest.portfolio import TopKPortfolio, PortfolioConstructor


@dataclass
class PaperCSI300Strategy:
    """Paper Table 2 strategy: daily top-k selection with overlapping tranches.

    This is a configuration class that produces the right portfolio constructor
    and engine parameters for reproducing the paper's backtest.
    """

    topk: int = 8                    # 7-8 stocks per tranche (paper uses 7-8)
    n_tranches: int = 20             # 20 overlapping tranches
    holding_days: int = 20           # each tranche holds for 20 days
    buy_cost: float = 0.0005         # 5bp
    sell_cost: float = 0.0015        # 15bp
    benchmark: str = "CSI300"        # benchmark index name
    annualization_factor: int = 238  # trading days per year (paper)

    # Paper Table 2 reference values for validation
    PAPER_RESULTS: dict[str, dict[str, float]] = field(default_factory=lambda: {
        "MC-JEPA":     {"AER": 0.135, "Sharpe": 1.19, "IR": 1.32, "MDD": 0.117},
        "Per-asset":   {"AER": 0.117, "Sharpe": 1.11, "IR": 1.20, "MDD": 0.132},
        "Alpha158":    {"AER": 0.103, "Sharpe": 1.07, "IR": 1.16, "MDD": 0.135},
        "Kronos-mini": {"AER": 0.128, "Sharpe": 1.09, "IR": 1.32, "MDD": 0.159},
    })

    def get_portfolio(self) -> TopKPortfolio:
        """Get the portfolio constructor for this strategy."""
        return TopKPortfolio(topk=self.topk, weighting="equal")

    def get_cost_model(self):
        """Get the transaction cost model."""
        from tools.backtest.costs import FixedRateCostModel
        return FixedRateCostModel(
            buy_rate=self.buy_cost,
            sell_rate=self.sell_cost,
        )

    def compare_with_paper(self, metrics: dict[str, float], model_name: str) -> dict:
        """Compare backtest results with paper Table 2 values.

        Args:
            metrics: dict with AER, Sharpe, IR, MDD from backtest.
            model_name: which paper row to compare against.

        Returns:
            dict with comparison results.
        """
        if model_name not in self.PAPER_RESULTS:
            return {"error": f"Unknown model: {model_name}"}

        paper = self.PAPER_RESULTS[model_name]
        comparison = {}
        for key in ["AER", "Sharpe", "IR", "MDD"]:
            actual = metrics.get(key, 0.0)
            expected = paper[key]
            diff = actual - expected
            diff_pct = diff / expected * 100 if expected != 0 else 0.0
            comparison[key] = {
                "actual": actual,
                "paper": expected,
                "diff": diff,
                "diff_pct": diff_pct,
            }
        return comparison


@dataclass
class PaperCSI300TrancheStrategy:
    """Tranche-based implementation of the paper strategy.

    More precisely models the paper's overlapping tranche approach:
      - Each day, create a new tranche with 1/20 of capital
      - Each tranche holds top-k stocks for 20 days
      - At any time, up to 20 tranches are active
      - Daily rebalancing only trades net weight changes
    """

    topk: int = 8
    n_tranches: int = 20
    holding_days: int = 20
    buy_cost: float = 0.0005
    sell_cost: float = 0.0015

    def __post_init__(self):
        self._topk_portfolio = TopKPortfolio(topk=self.topk)

    def construct_daily_target(
        self,
        scores: pd.Series,
        date: pd.Timestamp,
        active_tranches: list[dict],
        universe: list[str] | None = None,
    ) -> tuple[pd.Series, dict]:
        """Construct target weights from all active tranches plus new tranche.

        Args:
            scores: today's prediction scores.
            date: current date.
            active_tranches: list of {date, weights, expiry} dicts.
            universe: allowed symbols.

        Returns:
            (target_weights, new_tranche_dict)
        """
        # Create new tranche
        new_weights = self._topk_portfolio.construct(scores, date, universe=universe)
        new_weights = new_weights / self.n_tranches  # each tranche = 1/N of capital

        new_tranche = {
            "date": date,
            "weights": new_weights,
            "expiry": date + pd.DateOffset(days=int(self.holding_days)),
        }

        # Aggregate all non-expired tranches
        all_weights = pd.Series(dtype=float)
        for tranche in active_tranches:
            if tranche["expiry"] > date:
                all_weights = all_weights.add(tranche["weights"], fill_value=0.0)

        # Add new tranche
        all_weights = all_weights.add(new_weights, fill_value=0.0)

        return all_weights[all_weights != 0], new_tranche

    def update_tranches(
        self,
        active_tranches: list[dict],
        new_tranche: dict,
        current_date: pd.Timestamp,
    ) -> list[dict]:
        """Update active tranches: add new, remove expired."""
        # Remove expired
        active = [t for t in active_tranches if t["expiry"] > current_date]
        # Add new
        active.append(new_tranche)
        # Keep only last n_tranches
        if len(active) > self.n_tranches:
            active = active[-self.n_tranches:]
        return active
