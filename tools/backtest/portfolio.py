"""Portfolio construction from prediction scores.

Converts cross-sectional prediction scores into target position weights.
Supports:
  - Top-K long-only (paper Table 2 style)
  - Top-K with bottom-K short (long-short)
  - Weighting schemes: equal, score-proportional, score-softmax
  - Constraints: max position size, sector caps, turnover limits
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PortfolioConstructor:
    """Base class for portfolio construction."""

    def construct(
        self,
        scores: pd.Series,
        date: pd.Timestamp,
        current_positions: pd.Series | None = None,
        universe: list[str] | None = None,
    ) -> pd.Series:
        """Construct target weights from scores.

        Args:
            scores: cross-sectional scores (index=symbol, values=score).
            date: current date.
            current_positions: current weights (for turnover-aware construction).
            universe: allowed symbols (None = all in scores).

        Returns:
            Series of target weights (index=symbol).
        """
        raise NotImplementedError


@dataclass
class TopKPortfolio(PortfolioConstructor):
    """Top-K long-only equal-weight portfolio.

    Matches the paper's Table 2 strategy: select top-K stocks by predicted
    return, equal weight within the tranche.
    """

    topk: int = 8
    weighting: str = "equal"  # "equal" | "score_prop" | "softmax"
    max_weight: float = 1.0   # max weight per position
    long_only: bool = True

    def construct(
        self,
        scores: pd.Series,
        date: pd.Timestamp,
        current_positions: pd.Series | None = None,
        universe: list[str] | None = None,
    ) -> pd.Series:
        if universe is not None:
            scores = scores[scores.index.isin(universe)]

        scores = scores.dropna()
        if len(scores) == 0:
            return pd.Series(dtype=float)

        # Select top-K
        top_symbols = scores.nlargest(self.topk).index

        if self.weighting == "equal":
            weight = 1.0 / len(top_symbols)
            weights = pd.Series(weight, index=top_symbols)
        elif self.weighting == "score_prop":
            top_scores = scores[top_symbols]
            # Shift to positive for proportional weighting
            shifted = top_scores - top_scores.min() + 1e-8
            weights = shifted / shifted.sum()
        elif self.weighting == "softmax":
            top_scores = scores[top_symbols]
            exp_scores = np.exp(top_scores - top_scores.max())
            weights = pd.Series(exp_scores / exp_scores.sum(), index=top_symbols)
        else:
            raise ValueError(f"Unknown weighting: {self.weighting}")

        # Apply max weight constraint
        if self.max_weight < 1.0:
            weights = weights.clip(upper=self.max_weight)
            weights = weights / weights.sum()  # renormalize

        return weights


@dataclass
class TopKLongShortPortfolio(PortfolioConstructor):
    """Top-K long / Bottom-K short portfolio."""

    topk: int = 8
    bottomk: int = 8
    long_weight: float = 1.0   # total long exposure
    short_weight: float = 0.0  # total short exposure (0 = long-only)

    def construct(
        self,
        scores: pd.Series,
        date: pd.Timestamp,
        current_positions: pd.Series | None = None,
        universe: list[str] | None = None,
    ) -> pd.Series:
        if universe is not None:
            scores = scores[scores.index.isin(universe)]

        scores = scores.dropna()
        if len(scores) == 0:
            return pd.Series(dtype=float)

        weights = pd.Series(0.0, index=scores.index)

        # Long side
        long_symbols = scores.nlargest(self.topk).index
        weights[long_symbols] = self.long_weight / len(long_symbols)

        # Short side
        if self.short_weight > 0 and self.bottomk > 0:
            short_symbols = scores.nsmallest(self.bottomk).index
            weights[short_symbols] = -self.short_weight / len(short_symbols)

        return weights[weights != 0]


@dataclass
class TranchePortfolio:
    """Overlapping tranche portfolio (paper Table 2 style).

    Each day, a new tranche is created with 1/n_tranches of capital.
    Each tranche holds for holding_days then liquidates.
    At any time, up to n_tranches tranches are active.

    This matches the paper's approach:
      - 20 overlapping tranches
      - Each tranche: 1/20 of capital
      - New tranche daily, holds for 20 days
    """

    n_tranches: int = 20
    holding_days: int = 20
    topk: int = 8

    def __post_init__(self):
        self._tranche_portfolio = TopKPortfolio(topk=self.topk)
        self._active_tranches: list[dict] = []

    def construct_tranche(
        self,
        scores: pd.Series,
        date: pd.Timestamp,
        universe: list[str] | None = None,
    ) -> pd.Series:
        """Construct a single day's tranche weights."""
        tranche_weights = self._tranche_portfolio.construct(
            scores, date, universe=universe
        )
        # Scale by tranche size
        return tranche_weights / self.n_tranches

    def aggregate_positions(
        self,
        tranches: list[dict],
    ) -> pd.Series:
        """Aggregate all active tranches into total positions."""
        all_symbols = set()
        for t in tranches:
            all_symbols.update(t["weights"].index)

        total = pd.Series(0.0, index=sorted(all_symbols))
        for t in tranches:
            for sym, w in t["weights"].items():
                total[sym] += w

        return total[total != 0]


@dataclass
class TimingOverlayPortfolio(PortfolioConstructor):
    """Wraps another portfolio constructor with a timing overlay.

    Scales the target exposure based on market timing state:
      NORMAL:   100% of base weights
      ELEVATED:  70% of base weights (30% cash)
      STRESS:    30% of base weights (70% cash)
      CRISIS:     0% of base weights (100% cash)
    """

    base_constructor: PortfolioConstructor
    exposure_map: dict[str, float] = field(default_factory=lambda: {
        "NORMAL": 1.0,
        "ELEVATED": 0.7,
        "STRESS": 0.3,
        "CRISIS": 0.0,
    })

    def construct(
        self,
        scores: pd.Series,
        date: pd.Timestamp,
        current_positions: pd.Series | None = None,
        universe: list[str] | None = None,
        timing_state: str = "NORMAL",
    ) -> pd.Series:
        base_weights = self.base_constructor.construct(
            scores, date, current_positions, universe
        )
        exposure = self.exposure_map.get(timing_state, 1.0)
        return base_weights * exposure
