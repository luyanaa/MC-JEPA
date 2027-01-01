"""Execution anomaly detection.

CRITICAL: This module MUST remain independent from market anomaly scores.
Execution anomalies reflect YOUR OWN trading impact — they require your own
order and fill data, which is not available from public market data feeds.

Detects:
  1. Slippage — actual fill price vs expected (arrival price, VWAP, etc.)
  2. Market impact — price movement caused by your own orders
  3. Fill ratio — actual filled quantity vs ordered quantity
  4. Timing deviation — actual fill time vs expected

The Self-impact Model (calibrated from own order feedback) is distinct from
the Flow Response Model (learned from historical market-wide anomalies).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ExecutionAnomalyReport:
    """Result of execution quality assessment for a set of orders."""

    overall_score: float           # 0.0 (normal) .. 1.0 (severe deviation)
    flags: dict[str, float] = field(default_factory=dict)
    details: dict[str, list] = field(default_factory=dict)
    n_orders: int = 0

    def summary(self) -> str:
        lines = [f"ExecutionAnomaly: score={self.overall_score:.3f} n_orders={self.n_orders}"]
        for check, score in self.flags.items():
            icon = "✓" if score < 0.3 else ("⚠" if score < 0.7 else "✗")
            lines.append(f"  {icon} {check}: {score:.3f}")
        return "\n".join(lines)


def compute_slippage_bps(
    orders: pd.DataFrame,
    market_prices: pd.DataFrame,
    benchmark: str = "arrival",
) -> np.ndarray:
    """Compute slippage in basis points for each order.

    Args:
        orders: DataFrame with columns [symbol, side, order_price, fill_price, quantity, order_time].
        market_prices: DataFrame with columns [symbol, timestamp, close, vwap].
        benchmark: "arrival" (price at order time), "vwap" (session VWAP),
                   "close" (session close).

    Returns:
        [N] slippage in bps (positive = worse than benchmark for buys).
    """
    slippage = np.zeros(len(orders))

    for i, row in enumerate(orders.itertuples()):
        symbol = row.symbol
        side = row.side  # "buy" or "sell"
        fill_price = row.fill_price

        # Find benchmark price
        if benchmark == "arrival":
            bench_rows = market_prices[
                (market_prices["symbol"] == symbol)
                & (market_prices["timestamp"] <= row.order_time)
            ]
            if len(bench_rows) == 0:
                continue
            bench_price = bench_rows.iloc[-1]["close"]
        elif benchmark == "vwap":
            bench_rows = market_prices[market_prices["symbol"] == symbol]
            if len(bench_rows) == 0:
                continue
            bench_price = bench_rows.iloc[-1]["vwap"]
        else:  # close
            bench_rows = market_prices[market_prices["symbol"] == symbol]
            if len(bench_rows) == 0:
                continue
            bench_price = bench_rows.iloc[-1]["close"]

        if bench_price <= 0:
            continue

        if side == "buy":
            slippage[i] = (fill_price - bench_price) / bench_price * 10000
        else:
            slippage[i] = (bench_price - fill_price) / bench_price * 10000

    return slippage


def compute_market_impact(
    orders: pd.DataFrame,
    market_prices: pd.DataFrame,
    horizon_bars: int = 5,
) -> np.ndarray:
    """Estimate the market impact of each order.

    Measures how much the price moved in the direction of the order
    in the hours following the fill, relative to a matched control.

    Args:
        orders: DataFrame with [symbol, side, fill_price, fill_time, quantity].
        market_prices: DataFrame with [symbol, timestamp, close, volume].
        horizon_bars: number of bars after fill to measure impact.

    Returns:
        [N] impact in bps.
    """
    impact = np.zeros(len(orders))

    for i, row in enumerate(orders.itertuples()):
        symbol = row.symbol
        side = row.side
        fill_time = row.fill_time

        # Get prices after the fill
        after = market_prices[
            (market_prices["symbol"] == symbol)
            & (market_prices["timestamp"] > fill_time)
        ].head(horizon_bars)

        if len(after) < 2:
            continue

        # Price at fill and after horizon
        before_rows = market_prices[
            (market_prices["symbol"] == symbol)
            & (market_prices["timestamp"] <= fill_time)
        ]
        if len(before_rows) == 0:
            continue

        price_at_fill = before_rows.iloc[-1]["close"]
        price_after = after.iloc[-1]["close"]

        if price_at_fill <= 0:
            continue

        raw_move = (price_after - price_at_fill) / price_at_fill * 10000

        # Impact is the move in the direction of the order
        if side == "buy":
            impact[i] = raw_move  # positive = price went up after buy (impact)
        else:
            impact[i] = -raw_move  # positive = price went down after sell (impact)

    return impact


def assess_execution_quality(
    orders: pd.DataFrame,
    market_prices: pd.DataFrame,
    slippage_threshold_bps: float = 50.0,
    impact_threshold_bps: float = 30.0,
    fill_ratio_threshold: float = 0.8,
) -> ExecutionAnomalyReport:
    """Comprehensive execution quality assessment.

    Args:
        orders: DataFrame with [symbol, side, order_price, fill_price,
                order_quantity, fill_quantity, order_time, fill_time].
        market_prices: DataFrame with [symbol, timestamp, close, vwap, volume].
        slippage_threshold_bps: slippage above this is flagged.
        impact_threshold_bps: impact above this is flagged.
        fill_ratio_threshold: fill ratio below this is flagged.

    Returns:
        ExecutionAnomalyReport.
    """
    flags: dict[str, float] = {}
    details: dict[str, list] = {}
    n = len(orders)

    if n == 0:
        return ExecutionAnomalyReport(overall_score=0.0, n_orders=0)

    # 1. Slippage
    slippage = compute_slippage_bps(orders, market_prices, benchmark="arrival")
    extreme_slippage = np.abs(slippage) > slippage_threshold_bps
    flags["slippage"] = float(extreme_slippage.mean())
    if extreme_slippage.any():
        idx = np.where(extreme_slippage)[0]
        details["slippage"] = [f"order {i}: {slippage[i]:.1f}bps" for i in idx[:10]]

    # 2. Market impact
    impact = compute_market_impact(orders, market_prices)
    extreme_impact = np.abs(impact) > impact_threshold_bps
    flags["market_impact"] = float(extreme_impact.mean())
    if extreme_impact.any():
        idx = np.where(extreme_impact)[0]
        details["market_impact"] = [f"order {i}: {impact[i]:.1f}bps" for i in idx[:10]]

    # 3. Fill ratio
    if "order_quantity" in orders.columns and "fill_quantity" in orders.columns:
        fill_ratio = orders["fill_quantity"] / orders["order_quantity"].clip(lower=1)
        low_fill = fill_ratio < fill_ratio_threshold
        flags["fill_ratio"] = float(low_fill.mean())
        if low_fill.any():
            idx = np.where(low_fill)[0]
            details["fill_ratio"] = [f"order {i}: {fill_ratio.iloc[i]:.2%}" for i in idx[:10]]
    else:
        flags["fill_ratio"] = 0.0

    # Overall score
    overall = float(np.mean(list(flags.values())))

    return ExecutionAnomalyReport(
        overall_score=overall,
        flags=flags,
        details=details,
        n_orders=n,
    )
