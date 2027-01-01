"""Anomaly classification taxonomy.

Eight anomaly types, organized into three groups:

  Group A — Market microstructure anomalies (detectable from OHLCV + JEPA errors):
    PRICE, VOLUME, VOLATILITY, LIQUIDITY, CORRELATION, MARKET, REGIME

  Group B — Data quality anomalies (MUST be modeled separately):
    DATA — wrong prices, bad adjustments, missing bars.
           If not separated, bad data becomes the most "predictable" anomaly
           signal and contaminates all downstream models.

  Group C — Execution anomalies (MUST be modeled separately):
    EXECUTION — own fills deviating from expected (impact model failure).
                Requires own order/fill feedback, cannot be derived from
                public market data alone.

Reference: the framework described in the project discussion (2027-01).
"""

from dataclasses import dataclass
from enum import Enum


class AnomalyType(Enum):
    """The eight anomaly types in the classification system."""

    # Group A: market microstructure (JEPA-detectable)
    PRICE = "price"           # extreme returns, gaps — news, information repricing
    VOLUME = "volume"         # abnormal volume spike/drop — large flows, events
    VOLATILITY = "volatility" # variance suddenly rising — risk regime change
    LIQUIDITY = "liquidity"   # small trades causing large moves — shallow depth
    CORRELATION = "correlation" # decoupling from market/sector — company events
    MARKET = "market"         # many securities deviating simultaneously — systemic shock
    REGIME = "regime"         # persistent change in statistical patterns — state switch

    # Group B: data quality (separate module)
    DATA = "data"             # wrong ticks, adjustment errors, missing bars

    # Group C: execution (separate module)
    EXECUTION = "execution"   # own fills vs expected — impact model failure


@dataclass(frozen=True)
class AnomalySpec:
    """Specification for one anomaly type."""

    type: AnomalyType
    label_zh: str              # Chinese label
    typical_manifestation: str # typical observable signature
    possible_causes: str       # possible root causes
    group: str                 # "microstructure" | "data_quality" | "execution"
    jepa_detectable: bool      # whether JEPA prediction errors can detect it
    min_data_required: tuple[str, ...]  # minimum data fields needed


ANOMALY_TAXONOMY: dict[AnomalyType, AnomalySpec] = {
    AnomalyType.PRICE: AnomalySpec(
        type=AnomalyType.PRICE,
        label_zh="价格异常",
        typical_manifestation="极端收益、跳空缺口",
        possible_causes="新闻、信息重新定价",
        group="microstructure",
        jepa_detectable=True,
        min_data_required=("open", "high", "low", "close"),
    ),
    AnomalyType.VOLUME: AnomalySpec(
        type=AnomalyType.VOLUME,
        label_zh="成交量异常",
        typical_manifestation="异常放量或缩量",
        possible_causes="大额资金、事件驱动",
        group="microstructure",
        jepa_detectable=True,
        min_data_required=("volume",),
    ),
    AnomalyType.VOLATILITY: AnomalySpec(
        type=AnomalyType.VOLATILITY,
        label_zh="波动率异常",
        typical_manifestation="方差突然上升",
        possible_causes="风险状态改变",
        group="microstructure",
        jepa_detectable=True,
        min_data_required=("close",),
    ),
    AnomalyType.LIQUIDITY: AnomalySpec(
        type=AnomalyType.LIQUIDITY,
        label_zh="流动性异常",
        typical_manifestation="小额成交引发大幅波动",
        possible_causes="市场深度不足",
        group="microstructure",
        jepa_detectable=True,
        min_data_required=("close", "volume", "amount"),
    ),
    AnomalyType.CORRELATION: AnomalySpec(
        type=AnomalyType.CORRELATION,
        label_zh="相关性异常",
        typical_manifestation="与市场或行业突然脱钩",
        possible_causes="公司特定事件",
        group="microstructure",
        jepa_detectable=True,
        min_data_required=("close",),
    ),
    AnomalyType.MARKET: AnomalySpec(
        type=AnomalyType.MARKET,
        label_zh="市场异常",
        typical_manifestation="大量证券同时偏离预期",
        possible_causes="系统性冲击",
        group="microstructure",
        jepa_detectable=True,
        min_data_required=("close",),
    ),
    AnomalyType.REGIME: AnomalySpec(
        type=AnomalyType.REGIME,
        label_zh=" Regime 异常",
        typical_manifestation="市场统计规律持续变化",
        possible_causes="市场状态切换",
        group="microstructure",
        jepa_detectable=False,  # needs persistent monitoring, not single-point JEPA error
        min_data_required=("close", "volume"),
    ),
    AnomalyType.DATA: AnomalySpec(
        type=AnomalyType.DATA,
        label_zh="数据异常",
        typical_manifestation="错价、复权错误、缺失 bar",
        possible_causes="数据质量问题",
        group="data_quality",
        jepa_detectable=False,  # MUST be separate — see data_quality.py
        min_data_required=("open", "high", "low", "close", "volume"),
    ),
    AnomalyType.EXECUTION: AnomalySpec(
        type=AnomalyType.EXECUTION,
        label_zh="执行异常",
        typical_manifestation="实际成交偏离预期",
        possible_causes="冲击模型失效",
        group="execution",
        jepa_detectable=False,  # MUST be separate — needs own order feedback
        min_data_required=("own_orders", "own_fills", "market_prices"),
    ),
}


def get_microstructure_types() -> list[AnomalyType]:
    """Return anomaly types detectable from market microstructure data."""
    return [t for t, s in ANOMALY_TAXONOMY.items() if s.group == "microstructure"]


def get_separate_module_types() -> list[AnomalyType]:
    """Return anomaly types that MUST be modeled in separate modules."""
    return [t for t, s in ANOMALY_TAXONOMY.items() if s.group in ("data_quality", "execution")]
