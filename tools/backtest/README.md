# Backtest Engine for MC-JEPA

Lightweight vectorized backtest engine + Qlib adapter for MC-JEPA strategies.
Purely additive — zero modifications to existing MC-JEPA code.

## Architecture

```
tools/backtest/
├── __init__.py              — package exports
├── engine.py                — BacktestEngine (daily vectorized + timing overlay)
├── portfolio.py             — TopKPortfolio, TopKLongShortPortfolio, TranchePortfolio, TimingOverlayPortfolio
├── costs.py                 — FixedRateCostModel, SquareRootImpactModel, NoCostModel
├── metrics.py               — compute_metrics (paper Appendix D definitions)
├── timing.py                — TimingStateMachine (NORMAL/ELEVATED/STRESS/CRISIS)
├── qlib_adapter.py          — QlibAdapter (pred parquet → Qlib format)
└── strategies/
    ├── __init__.py
    └── paper_csi300.py      — PaperCSI300Strategy (Table 2 reproduction)
```

## Quick Start

### 1. Basic backtest (custom engine)

```python
from tools.backtest.engine import BacktestEngine
from tools.backtest.portfolio import TopKPortfolio
from tools.backtest.costs import FixedRateCostModel

engine = BacktestEngine(
    predictions="pred-return_20d-online-test.parquet",  # from eval_jepa_probe.py
    returns_data="daily_returns.parquet",                # symbol, date, return
    cost_model=FixedRateCostModel(buy_rate=0.0005, sell_rate=0.0015),
)

result = engine.run(
    portfolio=TopKPortfolio(topk=8),
    start_date="2023-01-01",
    end_date="2026-01-01",
)
print(result.summary())
# AER, Sharpe, IR, MDD — matching paper Table 2 format
```

### 2. Backtest with timing overlay

```python
from tools.backtest.timing import TimingStateMachine, TimingSignals

machine = TimingStateMachine()

def my_timing_signals(date):
    # Compute signals from market data
    return TimingSignals(
        date=date,
        predicted_vol=0.20,
        realized_vol=0.25,
        market_anomaly_percentile=0.75,
        volume_ratio=0.8,
    )

result = engine.run_with_timing(
    portfolio=TopKPortfolio(topk=8),
    timing_machine=machine,
    timing_signals_fn=my_timing_signals,
)
# result.timing_states shows daily NORMAL/ELEVATED/STRESS/CRISIS classification
```

### 3. Paper Table 2 reproduction

```python
from tools.backtest.strategies.paper_csi300 import PaperCSI300Strategy

strategy = PaperCSI300Strategy(topk=8, n_tranches=20, holding_days=20)

# Run backtest
result = engine.run(portfolio=strategy.get_portfolio())

# Compare with paper values
comparison = strategy.compare_with_paper(
    result.metrics.to_dict(),
    model_name="MC-JEPA",
)
# Paper: AER=0.135, Sharpe=1.19, IR=1.32, MDD=0.117
```

### 4. Qlib adapter (second engine for cross-validation)

```python
from tools.backtest.qlib_adapter import QlibAdapter, check_qlib_installation

print(check_qlib_installation())  # {'available': True, 'version': '0.9.7'}

adapter = QlibAdapter(
    pred_parquet="pred-return_20d-online-test.parquet",
)

# Simple mode (no Qlib data required — uses internal engine)
result = adapter.run_simple_backtest(
    topk=8,
    start_time="2023-01-01",
    end_time="2026-01-01",
)

# Full Qlib mode (requires Qlib data directory)
adapter.init_qlib(data_dir="~/.qlib/qlib_data/cn_data")
report_df, positions = adapter.run_backtest(topk=8)
```

## Metric Definitions (Paper Appendix D)

| Metric | Formula | Notes |
|---|---|---|
| AER | `238 * mean(r - b)` | Arithmetic annualization, 238 trading days |
| Sharpe | `sqrt(238) * mean(r) / std(r)` | Annualized |
| IR | `sqrt(238) * mean(r-b) / std(r-b)` | Information ratio |
| MDD | `max_{s<=d}(-sum_{u=s+1}^{d} r_u)` | Excess/arithmetic drawdown, NOT NAV-based |

## Timing State Machine

| State | Exposure | Trigger |
|---|---|---|
| NORMAL | 100% | Low stress score (<20) |
| ELEVATED | 70% | Moderate stress (20-40) |
| STRESS | 30% | High stress (40-65) |
| CRISIS | 0% | Extreme stress (>65) |

Signal weights: volatility (25) > anomaly (30) > regime (20) > liquidity (15) > embedding (10).

Priority rationale: MC-JEPA paper shows strongest prediction gains for volatility
(t=49.4) and liquidity (t=25-40), weakest for return direction (t=1.3~-1.1).

## Paper Table 2 Reference Values

| Model | AER | Sharpe | IR | MDD |
|---|---|---|---|---|
| MC-JEPA | 0.135 | 1.19 | 1.32 | 0.117 |
| Per-asset JEPA | 0.117 | 1.11 | 1.20 | 0.132 |
| Alpha158 | 0.103 | 1.07 | 1.16 | 0.135 |
| Kronos-mini | 0.128 | 1.09 | 1.32 | 0.159 |

## Environment Note

Qlib 0.9.7 installation pulled 161 packages and downgraded pyarrow from 27.0.0
to 26.0.1. All existing MC-JEPA functionality verified intact after installation
(parquet roundtrip, model imports, anomaly module tests, P0 tests all pass).

If pyarrow 27.0.0 is needed: `pip install pyarrow==27.0.0` (Qlib works with both).

## Testing

```bash
python -m pytest tests/test_backtest_module.py -v   # 29 tests
python -m pytest tests/test_anomaly_module.py -v     # 28 tests (existing)
python -m pytest tests/test_p0_builders.py -q        # 8 tests (existing)
```
