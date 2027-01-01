# MC-JEPA Anomaly Detection & Event Modeling

Purely additive extension package for anomaly detection and event modeling on top of
trained MC-JEPA checkpoints. **Zero modifications to existing MC-JEPA code** — all
anomaly scores are computed post-hoc via read-only inference.

## Design Principles

1. **No changes to MC-JEPA model or training code.** The other agent's kaggle/colab
   experiments are completely unaffected.
2. **Data quality and execution anomalies are separate modules.** They are never mixed
   into JEPA-based anomaly scores — otherwise bad data becomes the most "predictable"
   signal.
3. **Multi-dimensional anomaly vectors, not a single score.** Different anomaly types
   have different implications and should not be collapsed into one "trade signal."
4. **Calibration by session / time-of-day / liquidity group.** Opening-auction volatility
   is fundamentally different from mid-day levels.

## Package Structure

```
mc_jepa/anomaly/
├── __init__.py         — package exports
├── taxonomy.py         — 9-type anomaly classification system
├── data_quality.py     — data anomaly detection (SEPARATE module)
├── execution.py        — execution anomaly detection (SEPARATE module)
├── statistical.py      — rolling MAD, Mahalanobis, PCA residual, CUSUM, EVT, Isolation Forest
├── scores.py           — multi-dimensional AnomalyVector computation
├── calibration.py      — per-group calibration + adaptive conformal
└── events.py           — event clustering + self-supervised path labeling

tools/
├── export_anomaly_scores.py   — export A^U/A^C from checkpoint (post-hoc inference)
└── build_event_dataset.py     — end-to-end event dataset construction CLI

tests/
└── test_anomaly_module.py     — 28 tests, all passing
```

## Anomaly Classification (9 types)

| Type | Group | JEPA-detectable | Description |
|---|---|---|---|
| PRICE | microstructure | ✓ | extreme returns, gaps |
| VOLUME | microstructure | ✓ | abnormal volume spike/drop |
| VOLATILITY | microstructure | ✓ | variance suddenly rising |
| LIQUIDITY | microstructure | ✓ | small trades, large moves |
| CORRELATION | microstructure | ✓ | decoupling from market/sector |
| MARKET | microstructure | ✓ | many securities deviating simultaneously |
| REGIME | microstructure | ✗ | persistent statistical pattern change |
| DATA | data_quality | ✗ | wrong ticks, adjustment errors, missing bars |
| EXECUTION | execution | ✗ | own fills vs expected |

**DATA and EXECUTION must stay in separate modules.** If data anomalies leak into
JEPA scores, the model learns to "predict" data errors as market signals.

## Quick Start

### Step 1: Export JEPA anomaly scores from a trained checkpoint

```bash
python -m tools.export_anomaly_scores \
    --checkpoint experiments/<run>/global_step_20000 \
    --prefix /path/to/mmap-v4/1min/all-ohlcv \
    --out var/anomaly/scores.parquet \
    --start 20230101 --end 20260101 \
    --decision-times 100000,110000,140000,150000
```

This produces a parquet with columns:
`symbol, date, time, horizon, a_u, a_c, a_idio, explained, u_norm_sq, pred_norm_sq`

Where:
- `a_u` = A^U = ||u - û^U||² (unconditional JEPA error)
- `a_c` = A^C = ||u - û^C||² (conditional JEPA error)
- `a_idio` = A^U - A^C (idiosyncratic component)
- `explained` = 1 - A^C/A^U (market-explained share)

### Step 2: Build event dataset from raw bars

```bash
python -m tools.build_event_dataset \
    --bars-dir /path/to/ohlcv-1min-by-symbol \
    --out-dir var/anomaly/events \
    --start 20230101 --end 20260101 \
    --price-jump-std-mult 4.0 \
    --volume-shock-mult 5.0
```

This produces:
- `events.parquet` — clustered events with path labels (continuation/reversal/recovery/etc.)
- `labeled_bars.parquet` — bars with per-bar anomaly flags
- `data_quality.parquet` — per-stock-day data quality reports
- `config.json` — detection thresholds used

### Step 3: Compute multi-dimensional anomaly vectors (Python API)

```python
from mc_jepa.anomaly import compute_anomaly_vector, Calibrator
from mc_jepa.anomaly.data_quality import assess_data_quality

# Data quality first — exclude bad data before computing anomaly scores
dq = assess_data_quality(bars_df, symbol="600519", date_int=20240101)
if not dq.is_usable:
    print("Skip — bad data quality")

# Compute anomaly vector
vec = compute_anomaly_vector(
    jepa_a_u=2.5,       # from export_anomaly_scores.py
    jepa_a_c=0.5,
    returns=returns_array,
    volumes=volumes_array,
    symbol="600519",
    timestamp=20240101100000,
    session="morning",
    data_quality_score=dq.overall_score,
)

# Access individual dimensions
print(f"Price surprise:    {vec.price_surprise:.3f}")
print(f"Idiosyncratic:     {vec.idiosyncratic_surprise:.3f}")
print(f"Market-explained:  {vec.condition_explained:.3f}")
print(f"Volume surprise:   {vec.volume_surprise:.3f}")
print(f"Data quality:      {vec.data_quality:.3f}")  # kept separate

# Calibrate across groups
cal = Calibrator()
cal.fit(scores_df, group_cols=["session", "liquidity_tier"],
        score_cols=["price_surprise", "volume_surprise"])
normalized = cal.transform(scores_df)
```

## The 2×2 Interpretation Matrix

```
                    A^C low              A^C high
              ┌──────────────────┬──────────────────┐
    A^U low   │ Normal market    │ Condition model  │
              │ behavior         │ miscalibration   │
              ├──────────────────┼──────────────────┤
    A^U high  │ Common market    │ Idiosyncratic    │
              │ shock candidate  │ anomaly candidate│
              └──────────────────┴──────────────────┘
```

## Event Path Labels

After clustering consecutive anomalous minutes into single events, each event is
labeled with its post-event evolution path:

| Label | Meaning |
|---|---|
| `continuation` | trend persists in the same direction |
| `repricing` | new equilibrium at a different level |
| `recovery` | mean reversion toward pre-event level |
| `reversal` | overreaction followed by opposite move |
| `unresolved` | no clear pattern within observation window |

These labels are the self-supervised targets for the event prediction head
P(k | z_t, A_t, m_t).

## Key Design Decisions

### Why post-hoc inference instead of modifying the model?

The model's `forward()` already computes `stock_pred` and `stock_pred_cond`
internally. Rather than modifying the model to return them,
`export_anomaly_scores.py` reconstructs the same computation by calling the
model's public submodules directly (`encoder`, `target_encoder`,
`stock_predictor`, `factor_loadings`, `loadings_out`, `condition_proj`).
This means:
- Zero risk of breaking existing training runs
- Works with any existing checkpoint
- Can be run on historical data offline

### Why data quality is a hard filter, not a soft score

A single bad tick (e.g., +30% 1-min return from a data error) can produce an
enormous JEPA prediction error that looks like a massive "anomaly." If not
filtered, the model learns that data errors are the most predictable events.
The `is_usable` flag in `DataQualityReport` is a hard exclude — any stock-day
with OHLC inconsistencies, price spikes, or adjustment errors is removed
before anomaly scoring.

### Why calibration groups matter

Opening auction (09:30-10:00) volatility is typically 3-5x mid-day levels.
A global threshold at the 99th percentile would flag every opening bar.
The `Calibrator` maintains separate statistics per (session, time bucket,
liquidity tier) group, so a score of "2.0" means "2 robust std above normal
FOR THIS GROUP" — comparable across groups.

## Testing

```bash
python -m pytest tests/test_anomaly_module.py -v
# 28 passed
```

The `TestNoInterference` class verifies that importing anomaly modules does
not affect existing MC-JEPA code, and that the model config is unchanged.
