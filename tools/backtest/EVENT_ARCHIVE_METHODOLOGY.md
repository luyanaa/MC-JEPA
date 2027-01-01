# Historical Market Event Archive — Methodological Framework

## The Hindsight Bias Problem

Our previous validation approach had a fundamental flaw:

```
❌ BAD: Know events happened → tune thresholds → "validate" against known events
   └── This is hindsight bias. Of course we can find thresholds that match
       events we already know about. This proves nothing about predictive power.
```

## The Solution: Pre-Registered Quantitative Event Detection

```
✅ GOOD: Define events QUANTITATIVELY → detect INDEPENDENTLY → validate BLINDLY
   └── Event definitions are fixed before seeing model outputs.
       Events are detected from raw market data, NOT from JEPA outputs.
       The model is evaluated on events it wasn't tuned on.
```

## Framework Components

### 1. Pre-Registered Event Definitions (`event_archive.py`)

Events are defined by **quantitative markers** that can be computed from raw
market data alone — no JEPA model involved:

| Event Type | Quantitative Definition | Severity Rules |
|---|---|---|
| CRASH | Max drawdown > 8% in 20 days | severe: >15%, moderate: >10% |
| RALLY | Max gain > 10% in 20 days | severe: >20%, moderate: >15% |
| VOL_SPIKE | RV percentile > 95% (252d lookback) | severe: >99%, moderate: >97% |
| LIQUIDITY_DRY | Volume percentile < 10% for 10+ days | severe: <5%, moderate: <8% |
| REGIME_SHIFT | CUSUM > 5.0, mean shift > 50bp/day | severe: >150bp, moderate: >100bp |

**Key property**: These definitions are versioned (`v1.0.0`) and fixed before
any model validation. They don't reference specific historical episodes.

### 2. Independent Event Detection

The `EventDetector` class detects events using **only**:
- Daily market returns (for CRASH, RALLY, VOL_SPIKE, REGIME_SHIFT)
- Daily market volume (for LIQUIDITY_DRY)

It does **NOT** use:
- JEPA embeddings or anomaly scores
- Any model output
- Any narrative/historical knowledge

### 3. Blind Validation Protocol

```
Step 1: Detect events from raw data (independent of model)
Step 2: Run timing model with FROZEN thresholds
Step 3: Compare model outputs vs independently-detected events
Step 4: Measure: detection rate, detection delay, false positive rate
```

The critical property: **thresholds are frozen before seeing event labels**.

## Usage

### Step 1: List pre-registered definitions
```bash
python tools/backtest/event_archive.py list-definitions
```

### Step 2: Build event archive from raw market data
```bash
python tools/backtest/event_archive.py build \
    --returns market_returns.parquet \
    --volume market_volume.parquet \
    --output event_archive.json
```

### Step 3: Run blind validation
```python
from tools.backtest.event_archive import EventDetector, run_blind_validation

# Detect events independently
detector = EventDetector()
events = detector.detect_all(market_returns, market_volume)

# Run model with frozen thresholds
model_results = run_timing_experiment(daily_signals, frozen_machine)

# Blind validation
validation = run_blind_validation(events, model_results)

# Metrics:
# - Detection rate: % of events where model flagged STRESS/CRISIS
# - Detection delay: days from event start to first model flag
# - False positive rate: STRESS/CRISIS days outside event windows
```

## Validation Metrics

| Metric | What It Measures | Good Value |
|---|---|---|
| Detection Rate | % of independent events correctly flagged | > 70% |
| Detection Delay | Days from event start to model flag | < 5 days |
| False Positive Rate | STRESS/CRISIS days outside events | < 20% |
| Severity Ordering | Do severe events get higher stress scores? | Monotonic |

## What This Framework Prevents

1. **Hindsight bias**: Event definitions are pre-registered, not fitted to known episodes
2. **Circular validation**: Events are detected independently of model outputs
3. **Threshold tuning on test data**: Thresholds are frozen before validation
4. **Narrative-driven labels**: Events are quantitative, not subjective

## What This Framework Does NOT Solve

1. **Definition bias**: The choice of quantitative thresholds (8% drawdown, 95th percentile)
   is still a human choice. Different definitions → different events.
2. **Data snooping**: If we try many definition versions and pick the best,
   we reintroduce bias. Version control and pre-registration mitigate this.
3. **Regime dependence**: Events detected in 2021 may not represent 2024 market
   structure. The framework detects events; interpretation requires context.

## Recommended Workflow

```
1. Define event types and thresholds (pre-registration)
2. Build event archive from raw data (independent detection)
3. Freeze model thresholds (IS data only)
4. Run blind validation (OOS data)
5. Report: detection rate, delay, false positives
6. IF results are poor → revise definitions → increment version → repeat
   ( BUT: document all versions, don't cherry-pick )
```
