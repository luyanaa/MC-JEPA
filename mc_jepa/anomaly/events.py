"""Event clustering and self-supervised labeling from anomaly scores.

Raw anomaly scores fire every minute during a single shock. This module:
  1. Clusters consecutive anomalous minutes into single events (dedup)
  2. Classifies events by type (price jump, volume shock, etc.)
  3. Labels the post-event evolution path (continuation, reversal, etc.)
  4. Constructs self-supervised training samples for the event prediction head

Event types (initial screening thresholds — must be calibrated per market):
  Price Jump    — return > 4x robust std of historical same-scale returns
  Volume Shock  — volume > 5x historical median at same time-of-day
  Volatility Burst — short-window RV > 99th percentile of historical distribution
  Liquidity Shock  — price change per unit volume > 99th percentile
  Decorrelation    — |market residual| > dynamic threshold
  Market Shock     — many stocks anomalous simultaneously
  Recovery         — post-anomaly liquidity and price normalization

Post-event path labels (for the event prediction head P(k | z_t, A_t, m_t)):
  continuation — trend persists in the same direction
  repricing    — new equilibrium at a different level
  recovery     — mean reversion toward pre-event level
  reversal     — overreaction followed by opposite move
  unresolved   — no clear pattern within the observation window
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd


class EventType(Enum):
    PRICE_JUMP = "price_jump"
    VOLUME_SHOCK = "volume_shock"
    VOLATILITY_BURST = "volatility_burst"
    LIQUIDITY_SHOCK = "liquidity_shock"
    DECORRELATION = "decorrelation"
    MARKET_SHOCK = "market_shock"
    RECOVERY = "recovery"


class EventPath(Enum):
    """Post-event evolution path (the prediction target k)."""

    CONTINUATION = "continuation"
    REPRICING = "repricing"
    RECOVERY = "recovery"
    REVERSAL = "reversal"
    UNRESOLVED = "unresolved"


@dataclass
class Event:
    """A single clustered anomaly event."""

    event_id: str
    symbol: str
    event_type: EventType
    start_timestamp: int
    end_timestamp: int
    peak_timestamp: int
    peak_score: float
    direction: int               # +1 (up), -1 (down), 0 (neutral)
    n_bars: int = 1
    metadata: dict = field(default_factory=dict)

    # Post-event labels (filled by label_event_path)
    path_label: EventPath | None = None
    forward_return_5m: float = 0.0
    forward_return_30m: float = 0.0
    forward_return_60m: float = 0.0
    forward_return_240m: float = 0.0
    max_favorable_excursion: float = 0.0   # MFE
    max_adverse_excursion: float = 0.0      # MAE
    volatility_after: float = 0.0
    recovery_time_bars: int = -1             # bars until price recovers, -1 = never


@dataclass
class EventClusterConfig:
    """Configuration for event detection and clustering."""

    # Detection thresholds (first-round candidates — calibrate per market!)
    price_jump_robust_std_mult: float = 4.0
    volume_shock_median_mult: float = 5.0
    volatility_burst_percentile: float = 0.99
    liquidity_shock_percentile: float = 0.99
    decorrelation_threshold: float = 3.0   # robust z-score

    # Clustering parameters
    cluster_gap_bars: int = 10             # max gap between bars in same cluster
    cluster_max_duration_bars: int = 60    # max cluster duration

    # Labeling parameters
    label_horizons: tuple[int, ...] = (5, 30, 60, 240)  # forward windows in bars
    recovery_threshold: float = 0.5        # fraction of initial move recovered
    continuation_threshold: float = 0.3    # fraction of initial move extended
    reversal_threshold: float = 0.5        # fraction of opposite move


def detect_point_anomalies(
    df: pd.DataFrame,
    config: EventClusterConfig | None = None,
    returns_col: str = "return_1m",
    volume_col: str = "volume",
    robust_zscore_col: str | None = None,
) -> pd.DataFrame:
    """Detect point-in-time anomalies from bar data.

    Args:
        df: DataFrame with [symbol, date_int, time_int, close, volume, ...].
            Must be sorted by symbol, date_int, time_int.
        config: detection configuration.
        returns_col: column name for 1-min returns (computed if absent).
        volume_col: column name for volume.
        robust_zscore_col: pre-computed robust z-score column (from calibration).

    Returns:
        DataFrame with added boolean columns for each anomaly type.
    """
    if config is None:
        config = EventClusterConfig()

    df = df.copy()

    # Compute returns if not present
    if returns_col not in df.columns:
        df[returns_col] = df.groupby("symbol")["close"].pct_change().fillna(0)

    # Compute rolling robust statistics per symbol
    for symbol, group in df.groupby("symbol"):
        idx = group.index
        rets = group[returns_col].to_numpy()
        vols = group[volume_col].to_numpy(dtype=float)

        # Rolling robust z-score for returns (price jump detection)
        window = 240
        robust_z = np.full(len(group), np.nan)
        for i in range(len(group)):
            lo = max(0, i - window)
            w = rets[lo:i]
            w = w[~np.isnan(w)]
            if len(w) >= 30:
                med = np.median(w)
                mad = np.median(np.abs(w - med))
                if mad > 1e-10:
                    robust_z[i] = (rets[i] - med) / (1.4826 * mad)

        df.loc[idx, "_return_robust_z"] = robust_z

        # Rolling median for volume
        vol_median = np.full(len(group), np.nan)
        for i in range(len(group)):
            lo = max(0, i - window)
            w = vols[lo:i]
            w = w[~np.isnan(w)]
            if len(w) >= 30:
                vol_median[i] = np.median(w)
        df.loc[idx, "_volume_median"] = vol_median

        # Realized volatility (rolling 5-bar)
        rv = np.full(len(group), np.nan)
        for i in range(5, len(group)):
            rv[i] = np.std(rets[i - 4:i + 1])
        df.loc[idx, "_rv_5m"] = rv

        # RV percentile
        rv_pct = np.full(len(group), np.nan)
        for i in range(len(group)):
            lo = max(0, i - 500)
            w = rv[lo:i]
            w = w[~np.isnan(w)]
            if len(w) >= 50:
                rv_pct[i] = (w < rv[i]).mean() if not np.isnan(rv[i]) else np.nan
        df.loc[idx, "_rv_percentile"] = rv_pct

        # Amihud illiquidity
        with np.errstate(divide="ignore", invalid="ignore"):
            illiq = np.abs(rets) / np.where(vols > 0, vols, np.nan)
        df.loc[idx, "_illiq"] = illiq

        illiq_pct = np.full(len(group), np.nan)
        for i in range(len(group)):
            lo = max(0, i - 500)
            w = illiq[lo:i]
            w = w[~np.isnan(w)]
            if len(w) >= 50 and not np.isnan(illiq[i]):
                illiq_pct[i] = (w < illiq[i]).mean()
        df.loc[idx, "_illiq_percentile"] = illiq_pct

    # Apply detection thresholds
    df["is_price_jump"] = (
        df["_return_robust_z"].abs() > config.price_jump_robust_std_mult
    )
    df["is_volume_shock"] = (
        df[volume_col] > config.volume_shock_median_mult * df["_volume_median"]
    )
    df["is_volatility_burst"] = (
        df["_rv_percentile"] > config.volatility_burst_percentile
    )
    df["is_liquidity_shock"] = (
        df["_illiq_percentile"] > config.liquidity_shock_percentile
    )

    # Direction of the move
    df["_direction"] = np.sign(df[returns_col])

    return df


def cluster_events(
    df: pd.DataFrame,
    config: EventClusterConfig | None = None,
    anomaly_cols: list[str] | None = None,
) -> list[Event]:
    """Cluster consecutive anomalous bars into single events.

    The same shock often produces tens of consecutive anomalous minutes.
    These must be merged into one event cluster to avoid overcounting.

    P0 fix (cluster_gap_bars was completely ineffective): the old loop
    closed the cluster on the FIRST non-anomaly bar, so the gap between
    consecutive anomaly bars could never exceed 1 and cluster_gap_bars=10
    was dead code. The new implementation first extracts ALL anomaly bar
    indices, then splits them into clusters where consecutive anomaly bars
    are at most ``cluster_gap_bars`` apart (positional bar count) and the
    total cluster span is at most ``cluster_max_duration_bars``. Normal
    bars interspersed between anomaly bars no longer fragment a cluster.

    Args:
        df: output of detect_point_anomalies().
        config: clustering configuration.
        anomaly_cols: boolean columns indicating anomaly types.

    Returns:
        List of Event objects.
    """
    if config is None:
        config = EventClusterConfig()
    if anomaly_cols is None:
        anomaly_cols = [
            "is_price_jump", "is_volume_shock",
            "is_volatility_burst", "is_liquidity_shock",
        ]

    events: list[Event] = []
    event_counter = 0

    for symbol, group in df.groupby("symbol"):
        group = group.sort_values(["date_int", "time_int"]).reset_index(drop=True)

        # Combine all anomaly flags
        any_anom = group[anomaly_cols].any(axis=1)

        # Determine primary anomaly type per bar (vectorized)
        def primary_type(row) -> EventType | None:
            if row["is_price_jump"]:
                return EventType.PRICE_JUMP
            if row["is_volume_shock"]:
                return EventType.VOLUME_SHOCK
            if row["is_volatility_burst"]:
                return EventType.VOLATILITY_BURST
            if row["is_liquidity_shock"]:
                return EventType.LIQUIDITY_SHOCK
            return None

        primary_types = group.apply(primary_type, axis=1)

        # P0 fix: extract ALL anomaly bar indices first, then split by gap.
        anom_indices = np.flatnonzero(any_anom.to_numpy())
        if len(anom_indices) == 0:
            continue

        # Split into clusters: consecutive anomaly bars at most
        # cluster_gap_bars apart, total span at most cluster_max_duration_bars.
        clusters: list[list[int]] = []
        current = [int(anom_indices[0])]
        for idx in anom_indices[1:]:
            idx = int(idx)
            gap = idx - current[-1]
            duration = idx - current[0]
            if gap <= config.cluster_gap_bars and duration <= config.cluster_max_duration_bars:
                current.append(idx)
            else:
                clusters.append(current)
                current = [idx]
        clusters.append(current)

        for bar_indices in clusters:
            types = [primary_types.iloc[i] for i in bar_indices]
            events.append(_finalize_cluster(
                group, bar_indices, types, symbol,
                event_counter, config,
            ))
            event_counter += 1

    return events


def _finalize_cluster(
    group: pd.DataFrame,
    bar_indices: list[int],
    types: list[EventType | None],
    symbol: str,
    event_id: int,
    config: EventClusterConfig,
) -> Event:
    """Create an Event from a cluster of anomalous bars."""
    # Filter out None types
    valid_types = [t for t in types if t is not None]
    primary_type = max(set(valid_types), key=valid_types.count) if valid_types else EventType.PRICE_JUMP

    first_idx = bar_indices[0]
    last_idx = bar_indices[-1]

    # Find peak bar (max absolute robust z-score)
    peak_idx = first_idx
    peak_score = 0.0
    for i in bar_indices:
        z = abs(group.iloc[i].get("_return_robust_z", 0.0))
        if not np.isnan(z) and z > peak_score:
            peak_score = z
            peak_idx = i

    start_ts = int(group.iloc[first_idx]["date_int"]) * 1_000_000 + int(group.iloc[first_idx]["time_int"])
    end_ts = int(group.iloc[last_idx]["date_int"]) * 1_000_000 + int(group.iloc[last_idx]["time_int"])
    peak_ts = int(group.iloc[peak_idx]["date_int"]) * 1_000_000 + int(group.iloc[peak_idx]["time_int"])

    direction = int(group.iloc[peak_idx].get("_direction", 0))

    return Event(
        event_id=f"{symbol}_{event_id}",
        symbol=symbol,
        event_type=primary_type,
        start_timestamp=start_ts,
        end_timestamp=end_ts,
        peak_timestamp=peak_ts,
        peak_score=float(peak_score),
        direction=direction,
        n_bars=len(bar_indices),
        metadata={
            "all_types": [t.value for t in valid_types],
            "start_idx": first_idx,
            "peak_idx": peak_idx,
            "end_idx": last_idx,
        },
    )


def label_event_paths(
    events: list[Event],
    bars_df: pd.DataFrame,
    config: EventClusterConfig | None = None,
) -> list[Event]:
    """Label each event with its post-event evolution path.

    This creates the self-supervised training targets for the event
    prediction head P(k | z_t, A_t, m_t).

    Args:
        events: list of clustered events.
        bars_df: raw bar data with [symbol, date_int, time_int, close, volume].
        config: labeling configuration.

    Returns:
        Events with path_label and forward-looking metrics filled in.
    """
    if config is None:
        config = EventClusterConfig()

    for event in events:
        symbol_bars = bars_df[bars_df["symbol"] == event.symbol].sort_values(
            ["date_int", "time_int"]
        ).reset_index(drop=True)

        if len(symbol_bars) == 0:
            event.path_label = EventPath.UNRESOLVED
            continue

        peak_idx = event.metadata.get("peak_idx", 0)
        if peak_idx >= len(symbol_bars):
            event.path_label = EventPath.UNRESOLVED
            continue

        peak_price = symbol_bars.iloc[peak_idx]["close"]
        direction = event.direction

        if peak_price <= 0 or direction == 0:
            event.path_label = EventPath.UNRESOLVED
            continue

        # P0 fix (Bug 3b): compute the initial move amplitude for
        # normalizing path-classification thresholds. The config thresholds
        # (continuation/reversal/recovery) are RATIOS relative to the initial
        # move, but the old code compared them against ABSOLUTE returns —
        # requiring >30% absolute gain in 240min for CONTINUATION, which
        # almost never triggers under A-share daily limits and pushed nearly
        # all events into UNRESOLVED.
        pre_idx = max(0, peak_idx - 20)
        pre_price = float(symbol_bars.iloc[pre_idx]["close"])
        if pre_price > 0:
            initial_move = abs(peak_price - pre_price) / pre_price
        else:
            initial_move = 0.0
        initial_move = max(initial_move, 1e-3)  # floor to avoid division blowup
        event.metadata["initial_move"] = float(initial_move)
        event.metadata["pre_price"] = pre_price

        # Compute forward returns at each horizon
        for h in config.label_horizons:
            future_idx = peak_idx + h
            if future_idx < len(symbol_bars):
                future_price = symbol_bars.iloc[future_idx]["close"]
                fwd_ret = (future_price - peak_price) / peak_price
                # Direction-adjusted return
                adj_ret = fwd_ret * direction
                setattr(event, f"forward_return_{h}m", float(adj_ret))

        # Compute MFE / MAE over the longest horizon
        max_h = max(config.label_horizons)
        future_window = symbol_bars.iloc[peak_idx + 1:peak_idx + 1 + max_h]
        if len(future_window) > 0:
            prices = future_window["close"].to_numpy()
            returns_from_peak = (prices - peak_price) / peak_price * direction
            event.max_favorable_excursion = float(np.max(returns_from_peak))
            event.max_adverse_excursion = float(np.min(returns_from_peak))

        # Classify the path
        event.path_label = _classify_path(event, config)

        # Estimate recovery time
        event.recovery_time_bars = _estimate_recovery_time(
            symbol_bars, peak_idx, peak_price, direction, config
        )

        # Post-event volatility
        future_window = symbol_bars.iloc[peak_idx + 1:peak_idx + 1 + 30]
        if len(future_window) > 5:
            rets = future_window["close"].pct_change().dropna()
            event.volatility_after = float(rets.std())

    return events


def _classify_path(event: Event, config: EventClusterConfig) -> EventPath:
    """Classify the post-event path into one of the 5 categories.

    P0 fix (Bug 3b — threshold unit error): all thresholds are RATIOS
    relative to the initial move amplitude. The old code compared them
    against ABSOLUTE direction-adjusted returns (e.g. requiring final_ret
    > 0.3 = +30% in 240 minutes for CONTINUATION), which is unreachable
    under A-share daily price limits and pushed nearly all events into
    UNRESOLVED.

    Normalized ratio r = final_ret / initial_move, where final_ret is
    direction-adjusted (positive = same direction as the initial event):
      r > 0            move extended beyond the peak in the event direction
      r = 0            price unchanged from peak
      r = -1           price fully back at the pre-event level
      r < -1           price crossed to the opposite side of pre-event level

    Classification (all 5 labels reachable at normal A-share 1-5% moves):
      CONTINUATION  r > continuation_threshold (0.3) with immediate
                    follow-through (r5 > 0)
      REPRICING     0 < r <= continuation_threshold — held near the peak,
                    new equilibrium at a moderately different level
      RECOVERY      -1 < r <= -recovery_threshold (-0.5) — gave back at
                    least half the initial move, reverting toward pre-event
      REVERSAL      r <= -1 — crossed the pre-event level to the opposite
                    side (overreaction followed by opposite move)
      UNRESOLVED    -recovery_threshold < r <= 0 (indecisive give-back)
                    or no forward data
    """
    r5 = event.forward_return_5m
    r30 = event.forward_return_30m
    r60 = event.forward_return_60m
    r240 = event.forward_return_240m

    # Use the longest available horizon for classification
    final_ret = r240 if r240 != 0.0 else (r60 if r60 != 0.0 else r30)

    initial_move = event.metadata.get("initial_move", 0.0)
    if final_ret == 0.0 or initial_move <= 0.0:
        return EventPath.UNRESOLVED

    r = final_ret / initial_move

    # Continuation: extended beyond the peak in the event direction
    if r > config.continuation_threshold and r5 > 0:
        return EventPath.CONTINUATION

    # Reversal: crossed the pre-event level to the opposite side.
    # r <= -1 means the give-back exceeds 100% of the initial move.
    if r <= -1.0:
        return EventPath.REVERSAL

    # Recovery: gave back at least recovery_threshold of the initial move
    # but did NOT cross the pre-event level.
    if r <= -config.recovery_threshold:
        return EventPath.RECOVERY

    # Repricing: held near the peak — new equilibrium at a different level
    if r > 0:
        return EventPath.REPRICING

    # Indecisive: small give-back (-recovery_threshold < r <= 0)
    return EventPath.UNRESOLVED


def _estimate_recovery_time(
    symbol_bars: pd.DataFrame,
    peak_idx: int,
    peak_price: float,
    direction: int,
    config: EventClusterConfig,
) -> int:
    """Estimate how many bars until the price recovers to pre-event levels."""
    # Find pre-event price (20 bars before peak)
    pre_idx = max(0, peak_idx - 20)
    pre_price = symbol_bars.iloc[pre_idx]["close"]

    if pre_price <= 0:
        return -1

    # Recovery = price returns to within recovery_threshold of pre-event level
    target = pre_price + (peak_price - pre_price) * (1 - config.recovery_threshold)

    max_search = min(len(symbol_bars), peak_idx + 240)
    for i in range(peak_idx + 1, max_search):
        price = symbol_bars.iloc[i]["close"]
        if direction > 0 and price <= target:
            return i - peak_idx
        if direction < 0 and price >= target:
            return i - peak_idx

    return -1  # never recovered within window


def events_to_dataframe(events: list[Event]) -> pd.DataFrame:
    """Convert a list of Events to a DataFrame for analysis."""
    rows = []
    for e in events:
        row = {
            "event_id": e.event_id,
            "symbol": e.symbol,
            "event_type": e.event_type.value,
            "start_timestamp": e.start_timestamp,
            "end_timestamp": e.end_timestamp,
            "peak_timestamp": e.peak_timestamp,
            "peak_score": e.peak_score,
            "direction": e.direction,
            "n_bars": e.n_bars,
            "path_label": e.path_label.value if e.path_label else None,
            "forward_return_5m": e.forward_return_5m,
            "forward_return_30m": e.forward_return_30m,
            "forward_return_60m": e.forward_return_60m,
            "forward_return_240m": e.forward_return_240m,
            "max_favorable_excursion": e.max_favorable_excursion,
            "max_adverse_excursion": e.max_adverse_excursion,
            "volatility_after": e.volatility_after,
            "recovery_time_bars": e.recovery_time_bars,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def build_event_dataset(
    bars_df: pd.DataFrame,
    config: EventClusterConfig | None = None,
    min_events_per_type: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end event dataset construction.

    Args:
        bars_df: raw 1-min bars with [symbol, date_int, time_int, open, high, low, close, volume].
        config: event detection and clustering configuration.
        min_events_per_type: minimum events required per type for inclusion.

    Returns:
        (events_df, labeled_bars_df) — event table and bars with anomaly flags.
    """
    if config is None:
        config = EventClusterConfig()

    # Step 1: Detect point anomalies
    labeled_bars = detect_point_anomalies(bars_df, config)

    # Step 2: Cluster into events
    events = cluster_events(labeled_bars, config)

    # Step 3: Label post-event paths
    events = label_event_paths(events, bars_df, config)

    # Step 4: Convert to DataFrame
    events_df = events_to_dataframe(events)

    # Step 5: Filter types with insufficient samples
    if len(events_df) > 0:
        type_counts = events_df["event_type"].value_counts()
        valid_types = type_counts[type_counts >= min_events_per_type].index
        events_df = events_df[events_df["event_type"].isin(valid_types)]

    return events_df, labeled_bars
