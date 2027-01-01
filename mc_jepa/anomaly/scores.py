"""Multi-dimensional anomaly vector computation.

Instead of a single anomaly score, we compute a vector of distinct anomaly
dimensions. Each dimension captures a different type of market surprise and
should NOT be collapsed into a single "trade signal."

JEPA condition decomposition (v2 — corrected semantics):

    e_U = u - û_U          unconditional error vector
    d   = û_C - û_U        condition correction vector

    A^U = ||e_U||^2 / D                       unconditional error
    A^C = ||e_U - d||^2 / D                   conditional (residual) error
    A^U - A^C = (2 e_U^T d - ||d||^2) / D    condition gain (signed)

    M         = ||d||^2 / D                   condition magnitude
    Alignment = e_U^T d / (||e_U|| ||d|| + ε) direction consistency
    Gain      = A^U - A^C                     total error improvement
    Degradation = max(A^C - A^U, 0)           condition made things worse

CRITICAL SEMANTIC NOTE (v2 correction):
    A^U - A^C  is the error REDUCTION from adding market condition.
               High value = market condition EXPLAINS the move (common shock).
               NOT idiosyncratic anomaly.
    A^C        is the RESIDUAL error after conditioning.
               High value = UNEXPLAINED error (true idiosyncratic candidate).
               NOT market surprise.

    The v1 code had these two semantics INVERTED. This was fixed in v2.

Reference framework:
    anomaly = {
        "price_surprise": ...,
        "volume_surprise": ...,
        "volatility_surprise": ...,
        "market_surprise": ...,
        "sector_surprise": ...,
        "idiosyncratic_surprise": ...,
        "liquidity_surprise": ...,
        "embedding_ood": ...,
        "execution_surprise": ...,
        "data_quality": ...,
    }
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from mc_jepa.anomaly.statistical import (
    rolling_median_mad,
    mahalanobis_distance,
    pca_residual,
    extreme_value_threshold,
)

_EPS = 1e-10


@dataclass
class AnomalyVector:
    """Multi-dimensional anomaly representation for one (stock, timestamp).

    Each field is a normalized score where higher = more anomalous.
    Scores are calibrated per-group (session, liquidity tier) before comparison.
    """

    # --- JEPA-based scores (from export_anomaly_scores.py) ---
    # Core error measures
    unconditional_error: float = 0.0   # A^U = ||u - û_U||^2 / D
    conditional_error: float = 0.0     # A^C = ||u - û_C||^2 / D (residual after conditioning)

    # Condition decomposition (v2)
    condition_gain: float = 0.0        # A^U - A^C (signed): error reduction from condition
    condition_explained: float = 0.0   # (A^U - A^C) / max(A^U, ε): share of error explained
    positive_condition_gain: float = 0.0  # max(A^U - A^C, 0): condition helped
    condition_degradation: float = 0.0    # max(A^C - A^U, 0): condition hurt
    condition_magnitude: float = 0.0      # M = ||d||^2 / D: size of condition correction
    condition_alignment: float = 0.0      # cos(e_U, d): direction consistency [-1, 1]

    # Legacy aliases (deprecated — use the fields above)
    price_surprise: float = 0.0        # DEPRECATED: alias for unconditional_error
    market_surprise: float = 0.0       # DEPRECATED: was incorrectly A^C; use conditional_error
    idiosyncratic_surprise: float = 0.0  # DEPRECATED: was incorrectly A^U-A^C; use conditional_error

    # --- Statistical baseline scores ---
    volume_surprise: float = 0.0       # robust z-score of volume vs rolling MAD
    volatility_surprise: float = 0.0   # robust z-score of realized vol vs rolling MAD
    liquidity_surprise: float = 0.0    # price impact per unit volume vs historical
    embedding_ood: float = 0.0         # Mahalanobis distance in z-space
    pca_residual_score: float = 0.0    # PCA reconstruction residual norm

    # --- Cross-sectional scores ---
    sector_surprise: float = 0.0       # deviation from sector mean
    correlation_break: float = 0.0     # deviation from expected market beta * market move

    # --- Separate module scores (NEVER mixed into trading signals) ---
    data_quality: float = 0.0          # from data_quality.py — exclude if high
    execution_surprise: float = 0.0    # from execution.py — own fills only

    # --- Metadata ---
    symbol: str = ""
    timestamp: int = 0
    session: str = ""                  # "morning" | "afternoon"
    liquidity_tier: str = ""           # "high" | "mid" | "low"

    def to_dict(self) -> dict:
        return asdict(self)

    def microstructure_scores(self) -> dict[str, float]:
        """Return only the microstructure anomaly scores (excludes data/execution)."""
        return {
            "unconditional_error": self.unconditional_error,
            "conditional_error": self.conditional_error,
            "condition_gain": self.condition_gain,
            "condition_explained": self.condition_explained,
            "condition_degradation": self.condition_degradation,
            "condition_magnitude": self.condition_magnitude,
            "condition_alignment": self.condition_alignment,
            "volume_surprise": self.volume_surprise,
            "volatility_surprise": self.volatility_surprise,
            "sector_surprise": self.sector_surprise,
            "liquidity_surprise": self.liquidity_surprise,
            "embedding_ood": self.embedding_ood,
            "pca_residual_score": self.pca_residual_score,
            "correlation_break": self.correlation_break,
        }

    def is_data_usable(self, threshold: float = 0.3) -> bool:
        """Check if data quality is good enough to trust the other scores."""
        return self.data_quality < threshold

    def composite_score(self, weights: dict[str, float] | None = None) -> float:
        """Compute a weighted composite of microstructure scores.

        WARNING: This should be used cautiously. Different anomaly types have
        different implications — a volume spike with low price surprise suggests
        accumulation, while a price spike with low volume suggests a gap.
        Collapsing to one number loses this information.
        """
        if weights is None:
            weights = {
                "unconditional_error": 0.20,
                "conditional_error": 0.25,
                "condition_degradation": 0.10,
                "volume_surprise": 0.15,
                "volatility_surprise": 0.15,
                "liquidity_surprise": 0.10,
                "embedding_ood": 0.10,
                "correlation_break": 0.05,
            }
        scores = self.microstructure_scores()
        total = sum(weights.get(k, 0.0) * scores.get(k, 0.0) for k in weights)
        weight_sum = sum(weights.values())
        return total / weight_sum if weight_sum > 0 else 0.0


def compute_anomaly_vector(
    *,
    # JEPA scores (from export_anomaly_scores.py output)
    jepa_a_u: float = 0.0,
    jepa_a_c: float = 0.0,
    # Condition decomposition (v2 — from export tool)
    jepa_condition_magnitude: float = 0.0,
    jepa_condition_alignment: float = 0.0,
    # Raw bar data for statistical baselines
    returns: np.ndarray | None = None,
    volumes: np.ndarray | None = None,
    closes: np.ndarray | None = None,
    # Embedding for OOD detection
    embedding: np.ndarray | None = None,
    embedding_reference: np.ndarray | None = None,
    # Cross-sectional context
    sector_returns: np.ndarray | None = None,
    market_return: float = 0.0,
    expected_beta: float = 1.0,
    # Data quality (from data_quality.py)
    data_quality_score: float = 0.0,
    # Metadata
    symbol: str = "",
    timestamp: int = 0,
    session: str = "",
    liquidity_tier: str = "",
    # Calibration parameters
    volume_window: int = 240,
    vol_window: int = 60,
) -> AnomalyVector:
    """Compute the full multi-dimensional anomaly vector.

    Args:
        jepa_a_u: Unconditional JEPA prediction error ||u - û^U||^2 / D.
        jepa_a_c: Conditional JEPA prediction error ||u - û^C||^2 / D.
        jepa_condition_magnitude: M = ||û^C - û^U||^2 / D (condition correction size).
        jepa_condition_alignment: cos(e_U, d) in [-1, 1] (direction consistency).
        returns: array of recent 1-min returns for statistical baselines.
        volumes: array of recent 1-min volumes.
        closes: array of recent 1-min closes.
        embedding: current z_i embedding [D].
        embedding_reference: reference embeddings [M, D] for Mahalanobis.
        sector_returns: recent sector mean returns for relative analysis.
        market_return: current market return for correlation break detection.
        expected_beta: stock's expected beta to the market.
        data_quality_score: from assess_data_quality() — kept separate.
        symbol, timestamp, session, liquidity_tier: metadata.
        volume_window: rolling window for volume baseline.
        vol_window: rolling window for volatility baseline.

    Returns:
        AnomalyVector with all dimensions computed.
    """
    vec = AnomalyVector(
        symbol=symbol,
        timestamp=timestamp,
        session=session,
        liquidity_tier=liquidity_tier,
        data_quality=data_quality_score,
    )

    # --- JEPA-based scores (v2 corrected semantics) ---
    a_u = float(jepa_a_u)
    a_c = float(jepa_a_c)

    vec.unconditional_error = a_u
    vec.conditional_error = a_c

    # Condition gain: A^U - A^C (signed)
    #   Positive = condition REDUCED error (market explains the move)
    #   Negative = condition INCREASED error (condition made things worse)
    condition_gain = a_u - a_c
    vec.condition_gain = condition_gain
    vec.positive_condition_gain = max(condition_gain, 0.0)
    vec.condition_degradation = max(-condition_gain, 0.0)

    # Condition explained share: (A^U - A^C) / max(A^U, eps)
    #   Can be negative when condition degrades performance
    if a_u > _EPS:
        vec.condition_explained = condition_gain / a_u
    else:
        vec.condition_explained = 0.0

    # Condition magnitude and alignment (from export tool)
    vec.condition_magnitude = float(jepa_condition_magnitude)
    vec.condition_alignment = float(jepa_condition_alignment)

    # Legacy aliases (deprecated)
    vec.price_surprise = a_u
    vec.market_surprise = a_c  # NOTE: v1 incorrectly used this as "market"; it's residual error
    vec.idiosyncratic_surprise = a_c  # NOTE: v1 incorrectly used A^U-A^C; true idio candidate is A^C

    # --- Volume surprise (rolling MAD) ---
    if volumes is not None and len(volumes) > 10:
        vol_stats = rolling_median_mad(volumes, window=volume_window, min_periods=30)
        if not np.isnan(vol_stats.median[-1]):
            z = vol_stats.robust_zscore(volumes[-1:])
            vec.volume_surprise = float(max(0.0, float(z[0]) if len(z) > 0 else 0.0))

    # --- Volatility surprise (rolling MAD on |returns|) ---
    if returns is not None and len(returns) > 10:
        abs_returns = np.abs(returns)
        vol_stats = rolling_median_mad(abs_returns, window=vol_window, min_periods=20)
        if not np.isnan(vol_stats.median[-1]):
            z = vol_stats.robust_zscore(abs_returns[-1:])
            vec.volatility_surprise = float(max(0.0, float(z[0]) if len(z) > 0 else 0.0))

    # --- Liquidity surprise (price impact per unit volume) ---
    if returns is not None and volumes is not None and len(returns) == len(volumes):
        # Amihud illiquidity: |return| / volume
        with np.errstate(divide="ignore", invalid="ignore"):
            illiq = np.abs(returns) / np.where(volumes > 0, volumes, np.nan)
        illiq = illiq[~np.isnan(illiq)]
        if len(illiq) > 10:
            illiq_stats = rolling_median_mad(illiq, window=vol_window, min_periods=20)
            if not np.isnan(illiq_stats.median[-1]) and not np.isnan(illiq[-1]):
                z = illiq_stats.robust_zscore(illiq[-1:])
                vec.liquidity_surprise = float(max(0.0, float(z[0]) if len(z) > 0 else 0.0))

    # --- Embedding OOD (Mahalanobis) ---
    if embedding is not None and embedding_reference is not None:
        emb_2d = embedding.reshape(1, -1)
        dist = mahalanobis_distance(emb_2d, embedding_reference)
        vec.embedding_ood = float(dist[0])

    # --- PCA residual ---
    if embedding is not None and embedding_reference is not None:
        emb_2d = embedding.reshape(1, -1)
        residual_norms, _ = pca_residual(emb_2d, embedding_reference)
        vec.pca_residual_score = float(residual_norms[0])

    # --- Correlation break ---
    if returns is not None and len(returns) > 0:
        actual_return = returns[-1]
        expected_return = expected_beta * market_return
        vec.correlation_break = float(abs(actual_return - expected_return))

    # --- Sector surprise ---
    if sector_returns is not None and returns is not None and len(returns) > 0:
        sector_mean = np.mean(sector_returns[-5:]) if len(sector_returns) >= 5 else np.mean(sector_returns)
        vec.sector_surprise = float(abs(returns[-1] - sector_mean))

    return vec


def compute_anomaly_dataframe(
    jepa_scores_df: pd.DataFrame,
    bars_df: pd.DataFrame,
    embeddings: np.ndarray | None = None,
    embedding_dates: np.ndarray | None = None,
    embedding_symbols: np.ndarray | None = None,
    data_quality_df: pd.DataFrame | None = None,
    market_returns: pd.DataFrame | None = None,
    sector_returns_df: pd.DataFrame | None = None,
    volume_window: int = 240,
    vol_window: int = 60,
) -> pd.DataFrame:
    """Batch-compute anomaly vectors for a panel of stocks over time.

    P1 fixes (interface gaps from code audit):
      1. emb_lookup is keyed by (symbol, timestamp) — the old timestamp-only
         key let different stocks at the same timestamp overwrite each other.
         Requires ``embedding_symbols`` aligned with ``embeddings``.
      2. emb_ref is a PER-SYMBOL trailing window — the old code sliced the
         GLOBAL embeddings array by a single stock's local index i, mixing
         other stocks' embeddings into the reference.
      3. v2 fields (condition_magnitude, condition_alignment) are passed
         through from jepa_scores_df, and market_return / sector_returns
         context is wired in so correlation_break and sector_surprise are
         no longer identically zero.

    Args:
        jepa_scores_df: output of export_anomaly_scores.py with columns
            [symbol, date, time, horizon, a_u, a_c, condition_magnitude,
            condition_alignment, ...].
        bars_df: raw 1-min bars with [symbol, date_int, time_int, open, high, low, close, volume].
        embeddings: [N, D] array of z_i embeddings.
        embedding_dates: [N] array of (date_int * 1000000 + time_int).
        embedding_symbols: [N] array of symbol strings aligned with embeddings.
            REQUIRED when embeddings is provided (fix 1).
        data_quality_df: data_quality assessment with [symbol, date_int, overall_score].
        market_returns: DataFrame with [date_int, time_int, market_return] for
            correlation_break context.
        sector_returns_df: DataFrame with [symbol, date_int, time_int, sector_return].
        volume_window, vol_window: rolling window sizes.

    Returns:
        DataFrame with one row per (symbol, timestamp) and all anomaly dimensions as columns.
    """
    rows = []

    # Build embedding lookup keyed by (symbol, timestamp) — P1 fix 1.
    # Also build per-symbol embedding lists for correct trailing reference — fix 2.
    emb_lookup: dict[tuple[str, int], np.ndarray] = {}
    emb_by_symbol: dict[str, list[tuple[int, np.ndarray]]] = {}
    if embeddings is not None and embedding_dates is not None:
        if embedding_symbols is None:
            raise ValueError(
                "embedding_symbols is required when embeddings is provided "
                "(timestamp-only keys collide across stocks)."
            )
        for i, dt in enumerate(embedding_dates):
            sym = str(embedding_symbols[i])
            key = (sym, int(dt))
            emb_lookup[key] = embeddings[i]
            emb_by_symbol.setdefault(sym, []).append((int(dt), embeddings[i]))
        # Sort each symbol's embeddings by timestamp for trailing windows
        for sym in emb_by_symbol:
            emb_by_symbol[sym].sort(key=lambda x: x[0])

    # Build data quality lookup
    dq_lookup = {}
    if data_quality_df is not None:
        for row in data_quality_df.itertuples():
            dq_lookup[(row.symbol, row.date_int)] = row.overall_score

    # Build market return lookup: (date_int, time_int) -> market_return
    market_ret_lookup: dict[tuple[int, int], float] = {}
    if market_returns is not None:
        for row in market_returns.itertuples():
            market_ret_lookup[(int(row.date_int), int(row.time_int))] = float(row.market_return)

    # Build sector return lookup: (symbol, date_int, time_int) -> sector_return
    sector_ret_lookup: dict[tuple[str, int, int], float] = {}
    if sector_returns_df is not None:
        for row in sector_returns_df.itertuples():
            sector_ret_lookup[(str(row.symbol), int(row.date_int), int(row.time_int))] = float(row.sector_return)

    # Group bars by symbol for efficient rolling computation
    for symbol, symbol_bars in bars_df.groupby("symbol"):
        symbol = str(symbol)
        symbol_bars = symbol_bars.sort_values(["date_int", "time_int"]).reset_index(drop=True)
        returns = symbol_bars["close"].pct_change().fillna(0).to_numpy()
        volumes = symbol_bars["volume"].to_numpy(dtype=float)
        closes = symbol_bars["close"].to_numpy(dtype=float)
        timestamps = (symbol_bars["date_int"].to_numpy() * 1_000_000
                       + symbol_bars["time_int"].to_numpy())

        # Per-symbol embedding history (P1 fix 2) — list of (ts, emb) sorted by ts
        sym_emb_history = emb_by_symbol.get(symbol, [])

        # Get JEPA scores for this symbol
        symbol_jepa = jepa_scores_df[jepa_scores_df["symbol"] == symbol]

        for i in range(len(symbol_bars)):
            ts = int(timestamps[i])
            date_int = int(symbol_bars.iloc[i]["date_int"])
            time_int = int(symbol_bars.iloc[i]["time_int"])

            # Determine session
            hour = time_int // 10000
            session = "morning" if hour < 12 else "afternoon"

            # Look up JEPA scores (use the finest horizon available),
            # including v2 condition decomposition fields (P1 fix 3).
            a_u, a_c = 0.0, 0.0
            cond_mag, cond_align = 0.0, 0.0
            if len(symbol_jepa) > 0:
                ts_jepa = symbol_jepa[
                    (symbol_jepa["date"] * 1_000_000 + symbol_jepa["time"]) == ts
                ]
                if len(ts_jepa) > 0:
                    best = ts_jepa.loc[ts_jepa["horizon"].idxmin()]
                    a_u = float(best["a_u"])
                    a_c = float(best["a_c"])
                    cond_mag = float(best.get("condition_magnitude", 0.0))
                    cond_align = float(best.get("condition_alignment", 0.0))

            # Look up embedding by (symbol, timestamp) — P1 fix 1
            emb = emb_lookup.get((symbol, ts))
            emb_ref = None
            if emb is not None and sym_emb_history:
                # P1 fix 2: trailing reference from THIS symbol's own history
                # (bars strictly before ts), not a global-array slice.
                prior = [e for (t, e) in sym_emb_history if t < ts]
                if len(prior) > 50:
                    emb_ref = np.stack(prior[-500:])
                elif len(prior) > 1:
                    emb_ref = np.stack(prior)

            # Look up data quality
            dq_score = dq_lookup.get((symbol, date_int), 0.0)

            # Market / sector context (P1 fix 3) — was never wired in,
            # leaving correlation_break and sector_surprise identically zero.
            market_ret = market_ret_lookup.get((date_int, time_int), 0.0)
            sector_ret = sector_ret_lookup.get((symbol, date_int, time_int))
            sector_ret_arr = np.array([sector_ret]) if sector_ret is not None else None

            # Compute trailing window slices (include current bar; the robust
            # z-score of the last element is computed against the rolling
            # window — median/MAD are robust to single-point inclusion).
            lo = max(0, i - volume_window)
            window_returns = returns[lo:i + 1]
            window_volumes = volumes[lo:i + 1]

            vec = compute_anomaly_vector(
                jepa_a_u=a_u,
                jepa_a_c=a_c,
                jepa_condition_magnitude=cond_mag,
                jepa_condition_alignment=cond_align,
                returns=window_returns,
                volumes=window_volumes,
                closes=closes[lo:i + 1],
                embedding=emb,
                embedding_reference=emb_ref,
                market_return=market_ret,
                sector_returns=sector_ret_arr,
                data_quality_score=dq_score,
                symbol=symbol,
                timestamp=ts,
                session=session,
                volume_window=volume_window,
                vol_window=vol_window,
            )
            rows.append(vec.to_dict())

    return pd.DataFrame(rows)
