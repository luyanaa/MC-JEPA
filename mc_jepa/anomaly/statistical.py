"""Statistical baseline anomaly detection methods.

These complement JEPA prediction errors with model-free statistical baselines.
All methods are designed for streaming/online use on 1-min bars.

Methods:
  - Rolling Median / MAD    — robust baseline for heavy-tailed financial data
  - Mahalanobis Distance    — multivariate outlier detection in embedding space
  - PCA Residual           — detection of moves orthogonal to main factors
  - Extreme Value Theory   — tail-aware threshold (GPD fit)
  - Isolation Forest       — nonlinear anomaly baseline (sklearn wrapper)
  - Online Change Point    — persistent regime shift detection (CUSUM/BOCPD)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RollingStats:
    """Rolling window statistics for robust z-score computation."""

    window: int
    median: np.ndarray
    mad: np.ndarray          # Median Absolute Deviation
    mean: np.ndarray
    std: np.ndarray
    count: np.ndarray

    def robust_zscore(self, x: np.ndarray) -> np.ndarray:
        """Compute robust z-score: (x - median) / (1.4826 * MAD)."""
        scale = 1.4826 * self.mad
        scale = np.where(scale < 1e-10, self.std + 1e-10, scale)
        return (x - self.median) / scale


def rolling_median_mad(
    x: np.ndarray,
    window: int = 240,
    min_periods: int = 60,
) -> RollingStats:
    """Compute rolling median and MAD for robust anomaly detection.

    Args:
        x: 1-D array of values (e.g., 1-min returns, volumes).
        window: rolling window size in bars.
        min_periods: minimum observations required to compute stats.

    Returns:
        RollingStats with median, MAD, mean, std per position.
    """
    n = len(x)
    median = np.full(n, np.nan)
    mad = np.full(n, np.nan)
    mean = np.full(n, np.nan)
    std = np.full(n, np.nan)
    count = np.zeros(n, dtype=int)

    for i in range(n):
        lo = max(0, i - window + 1)
        window_x = x[lo:i + 1]
        window_x = window_x[~np.isnan(window_x)]
        count[i] = len(window_x)
        if len(window_x) >= min_periods:
            med = np.median(window_x)
            median[i] = med
            mad[i] = np.median(np.abs(window_x - med))
            mean[i] = np.mean(window_x)
            std[i] = np.std(window_x, ddof=1) if len(window_x) > 1 else 0.0

    return RollingStats(window=window, median=median, mad=mad, mean=mean, std=std, count=count)


def rolling_median_mad_by_group(
    x: np.ndarray,
    groups: np.ndarray,
    window: int = 240,
    min_periods: int = 60,
) -> dict[object, RollingStats]:
    """Compute rolling stats separately per group (e.g., time-of-day, liquidity tier).

    Critical because opening-auction volatility differs fundamentally from
    mid-day levels — a single global threshold would flag every open as anomalous.
    """
    result = {}
    for g in np.unique(groups):
        mask = groups == g
        result[g] = rolling_median_mad(x[mask], window=window, min_periods=min_periods)
    return result


def mahalanobis_distance(
    x: np.ndarray,
    reference: np.ndarray,
    shrinkage: float = 0.1,
) -> np.ndarray:
    """Compute Mahalanobis distance of each row of x from the reference distribution.

    Used for embedding-space OOD detection: how far is z_i from the typical
    embedding distribution?

    Args:
        x: [N, D] query points.
        reference: [M, D] reference distribution (e.g., trailing window of embeddings).
        shrinkage: Ledoit-Wolf style shrinkage toward diagonal for stability.

    Returns:
        [N] Mahalanobis distances.
    """
    ref_mean = reference.mean(axis=0)
    ref_cov = np.cov(reference.T)

    # Shrinkage toward diagonal for numerical stability
    d = ref_cov.shape[0]
    ref_cov = (1 - shrinkage) * ref_cov + shrinkage * np.diag(np.diag(ref_cov))
    ref_cov += 1e-6 * np.eye(d)

    diff = x - ref_mean
    inv_cov = np.linalg.inv(ref_cov)
    dist = np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))
    return dist


def pca_residual(
    x: np.ndarray,
    reference: np.ndarray,
    n_components: int | None = None,
    variance_threshold: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PCA reconstruction residual as an anomaly score.

    Measures how much of x lies orthogonal to the main factors learned from
    the reference distribution. Large residual = movement in non-mainstream
    factor directions.

    Args:
        x: [N, D] query points.
        reference: [M, D] reference distribution.
        n_components: number of PCA components (None = auto from variance_threshold).
        variance_threshold: cumulative variance to retain if n_components is None.

    Returns:
        (residual_norms [N], n_components_used)
    """
    ref_mean = reference.mean(axis=0)
    ref_centered = reference - ref_mean

    # SVD-based PCA
    U, S, Vt = np.linalg.svd(ref_centered, full_matrices=False)
    explained_var = S ** 2 / (len(reference) - 1)
    cum_var = np.cumsum(explained_var) / explained_var.sum()

    if n_components is None:
        n_components = int(np.searchsorted(cum_var, variance_threshold) + 1)
    n_components = min(n_components, Vt.shape[0])

    components = Vt[:n_components]  # [K, D]

    # Project and reconstruct
    x_centered = x - ref_mean
    projected = x_centered @ components.T  # [N, K]
    reconstructed = projected @ components  # [N, D]
    residual = x_centered - reconstructed
    residual_norms = np.linalg.norm(residual, axis=1)

    return residual_norms, n_components


def cusum_change_point(
    x: np.ndarray,
    target_mean: float | None = None,
    threshold: float = 5.0,
    drift: float = 0.5,
) -> tuple[np.ndarray, list[int]]:
    """CUSUM-based online change point detection.

    Detects persistent shifts in the mean of a time series (regime changes).
    Unlike point anomaly scores, this accumulates evidence over time.

    Args:
        x: 1-D array of values.
        target_mean: reference mean (None = use expanding mean).
        threshold: CUSUM threshold for flagging a change.
        drift: allowed drift (slack) in the CUSUM.

    Returns:
        (cusum_values [N], change_point_indices)
    """
    n = len(x)
    cusum_pos = np.zeros(n)
    cusum_neg = np.zeros(n)
    change_points = []

    if target_mean is None:
        # Use expanding mean as reference
        cumsum = np.cumsum(x)
        target_mean_arr = cumsum / np.arange(1, n + 1)
    else:
        target_mean_arr = np.full(n, target_mean)

    for i in range(1, n):
        deviation = x[i] - target_mean_arr[i]
        cusum_pos[i] = max(0, cusum_pos[i - 1] + deviation - drift)
        cusum_neg[i] = max(0, cusum_neg[i - 1] - deviation - drift)

        if cusum_pos[i] > threshold or cusum_neg[i] > threshold:
            change_points.append(i)
            # Reset after detection
            cusum_pos[i] = 0
            cusum_neg[i] = 0

    cusum = np.maximum(cusum_pos, cusum_neg)
    return cusum, change_points


def extreme_value_threshold(
    x: np.ndarray,
    quantile: float = 0.95,
    threshold_percentile: float = 0.99,
) -> float:
    """Fit a Generalized Pareto Distribution to the tail and compute an extreme threshold.

    More principled than a fixed percentile for heavy-tailed financial data.
    Uses the peaks-over-threshold (POT) approach.

    Args:
        x: 1-D array of values (e.g., absolute returns).
        quantile: quantile above which to fit the GPD (the "threshold" u).
        threshold_percentile: desired exceedance probability for the returned threshold.

    Returns:
        Extreme value threshold.
    """
    from scipy import stats

    x = np.asarray(x)
    x = x[~np.isnan(x)]
    if len(x) < 30:
        return float(np.quantile(x, threshold_percentile))

    u = np.quantile(x, quantile)
    exceedances = x[x > u] - u

    if len(exceedances) < 10:
        return float(np.quantile(x, threshold_percentile))

    try:
        # Fit GPD to exceedances
        c, loc, scale = stats.genpareto.fit(exceedances, floc=0)
        # Compute the threshold for the desired exceedance probability
        n_total = len(x)
        n_exceed = len(exceedances)
        prob_exceed_u = n_exceed / n_total
        target_prob = 1 - threshold_percentile
        # P(X > x) = P(X > u) * P(X - u > x - u | X > u)
        # target_prob = prob_exceed_u * (1 - GPD_cdf(x - u))
        gpd_survival_prob = target_prob / prob_exceed_u
        if gpd_survival_prob >= 1.0:
            return float(u)
        x_threshold = u + stats.genpareto.ppf(1 - gpd_survival_prob, c, loc=loc, scale=scale)
        return float(x_threshold)
    except Exception:
        return float(np.quantile(x, threshold_percentile))


def isolation_forest_scores(
    x: np.ndarray,
    reference: np.ndarray | None = None,
    contamination: float = 0.05,
    random_state: int = 42,
) -> np.ndarray:
    """Isolation Forest anomaly scores (sklearn wrapper).

    Nonlinear baseline that isolates anomalies by random partitioning.
    Useful as a model-free comparison against JEPA-based scores.

    Args:
        x: [N, D] query points.
        reference: [M, D] training data (None = use x itself).
        contamination: expected fraction of anomalies.
        random_state: for reproducibility.

    Returns:
        [N] anomaly scores (higher = more anomalous).
    """
    from sklearn.ensemble import IsolationForest

    train = reference if reference is not None else x
    clf = IsolationForest(contamination=contamination, random_state=random_state, n_jobs=-1)
    clf.fit(train)
    # score_samples returns the opposite: lower = more anomalous
    # We negate so higher = more anomalous
    scores = -clf.score_samples(x)
    return scores
