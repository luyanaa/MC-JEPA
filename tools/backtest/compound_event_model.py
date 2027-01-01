#!/usr/bin/env python3
"""Phase 3: Formal compound event probability modeling (Copula + HMM).

Motivation from blind validation v2:
  28.2% "false positive" rate suggests binary event labels are too coarse.
  Many "false positives" may be real market stress that narrow event
  definitions miss — e.g., mild vol elevation, dispersion spikes, or
  mild overlaps of multiple event types that individually don't cross
  thresholds but jointly signal stress.

Approach:
  Layer 1: Continuous event intensity scores (not binary 0/1)
    ├── crash_intensity:    rolling max drawdown (normalized to [0,1])
    ├── rally_intensity:    rolling max gain (normalized to [0,1])
    ├── vol_intensity:      realized vol percentile [0,1]
    ├── liq_intensity:      volume percentile (inverted, [0,1])
    └── dispersion_intensity: cross-index dispersion percentile [0,1]

  Layer 2: Gaussian Copula for joint distribution
    └── Models dependency structure between event intensities
        Outputs: joint CDF, conditional probabilities, tail dependence

  Layer 3: Gaussian HMM for regime state modeling
    └── 4 hidden states: NORMAL, ELEVATED, STRESS, CRISIS
        Input: compound intensity features
        Output: P(state | observations) per day

  Layer 4: Compound event probability
    └── P(compound) = f(marginal intensities, copula joint, HMM state)
        Not max(s_i) but a joint function capturing overlap amplification

Usage:
    python tools/backtest/compound_event_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "tools" / "backtest" / "market_data"


# ============================================================
# Layer 1: Continuous event intensity scores
# ============================================================

def compute_intensity_scores(
    returns: pd.Series,
    volume: pd.Series,
    dispersion: pd.Series,
    window: int = 20,
    lookback: int = 252,
) -> pd.DataFrame:
    """Compute continuous intensity scores for each event type.

    All scores normalized to [0, 1] where 1 = most extreme.

    Args:
        returns: daily market returns.
        volume: daily market volume.
        dispersion: cross-index return dispersion.
        window: rolling window for drawdown/gain calculation.
        lookback: lookback for percentile calculation.

    Returns:
        DataFrame with columns: date, crash_int, rally_int, vol_int,
        liq_int, disp_int, and composite scores.
    """
    df = pd.DataFrame(index=returns.index)

    # --- Crash intensity: rolling max drawdown ---
    # Higher drawdown → higher intensity
    rolling_dd = pd.Series(0.0, index=returns.index)
    for i in range(window, len(returns)):
        w = returns.iloc[i - window:i]
        cum = (1 + w).cumprod()
        run_max = cum.cummax()
        dd = ((cum - run_max) / run_max).min()
        rolling_dd.iloc[i] = abs(dd)
    # Normalize: 0% DD → 0, 20%+ DD → 1
    df["crash_int"] = (rolling_dd / 0.20).clip(0, 1)

    # --- Rally intensity: rolling max gain ---
    rolling_gain = pd.Series(0.0, index=returns.index)
    for i in range(window, len(returns)):
        w = returns.iloc[i - window:i]
        cum = (1 + w).cumprod()
        run_min = cum.cummin()
        gain = ((cum - run_min) / run_min).max()
        rolling_gain.iloc[i] = gain
    # Normalize: 0% gain → 0, 20%+ gain → 1
    df["rally_int"] = (rolling_gain / 0.20).clip(0, 1)

    # --- Volatility intensity: RV percentile ---
    rv = returns.rolling(window).std() * np.sqrt(238)
    rv_pct = rv.rolling(lookback).apply(
        lambda x: (x < x.iloc[-1]).mean(), raw=False
    )
    df["vol_int"] = rv_pct.fillna(0.5)

    # --- Liquidity intensity: volume percentile (inverted) ---
    # Low volume → high intensity
    vol_pct = volume.rolling(lookback).apply(
        lambda x: (x < x.iloc[-1]).mean(), raw=False
    )
    df["liq_int"] = (1 - vol_pct).fillna(0.5)  # invert: low volume → high intensity

    # --- Dispersion intensity: cross-index dispersion percentile ---
    disp_pct = dispersion.rolling(lookback).apply(
        lambda x: (x < x.iloc[-1]).mean(), raw=False
    )
    df["disp_int"] = disp_pct.fillna(0.5)

    # --- Composite scores ---
    # Simple average (baseline)
    df["composite_mean"] = df[["crash_int", "rally_int", "vol_int", "liq_int", "disp_int"]].mean(axis=1)

    # Max (most extreme single dimension)
    df["composite_max"] = df[["crash_int", "rally_int", "vol_int", "liq_int", "disp_int"]].max(axis=1)

    # Directional stress: crash + vol + liq (negative events)
    df["stress_composite"] = (
        0.4 * df["crash_int"] + 0.3 * df["vol_int"] + 0.3 * df["liq_int"]
    )

    # Directional exuberance: rally + vol (positive events with vol)
    df["exuberance_composite"] = (
        0.5 * df["rally_int"] + 0.5 * df["vol_int"]
    )

    df["date"] = df.index
    return df.reset_index(drop=True)


# ============================================================
# Layer 2: Gaussian Copula for joint distribution
# ============================================================

class GaussianCopulaModel:
    """Gaussian Copula for modeling joint distribution of event intensities.

    The copula separates marginal distributions from dependency structure:
      F(x1, ..., xd) = C(F1(x1), ..., Fd(xd))

    where C is the copula (Gaussian here) and Fi are marginal CDFs.

    IMPORTANT: Marginal transformation uses EMPIRICAL CDF (stored sorted
    training values) both at fit time and predict time. This ensures
    consistency — the same x maps to the same u regardless of when it
    is observed. No look-ahead: predict-time CDF only references frozen
    training data.

    Key outputs:
      - joint_cdf: P(X1 <= x1, ..., Xd <= xd)
      - conditional_cdf: P(Xj <= xj | X1=x1, ..., X_{j-1}=x_{j-1})
      - tail_dependence: measure of joint extreme behavior
      - lift: P(A ∧ B) / (P(A) × P(B)) — overlap amplification
    """

    def __init__(self, intensity_cols: list[str]):
        self.intensity_cols = intensity_cols
        self.correlation_matrix: np.ndarray | None = None
        self.marginal_params: dict[str, dict] = {}
        # Frozen sorted training values for empirical CDF transform.
        # Key: column name, Value: sorted 1D numpy array of training values.
        self._train_sorted: dict[str, np.ndarray] = {}
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "GaussianCopulaModel":
        """Fit copula on intensity scores.

        Stores sorted training values per marginal for consistent
        empirical-CDF transform at predict time (no look-ahead).
        """
        X = df[self.intensity_cols].dropna()

        # Step 1: Transform to uniform via empirical CDF (rank-based)
        U = np.zeros_like(X.values)
        for j, col in enumerate(self.intensity_cols):
            values = X[col].values
            sorted_vals = np.sort(values)
            self._train_sorted[col] = sorted_vals

            # Empirical CDF (rank-based) — consistent with predict-time transform
            ranks = stats.rankdata(values)
            U[:, j] = ranks / (len(values) + 1)

            # Store marginal info (for reference / backward compat)
            self.marginal_params[col] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
                "std": float(values.std()),
            }

        # Step 2: Transform to normal scores (inverse normal CDF)
        Z = stats.norm.ppf(np.clip(U, 1e-10, 1 - 1e-10))

        # Step 3: Estimate correlation matrix of normal scores
        self.correlation_matrix = np.corrcoef(Z.T)

        # Ensure positive semi-definite
        eigvals = np.linalg.eigvalsh(self.correlation_matrix)
        if eigvals.min() < 1e-10:
            self.correlation_matrix += 1e-6 * np.eye(len(self.intensity_cols))

        # Store frozen training copula densities for percentile scoring
        self._train_copula_density = self._compute_copula_density(Z)
        self._train_density_sorted = np.sort(self._train_copula_density)

        self.fitted = True
        return self

    def _empirical_cdf(self, col: str, values: np.ndarray) -> np.ndarray:
        """Empirical CDF using frozen training sorted values.

        No look-ahead: only references training data stored at fit time.
        Uses searchsorted for O(log n) lookup.
        """
        sorted_vals = self._train_sorted[col]
        # searchsorted side="right" gives count of training values <= x
        counts = np.searchsorted(sorted_vals, values, side="right")
        return counts / (len(sorted_vals) + 1)

    def _to_normal_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Transform intensity scores to normal scores via empirical CDF.

        Uses frozen training empirical CDF — consistent with fit-time
        transformation. No normal approximation, no look-ahead.
        """
        X = df[self.intensity_cols].values
        U = np.zeros_like(X)
        for j, col in enumerate(self.intensity_cols):
            U[:, j] = self._empirical_cdf(col, X[:, j])
        U = np.clip(U, 1e-10, 1 - 1e-10)
        return stats.norm.ppf(U)

    def _compute_copula_density(self, Z: np.ndarray) -> np.ndarray:
        """Compute Gaussian copula density c(u) for normal scores Z.

        c(u) = |Sigma|^(-1/2) * exp(-0.5 * z^T (Sigma^-1 - I) z)

        NOTE: This is a DEPENDENCY DENSITY, not an anomaly probability.
        High copula density means the observation is consistent with the
        historical dependency structure — NOT necessarily extreme.
        """
        det = np.linalg.det(self.correlation_matrix)
        inv_corr = np.linalg.inv(self.correlation_matrix)

        result = np.zeros(len(Z))
        for i in range(len(Z)):
            z = Z[i]
            exponent = -0.5 * (z @ inv_corr @ z - z @ z)
            copula_density = (1.0 / np.sqrt(det)) * np.exp(exponent)
            result[i] = copula_density
        return result

    def copula_density_percentile(self, df: pd.DataFrame) -> np.ndarray:
        """Percentile of current copula density within frozen training distribution.

        Returns value in [0, 1]. Uses searchsorted against sorted training
        densities — no look-ahead, causal.
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        Z = self._to_normal_scores(df)
        density = self._compute_copula_density(Z)
        ref = self._train_density_sorted
        pct = np.searchsorted(ref, density, side="right") / len(ref)
        return pct

    def joint_cdf(self, df: pd.DataFrame) -> np.ndarray:
        """Compute joint CDF P(X1 <= x1, ..., Xd <= xd) for each row."""
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        Z = self._to_normal_scores(df)
        d = Z.shape[1]
        result = np.zeros(len(Z))

        for i in range(len(Z)):
            result[i] = stats.multivariate_normal.cdf(
                Z[i], mean=np.zeros(d), cov=self.correlation_matrix
            )
        return result

    def joint_pdf(self, df: pd.DataFrame) -> np.ndarray:
        """Compute copula density c(u) for each row.

        NOTE: This is the copula DEPENDENCY density, not a joint probability
        density of the original variables, and NOT an anomaly score.
        Use copula_density_percentile() for a [0,1] normalized score.
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        Z = self._to_normal_scores(df)
        return self._compute_copula_density(Z)

    def conditional_prob(self, df: pd.DataFrame, target_col: str, threshold: float) -> np.ndarray:
        """P(target > threshold | other intensities at observed values).

        Uses the conditional distribution of the Gaussian copula.
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        target_idx = self.intensity_cols.index(target_col)
        other_idx = [i for i in range(len(self.intensity_cols)) if i != target_idx]

        Z = self._to_normal_scores(df)
        d = len(self.intensity_cols)

        # Partition correlation matrix
        Sigma_tt = self.correlation_matrix[target_idx, target_idx]
        Sigma_to = self.correlation_matrix[target_idx, other_idx]
        Sigma_oo = self.correlation_matrix[np.ix_(other_idx, other_idx)]

        result = np.zeros(len(Z))
        for i in range(len(Z)):
            z_o = Z[i, other_idx]
            # Conditional mean and variance
            cond_mean = Sigma_to @ np.linalg.inv(Sigma_oo) @ z_o
            cond_var = Sigma_tt - Sigma_to @ np.linalg.inv(Sigma_oo) @ Sigma_to.T
            cond_var = max(cond_var, 1e-10)

            # P(Z_target > z_threshold | Z_others)
            # Convert threshold to normal score via frozen empirical CDF
            u_thresh = self._empirical_cdf(target_col, np.array([threshold]))[0]
            u_thresh = np.clip(u_thresh, 1e-10, 1 - 1e-10)
            z_thresh = stats.norm.ppf(u_thresh)
            result[i] = 1 - stats.norm.cdf(z_thresh, loc=cond_mean, scale=np.sqrt(cond_var))

        return result

    def lift_matrix(self, df: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
        """Compute lift = P(A ∧ B) / (P(A) × P(B)) for all pairs.

        lift > 1: positive dependence (events cluster together)
        lift = 1: independence
        lift < 1: negative dependence (events are substitutes)
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        cols = self.intensity_cols
        n = len(cols)
        lift = pd.DataFrame(np.ones((n, n)), index=cols, columns=cols)

        Z = self._to_normal_scores(df)

        for i, col_a in enumerate(cols):
            for j, col_b in enumerate(cols):
                if i >= j:
                    continue

                thresh_a = thresholds.get(col_a, 0.7)
                thresh_b = thresholds.get(col_b, 0.7)

                # Marginal probabilities via frozen empirical CDF
                u_a = float(np.clip(self._empirical_cdf(col_a, np.array([thresh_a]))[0], 1e-10, 1 - 1e-10))
                u_b = float(np.clip(self._empirical_cdf(col_b, np.array([thresh_b]))[0], 1e-10, 1 - 1e-10))
                p_a = 1 - u_a
                p_b = 1 - u_b

                # Joint probability using bivariate normal
                z_a = stats.norm.ppf(u_a)
                z_b = stats.norm.ppf(u_b)
                rho = self.correlation_matrix[i, j]

                # P(Z_a > z_a, Z_b > z_b) for bivariate normal
                cov = np.array([[1, rho], [rho, 1]])
                p_joint = 1 - stats.multivariate_normal.cdf(
                    [z_a, z_b], mean=[0, 0], cov=cov
                ) - stats.norm.cdf(z_a) - stats.norm.cdf(z_b) + 1
                # Simplification: use survival function approximation
                p_joint = max(0, 1 - stats.norm.cdf(z_a) - stats.norm.cdf(z_b)
                              + stats.multivariate_normal.cdf([z_a, z_b], mean=[0, 0], cov=cov))

                lift_val = p_joint / (p_a * p_b) if p_a * p_b > 1e-10 else 1.0
                lift.loc[col_a, col_b] = lift_val
                lift.loc[col_b, col_a] = lift_val

        return lift

    def tail_dependence(self) -> dict[str, float]:
        """Compute tail dependence coefficients for each pair.

        For Gaussian copula, tail dependence is 0 (asymptotic independence).
        We report the correlation-based approximation instead.
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        cols = self.intensity_cols
        result = {}
        for i, col_a in enumerate(cols):
            for j, col_b in enumerate(cols):
                if i < j:
                    rho = self.correlation_matrix[i, j]
                    result[f"{col_a}*{col_b}"] = float(rho)
        return result


# ============================================================
# Layer 3: Gaussian HMM for regime state modeling
# ============================================================

class RegimeHMM:
    """Gaussian HMM for market regime state modeling.

    Supports variable number of states. Default state names are
    NORMAL, ELEVATED, STRESS, CRISIS for 4 states; for other counts,
    generic names S0, S1, ... are used.

    Observations: compound intensity features

    Outputs per day:
      - P(state | data up to t) — filtered probability
      - P(state | all data) — smoothed probability
      - Most likely state sequence (Viterbi)
    """

    DEFAULT_STATE_NAMES = ["NORMAL", "ELEVATED", "STRESS", "CRISIS"]

    def __init__(self, n_states: int = 4, n_iter: int = 100, random_state: int = 42):
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state
        self.model = None
        self.fitted = False
        self.feature_cols: list[str] = []

        # Set state names based on n_states
        if n_states == 4:
            self.STATE_NAMES = self.DEFAULT_STATE_NAMES.copy()
        else:
            self.STATE_NAMES = [f"S{i}" for i in range(n_states)]

        # Data-driven stress state identification (populated after fit)
        self.stress_state_names: list[str] = []
        self.stress_col: str = "stress_composite"

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        stress_col: str = "stress_composite",
    ) -> "RegimeHMM":
        """Fit HMM on intensity features.

        Args:
            df: DataFrame with feature columns.
            feature_cols: columns used as HMM observations.
            stress_col: column used to identify stress states (data-driven:
                states whose mean of this column exceeds the cross-state
                median are labeled stress states). MUST be explicitly named —
                never inferred from column position, since callers may append
                additional features after it.
        """
        from hmmlearn.hmm import GaussianHMM

        if stress_col not in feature_cols:
            raise ValueError(
                f"stress_col {stress_col!r} not found in feature_cols {feature_cols}. "
                f"Pass stress_col explicitly; it is never inferred from position."
            )
        self.stress_col = stress_col
        self.feature_cols = feature_cols
        X = df[feature_cols].dropna().values

        # Standardize features for numerical stability
        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0) + 1e-10
        X_scaled = (X - X_mean) / X_std
        self._feature_mean = X_mean
        self._feature_std = X_std

        self.model = GaussianHMM(
            n_components=self.n_states,
            covariance_type="diag",  # diagonal covariance — more stable than "full"
            min_covar=1e-3,           # regularization to ensure positive-definite
            n_iter=self.n_iter,
            random_state=self.random_state,
            tol=1e-4,
        )
        self.model.fit(X_scaled)

        # Sort states by mean of first feature (crash_int) to order them
        means = self.model.means_[:, 0]
        order = np.argsort(means)

        # _state_order: sorted_position → original_state_id
        #   ordered_proba = proba[:, _state_order]  → column i = P(original state order[i])
        # _inverse_state_order: original_state_id → sorted_position
        #   Use this to map raw predicted state IDs to sorted state names.
        self._state_order = order
        self._inverse_state_order = np.argsort(order)

        # Data-driven identification of "stress states":
        # A state is "stress-like" if its mean of stress_col (located by NAME,
        # never by position) is above the median across all states.
        stress_idx = feature_cols.index(self.stress_col)
        state_stress_means = self.model.means_[:, stress_idx]
        median_stress = np.median(state_stress_means)
        stress_state_indices = [
            i for i in range(self.n_states)
            if state_stress_means[order[i]] > median_stress
        ]
        self.stress_state_names = [self.STATE_NAMES[i] for i in stress_state_indices]

        self.fitted = True
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute P(state | ALL data) for each day — OFFLINE SMOOTHING.

        WARNING: This uses the full observation sequence (forward-backward
        algorithm). P(S_t | X_1..X_T) includes FUTURE information.
        For online/backtest use, call filter_online() instead.

        Returns DataFrame with columns = STATE_NAMES (sorted by crash_int).
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        X = df[self.feature_cols].dropna().values
        X_scaled = (X - self._feature_mean) / self._feature_std
        proba = self.model.predict_proba(X_scaled)

        # Reorder columns: sorted_position i ← original state _state_order[i]
        ordered_proba = proba[:, self._state_order]

        result = pd.DataFrame(
            ordered_proba,
            columns=self.STATE_NAMES,
            index=df[self.feature_cols].dropna().index,
        )
        return result

    def smooth_offline(self, df: pd.DataFrame) -> pd.DataFrame:
        """Alias for predict_proba — explicit name for offline smoothing.

        Uses forward-backward: P(S_t | X_1..X_T). Contains look-ahead.
        Only for historical event research, NOT for backtesting.
        """
        return self.predict_proba(df)

    def filter_online(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forward filtering: P(S_t | X_1..X_t) for each day t.

        Causal — uses ONLY past and current observations. No look-ahead.
        Required for backtesting, online detection, and live trading.

        Algorithm (standard HMM forward recursion with scaling):
          p_bar_t = A^T @ p_{t-1}                          (predict)
          p_t = emission(x_t) ⊙ p_bar_t / normalizer       (update)

        Numerical stability: uses log-space emission with max-subtraction
        and per-step normalization. Falls back to uniform distribution
        if total probability underflows.

        Returns DataFrame with columns = STATE_NAMES (sorted by crash_int).
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        X = df[self.feature_cols].dropna().values
        X_scaled = (X - self._feature_mean) / self._feature_std
        T = len(X_scaled)

        transmat = self.model.transmat_       # [K, K]
        means = self.model.means_             # [K, F]
        covars_raw = self.model.covars_       # [K, F, F] (full matrices from hmmlearn)
        startprob = self.model.startprob_     # [K]

        K = self.n_states
        F = X_scaled.shape[1]

        # Extract diagonal covariance
        if covars_raw.ndim == 3:
            covars = np.array([np.diag(covars_raw[k]) for k in range(K)])
        else:
            covars = covars_raw
        covars = np.maximum(covars, 1e-6)

        # Floor startprob to avoid initialization underflow
        startprob = np.maximum(startprob, 1e-10)
        startprob = startprob / startprob.sum()

        # Pre-compute emission log-probs for all t, k: log P(x_t | S_t=k)
        log_emission = np.zeros((T, K))
        for k in range(K):
            diff = X_scaled - means[k]                          # [T, F]
            var = covars[k]                                     # [F]
            log_det = np.sum(np.log(2 * np.pi * var))
            log_emission[:, k] = -0.5 * (log_det + np.sum(diff ** 2 / var, axis=1))

        # Forward recursion with per-step scaling
        filtered = np.zeros((T, K))

        # t=0: p_0 ∝ startprob * emission(x_0)
        log_e0 = log_emission[0] - log_emission[0].max()
        p = startprob * np.exp(log_e0)
        p_sum = p.sum()
        if p_sum < 1e-300 or not np.isfinite(p_sum):
            p = np.ones(K) / K
        else:
            p = p / p_sum
        filtered[0] = p

        for t in range(1, T):
            # Predict: p_bar[j] = sum_i p[i] * transmat[i,j]
            p_bar = p @ transmat
            p_bar = np.maximum(p_bar, 1e-300)  # floor to avoid underflow

            # Update: p_t ∝ emission(x_t) * p_bar
            log_e = log_emission[t] - log_emission[t].max()
            p_new = np.exp(log_e) * p_bar
            p_new_sum = p_new.sum()
            if p_new_sum < 1e-300 or not np.isfinite(p_new_sum):
                p_new = np.ones(K) / K
            else:
                p_new = p_new / p_new_sum

            filtered[t] = p_new
            p = p_new

        # Reorder columns to match STATE_NAMES (sorted by crash_int)
        ordered = filtered[:, self._state_order]

        result = pd.DataFrame(
            ordered,
            columns=self.STATE_NAMES,
            index=df[self.feature_cols].dropna().index,
        )
        return result

    def filter_step(
        self,
        x_t: np.ndarray,
        prev_proba: np.ndarray,
    ) -> np.ndarray:
        """Single-step forward filter update.

        Args:
            x_t: current observation [F] (raw, unstandardized).
            prev_proba: P(S_{t-1} | X_1..X_{t-1}) as [K] array in ORIGINAL
                state order (not sorted). Use `to_original_order()` to convert.

        Returns:
            P(S_t | X_1..X_t) as [K] array in ORIGINAL state order.
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        x_scaled = (x_t - self._feature_mean) / self._feature_std

        transmat = self.model.transmat_
        means = self.model.means_
        covars_raw = self.model.covars_
        K = self.n_states

        # Extract diagonal covariance
        if covars_raw.ndim == 3:
            covars = np.array([np.diag(covars_raw[k]) for k in range(K)])
        else:
            covars = covars_raw
        covars = np.maximum(covars, 1e-6)

        # Emission log-prob
        log_e = np.zeros(K)
        for k in range(K):
            diff = x_scaled - means[k]
            var = covars[k]
            log_det = np.sum(np.log(2 * np.pi * var))
            log_e[k] = -0.5 * (log_det + np.sum(diff ** 2 / var))
        log_e = log_e - log_e.max()

        # Predict + update
        p_bar = prev_proba @ transmat
        p_bar = np.maximum(p_bar, 1e-300)
        p_new = np.exp(log_e) * p_bar
        p_new_sum = p_new.sum()
        if p_new_sum < 1e-300 or not np.isfinite(p_new_sum):
            p_new = np.ones(K) / K
        else:
            p_new = p_new / p_new_sum
        return p_new

    def to_original_order(self, sorted_proba: np.ndarray) -> np.ndarray:
        """Convert probability array from sorted order to original HMM state order.

        sorted_proba[i] = P(state at sorted position i)
        Returns: original_proba[j] = P(original state j)
        """
        original = np.zeros_like(sorted_proba)
        original[self._state_order] = sorted_proba
        return original

    def to_sorted_order(self, original_proba: np.ndarray) -> np.ndarray:
        """Convert probability array from original HMM state order to sorted order."""
        return original_proba[self._state_order]

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Most likely state per day (Viterbi) — OFFLINE, contains look-ahead.

        For online use, use filter_online() + argmax instead.
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        X = df[self.feature_cols].dropna().values
        X_scaled = (X - self._feature_mean) / self._feature_std
        states = self.model.predict(X_scaled)  # original state IDs

        # Map original state ID → sorted position → state name
        # _inverse_state_order[original_id] = sorted_position
        ordered_states = [
            self.STATE_NAMES[self._inverse_state_order[s]] for s in states
        ]

        return pd.Series(ordered_states, index=df[self.feature_cols].dropna().index, name="hmm_state")

    def predict_online(self, df: pd.DataFrame) -> pd.Series:
        """Most likely state per day from FORWARD FILTERING — causal, no look-ahead.

        Uses argmax of filtered probabilities P(S_t | X_1..X_t).
        """
        proba_df = self.filter_online(df)
        return pd.Series(
            proba_df.idxmax(axis=1).values,
            index=proba_df.index,
            name="hmm_state",
        )

    def state_summary(self) -> dict:
        """Summary of learned state parameters."""
        if not self.fitted:
            return {}

        summary = {}
        for i, name in enumerate(self.STATE_NAMES):
            orig_idx = self._state_order[i]
            summary[name] = {
                "mean_features": self.model.means_[orig_idx].tolist(),
                "weight": float(self.model.transmat_[orig_idx].sum() / self.n_states),
            }
        return summary


# ============================================================
# Layer 4: Compound event probability
# ============================================================

class CompoundEventModel:
    """Combined Copula + HMM model for compound event SCORING.

    IMPORTANT: The output is a compound SCORE, not a calibrated probability.
    It combines:
      - Copula density percentile (vs frozen training reference)
      - HMM stress-state probability (online filtering or offline smoothing)
      - Max marginal intensity

    For a true event probability P(future_stress_event | X_<=t), separate
    probability calibration (e.g., isotonic regression on a validation set)
    with Brier score / log loss / reliability diagrams is required.

    Parameters:
        hmm_mode: "online" (forward filtering, causal, for backtest/live)
                  or "offline" (forward-backward smoothing, for research only)
    """

    INTENSITY_COLS = ["crash_int", "rally_int", "vol_int", "liq_int", "disp_int"]

    def __init__(self, hmm_mode: str = "online"):
        if hmm_mode not in ("online", "offline"):
            raise ValueError(f"hmm_mode must be 'online' or 'offline', got {hmm_mode}")
        self.hmm_mode = hmm_mode
        self.copula = GaussianCopulaModel(self.INTENSITY_COLS)
        self.hmm = RegimeHMM(n_states=4)
        self.fitted = False
        self.thresholds = {
            "crash_int": 0.5,
            "rally_int": 0.5,
            "vol_int": 0.8,
            "liq_int": 0.7,
            "disp_int": 0.7,
        }
        # Frozen training reference for composite_max percentile
        self._train_composite_max_sorted: np.ndarray | None = None

    def fit(self, intensity_df: pd.DataFrame) -> "CompoundEventModel":
        """Fit both copula and HMM. Stores frozen training references."""
        # Fit copula (stores sorted marginals + copula density reference)
        self.copula.fit(intensity_df)

        # Fit HMM on composite features
        hmm_features = ["crash_int", "vol_int", "liq_int", "disp_int", "stress_composite"]
        self.hmm.fit(intensity_df, hmm_features, stress_col="stress_composite")

        # Store frozen training composite_max for causal percentile scoring
        self._train_composite_max_sorted = np.sort(
            intensity_df["composite_max"].dropna().values
        )

        self.fitted = True
        return self

    def _frozen_percentile(self, values: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Compute percentile of values within frozen reference distribution.

        Uses searchsorted — causal, no look-ahead.
        """
        return np.searchsorted(reference, values, side="right") / len(reference)

    def predict(self, intensity_df: pd.DataFrame) -> pd.DataFrame:
        """Generate compound event scores for each day.

        All percentile scores use FROZEN training references (no look-ahead).
        HMM probabilities use online filtering (causal) or offline smoothing
        depending on self.hmm_mode.
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        result = intensity_df.copy()

        # --- Copula outputs ---
        result["copula_joint_cdf"] = self.copula.joint_cdf(intensity_df)
        result["copula_density"] = self.copula.joint_pdf(intensity_df)
        # Causal percentile vs frozen training copula density distribution
        result["copula_density_pct"] = self.copula.copula_density_percentile(intensity_df)

        # Conditional probabilities
        for col in self.INTENSITY_COLS:
            thresh = self.thresholds.get(col, 0.7)
            result[f"P({col}>{thresh}|others)"] = self.copula.conditional_prob(
                intensity_df, col, thresh
            )

        # --- HMM outputs ---
        if self.hmm_mode == "online":
            hmm_proba = self.hmm.filter_online(intensity_df)
            result["hmm_state"] = self.hmm.predict_online(intensity_df)
        else:
            hmm_proba = self.hmm.smooth_offline(intensity_df)
            result["hmm_state"] = self.hmm.predict(intensity_df)

        for state in self.hmm.STATE_NAMES:
            result[f"P({state})"] = hmm_proba[state]

        # --- Compound SCORE (not a calibrated probability) ---
        # Components:
        #   1. Copula density percentile (frozen training reference, causal)
        #   2. HMM stress-state probability (online filter or offline smooth)
        #   3. Composite max percentile (frozen training reference, causal)
        stress_prob = sum(
            result[f"P({s})"] for s in self.hmm.stress_state_names
        )

        composite_max_pct = self._frozen_percentile(
            result["composite_max"].values,
            self._train_composite_max_sorted,
        )

        result["compound_score"] = (
            0.3 * result["copula_density_pct"]
            + 0.4 * stress_prob
            + 0.3 * composite_max_pct
        )

        # Backward compat alias (deprecated — use compound_score)
        result["compound_prob"] = result["compound_score"]

        return result

    def lift_matrix(self, intensity_df: pd.DataFrame) -> pd.DataFrame:
        """Compute overlap lift matrix."""
        return self.copula.lift_matrix(intensity_df, self.thresholds)

    def summary(self) -> dict:
        """Model summary."""
        return {
            "copula_correlation": self.copula.correlation_matrix.tolist() if self.copula.correlation_matrix is not None else None,
            "copula_marginals": self.copula.marginal_params,
            "hmm_states": self.hmm.state_summary(),
            "hmm_mode": self.hmm_mode,
            "stress_state_names": self.hmm.stress_state_names,
            "thresholds": self.thresholds,
        }


# ============================================================
# Main experiment
# ============================================================

def main() -> None:
    print("=" * 80)
    print("  Phase 3: Compound Event Probability Modeling (Copula + HMM)")
    print("=" * 80)

    # Load market data
    print("\n[1/5] Loading market data...")
    returns_df = pd.read_parquet(DATA_DIR / "market_daily_returns.parquet")
    returns_df["date"] = pd.to_datetime(returns_df["date"])
    returns_df = returns_df.set_index("date").sort_index()

    volume_df = pd.read_parquet(DATA_DIR / "market_daily_volume.parquet")
    volume_df["date"] = pd.to_datetime(volume_df["date"])
    volume_df = volume_df.set_index("date").sort_index()

    returns = returns_df["market_return"]
    dispersion = returns_df["market_dispersion"]
    volume = volume_df["market_volume"]

    print(f"  {len(returns)} days: {returns.index.min()} to {returns.index.max()}")

    # Layer 1: Compute intensity scores
    print("\n[2/5] Computing continuous intensity scores...")
    intensity_df = compute_intensity_scores(returns, volume, dispersion)
    print(f"  Intensity columns: {CompoundEventModel.INTENSITY_COLS}")
    print(f"  Composite columns: composite_mean, composite_max, stress_composite, exuberance_composite")

    print(f"\n  Intensity summary:")
    print(intensity_df[CompoundEventModel.INTENSITY_COLS].describe().round(3).to_string())

    # Layer 2+3: Fit compound model
    print("\n[3/5] Fitting Copula + HMM...")
    model = CompoundEventModel()
    model.fit(intensity_df)
    print("  Copula fitted")
    print("  HMM fitted")

    # Layer 4: Predict
    print("\n[4/5] Generating compound probabilities...")
    result = model.predict(intensity_df)

    # Lift matrix
    print("\n  Overlap Lift Matrix (lift > 1 means events cluster):")
    lift = model.lift_matrix(intensity_df)
    print(lift.round(2).to_string())

    # Copula correlation
    print("\n  Copula Correlation Matrix:")
    corr_df = pd.DataFrame(
        model.copula.correlation_matrix,
        index=CompoundEventModel.INTENSITY_COLS,
        columns=CompoundEventModel.INTENSITY_COLS,
    )
    print(corr_df.round(3).to_string())

    # HMM state summary
    print("\n  HMM State Summary:")
    hmm_summary = model.hmm.state_summary()
    for state, info in hmm_summary.items():
        print(f"    {state}: mean_features={[f'{m:.3f}' for m in info['mean_features']]}")

    # Top compound score days
    print("\n[5/5] Top 20 compound score days:")
    state_cols = [f"P({s})" for s in model.hmm.STATE_NAMES]
    top_days = result.nlargest(20, "compound_score")[
        ["date", "compound_score", "crash_int", "rally_int", "vol_int", "liq_int",
         "disp_int"] + state_cols + ["hmm_state"]
    ]
    print(top_days.to_string(index=False))

    # Compare with timing model states
    print("\n  === HMM State Distribution ===")
    hmm_counts = result["hmm_state"].value_counts()
    print(f"  HMM state distribution (mode={model.hmm_mode}):")
    for state in model.hmm.STATE_NAMES:
        cnt = hmm_counts.get(state, 0)
        marker = " [STRESS]" if state in model.hmm.stress_state_names else ""
        print(f"    {state:10s}: {cnt:4d} ({cnt/len(result)*100:5.1f}%){marker}")

    # Save results
    output_cols = ["date"] + CompoundEventModel.INTENSITY_COLS + [
        "composite_mean", "composite_max", "stress_composite",
        "copula_joint_cdf", "copula_density", "copula_density_pct",
    ] + state_cols + [
        "hmm_state", "compound_score",
    ]
    available_cols = [c for c in output_cols if c in result.columns]
    result[available_cols].to_parquet(DATA_DIR / "compound_event_probabilities.parquet", index=False)
    print(f"\n  Saved: {DATA_DIR / 'compound_event_probabilities.parquet'}")

    # Save model summary
    summary = model.summary()
    summary["lift_matrix"] = lift.to_dict()
    with open(DATA_DIR / "compound_model_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Saved: {DATA_DIR / 'compound_model_summary.json'}")

    print("\n" + "=" * 80)
    print("  Phase 3 Complete")
    print("=" * 80)


if __name__ == "__main__":
    main()
