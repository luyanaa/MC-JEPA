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
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "GaussianCopulaModel":
        """Fit copula on intensity scores."""
        X = df[self.intensity_cols].dropna()

        # Step 1: Transform to uniform via empirical CDF
        U = np.zeros_like(X.values)
        for j, col in enumerate(self.intensity_cols):
            values = X[col].values
            # Empirical CDF (rank-based)
            ranks = stats.rankdata(values)
            U[:, j] = ranks / (len(values) + 1)
            # Store marginal info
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
            # Add small ridge
            self.correlation_matrix += 1e-6 * np.eye(len(self.intensity_cols))

        self.fitted = True
        return self

    def _to_normal_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Transform intensity scores to normal scores via marginal CDFs."""
        X = df[self.intensity_cols].values
        U = np.zeros_like(X)
        for j, col in enumerate(self.intensity_cols):
            params = self.marginal_params[col]
            # Use empirical CDF approximation (normal with stored params)
            U[:, j] = stats.norm.cdf(
                X[:, j], loc=params["mean"], scale=params["std"] + 1e-10
            )
        U = np.clip(U, 1e-10, 1 - 1e-10)
        return stats.norm.ppf(U)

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
        """Compute joint PDF (copula density × marginal densities)."""
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        Z = self._to_normal_scores(df)
        d = Z.shape[1]

        # Copula density
        det = np.linalg.det(self.correlation_matrix)
        inv_corr = np.linalg.inv(self.correlation_matrix)

        result = np.zeros(len(Z))
        for i in range(len(Z)):
            z = Z[i]
            exponent = -0.5 * (z @ inv_corr @ z - z @ z)
            copula_density = (1.0 / np.sqrt(det)) * np.exp(exponent)
            result[i] = copula_density

        return result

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
            # Convert threshold to normal score
            params = self.marginal_params[target_col]
            z_thresh = stats.norm.ppf(
                stats.norm.cdf(threshold, loc=params["mean"], scale=params["std"] + 1e-10)
            )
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

                # Marginal probabilities
                params_a = self.marginal_params[col_a]
                params_b = self.marginal_params[col_b]
                p_a = 1 - stats.norm.cdf(thresh_a, loc=params_a["mean"], scale=params_a["std"] + 1e-10)
                p_b = 1 - stats.norm.cdf(thresh_b, loc=params_b["mean"], scale=params_b["std"] + 1e-10)

                # Joint probability using bivariate normal
                z_a = stats.norm.ppf(stats.norm.cdf(thresh_a, loc=params_a["mean"], scale=params_a["std"] + 1e-10))
                z_b = stats.norm.ppf(stats.norm.cdf(thresh_b, loc=params_b["mean"], scale=params_b["std"] + 1e-10))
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

    def fit(self, df: pd.DataFrame, feature_cols: list[str]) -> "RegimeHMM":
        """Fit HMM on intensity features."""
        from hmmlearn.hmm import GaussianHMM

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

        self._state_order = order

        # Data-driven identification of "stress states":
        # A state is "stress-like" if its mean stress_composite (last feature)
        # is above the median across all states. This works for any n_states.
        stress_idx = len(feature_cols) - 1  # stress_composite is last feature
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
        """Compute P(state | data) for each day."""
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        X = df[self.feature_cols].dropna().values
        X_scaled = (X - self._feature_mean) / self._feature_std
        proba = self.model.predict_proba(X_scaled)

        # Reorder columns to match STATE_NAMES
        ordered_proba = proba[:, self._state_order]

        result = pd.DataFrame(
            ordered_proba,
            columns=self.STATE_NAMES,
            index=df[self.feature_cols].dropna().index,
        )
        return result

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Most likely state per day (Viterbi)."""
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        X = df[self.feature_cols].dropna().values
        X_scaled = (X - self._feature_mean) / self._feature_std
        states = self.model.predict(X_scaled)
        ordered_states = [self.STATE_NAMES[self._state_order[s]] for s in states]

        return pd.Series(ordered_states, index=df[self.feature_cols].dropna().index, name="hmm_state")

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
    """Combined Copula + HMM model for compound event probabilities.

    Outputs per day:
      - Marginal intensities (5 dimensions)
      - Copula joint probability
      - HMM state probabilities
      - Compound event probability (combined signal)
      - Lift matrix (overlap amplification)
    """

    INTENSITY_COLS = ["crash_int", "rally_int", "vol_int", "liq_int", "disp_int"]

    def __init__(self):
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

    def fit(self, intensity_df: pd.DataFrame) -> "CompoundEventModel":
        """Fit both copula and HMM."""
        # Fit copula
        self.copula.fit(intensity_df)

        # Fit HMM on composite features
        hmm_features = ["crash_int", "vol_int", "liq_int", "disp_int", "stress_composite"]
        self.hmm.fit(intensity_df, hmm_features)

        self.fitted = True
        return self

    def predict(self, intensity_df: pd.DataFrame) -> pd.DataFrame:
        """Generate compound event probabilities for each day."""
        if not self.fitted:
            raise RuntimeError("Model not fitted")

        result = intensity_df.copy()

        # Copula outputs
        result["copula_joint_cdf"] = self.copula.joint_cdf(intensity_df)
        result["copula_joint_pdf"] = self.copula.joint_pdf(intensity_df)

        # Conditional probabilities
        for col in self.INTENSITY_COLS:
            thresh = self.thresholds.get(col, 0.7)
            result[f"P({col}>{thresh}|others)"] = self.copula.conditional_prob(
                intensity_df, col, thresh
            )

        # HMM outputs
        hmm_proba = self.hmm.predict_proba(intensity_df)
        for state in self.hmm.STATE_NAMES:
            result[f"P({state})"] = hmm_proba[state]

        result["hmm_state"] = self.hmm.predict(intensity_df)

        # Compound probability: combine copula and HMM
        # P(compound) = weighted combination of:
        #   - copula joint PDF (dependency structure)
        #   - HMM P(stress states) — data-driven: states with above-median
        #     mean stress_composite (works for any n_states)
        #   - max marginal intensity (extremeness)
        stress_prob = sum(
            result[f"P({s})"] for s in self.hmm.stress_state_names
        )
        result["compound_prob"] = (
            0.3 * result["copula_joint_pdf"].rank(pct=True)
            + 0.4 * stress_prob
            + 0.3 * result["composite_max"]
        )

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

    # Top compound probability days
    print("\n[5/5] Top 20 compound probability days:")
    top_days = result.nlargest(20, "compound_prob")[
        ["date", "compound_prob", "crash_int", "rally_int", "vol_int", "liq_int",
         "disp_int", "P(STRESS)", "P(CRISIS)", "hmm_state"]
    ]
    print(top_days.to_string(index=False))

    # Compare with timing model states
    print("\n  === Comparison: HMM states vs Timing Model states ===")
    hmm_counts = result["hmm_state"].value_counts()
    print(f"  HMM state distribution:")
    for state in ["NORMAL", "ELEVATED", "STRESS", "CRISIS"]:
        cnt = hmm_counts.get(state, 0)
        print(f"    {state:10s}: {cnt:4d} ({cnt/len(result)*100:5.1f}%)")

    # Save results
    output_cols = ["date"] + CompoundEventModel.INTENSITY_COLS + [
        "composite_mean", "composite_max", "stress_composite",
        "copula_joint_cdf", "copula_joint_pdf",
        "P(NORMAL)", "P(ELEVATED)", "P(STRESS)", "P(CRISIS)",
        "hmm_state", "compound_prob",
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
