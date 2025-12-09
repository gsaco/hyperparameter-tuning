"""
Estimators Module
=================

Double Machine Learning (DML) estimators for ATE and CATE:
- Cross-fitted DML estimator with EIF computation
- CATE estimators (DR-learner, R-learner)
- Utility functions for influence functions

Key equations from proposal:
    
EIF for ATE (Eq. 4):
    ψ(W; η, θ) = {D/e(X) - (1-D)/(1-e(X))} * (Y - m(D,X)) + m(1,X) - m(0,X) - θ

DML estimator (Eq. 10):
    θ̂(λ) = θ̂_init + (1/n) * Σ ψ̂_i(λ)
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any, Union
from numpy.typing import NDArray

from .data_generation import CausalData
from .nuisance_models import (
    OutcomeModel, PropensityModel, NuisancePair,
    create_nuisance_pair
)


@dataclass
class DMLResult:
    """Container for DML estimation results."""
    ate: float                          # Point estimate of ATE
    se: float                           # Standard error
    ci_lower: float                     # Lower 95% CI
    ci_upper: float                     # Upper 95% CI
    eif_values: NDArray[np.float64]     # Individual EIF values
    eif_variance: float                 # Variance of EIF
    nuisance_fits: Dict[int, Dict]      # Fitted nuisances per fold
    hyperparameters: Optional[Dict]     # Hyperparameters used
    
    @property
    def bias(self) -> Optional[float]:
        """Bias if true ATE is stored."""
        return getattr(self, '_bias', None)
    
    def compute_bias(self, true_ate: float) -> float:
        """Compute bias given true ATE."""
        self._bias = self.ate - true_ate
        return self._bias
    
    @property
    def rmse(self) -> Optional[float]:
        """RMSE if true ATE is stored."""
        if self.bias is not None:
            return np.sqrt(self.bias**2)
        return None


def compute_eif_ate(
    Y: NDArray,
    D: NDArray,
    X: NDArray,
    m1_pred: NDArray,
    m0_pred: NDArray,
    e_pred: NDArray,
    clip: float = 0.01
) -> NDArray:
    """
    Compute the efficient influence function for ATE.
    
    EIF(W; η, θ) = {D/e(X) - (1-D)/(1-e(X))} * (Y - m(D,X)) + m(1,X) - m(0,X) - θ
    
    Note: We don't subtract θ here since it's used for centering later.
    This returns the "uncentered" EIF: ψ(W) = φ(W) - θ where φ(W) is returned.
    
    Parameters
    ----------
    Y : NDArray
        Observed outcomes
    D : NDArray
        Treatment indicators
    X : NDArray
        Covariates (not used directly, but kept for interface consistency)
    m1_pred : NDArray
        Predicted E[Y|D=1, X]
    m0_pred : NDArray
        Predicted E[Y|D=0, X]
    e_pred : NDArray
        Predicted propensity scores P(D=1|X)
        
    Returns
    -------
    NDArray
        EIF values (uncentered)
    """
    # Clip propensity scores for stability
    e_clipped = np.clip(e_pred, clip, 1 - clip)
    
    # Observed m(D, X)
    m_obs = np.where(D == 1, m1_pred, m0_pred)
    
    # IPW weights
    weights = D / e_clipped - (1 - D) / (1 - e_clipped)
    
    # Residual
    residual = Y - m_obs
    
    # Augmented IPW term
    aipw_term = weights * residual
    
    # Outcome regression term
    outcome_term = m1_pred - m0_pred
    
    # Uncentered EIF (estimating function for θ)
    phi = aipw_term + outcome_term
    
    return phi


def compute_ate_from_eif(eif_values: NDArray) -> Tuple[float, float, float, float]:
    """
    Compute ATE estimate and inference from EIF values.
    
    Parameters
    ----------
    eif_values : NDArray
        Uncentered EIF values (φ_i)
        
    Returns
    -------
    Tuple of (ate, se, ci_lower, ci_upper)
    """
    n = len(eif_values)
    ate = np.mean(eif_values)
    
    # Centered EIF for variance estimation
    eif_centered = eif_values - ate
    variance = np.var(eif_centered, ddof=1)
    se = np.sqrt(variance / n)
    
    # 95% CI using normal approximation
    z = 1.96
    ci_lower = ate - z * se
    ci_upper = ate + z * se
    
    return ate, se, ci_lower, ci_upper


class CrossFitter:
    """
    Cross-fitting helper for DML estimation.
    
    Implements K-fold cross-fitting where nuisance models are trained
    on K-1 folds and predictions are made on the held-out fold.
    """
    
    def __init__(
        self,
        n_folds: int = 5,
        random_state: Optional[int] = None
    ):
        self.n_folds = n_folds
        self.random_state = random_state
        
    def create_folds(self, n: int) -> List[Tuple[NDArray, NDArray]]:
        """
        Create fold indices for cross-fitting.
        
        Parameters
        ----------
        n : int
            Number of observations
            
        Returns
        -------
        List of (train_idx, val_idx) tuples
        """
        rng = np.random.default_rng(self.random_state)
        indices = rng.permutation(n)
        fold_size = n // self.n_folds
        
        folds = []
        for k in range(self.n_folds):
            start = k * fold_size
            if k == self.n_folds - 1:
                end = n  # Last fold gets remainder
            else:
                end = (k + 1) * fold_size
            
            val_idx = indices[start:end]
            train_idx = np.concatenate([indices[:start], indices[end:]])
            folds.append((train_idx, val_idx))
        
        return folds
    
    def fit_nuisances_crossfit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray,
        nuisance_pair: NuisancePair
    ) -> Tuple[NDArray, NDArray, NDArray, Dict]:
        """
        Fit nuisance models with cross-fitting.
        
        For each fold k:
        1. Train outcome models m(0,·) and m(1,·) on training data
        2. Train propensity model e(·) on training data
        3. Predict on held-out fold
        
        Parameters
        ----------
        X : NDArray
            Covariates
        D : NDArray
            Treatment indicators
        Y : NDArray
            Outcomes
        nuisance_pair : NuisancePair
            Template models to clone and fit
            
        Returns
        -------
        Tuple of (m1_pred, m0_pred, e_pred, fitted_models)
        """
        n = len(Y)
        m1_pred = np.zeros(n)
        m0_pred = np.zeros(n)
        e_pred = np.zeros(n)
        fitted_models = {}
        
        folds = self.create_folds(n)
        
        for k, (train_idx, val_idx) in enumerate(folds):
            # Training data
            X_train, D_train, Y_train = X[train_idx], D[train_idx], Y[train_idx]
            X_val = X[val_idx]
            
            # Clone models for this fold
            outcome_model = nuisance_pair.outcome_model.clone()
            propensity_model = nuisance_pair.propensity_model.clone()
            
            # Fit propensity model
            propensity_model.fit(X_train, D_train)
            e_pred[val_idx] = propensity_model.predict_proba(X_val)
            
            # Fit outcome models separately for treated and control
            treated_idx = D_train == 1
            control_idx = D_train == 0
            
            # Model for m(1, X) - trained on treated units
            outcome_model_1 = nuisance_pair.outcome_model.clone()
            if np.sum(treated_idx) > 10:  # Need sufficient data
                outcome_model_1.fit(X_train[treated_idx], Y_train[treated_idx])
                m1_pred[val_idx] = outcome_model_1.predict(X_val)
            else:
                # Fallback: use overall model
                outcome_model_1.fit(X_train, Y_train)
                m1_pred[val_idx] = outcome_model_1.predict(X_val)
            
            # Model for m(0, X) - trained on control units
            outcome_model_0 = nuisance_pair.outcome_model.clone()
            if np.sum(control_idx) > 10:
                outcome_model_0.fit(X_train[control_idx], Y_train[control_idx])
                m0_pred[val_idx] = outcome_model_0.predict(X_val)
            else:
                outcome_model_0.fit(X_train, Y_train)
                m0_pred[val_idx] = outcome_model_0.predict(X_val)
            
            # Store fitted models
            fitted_models[k] = {
                "outcome_1": outcome_model_1,
                "outcome_0": outcome_model_0,
                "propensity": propensity_model,
                "train_idx": train_idx,
                "val_idx": val_idx
            }
        
        return m1_pred, m0_pred, e_pred, fitted_models


class DMLEstimator:
    """
    Double Machine Learning estimator for ATE.
    
    Implements the cross-fitted DML estimator from the proposal:
        θ̂(λ) = (1/n) * Σ ψ̂_i(λ)
    
    where ψ̂_i are cross-fitted EIF pseudo-residuals.
    """
    
    def __init__(
        self,
        nuisance_pair: Optional[NuisancePair] = None,
        outcome_type: str = "rf",
        propensity_type: str = "rf",
        n_folds: int = 5,
        random_state: Optional[int] = None
    ):
        """
        Initialize DML estimator.
        
        Parameters
        ----------
        nuisance_pair : NuisancePair, optional
            Pre-configured nuisance models. If None, creates default models.
        outcome_type : str
            Type of outcome model if creating default
        propensity_type : str
            Type of propensity model if creating default
        n_folds : int
            Number of cross-fitting folds
        random_state : int, optional
            Random seed
        """
        if nuisance_pair is None:
            nuisance_pair = create_nuisance_pair(
                outcome_type=outcome_type,
                propensity_type=propensity_type,
                random_state=random_state
            )
        
        self.nuisance_pair = nuisance_pair
        self.n_folds = n_folds
        self.random_state = random_state
        self.cross_fitter = CrossFitter(n_folds=n_folds, random_state=random_state)
        
        # Results storage
        self._fitted = False
        self._result: Optional[DMLResult] = None
        self._m1_pred: Optional[NDArray] = None
        self._m0_pred: Optional[NDArray] = None
        self._e_pred: Optional[NDArray] = None
    
    def fit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> "DMLEstimator":
        """
        Fit the DML estimator.
        
        Parameters
        ----------
        X : NDArray
            Covariates (n, p)
        D : NDArray
            Treatment indicators (n,)
        Y : NDArray
            Outcomes (n,)
            
        Returns
        -------
        self
        """
        # Cross-fit nuisance models
        m1_pred, m0_pred, e_pred, fitted_models = self.cross_fitter.fit_nuisances_crossfit(
            X, D, Y, self.nuisance_pair
        )
        
        # Store predictions
        self._m1_pred = m1_pred
        self._m0_pred = m0_pred
        self._e_pred = e_pred
        
        # Compute EIF values
        eif_values = compute_eif_ate(Y, D, X, m1_pred, m0_pred, e_pred)
        
        # Compute ATE and inference
        ate, se, ci_lower, ci_upper = compute_ate_from_eif(eif_values)
        
        # Store results
        self._result = DMLResult(
            ate=ate,
            se=se,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            eif_values=eif_values,
            eif_variance=np.var(eif_values - ate, ddof=1),
            nuisance_fits=fitted_models,
            hyperparameters={
                "outcome": self.nuisance_pair.outcome_model.get_hyperparameters(),
                "propensity": self.nuisance_pair.propensity_model.get_hyperparameters()
            }
        )
        
        self._fitted = True
        return self
    
    def fit_from_data(self, data: CausalData) -> "DMLEstimator":
        """Convenience method to fit from CausalData object."""
        return self.fit(data.X, data.D, data.Y)
    
    @property
    def result(self) -> DMLResult:
        """Get estimation results."""
        if not self._fitted:
            raise ValueError("Estimator not fitted. Call fit() first.")
        return self._result
    
    def get_eif_values(self) -> NDArray:
        """Get cross-fitted EIF values."""
        if not self._fitted:
            raise ValueError("Estimator not fitted. Call fit() first.")
        return self._result.eif_values
    
    def get_eif_variance(self) -> float:
        """Get variance of EIF (used in IF-based tuning)."""
        if not self._fitted:
            raise ValueError("Estimator not fitted. Call fit() first.")
        return self._result.eif_variance


# =============================================================================
# CATE Estimators
# =============================================================================

@dataclass
class CATEResult:
    """Container for CATE estimation results."""
    tau_pred: NDArray[np.float64]       # Predicted CATE values
    ate: float                          # Estimated ATE (mean of tau_pred)
    ate_se: float                       # SE for ATE
    mse: Optional[float] = None         # MSE if true tau known
    
    def compute_mse(self, tau_true: NDArray) -> float:
        """Compute MSE given true CATE."""
        self.mse = np.mean((self.tau_pred - tau_true)**2)
        return self.mse


class DRLearner:
    """
    Doubly Robust Learner for CATE estimation.
    
    Two-stage procedure:
    1. Estimate nuisances (m, e) with cross-fitting
    2. Regress doubly robust pseudo-outcomes on X to estimate τ(x)
    
    Pseudo-outcome:
        Γ_i = m(1,X_i) - m(0,X_i) + D_i/e(X_i) * (Y_i - m(1,X_i))
                                  - (1-D_i)/(1-e(X_i)) * (Y_i - m(0,X_i))
    """
    
    def __init__(
        self,
        nuisance_pair: Optional[NuisancePair] = None,
        cate_model: Optional[OutcomeModel] = None,
        outcome_type: str = "rf",
        propensity_type: str = "rf",
        n_folds: int = 5,
        random_state: Optional[int] = None
    ):
        from .nuisance_models import create_outcome_model
        
        if nuisance_pair is None:
            nuisance_pair = create_nuisance_pair(
                outcome_type=outcome_type,
                propensity_type=propensity_type,
                random_state=random_state
            )
        
        if cate_model is None:
            cate_model = create_outcome_model(outcome_type, random_state=random_state)
        
        self.nuisance_pair = nuisance_pair
        self.cate_model = cate_model
        self.n_folds = n_folds
        self.random_state = random_state
        self.cross_fitter = CrossFitter(n_folds=n_folds, random_state=random_state)
        
        self._fitted = False
        self._result: Optional[CATEResult] = None
    
    def _compute_pseudo_outcomes(
        self,
        Y: NDArray,
        D: NDArray,
        m1_pred: NDArray,
        m0_pred: NDArray,
        e_pred: NDArray,
        clip: float = 0.01
    ) -> NDArray:
        """Compute DR pseudo-outcomes for CATE regression."""
        e_clipped = np.clip(e_pred, clip, 1 - clip)
        
        # DR pseudo-outcome
        gamma = (m1_pred - m0_pred + 
                 D / e_clipped * (Y - m1_pred) -
                 (1 - D) / (1 - e_clipped) * (Y - m0_pred))
        
        return gamma
    
    def fit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> "DRLearner":
        """Fit the DR-Learner."""
        # Stage 1: Cross-fit nuisances
        m1_pred, m0_pred, e_pred, _ = self.cross_fitter.fit_nuisances_crossfit(
            X, D, Y, self.nuisance_pair
        )
        
        # Compute pseudo-outcomes
        gamma = self._compute_pseudo_outcomes(Y, D, m1_pred, m0_pred, e_pred)
        
        # Stage 2: Regress pseudo-outcomes on X
        self.cate_model.fit(X, gamma)
        
        # Predict CATE
        tau_pred = self.cate_model.predict(X)
        
        # Compute ATE
        ate = np.mean(tau_pred)
        ate_se = np.std(tau_pred) / np.sqrt(len(tau_pred))
        
        self._result = CATEResult(
            tau_pred=tau_pred,
            ate=ate,
            ate_se=ate_se
        )
        
        self._fitted = True
        return self
    
    def predict(self, X: NDArray) -> NDArray:
        """Predict CATE for new observations."""
        if not self._fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.cate_model.predict(X)
    
    @property
    def result(self) -> CATEResult:
        """Get estimation results."""
        if not self._fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        return self._result


# =============================================================================
# Utility Functions
# =============================================================================

def evaluate_ate_estimator(
    result: DMLResult,
    true_ate: float
) -> Dict[str, float]:
    """
    Evaluate ATE estimator performance.
    
    Parameters
    ----------
    result : DMLResult
        Estimation result
    true_ate : float
        True ATE value
        
    Returns
    -------
    Dict with performance metrics
    """
    bias = result.ate - true_ate
    rmse = np.abs(bias)  # For single estimate, RMSE = |bias|
    covers = result.ci_lower <= true_ate <= result.ci_upper
    ci_length = result.ci_upper - result.ci_lower
    
    return {
        "estimate": result.ate,
        "true_ate": true_ate,
        "bias": bias,
        "rmse": rmse,
        "se": result.se,
        "ci_lower": result.ci_lower,
        "ci_upper": result.ci_upper,
        "covers": float(covers),
        "ci_length": ci_length,
        "eif_variance": result.eif_variance
    }


def evaluate_cate_estimator(
    result: CATEResult,
    true_tau: NDArray,
    true_ate: float
) -> Dict[str, float]:
    """
    Evaluate CATE estimator performance.
    
    Parameters
    ----------
    result : CATEResult
        Estimation result
    true_tau : NDArray
        True CATE values
    true_ate : float
        True ATE value
        
    Returns
    -------
    Dict with performance metrics
    """
    tau_mse = np.mean((result.tau_pred - true_tau)**2)
    tau_bias = np.mean(result.tau_pred - true_tau)
    ate_bias = result.ate - true_ate
    
    # Rank correlation (for heterogeneity detection)
    from scipy.stats import spearmanr
    rank_corr, _ = spearmanr(result.tau_pred, true_tau)
    
    return {
        "tau_mse": tau_mse,
        "tau_rmse": np.sqrt(tau_mse),
        "tau_bias": tau_bias,
        "ate_estimate": result.ate,
        "ate_bias": ate_bias,
        "rank_correlation": rank_corr
    }
