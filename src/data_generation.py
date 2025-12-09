"""
Data Generation Module
======================

Implements simulation designs from the proposal:
- DGP1: Standard ATE with mild nonlinearity
- DGP2: High-dimensional covariates with sparsity  
- DGP3: CATE estimation with heterogeneous treatment effects

All DGPs follow the potential outcomes framework:
    Y = D * Y(1) + (1-D) * Y(0)
    D ~ Bernoulli(e(X))
    
Where:
    m(d,x) = E[Y|D=d, X=x] - outcome regression
    e(x) = P(D=1|X=x) - propensity score
    tau(x) = E[Y(1) - Y(0)|X=x] - CATE
    theta = E[tau(X)] - ATE
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, Callable
from numpy.typing import NDArray


@dataclass
class CausalData:
    """Container for causal inference data."""
    X: NDArray[np.float64]          # Covariates (n, p)
    D: NDArray[np.int64]            # Treatment indicator (n,)
    Y: NDArray[np.float64]          # Observed outcome (n,)
    Y1: NDArray[np.float64]         # Potential outcome under treatment (n,)
    Y0: NDArray[np.float64]         # Potential outcome under control (n,)
    tau: NDArray[np.float64]        # Individual treatment effects (n,)
    e_true: NDArray[np.float64]     # True propensity scores (n,)
    m1_true: NDArray[np.float64]    # True E[Y|D=1,X] (n,)
    m0_true: NDArray[np.float64]    # True E[Y|D=0,X] (n,)
    ate: float                       # True ATE
    
    @property
    def n(self) -> int:
        return len(self.Y)
    
    @property
    def p(self) -> int:
        return self.X.shape[1]


def sigmoid(x: NDArray) -> NDArray:
    """Numerically stable sigmoid function."""
    return np.where(x >= 0, 
                    1 / (1 + np.exp(-x)), 
                    np.exp(x) / (1 + np.exp(x)))


def clip_propensity(e: NDArray, clip: float = 0.01) -> NDArray:
    """Clip propensity scores to ensure overlap."""
    return np.clip(e, clip, 1 - clip)


# =============================================================================
# DGP 1: Standard ATE with Mild Nonlinearity
# =============================================================================

def generate_dgp1(
    n: int = 2000,
    p: int = 10,
    ate_true: float = 1.0,
    noise_std: float = 1.0,
    propensity_strength: float = 0.5,
    outcome_nonlinearity: float = 0.5,
    seed: Optional[int] = None
) -> CausalData:
    """
    DGP 1: Standard ATE estimation with mild nonlinearity.
    
    Design from proposal Section 7.1:
    - X ~ N(0, Sigma) with AR(1) correlation
    - D ~ Bernoulli(sigmoid(propensity_strength * f_e(X)))
    - Y(d) = m(d,X) + epsilon, epsilon ~ N(0, noise_std^2)
    - CATE: tau(X) = ate_true + effect heterogeneity
    
    Parameters
    ----------
    n : int
        Sample size
    p : int
        Number of covariates
    ate_true : float
        True average treatment effect
    noise_std : float
        Standard deviation of outcome noise
    propensity_strength : float
        Controls confounding strength (0 = RCT, higher = more confounding)
    outcome_nonlinearity : float
        Controls nonlinearity in outcome model (0 = linear)
    seed : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    CausalData
        Data container with all observed and latent quantities
    """
    rng = np.random.default_rng(seed)
    
    # Generate covariates with AR(1) correlation structure
    rho = 0.5
    Sigma = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            Sigma[i, j] = rho ** abs(i - j)
    
    X = rng.multivariate_normal(np.zeros(p), Sigma, size=n)
    
    # Propensity score model (nonlinear in X)
    # e(X) = sigmoid(propensity_strength * (X1 + 0.5*X2^2 - X1*X3 + 0.25*X4))
    linear_ps = (X[:, 0] + 
                 0.5 * X[:, 1]**2 - 
                 X[:, 0] * X[:, 2] + 
                 0.25 * X[:, 3] if p > 3 else X[:, 0])
    e_true = sigmoid(propensity_strength * linear_ps)
    e_true = clip_propensity(e_true)
    
    # Treatment assignment
    D = rng.binomial(1, e_true)
    
    # Outcome model with mild nonlinearity
    # Base outcome: linear + nonlinear components
    linear_outcome = 0.5 * X[:, 0] + 0.3 * X[:, 1] - 0.2 * X[:, 2]
    if p > 4:
        linear_outcome += 0.1 * X[:, 4]
    
    nonlinear_outcome = outcome_nonlinearity * (
        0.5 * np.sin(np.pi * X[:, 0]) + 
        0.3 * X[:, 1]**2 - 
        0.2 * np.abs(X[:, 2])
    )
    
    # CATE with mild heterogeneity
    tau = ate_true + 0.3 * X[:, 0] - 0.2 * X[:, 1]
    
    # Potential outcomes
    baseline = linear_outcome + nonlinear_outcome
    m0_true = baseline
    m1_true = baseline + tau
    
    epsilon = rng.normal(0, noise_std, n)
    Y0 = m0_true + epsilon
    Y1 = m1_true + epsilon  # Same epsilon for consistency
    
    # Observed outcome
    Y = D * Y1 + (1 - D) * Y0
    
    # True ATE
    ate = np.mean(tau)
    
    return CausalData(
        X=X, D=D, Y=Y, Y1=Y1, Y0=Y0, tau=tau,
        e_true=e_true, m1_true=m1_true, m0_true=m0_true, ate=ate
    )


# =============================================================================
# DGP 2: High-Dimensional Covariates with Sparsity
# =============================================================================

def generate_dgp2(
    n: int = 2000,
    p: int = 100,
    s: int = 10,
    ate_true: float = 1.0,
    noise_std: float = 1.0,
    propensity_strength: float = 0.5,
    seed: Optional[int] = None
) -> CausalData:
    """
    DGP 2: High-dimensional covariates with sparsity.
    
    Design from proposal Section 7.1:
    - p large (e.g., 100), only s << p variables affect Y and D
    - Sparse linear models with some nonlinearity
    - Tests regularization parameter selection
    
    Parameters
    ----------
    n : int
        Sample size
    p : int
        Total number of covariates (high-dimensional)
    s : int
        Number of truly relevant covariates (sparse)
    ate_true : float
        True average treatment effect
    noise_std : float
        Standard deviation of outcome noise
    propensity_strength : float
        Controls confounding strength
    seed : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    CausalData
        Data container with all observed and latent quantities
    """
    rng = np.random.default_rng(seed)
    
    # Generate high-dimensional covariates (independent)
    X = rng.normal(0, 1, size=(n, p))
    
    # Active set: first s variables
    X_active = X[:, :s]
    
    # Propensity score (depends on first s/2 active variables)
    ps_vars = s // 2
    beta_e = rng.uniform(-1, 1, ps_vars)
    linear_ps = X_active[:, :ps_vars] @ beta_e
    # Add mild nonlinearity
    linear_ps += 0.3 * X_active[:, 0]**2 - 0.2 * X_active[:, 1] * X_active[:, 2]
    
    e_true = sigmoid(propensity_strength * linear_ps)
    e_true = clip_propensity(e_true)
    
    # Treatment assignment
    D = rng.binomial(1, e_true)
    
    # Outcome model (depends on all s active variables)
    beta_y = rng.uniform(-1, 1, s)
    baseline = X_active @ beta_y
    # Add nonlinearity
    baseline += 0.5 * np.sin(np.pi * X_active[:, 0]) + 0.3 * X_active[:, 1]**2
    
    # CATE (heterogeneous treatment effect depending on first few variables)
    tau = ate_true + 0.5 * X_active[:, 0] - 0.3 * X_active[:, 1] + 0.2 * X_active[:, 2]
    
    # Potential outcomes
    m0_true = baseline
    m1_true = baseline + tau
    
    epsilon = rng.normal(0, noise_std, n)
    Y0 = m0_true + epsilon
    Y1 = m1_true + epsilon
    
    # Observed outcome
    Y = D * Y1 + (1 - D) * Y0
    
    # True ATE
    ate = np.mean(tau)
    
    return CausalData(
        X=X, D=D, Y=Y, Y1=Y1, Y0=Y0, tau=tau,
        e_true=e_true, m1_true=m1_true, m0_true=m0_true, ate=ate
    )


# =============================================================================
# DGP 3: CATE Estimation with Strong Heterogeneity
# =============================================================================

def generate_dgp3(
    n: int = 2000,
    p: int = 10,
    ate_true: float = 0.5,
    noise_std: float = 0.5,
    propensity_strength: float = 0.3,
    heterogeneity_type: str = "nonlinear",
    seed: Optional[int] = None
) -> CausalData:
    """
    DGP 3: CATE estimation with strong treatment effect heterogeneity.
    
    Design from proposal Section 7.1:
    - Focus on heterogeneous treatment effects tau(x)
    - Tests DR-learner and R-learner variants
    - Different heterogeneity patterns
    
    Parameters
    ----------
    n : int
        Sample size
    p : int
        Number of covariates
    ate_true : float
        True average treatment effect (mean of tau)
    noise_std : float
        Standard deviation of outcome noise
    propensity_strength : float
        Controls confounding strength
    heterogeneity_type : str
        Type of treatment effect heterogeneity:
        - "linear": tau(x) = ate + beta' * x
        - "nonlinear": tau(x) = nonlinear function of x
        - "step": tau(x) = different effects for subgroups
    seed : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    CausalData
        Data container with all observed and latent quantities
    """
    rng = np.random.default_rng(seed)
    
    # Generate covariates
    X = rng.normal(0, 1, size=(n, p))
    
    # Propensity score (mild confounding)
    linear_ps = 0.5 * X[:, 0] + 0.3 * X[:, 1] - 0.2 * X[:, 0] * X[:, 1]
    e_true = sigmoid(propensity_strength * linear_ps)
    e_true = clip_propensity(e_true)
    
    # Treatment assignment
    D = rng.binomial(1, e_true)
    
    # CATE function depending on heterogeneity type
    if heterogeneity_type == "linear":
        tau = ate_true + 0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 2]
    elif heterogeneity_type == "nonlinear":
        tau = (ate_true + 
               np.sin(np.pi * X[:, 0]) + 
               0.5 * X[:, 1]**2 - 
               0.3 * np.abs(X[:, 2]) +
               0.5 * np.tanh(X[:, 0] * X[:, 1]))
    elif heterogeneity_type == "step":
        # Subgroup-based treatment effects
        tau = np.where(X[:, 0] > 0,
                      ate_true + 1.0,
                      ate_true - 0.5)
        tau = np.where(X[:, 1] > 0, tau + 0.5, tau - 0.25)
    else:
        raise ValueError(f"Unknown heterogeneity_type: {heterogeneity_type}")
    
    # Center tau to have mean = ate_true (approximately)
    tau = tau - np.mean(tau) + ate_true
    
    # Baseline outcome (affects both Y0 and Y1)
    baseline = (0.5 * X[:, 0] + 
                0.3 * X[:, 1]**2 - 
                0.2 * np.sin(np.pi * X[:, 2]) +
                0.1 * X[:, 3] if p > 3 else 0.5 * X[:, 0])
    
    # Potential outcomes
    m0_true = baseline
    m1_true = baseline + tau
    
    epsilon = rng.normal(0, noise_std, n)
    Y0 = m0_true + epsilon
    Y1 = m1_true + epsilon
    
    # Observed outcome
    Y = D * Y1 + (1 - D) * Y0
    
    # True ATE
    ate = np.mean(tau)
    
    return CausalData(
        X=X, D=D, Y=Y, Y1=Y1, Y0=Y0, tau=tau,
        e_true=e_true, m1_true=m1_true, m0_true=m0_true, ate=ate
    )


# =============================================================================
# Factory Function
# =============================================================================

def generate_data(
    dgp: str = "dgp1",
    n: int = 2000,
    seed: Optional[int] = None,
    **kwargs
) -> CausalData:
    """
    Factory function to generate data from specified DGP.
    
    Parameters
    ----------
    dgp : str
        Data generating process: "dgp1", "dgp2", or "dgp3"
    n : int
        Sample size
    seed : int, optional
        Random seed
    **kwargs
        Additional arguments passed to specific DGP function
        
    Returns
    -------
    CausalData
        Generated data
    """
    dgp_functions = {
        "dgp1": generate_dgp1,
        "dgp2": generate_dgp2,
        "dgp3": generate_dgp3,
    }
    
    if dgp not in dgp_functions:
        raise ValueError(f"Unknown DGP: {dgp}. Choose from {list(dgp_functions.keys())}")
    
    return dgp_functions[dgp](n=n, seed=seed, **kwargs)


# =============================================================================
# Utilities for Oracle Quantities
# =============================================================================

def compute_oracle_eif(data: CausalData) -> NDArray[np.float64]:
    """
    Compute the efficient influence function using true nuisance functions.
    
    EIF(W; eta_0, theta_0) = 
        {D/e(X) - (1-D)/(1-e(X))} * (Y - m(D,X)) + m(1,X) - m(0,X) - theta
    
    Parameters
    ----------
    data : CausalData
        Data with true nuisance values
        
    Returns
    -------
    NDArray
        EIF values for each observation
    """
    # True nuisances
    e = data.e_true
    m_obs = np.where(data.D == 1, data.m1_true, data.m0_true)
    
    # IPW weights
    weights = data.D / e - (1 - data.D) / (1 - e)
    
    # Residual
    residual = data.Y - m_obs
    
    # EIF components
    ipw_term = weights * residual
    outcome_term = data.m1_true - data.m0_true
    
    eif = ipw_term + outcome_term - data.ate
    
    return eif


def compute_semiparametric_efficiency_bound(data: CausalData) -> float:
    """
    Compute the semiparametric efficiency bound for ATE estimation.
    
    Var(EIF) = E[{D/e(X) - (1-D)/(1-e(X))}^2 * Var(Y|D,X)] + Var(tau(X))
    
    For our DGPs with constant noise variance, this simplifies.
    
    Parameters
    ----------
    data : CausalData
        Data with true nuisance values
        
    Returns
    -------
    float
        Efficiency bound (asymptotic variance)
    """
    eif = compute_oracle_eif(data)
    return np.var(eif)
