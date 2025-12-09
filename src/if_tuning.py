"""
Influence-Function Based Hyperparameter Tuning
===============================================

Core implementation of EIF-based hyperparameter tuning from the proposal.

Key equations:
    
EIF Risk (Eq. 17):
    L_IF(λ) = Var(ψ(W; η̂_λ)) + ρ * B̂(λ)

Empirical EIF Risk (Eq. 18):
    L̂_IF(λ) = (1/n) Σ (ψ̂_i(λ) - ψ̄(λ))²

Hyperparameter Selection (Eq. 19):
    λ̂ = argmin_{λ ∈ Λ} L̂_IF(λ)

This module implements:
1. EIF risk computation via cross-fitting
2. Grid search optimization
3. Gradient-based optimization (for differentiable models)
4. Bayesian optimization wrapper
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable, Any, Union
from numpy.typing import NDArray
import warnings
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed

from .data_generation import CausalData
from .nuisance_models import (
    NuisancePair, OutcomeModel, PropensityModel,
    create_nuisance_pair, HyperparameterSpec,
    OUTCOME_MODELS, PROPENSITY_MODELS
)
from .estimators import (
    DMLEstimator, DMLResult, CrossFitter,
    compute_eif_ate, compute_ate_from_eif
)


@dataclass
class IFTuningResult:
    """Container for IF-based hyperparameter tuning results."""
    best_hyperparameters: Dict[str, Any]
    best_eif_variance: float
    best_ate: float
    best_se: float
    all_results: List[Dict[str, Any]]
    optimization_path: Optional[List[Dict]] = None
    
    def summary(self) -> str:
        """Return a summary string."""
        lines = [
            "IF-Based Hyperparameter Tuning Results",
            "=" * 40,
            f"Best EIF Variance: {self.best_eif_variance:.6f}",
            f"Best ATE Estimate: {self.best_ate:.4f} (SE: {self.best_se:.4f})",
            "",
            "Best Hyperparameters:",
        ]
        for key, val in self.best_hyperparameters.items():
            lines.append(f"  {key}: {val}")
        return "\n".join(lines)


# =============================================================================
# Core EIF Risk Computation
# =============================================================================

def compute_eif_risk(
    X: NDArray,
    D: NDArray,
    Y: NDArray,
    nuisance_pair: NuisancePair,
    n_folds: int = 5,
    random_state: Optional[int] = None,
    bias_penalty: float = 0.0,
    return_details: bool = False
) -> Union[float, Tuple[float, Dict]]:
    """
    Compute the empirical EIF-based risk for given hyperparameters.
    
    L̂_IF(λ) = Var(ψ̂(λ)) + ρ * B̂(λ)
    
    where ψ̂_i(λ) are cross-fitted EIF pseudo-residuals.
    
    Parameters
    ----------
    X : NDArray
        Covariates (n, p)
    D : NDArray
        Treatment indicators (n,)
    Y : NDArray
        Outcomes (n,)
    nuisance_pair : NuisancePair
        Nuisance models with hyperparameters to evaluate
    n_folds : int
        Number of cross-fitting folds
    random_state : int, optional
        Random seed for reproducibility
    bias_penalty : float
        Weight ρ for bias penalty term (default 0 = variance only)
    return_details : bool
        Whether to return additional details
        
    Returns
    -------
    float or Tuple[float, Dict]
        EIF risk value, optionally with details dict
    """
    cross_fitter = CrossFitter(n_folds=n_folds, random_state=random_state)
    
    # Cross-fit nuisances and get predictions
    m1_pred, m0_pred, e_pred, fitted_models = cross_fitter.fit_nuisances_crossfit(
        X, D, Y, nuisance_pair
    )
    
    # Compute EIF values
    eif_values = compute_eif_ate(Y, D, X, m1_pred, m0_pred, e_pred)
    
    # EIF risk = variance of centered EIF
    ate_estimate = np.mean(eif_values)
    eif_centered = eif_values - ate_estimate
    eif_variance = np.var(eif_centered, ddof=1)
    
    # Optional bias penalty (e.g., based on difference between folds)
    bias_term = 0.0
    if bias_penalty > 0:
        # Simple bias diagnostic: variance of fold-specific ATE estimates
        fold_ates = []
        for k, info in fitted_models.items():
            val_idx = info["val_idx"]
            fold_ate = np.mean(eif_values[val_idx])
            fold_ates.append(fold_ate)
        bias_term = np.var(fold_ates) * bias_penalty
    
    eif_risk = eif_variance + bias_term
    
    if return_details:
        details = {
            "eif_variance": eif_variance,
            "bias_term": bias_term,
            "ate": ate_estimate,
            "se": np.sqrt(eif_variance / len(Y)),
            "eif_values": eif_values,
            "m1_pred": m1_pred,
            "m0_pred": m0_pred,
            "e_pred": e_pred
        }
        return eif_risk, details
    
    return eif_risk


def compute_eif_risk_from_data(
    data: CausalData,
    nuisance_pair: NuisancePair,
    **kwargs
) -> Union[float, Tuple[float, Dict]]:
    """Convenience wrapper for compute_eif_risk using CausalData."""
    return compute_eif_risk(data.X, data.D, data.Y, nuisance_pair, **kwargs)


# =============================================================================
# Hyperparameter Space Definition
# =============================================================================

@dataclass
class HyperparameterSpace:
    """
    Defines the hyperparameter search space for IF-based tuning.
    
    Supports both outcome and propensity model hyperparameters.
    """
    outcome_specs: List[HyperparameterSpec] = field(default_factory=list)
    propensity_specs: List[HyperparameterSpec] = field(default_factory=list)
    
    @classmethod
    def from_nuisance_pair(cls, nuisance_pair: NuisancePair) -> "HyperparameterSpace":
        """Create space from nuisance pair's default specs."""
        return cls(
            outcome_specs=nuisance_pair.outcome_model.get_hyperparameter_specs(),
            propensity_specs=nuisance_pair.propensity_model.get_hyperparameter_specs()
        )
    
    def sample_random(
        self,
        rng: np.random.Generator
    ) -> Dict[str, Dict[str, Any]]:
        """Sample random hyperparameters from the space."""
        outcome_params = {
            spec.name: spec.sample(rng) for spec in self.outcome_specs
        }
        propensity_params = {
            spec.name: spec.sample(rng) for spec in self.propensity_specs
        }
        return {"outcome": outcome_params, "propensity": propensity_params}
    
    def create_grid(
        self,
        n_points_per_dim: int = 5
    ) -> List[Dict[str, Dict[str, Any]]]:
        """Create a grid of hyperparameter configurations."""
        from itertools import product
        
        # Create grid for each parameter
        outcome_grids = {}
        for spec in self.outcome_specs:
            if spec.log_scale:
                values = np.exp(np.linspace(
                    np.log(spec.low), np.log(spec.high), n_points_per_dim
                ))
            else:
                values = np.linspace(spec.low, spec.high, n_points_per_dim)
            outcome_grids[spec.name] = [spec.dtype(v) for v in values]
        
        propensity_grids = {}
        for spec in self.propensity_specs:
            if spec.log_scale:
                values = np.exp(np.linspace(
                    np.log(spec.low), np.log(spec.high), n_points_per_dim
                ))
            else:
                values = np.linspace(spec.low, spec.high, n_points_per_dim)
            propensity_grids[spec.name] = [spec.dtype(v) for v in values]
        
        # Generate all combinations
        configs = []
        
        outcome_keys = list(outcome_grids.keys())
        propensity_keys = list(propensity_grids.keys())
        
        outcome_values = [outcome_grids[k] for k in outcome_keys]
        propensity_values = [propensity_grids[k] for k in propensity_keys]
        
        for o_vals in product(*outcome_values):
            for p_vals in product(*propensity_values):
                config = {
                    "outcome": dict(zip(outcome_keys, o_vals)),
                    "propensity": dict(zip(propensity_keys, p_vals))
                }
                configs.append(config)
        
        return configs


# =============================================================================
# Grid Search Optimizer
# =============================================================================

class IFGridSearchTuner:
    """
    Grid search for IF-based hyperparameter tuning.
    
    Evaluates EIF risk on a grid of hyperparameter configurations
    and selects the one with minimum risk.
    """
    
    def __init__(
        self,
        outcome_type: str = "rf",
        propensity_type: str = "rf",
        n_folds: int = 5,
        n_grid_points: int = 3,
        bias_penalty: float = 0.0,
        random_state: Optional[int] = None,
        n_jobs: int = 1,
        verbose: bool = True
    ):
        """
        Initialize grid search tuner.
        
        Parameters
        ----------
        outcome_type : str
            Type of outcome model ("rf", "gb", "elasticnet", "mlp")
        propensity_type : str
            Type of propensity model ("rf", "gb", "logistic", "mlp")
        n_folds : int
            Number of cross-fitting folds
        n_grid_points : int
            Number of points per hyperparameter dimension
        bias_penalty : float
            Weight for bias penalty in EIF risk
        random_state : int, optional
            Random seed
        n_jobs : int
            Number of parallel jobs (1 = sequential)
        verbose : bool
            Whether to print progress
        """
        self.outcome_type = outcome_type
        self.propensity_type = propensity_type
        self.n_folds = n_folds
        self.n_grid_points = n_grid_points
        self.bias_penalty = bias_penalty
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        
        self._result: Optional[IFTuningResult] = None
    
    def _evaluate_config(
        self,
        config: Dict,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> Dict:
        """Evaluate a single hyperparameter configuration."""
        try:
            # Create nuisance pair with config
            nuisance_pair = create_nuisance_pair(
                outcome_type=self.outcome_type,
                propensity_type=self.propensity_type,
                random_state=self.random_state,
                outcome_kwargs=config["outcome"],
                propensity_kwargs=config["propensity"]
            )
            
            # Compute EIF risk
            eif_risk, details = compute_eif_risk(
                X, D, Y, nuisance_pair,
                n_folds=self.n_folds,
                random_state=self.random_state,
                bias_penalty=self.bias_penalty,
                return_details=True
            )
            
            return {
                "config": config,
                "eif_risk": eif_risk,
                "eif_variance": details["eif_variance"],
                "ate": details["ate"],
                "se": details["se"],
                "success": True
            }
        except Exception as e:
            return {
                "config": config,
                "eif_risk": np.inf,
                "eif_variance": np.inf,
                "ate": np.nan,
                "se": np.nan,
                "success": False,
                "error": str(e)
            }
    
    def fit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray,
        param_grid: Optional[List[Dict]] = None
    ) -> "IFGridSearchTuner":
        """
        Run grid search to find optimal hyperparameters.
        
        Parameters
        ----------
        X : NDArray
            Covariates
        D : NDArray
            Treatment indicators
        Y : NDArray
            Outcomes
        param_grid : List[Dict], optional
            Custom parameter grid. If None, generates from model specs.
            
        Returns
        -------
        self
        """
        # Create parameter grid if not provided
        if param_grid is None:
            base_pair = create_nuisance_pair(
                self.outcome_type, self.propensity_type, self.random_state
            )
            space = HyperparameterSpace.from_nuisance_pair(base_pair)
            param_grid = space.create_grid(self.n_grid_points)
        
        if self.verbose:
            print(f"IF-based Grid Search: evaluating {len(param_grid)} configurations")
        
        # Evaluate all configurations
        all_results = []
        
        for i, config in enumerate(param_grid):
            result = self._evaluate_config(config, X, D, Y)
            all_results.append(result)
            
            if self.verbose and (i + 1) % max(1, len(param_grid) // 10) == 0:
                print(f"  Progress: {i+1}/{len(param_grid)}")
        
        # Find best configuration
        valid_results = [r for r in all_results if r["success"]]
        if not valid_results:
            raise ValueError("All hyperparameter configurations failed!")
        
        best_result = min(valid_results, key=lambda x: x["eif_risk"])
        
        self._result = IFTuningResult(
            best_hyperparameters=best_result["config"],
            best_eif_variance=best_result["eif_variance"],
            best_ate=best_result["ate"],
            best_se=best_result["se"],
            all_results=all_results
        )
        
        if self.verbose:
            print(f"\nBest EIF variance: {best_result['eif_variance']:.6f}")
            print(f"Best ATE: {best_result['ate']:.4f}")
        
        return self
    
    def fit_from_data(self, data: CausalData, **kwargs) -> "IFGridSearchTuner":
        """Convenience method to fit from CausalData."""
        return self.fit(data.X, data.D, data.Y, **kwargs)
    
    @property
    def result(self) -> IFTuningResult:
        """Get tuning results."""
        if self._result is None:
            raise ValueError("Tuner not fitted. Call fit() first.")
        return self._result
    
    def get_best_estimator(self) -> DMLEstimator:
        """Get DML estimator with best hyperparameters."""
        if self._result is None:
            raise ValueError("Tuner not fitted. Call fit() first.")
        
        best_config = self._result.best_hyperparameters
        nuisance_pair = create_nuisance_pair(
            outcome_type=self.outcome_type,
            propensity_type=self.propensity_type,
            random_state=self.random_state,
            outcome_kwargs=best_config["outcome"],
            propensity_kwargs=best_config["propensity"]
        )
        
        return DMLEstimator(
            nuisance_pair=nuisance_pair,
            n_folds=self.n_folds,
            random_state=self.random_state
        )


# =============================================================================
# Random Search Optimizer
# =============================================================================

class IFRandomSearchTuner:
    """
    Random search for IF-based hyperparameter tuning.
    
    More efficient than grid search in high-dimensional spaces.
    """
    
    def __init__(
        self,
        outcome_type: str = "rf",
        propensity_type: str = "rf",
        n_folds: int = 5,
        n_iter: int = 50,
        bias_penalty: float = 0.0,
        random_state: Optional[int] = None,
        verbose: bool = True
    ):
        self.outcome_type = outcome_type
        self.propensity_type = propensity_type
        self.n_folds = n_folds
        self.n_iter = n_iter
        self.bias_penalty = bias_penalty
        self.random_state = random_state
        self.verbose = verbose
        
        self._result: Optional[IFTuningResult] = None
    
    def fit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> "IFRandomSearchTuner":
        """Run random search for optimal hyperparameters."""
        rng = np.random.default_rng(self.random_state)
        
        # Get hyperparameter space
        base_pair = create_nuisance_pair(
            self.outcome_type, self.propensity_type, self.random_state
        )
        space = HyperparameterSpace.from_nuisance_pair(base_pair)
        
        if self.verbose:
            print(f"IF-based Random Search: {self.n_iter} iterations")
        
        all_results = []
        best_risk = np.inf
        best_result = None
        
        for i in range(self.n_iter):
            # Sample random configuration
            config = space.sample_random(rng)
            
            try:
                nuisance_pair = create_nuisance_pair(
                    outcome_type=self.outcome_type,
                    propensity_type=self.propensity_type,
                    random_state=self.random_state,
                    outcome_kwargs=config["outcome"],
                    propensity_kwargs=config["propensity"]
                )
                
                eif_risk, details = compute_eif_risk(
                    X, D, Y, nuisance_pair,
                    n_folds=self.n_folds,
                    random_state=self.random_state,
                    bias_penalty=self.bias_penalty,
                    return_details=True
                )
                
                result = {
                    "config": config,
                    "eif_risk": eif_risk,
                    "eif_variance": details["eif_variance"],
                    "ate": details["ate"],
                    "se": details["se"],
                    "success": True
                }
                
                if eif_risk < best_risk:
                    best_risk = eif_risk
                    best_result = result
                    
            except Exception as e:
                result = {
                    "config": config,
                    "eif_risk": np.inf,
                    "success": False,
                    "error": str(e)
                }
            
            all_results.append(result)
            
            if self.verbose and (i + 1) % max(1, self.n_iter // 10) == 0:
                print(f"  Iter {i+1}/{self.n_iter}, best EIF var: {best_risk:.6f}")
        
        if best_result is None:
            raise ValueError("All configurations failed!")
        
        self._result = IFTuningResult(
            best_hyperparameters=best_result["config"],
            best_eif_variance=best_result["eif_variance"],
            best_ate=best_result["ate"],
            best_se=best_result["se"],
            all_results=all_results
        )
        
        return self
    
    def fit_from_data(self, data: CausalData) -> "IFRandomSearchTuner":
        """Convenience method to fit from CausalData."""
        return self.fit(data.X, data.D, data.Y)
    
    @property
    def result(self) -> IFTuningResult:
        if self._result is None:
            raise ValueError("Tuner not fitted. Call fit() first.")
        return self._result
    
    def get_best_estimator(self) -> DMLEstimator:
        """Get DML estimator with best hyperparameters."""
        if self._result is None:
            raise ValueError("Tuner not fitted. Call fit() first.")
        
        best_config = self._result.best_hyperparameters
        nuisance_pair = create_nuisance_pair(
            outcome_type=self.outcome_type,
            propensity_type=self.propensity_type,
            random_state=self.random_state,
            outcome_kwargs=best_config["outcome"],
            propensity_kwargs=best_config["propensity"]
        )
        
        return DMLEstimator(
            nuisance_pair=nuisance_pair,
            n_folds=self.n_folds,
            random_state=self.random_state
        )


# =============================================================================
# Bayesian Optimization (Optional, requires scikit-optimize)
# =============================================================================

class IFBayesianTuner:
    """
    Bayesian optimization for IF-based hyperparameter tuning.
    
    Uses Gaussian Process surrogate to efficiently search the space.
    Requires scikit-optimize package.
    """
    
    def __init__(
        self,
        outcome_type: str = "rf",
        propensity_type: str = "rf",
        n_folds: int = 5,
        n_iter: int = 30,
        n_initial: int = 10,
        bias_penalty: float = 0.0,
        random_state: Optional[int] = None,
        verbose: bool = True
    ):
        self.outcome_type = outcome_type
        self.propensity_type = propensity_type
        self.n_folds = n_folds
        self.n_iter = n_iter
        self.n_initial = n_initial
        self.bias_penalty = bias_penalty
        self.random_state = random_state
        self.verbose = verbose
        
        self._result: Optional[IFTuningResult] = None
    
    def fit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> "IFBayesianTuner":
        """Run Bayesian optimization for hyperparameters."""
        try:
            from skopt import gp_minimize
            from skopt.space import Real, Integer
        except ImportError:
            raise ImportError(
                "Bayesian optimization requires scikit-optimize. "
                "Install with: pip install scikit-optimize"
            )
        
        # Build search space
        base_pair = create_nuisance_pair(
            self.outcome_type, self.propensity_type, self.random_state
        )
        hp_space = HyperparameterSpace.from_nuisance_pair(base_pair)
        
        # Convert to skopt space
        dimensions = []
        dim_names = []
        dim_info = []  # (model_type, param_name, dtype)
        
        for spec in hp_space.outcome_specs:
            if spec.dtype == int:
                dim = Integer(int(spec.low), int(spec.high), name=f"outcome_{spec.name}")
            else:
                if spec.log_scale:
                    dim = Real(spec.low, spec.high, prior='log-uniform', 
                              name=f"outcome_{spec.name}")
                else:
                    dim = Real(spec.low, spec.high, name=f"outcome_{spec.name}")
            dimensions.append(dim)
            dim_names.append(f"outcome_{spec.name}")
            dim_info.append(("outcome", spec.name, spec.dtype))
        
        for spec in hp_space.propensity_specs:
            if spec.dtype == int:
                dim = Integer(int(spec.low), int(spec.high), name=f"propensity_{spec.name}")
            else:
                if spec.log_scale:
                    dim = Real(spec.low, spec.high, prior='log-uniform',
                              name=f"propensity_{spec.name}")
                else:
                    dim = Real(spec.low, spec.high, name=f"propensity_{spec.name}")
            dimensions.append(dim)
            dim_names.append(f"propensity_{spec.name}")
            dim_info.append(("propensity", spec.name, spec.dtype))
        
        all_results = []
        
        def objective(params):
            # Convert flat params to config dict
            config = {"outcome": {}, "propensity": {}}
            for val, (model_type, param_name, dtype) in zip(params, dim_info):
                config[model_type][param_name] = dtype(val)
            
            try:
                nuisance_pair = create_nuisance_pair(
                    outcome_type=self.outcome_type,
                    propensity_type=self.propensity_type,
                    random_state=self.random_state,
                    outcome_kwargs=config["outcome"],
                    propensity_kwargs=config["propensity"]
                )
                
                eif_risk, details = compute_eif_risk(
                    X, D, Y, nuisance_pair,
                    n_folds=self.n_folds,
                    random_state=self.random_state,
                    bias_penalty=self.bias_penalty,
                    return_details=True
                )
                
                all_results.append({
                    "config": config,
                    "eif_risk": eif_risk,
                    "eif_variance": details["eif_variance"],
                    "ate": details["ate"],
                    "se": details["se"],
                    "success": True
                })
                
                return eif_risk
                
            except Exception as e:
                all_results.append({
                    "config": config,
                    "eif_risk": 1e10,
                    "success": False,
                    "error": str(e)
                })
                return 1e10
        
        if self.verbose:
            print(f"IF-based Bayesian Optimization: {self.n_iter} iterations")
        
        # Run optimization
        result = gp_minimize(
            objective,
            dimensions,
            n_calls=self.n_iter,
            n_initial_points=self.n_initial,
            random_state=self.random_state,
            verbose=self.verbose
        )
        
        # Extract best result
        best_params = result.x
        best_config = {"outcome": {}, "propensity": {}}
        for val, (model_type, param_name, dtype) in zip(best_params, dim_info):
            best_config[model_type][param_name] = dtype(val)
        
        # Find best result details
        best_result = min(
            [r for r in all_results if r["success"]],
            key=lambda x: x["eif_risk"]
        )
        
        self._result = IFTuningResult(
            best_hyperparameters=best_config,
            best_eif_variance=best_result["eif_variance"],
            best_ate=best_result["ate"],
            best_se=best_result["se"],
            all_results=all_results,
            optimization_path=[{"x": r.x, "fun": r.fun} 
                             for r in [result] if hasattr(r, 'x_iters')]
        )
        
        return self
    
    def fit_from_data(self, data: CausalData) -> "IFBayesianTuner":
        """Convenience method to fit from CausalData."""
        return self.fit(data.X, data.D, data.Y)
    
    @property
    def result(self) -> IFTuningResult:
        if self._result is None:
            raise ValueError("Tuner not fitted. Call fit() first.")
        return self._result
    
    def get_best_estimator(self) -> DMLEstimator:
        """Get DML estimator with best hyperparameters."""
        if self._result is None:
            raise ValueError("Tuner not fitted. Call fit() first.")
        
        best_config = self._result.best_hyperparameters
        nuisance_pair = create_nuisance_pair(
            outcome_type=self.outcome_type,
            propensity_type=self.propensity_type,
            random_state=self.random_state,
            outcome_kwargs=best_config["outcome"],
            propensity_kwargs=best_config["propensity"]
        )
        
        return DMLEstimator(
            nuisance_pair=nuisance_pair,
            n_folds=self.n_folds,
            random_state=self.random_state
        )


# =============================================================================
# Combined IF Tuner (High-level API)
# =============================================================================

class IFHyperparameterTuner:
    """
    High-level API for IF-based hyperparameter tuning.
    
    Wraps different optimization strategies with a unified interface.
    """
    
    def __init__(
        self,
        outcome_type: str = "rf",
        propensity_type: str = "rf",
        n_folds: int = 5,
        optimization: str = "random",
        n_iter: int = 50,
        bias_penalty: float = 0.0,
        random_state: Optional[int] = None,
        verbose: bool = True
    ):
        """
        Initialize IF hyperparameter tuner.
        
        Parameters
        ----------
        outcome_type : str
            Type of outcome model
        propensity_type : str
            Type of propensity model
        n_folds : int
            Number of cross-fitting folds
        optimization : str
            Optimization strategy: "grid", "random", or "bayesian"
        n_iter : int
            Number of iterations (for random/bayesian) or grid points per dim
        bias_penalty : float
            Weight for bias penalty in EIF risk
        random_state : int, optional
            Random seed
        verbose : bool
            Print progress
        """
        self.outcome_type = outcome_type
        self.propensity_type = propensity_type
        self.n_folds = n_folds
        self.optimization = optimization
        self.n_iter = n_iter
        self.bias_penalty = bias_penalty
        self.random_state = random_state
        self.verbose = verbose
        
        self._tuner = None
        self._fitted = False
    
    def fit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> "IFHyperparameterTuner":
        """
        Fit the hyperparameter tuner.
        
        Parameters
        ----------
        X, D, Y : NDArray
            Causal inference data
            
        Returns
        -------
        self
        """
        if self.optimization == "grid":
            self._tuner = IFGridSearchTuner(
                outcome_type=self.outcome_type,
                propensity_type=self.propensity_type,
                n_folds=self.n_folds,
                n_grid_points=self.n_iter,
                bias_penalty=self.bias_penalty,
                random_state=self.random_state,
                verbose=self.verbose
            )
        elif self.optimization == "random":
            self._tuner = IFRandomSearchTuner(
                outcome_type=self.outcome_type,
                propensity_type=self.propensity_type,
                n_folds=self.n_folds,
                n_iter=self.n_iter,
                bias_penalty=self.bias_penalty,
                random_state=self.random_state,
                verbose=self.verbose
            )
        elif self.optimization == "bayesian":
            self._tuner = IFBayesianTuner(
                outcome_type=self.outcome_type,
                propensity_type=self.propensity_type,
                n_folds=self.n_folds,
                n_iter=self.n_iter,
                bias_penalty=self.bias_penalty,
                random_state=self.random_state,
                verbose=self.verbose
            )
        else:
            raise ValueError(f"Unknown optimization: {self.optimization}")
        
        self._tuner.fit(X, D, Y)
        self._fitted = True
        return self
    
    def fit_from_data(self, data: CausalData) -> "IFHyperparameterTuner":
        """Convenience method to fit from CausalData."""
        return self.fit(data.X, data.D, data.Y)
    
    @property
    def result(self) -> IFTuningResult:
        """Get tuning results."""
        if not self._fitted:
            raise ValueError("Tuner not fitted. Call fit() first.")
        return self._tuner.result
    
    def get_best_estimator(self) -> DMLEstimator:
        """Get DML estimator with optimal hyperparameters."""
        if not self._fitted:
            raise ValueError("Tuner not fitted. Call fit() first.")
        return self._tuner.get_best_estimator()
    
    def fit_and_estimate(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> DMLResult:
        """
        Fit tuner, select hyperparameters, and estimate ATE.
        
        Convenience method that does tuning and final estimation.
        
        Parameters
        ----------
        X, D, Y : NDArray
            Causal inference data
            
        Returns
        -------
        DMLResult
            Final estimation result with optimal hyperparameters
        """
        self.fit(X, D, Y)
        estimator = self.get_best_estimator()
        estimator.fit(X, D, Y)
        return estimator.result
