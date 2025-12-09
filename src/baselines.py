"""
Baseline Methods
================

Standard hyperparameter tuning baselines for comparison:
1. Prediction-based CV tuning (standard DML practice)
2. Super Learner with EIF-based model selection
3. Oracle (using true nuisances, theoretical benchmark)

These baselines follow the proposal's experimental design (Section 7).
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from numpy.typing import NDArray
from sklearn.model_selection import cross_val_score, KFold
import warnings

from .data_generation import CausalData
from .nuisance_models import (
    NuisancePair, OutcomeModel, PropensityModel,
    create_nuisance_pair, create_outcome_model, create_propensity_model,
    OUTCOME_MODELS, PROPENSITY_MODELS
)
from .estimators import (
    DMLEstimator, DMLResult, CrossFitter,
    compute_eif_ate, compute_ate_from_eif
)
from .if_tuning import HyperparameterSpace


@dataclass
class BaselineTuningResult:
    """Container for baseline tuning results."""
    method: str
    best_hyperparameters: Dict[str, Any]
    ate: float
    se: float
    eif_variance: float
    cv_score_outcome: Optional[float] = None
    cv_score_propensity: Optional[float] = None
    all_results: Optional[List[Dict]] = None


# =============================================================================
# Prediction-Based Cross-Validation Tuning
# =============================================================================

class PredictionCVTuner:
    """
    Standard prediction-based hyperparameter tuning.
    
    This is the conventional approach in DML:
    - Tune outcome model hyperparameters to minimize prediction MSE
    - Tune propensity model hyperparameters to minimize log-loss
    - Use tuned nuisances in DML estimator
    
    This baseline is described in proposal Section 7.1.
    """
    
    def __init__(
        self,
        outcome_type: str = "rf",
        propensity_type: str = "rf",
        n_folds: int = 5,
        n_cv_folds: int = 5,
        n_grid_points: int = 3,
        random_state: Optional[int] = None,
        verbose: bool = True
    ):
        """
        Initialize prediction CV tuner.
        
        Parameters
        ----------
        outcome_type : str
            Type of outcome model
        propensity_type : str
            Type of propensity model
        n_folds : int
            Number of cross-fitting folds for final DML
        n_cv_folds : int
            Number of CV folds for hyperparameter tuning
        n_grid_points : int
            Number of grid points per hyperparameter
        random_state : int, optional
            Random seed
        verbose : bool
            Print progress
        """
        self.outcome_type = outcome_type
        self.propensity_type = propensity_type
        self.n_folds = n_folds
        self.n_cv_folds = n_cv_folds
        self.n_grid_points = n_grid_points
        self.random_state = random_state
        self.verbose = verbose
        
        self._result: Optional[BaselineTuningResult] = None
        self._best_outcome_params: Optional[Dict] = None
        self._best_propensity_params: Optional[Dict] = None
    
    def _tune_outcome_model(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> Tuple[Dict, float]:
        """Tune outcome model using prediction CV."""
        base_model = create_outcome_model(self.outcome_type, random_state=self.random_state)
        specs = base_model.get_hyperparameter_specs()
        space = HyperparameterSpace(outcome_specs=specs, propensity_specs=[])
        
        # Create parameter grid
        param_configs = space.create_grid(self.n_grid_points)
        
        best_score = -np.inf
        best_params = None
        
        # Separate outcome data by treatment status
        # We tune separately for treated and control, then average
        X_treated, Y_treated = X[D == 1], Y[D == 1]
        X_control, Y_control = X[D == 0], Y[D == 0]
        
        for config in param_configs:
            outcome_params = config["outcome"]
            
            try:
                model = create_outcome_model(
                    self.outcome_type,
                    random_state=self.random_state,
                    **outcome_params
                )
                
                # CV score for treated
                scores_treated = []
                if len(X_treated) > self.n_cv_folds:
                    kf = KFold(n_splits=self.n_cv_folds, shuffle=True, 
                              random_state=self.random_state)
                    for train_idx, val_idx in kf.split(X_treated):
                        model_copy = model.clone()
                        model_copy.fit(X_treated[train_idx], Y_treated[train_idx])
                        pred = model_copy.predict(X_treated[val_idx])
                        mse = -np.mean((Y_treated[val_idx] - pred)**2)
                        scores_treated.append(mse)
                
                # CV score for control
                scores_control = []
                if len(X_control) > self.n_cv_folds:
                    kf = KFold(n_splits=self.n_cv_folds, shuffle=True,
                              random_state=self.random_state)
                    for train_idx, val_idx in kf.split(X_control):
                        model_copy = model.clone()
                        model_copy.fit(X_control[train_idx], Y_control[train_idx])
                        pred = model_copy.predict(X_control[val_idx])
                        mse = -np.mean((Y_control[val_idx] - pred)**2)
                        scores_control.append(mse)
                
                # Average score (negative MSE, so higher is better)
                all_scores = scores_treated + scores_control
                if all_scores:
                    avg_score = np.mean(all_scores)
                    if avg_score > best_score:
                        best_score = avg_score
                        best_params = outcome_params
                        
            except Exception as e:
                continue
        
        if best_params is None:
            # Fallback to defaults
            best_params = {spec.name: spec.default for spec in specs}
            best_score = 0.0
        
        return best_params, -best_score  # Return positive MSE
    
    def _tune_propensity_model(
        self,
        X: NDArray,
        D: NDArray
    ) -> Tuple[Dict, float]:
        """Tune propensity model using prediction CV (log-loss)."""
        base_model = create_propensity_model(self.propensity_type, random_state=self.random_state)
        specs = base_model.get_hyperparameter_specs()
        space = HyperparameterSpace(outcome_specs=[], propensity_specs=specs)
        
        param_configs = space.create_grid(self.n_grid_points)
        
        best_score = -np.inf
        best_params = None
        
        for config in param_configs:
            propensity_params = config["propensity"]
            
            try:
                model = create_propensity_model(
                    self.propensity_type,
                    random_state=self.random_state,
                    **propensity_params
                )
                
                # Cross-validation for propensity
                kf = KFold(n_splits=self.n_cv_folds, shuffle=True,
                          random_state=self.random_state)
                scores = []
                
                for train_idx, val_idx in kf.split(X):
                    model_copy = model.clone()
                    model_copy.fit(X[train_idx], D[train_idx])
                    proba = model_copy.predict_proba(X[val_idx])
                    
                    # Log-loss (negative, so higher is better)
                    eps = 1e-10
                    proba = np.clip(proba, eps, 1 - eps)
                    log_loss = -np.mean(
                        D[val_idx] * np.log(proba) + 
                        (1 - D[val_idx]) * np.log(1 - proba)
                    )
                    scores.append(-log_loss)
                
                avg_score = np.mean(scores)
                if avg_score > best_score:
                    best_score = avg_score
                    best_params = propensity_params
                    
            except Exception as e:
                continue
        
        if best_params is None:
            best_params = {spec.name: spec.default for spec in specs}
            best_score = 0.0
        
        return best_params, -best_score  # Return positive log-loss
    
    def fit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> "PredictionCVTuner":
        """
        Run prediction-based CV tuning and estimate ATE.
        
        Parameters
        ----------
        X : NDArray
            Covariates
        D : NDArray
            Treatment indicators
        Y : NDArray
            Outcomes
            
        Returns
        -------
        self
        """
        if self.verbose:
            print("Prediction-based CV Tuning")
            print("-" * 40)
        
        # Tune outcome model
        if self.verbose:
            print("Tuning outcome model...")
        best_outcome_params, outcome_cv_score = self._tune_outcome_model(X, D, Y)
        self._best_outcome_params = best_outcome_params
        
        # Tune propensity model
        if self.verbose:
            print("Tuning propensity model...")
        best_propensity_params, propensity_cv_score = self._tune_propensity_model(X, D)
        self._best_propensity_params = best_propensity_params
        
        # Create nuisance pair with best hyperparameters
        nuisance_pair = create_nuisance_pair(
            outcome_type=self.outcome_type,
            propensity_type=self.propensity_type,
            random_state=self.random_state,
            outcome_kwargs=best_outcome_params,
            propensity_kwargs=best_propensity_params
        )
        
        # Fit DML estimator
        if self.verbose:
            print("Fitting DML estimator...")
        estimator = DMLEstimator(
            nuisance_pair=nuisance_pair,
            n_folds=self.n_folds,
            random_state=self.random_state
        )
        estimator.fit(X, D, Y)
        result = estimator.result
        
        self._result = BaselineTuningResult(
            method="prediction_cv",
            best_hyperparameters={
                "outcome": best_outcome_params,
                "propensity": best_propensity_params
            },
            ate=result.ate,
            se=result.se,
            eif_variance=result.eif_variance,
            cv_score_outcome=outcome_cv_score,
            cv_score_propensity=propensity_cv_score
        )
        
        if self.verbose:
            print(f"\nBest outcome CV MSE: {outcome_cv_score:.4f}")
            print(f"Best propensity CV log-loss: {propensity_cv_score:.4f}")
            print(f"ATE estimate: {result.ate:.4f} (SE: {result.se:.4f})")
        
        return self
    
    def fit_from_data(self, data: CausalData) -> "PredictionCVTuner":
        """Convenience method to fit from CausalData."""
        return self.fit(data.X, data.D, data.Y)
    
    @property
    def result(self) -> BaselineTuningResult:
        """Get tuning results."""
        if self._result is None:
            raise ValueError("Tuner not fitted. Call fit() first.")
        return self._result
    
    def get_estimator(self) -> DMLEstimator:
        """Get DML estimator with tuned hyperparameters."""
        if self._result is None:
            raise ValueError("Tuner not fitted. Call fit() first.")
        
        nuisance_pair = create_nuisance_pair(
            outcome_type=self.outcome_type,
            propensity_type=self.propensity_type,
            random_state=self.random_state,
            outcome_kwargs=self._best_outcome_params,
            propensity_kwargs=self._best_propensity_params
        )
        
        return DMLEstimator(
            nuisance_pair=nuisance_pair,
            n_folds=self.n_folds,
            random_state=self.random_state
        )


# =============================================================================
# Super Learner with EIF-based Model Selection
# =============================================================================

class SuperLearnerEIF:
    """
    Super Learner-style ensemble with EIF-based model selection.
    
    Instead of selecting/weighting models by prediction loss,
    we use EIF variance to select the best model from a library.
    
    This is a discrete model selection approach (as opposed to
    continuous hyperparameter optimization in IFHyperparameterTuner).
    """
    
    def __init__(
        self,
        outcome_types: List[str] = ["rf", "gb", "elasticnet"],
        propensity_types: List[str] = ["rf", "gb", "logistic"],
        n_folds: int = 5,
        random_state: Optional[int] = None,
        verbose: bool = True
    ):
        """
        Initialize Super Learner.
        
        Parameters
        ----------
        outcome_types : List[str]
            List of outcome model types to consider
        propensity_types : List[str]
            List of propensity model types to consider
        n_folds : int
            Number of cross-fitting folds
        random_state : int, optional
            Random seed
        verbose : bool
            Print progress
        """
        self.outcome_types = outcome_types
        self.propensity_types = propensity_types
        self.n_folds = n_folds
        self.random_state = random_state
        self.verbose = verbose
        
        self._result: Optional[BaselineTuningResult] = None
        self._best_outcome_type: Optional[str] = None
        self._best_propensity_type: Optional[str] = None
    
    def fit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> "SuperLearnerEIF":
        """
        Fit Super Learner with EIF-based model selection.
        
        Evaluates all combinations of outcome and propensity models,
        selects the pair with lowest EIF variance.
        """
        if self.verbose:
            print("Super Learner with EIF-based Model Selection")
            print("-" * 40)
        
        all_results = []
        best_eif_var = np.inf
        best_result = None
        
        total_combos = len(self.outcome_types) * len(self.propensity_types)
        combo_idx = 0
        
        for outcome_type in self.outcome_types:
            for propensity_type in self.propensity_types:
                combo_idx += 1
                
                try:
                    nuisance_pair = create_nuisance_pair(
                        outcome_type=outcome_type,
                        propensity_type=propensity_type,
                        random_state=self.random_state
                    )
                    
                    estimator = DMLEstimator(
                        nuisance_pair=nuisance_pair,
                        n_folds=self.n_folds,
                        random_state=self.random_state
                    )
                    estimator.fit(X, D, Y)
                    result = estimator.result
                    
                    combo_result = {
                        "outcome_type": outcome_type,
                        "propensity_type": propensity_type,
                        "ate": result.ate,
                        "se": result.se,
                        "eif_variance": result.eif_variance,
                        "success": True
                    }
                    all_results.append(combo_result)
                    
                    if result.eif_variance < best_eif_var:
                        best_eif_var = result.eif_variance
                        best_result = combo_result
                        self._best_outcome_type = outcome_type
                        self._best_propensity_type = propensity_type
                    
                    if self.verbose:
                        print(f"  [{combo_idx}/{total_combos}] "
                              f"{outcome_type}/{propensity_type}: "
                              f"EIF var = {result.eif_variance:.4f}")
                        
                except Exception as e:
                    all_results.append({
                        "outcome_type": outcome_type,
                        "propensity_type": propensity_type,
                        "success": False,
                        "error": str(e)
                    })
        
        if best_result is None:
            raise ValueError("All model combinations failed!")
        
        self._result = BaselineTuningResult(
            method="super_learner_eif",
            best_hyperparameters={
                "outcome_type": self._best_outcome_type,
                "propensity_type": self._best_propensity_type
            },
            ate=best_result["ate"],
            se=best_result["se"],
            eif_variance=best_result["eif_variance"],
            all_results=all_results
        )
        
        if self.verbose:
            print(f"\nBest combination: {self._best_outcome_type}/{self._best_propensity_type}")
            print(f"EIF variance: {best_result['eif_variance']:.4f}")
            print(f"ATE: {best_result['ate']:.4f} (SE: {best_result['se']:.4f})")
        
        return self
    
    def fit_from_data(self, data: CausalData) -> "SuperLearnerEIF":
        """Convenience method to fit from CausalData."""
        return self.fit(data.X, data.D, data.Y)
    
    @property
    def result(self) -> BaselineTuningResult:
        if self._result is None:
            raise ValueError("Not fitted. Call fit() first.")
        return self._result
    
    def get_estimator(self) -> DMLEstimator:
        """Get DML estimator with selected models."""
        if self._result is None:
            raise ValueError("Not fitted. Call fit() first.")
        
        nuisance_pair = create_nuisance_pair(
            outcome_type=self._best_outcome_type,
            propensity_type=self._best_propensity_type,
            random_state=self.random_state
        )
        
        return DMLEstimator(
            nuisance_pair=nuisance_pair,
            n_folds=self.n_folds,
            random_state=self.random_state
        )


# =============================================================================
# Oracle Estimator (Theoretical Benchmark)
# =============================================================================

class OracleEstimator:
    """
    Oracle estimator using true nuisance functions.
    
    This provides a theoretical benchmark - the best achievable
    performance when nuisances are known. Used for:
    - Computing efficiency bounds
    - Evaluating how close tuned estimators get to oracle
    """
    
    def __init__(self):
        self._result: Optional[DMLResult] = None
    
    def fit(self, data: CausalData) -> "OracleEstimator":
        """
        Fit oracle estimator using true nuisances.
        
        Parameters
        ----------
        data : CausalData
            Must contain true nuisance values (e_true, m1_true, m0_true)
            
        Returns
        -------
        self
        """
        # Compute EIF with true nuisances
        eif_values = compute_eif_ate(
            data.Y, data.D, data.X,
            data.m1_true, data.m0_true, data.e_true
        )
        
        # Compute ATE and inference
        ate, se, ci_lower, ci_upper = compute_ate_from_eif(eif_values)
        
        self._result = DMLResult(
            ate=ate,
            se=se,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            eif_values=eif_values,
            eif_variance=np.var(eif_values - ate, ddof=1),
            nuisance_fits={},
            hyperparameters={"oracle": True}
        )
        
        return self
    
    @property
    def result(self) -> DMLResult:
        if self._result is None:
            raise ValueError("Not fitted. Call fit() first.")
        return self._result


# =============================================================================
# Default Hyperparameters Baseline
# =============================================================================

class DefaultHyperparameterEstimator:
    """
    DML estimator with default hyperparameters (no tuning).
    
    Simple baseline to see the value of hyperparameter tuning.
    """
    
    def __init__(
        self,
        outcome_type: str = "rf",
        propensity_type: str = "rf",
        n_folds: int = 5,
        random_state: Optional[int] = None
    ):
        self.outcome_type = outcome_type
        self.propensity_type = propensity_type
        self.n_folds = n_folds
        self.random_state = random_state
        
        self._result: Optional[BaselineTuningResult] = None
    
    def fit(
        self,
        X: NDArray,
        D: NDArray,
        Y: NDArray
    ) -> "DefaultHyperparameterEstimator":
        """Fit with default hyperparameters."""
        nuisance_pair = create_nuisance_pair(
            outcome_type=self.outcome_type,
            propensity_type=self.propensity_type,
            random_state=self.random_state
        )
        
        estimator = DMLEstimator(
            nuisance_pair=nuisance_pair,
            n_folds=self.n_folds,
            random_state=self.random_state
        )
        estimator.fit(X, D, Y)
        result = estimator.result
        
        self._result = BaselineTuningResult(
            method="default",
            best_hyperparameters=result.hyperparameters,
            ate=result.ate,
            se=result.se,
            eif_variance=result.eif_variance
        )
        
        return self
    
    def fit_from_data(self, data: CausalData) -> "DefaultHyperparameterEstimator":
        """Convenience method to fit from CausalData."""
        return self.fit(data.X, data.D, data.Y)
    
    @property
    def result(self) -> BaselineTuningResult:
        if self._result is None:
            raise ValueError("Not fitted. Call fit() first.")
        return self._result
