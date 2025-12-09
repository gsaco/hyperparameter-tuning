"""
Nuisance Models Module
======================

Flexible nuisance estimators with hyperparameter control for:
- Outcome regression m(d,x) = E[Y|D=d, X=x]
- Propensity score e(x) = P(D=1|X=x)

Supported model classes:
- Random Forest
- Gradient Boosting (LightGBM/XGBoost)
- Neural Networks (PyTorch)
- Elastic Net / Lasso

All models expose hyperparameters that can be tuned via IF-based optimization.
"""

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, List, Union
from numpy.typing import NDArray

# Sklearn models
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone, BaseEstimator

# For differentiable models
import warnings


@dataclass
class HyperparameterSpec:
    """Specification for a hyperparameter."""
    name: str
    default: float
    low: float
    high: float
    log_scale: bool = False
    dtype: type = float
    
    def sample(self, rng: np.random.Generator) -> float:
        """Sample a random value for this hyperparameter."""
        if self.log_scale:
            log_val = rng.uniform(np.log(self.low), np.log(self.high))
            val = np.exp(log_val)
        else:
            val = rng.uniform(self.low, self.high)
        return self.dtype(val)
    
    def clip(self, value: float) -> float:
        """Clip value to valid range."""
        return self.dtype(np.clip(value, self.low, self.high))


# =============================================================================
# Base Classes
# =============================================================================

class NuisanceModel(ABC):
    """Abstract base class for nuisance models."""
    
    @abstractmethod
    def fit(self, X: NDArray, y: NDArray, **kwargs) -> "NuisanceModel":
        """Fit the model to training data."""
        pass
    
    @abstractmethod
    def predict(self, X: NDArray) -> NDArray:
        """Predict on new data."""
        pass
    
    @abstractmethod
    def get_hyperparameters(self) -> Dict[str, float]:
        """Return current hyperparameter values."""
        pass
    
    @abstractmethod
    def set_hyperparameters(self, **params) -> "NuisanceModel":
        """Set hyperparameters and return self."""
        pass
    
    @classmethod
    @abstractmethod
    def get_hyperparameter_specs(cls) -> List[HyperparameterSpec]:
        """Return specifications for all tunable hyperparameters."""
        pass
    
    def clone(self) -> "NuisanceModel":
        """Create a fresh copy with same hyperparameters."""
        return self.__class__(**self.get_hyperparameters())


class OutcomeModel(NuisanceModel):
    """Base class for outcome regression models m(d,x)."""
    pass


class PropensityModel(NuisanceModel):
    """Base class for propensity score models e(x)."""
    
    @abstractmethod
    def predict_proba(self, X: NDArray) -> NDArray:
        """Predict probabilities P(D=1|X)."""
        pass


# =============================================================================
# Random Forest Models
# =============================================================================

class RFOutcomeModel(OutcomeModel):
    """Random Forest for outcome regression."""
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        min_samples_leaf: int = 5,
        max_features: float = 0.5,
        random_state: Optional[int] = None
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = float(max_features)
        self.random_state = random_state
        self._model = None
    
    def fit(self, X: NDArray, y: NDArray, **kwargs) -> "RFOutcomeModel":
        self._model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1
        )
        self._model.fit(X, y)
        return self
    
    def predict(self, X: NDArray) -> NDArray:
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self._model.predict(X)
    
    def get_hyperparameters(self) -> Dict[str, float]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "random_state": self.random_state
        }
    
    def set_hyperparameters(self, **params) -> "RFOutcomeModel":
        for key, val in params.items():
            if hasattr(self, key):
                setattr(self, key, val)
        return self
    
    @classmethod
    def get_hyperparameter_specs(cls) -> List[HyperparameterSpec]:
        return [
            HyperparameterSpec("n_estimators", 100, 50, 500, dtype=int),
            HyperparameterSpec("max_depth", 10, 3, 30, dtype=int),
            HyperparameterSpec("min_samples_leaf", 5, 1, 50, dtype=int),
            HyperparameterSpec("max_features", 0.5, 0.1, 1.0),
        ]


class RFPropensityModel(PropensityModel):
    """Random Forest for propensity score estimation."""
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        min_samples_leaf: int = 10,
        max_features: float = 0.5,
        random_state: Optional[int] = None
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = float(max_features)
        self.random_state = random_state
        self._model = None
        self._clip = 0.01
    
    def fit(self, X: NDArray, y: NDArray, **kwargs) -> "RFPropensityModel":
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1
        )
        self._model.fit(X, y)
        return self
    
    def predict(self, X: NDArray) -> NDArray:
        return self.predict_proba(X)
    
    def predict_proba(self, X: NDArray) -> NDArray:
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        proba = self._model.predict_proba(X)[:, 1]
        return np.clip(proba, self._clip, 1 - self._clip)
    
    def get_hyperparameters(self) -> Dict[str, float]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "random_state": self.random_state
        }
    
    def set_hyperparameters(self, **params) -> "RFPropensityModel":
        for key, val in params.items():
            if hasattr(self, key):
                setattr(self, key, val)
        return self
    
    @classmethod
    def get_hyperparameter_specs(cls) -> List[HyperparameterSpec]:
        return [
            HyperparameterSpec("n_estimators", 100, 50, 500, dtype=int),
            HyperparameterSpec("max_depth", 10, 3, 30, dtype=int),
            HyperparameterSpec("min_samples_leaf", 10, 1, 50, dtype=int),
            HyperparameterSpec("max_features", 0.5, 0.1, 1.0),
        ]


# =============================================================================
# Gradient Boosting Models
# =============================================================================

class GBOutcomeModel(OutcomeModel):
    """Gradient Boosting for outcome regression."""
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        learning_rate: float = 0.1,
        min_samples_leaf: int = 10,
        subsample: float = 0.8,
        random_state: Optional[int] = None
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.random_state = random_state
        self._model = None
    
    def fit(self, X: NDArray, y: NDArray, **kwargs) -> "GBOutcomeModel":
        self._model = GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_samples_leaf=self.min_samples_leaf,
            subsample=self.subsample,
            random_state=self.random_state
        )
        self._model.fit(X, y)
        return self
    
    def predict(self, X: NDArray) -> NDArray:
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self._model.predict(X)
    
    def get_hyperparameters(self) -> Dict[str, float]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_samples_leaf": self.min_samples_leaf,
            "subsample": self.subsample,
            "random_state": self.random_state
        }
    
    def set_hyperparameters(self, **params) -> "GBOutcomeModel":
        for key, val in params.items():
            if hasattr(self, key):
                setattr(self, key, val)
        return self
    
    @classmethod
    def get_hyperparameter_specs(cls) -> List[HyperparameterSpec]:
        return [
            HyperparameterSpec("n_estimators", 100, 50, 500, dtype=int),
            HyperparameterSpec("max_depth", 5, 2, 15, dtype=int),
            HyperparameterSpec("learning_rate", 0.1, 0.01, 0.5, log_scale=True),
            HyperparameterSpec("min_samples_leaf", 10, 1, 50, dtype=int),
            HyperparameterSpec("subsample", 0.8, 0.5, 1.0),
        ]


class GBPropensityModel(PropensityModel):
    """Gradient Boosting for propensity score estimation."""
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        learning_rate: float = 0.1,
        min_samples_leaf: int = 10,
        subsample: float = 0.8,
        random_state: Optional[int] = None
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.random_state = random_state
        self._model = None
        self._clip = 0.01
    
    def fit(self, X: NDArray, y: NDArray, **kwargs) -> "GBPropensityModel":
        self._model = GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_samples_leaf=self.min_samples_leaf,
            subsample=self.subsample,
            random_state=self.random_state
        )
        self._model.fit(X, y)
        return self
    
    def predict(self, X: NDArray) -> NDArray:
        return self.predict_proba(X)
    
    def predict_proba(self, X: NDArray) -> NDArray:
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        proba = self._model.predict_proba(X)[:, 1]
        return np.clip(proba, self._clip, 1 - self._clip)
    
    def get_hyperparameters(self) -> Dict[str, float]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_samples_leaf": self.min_samples_leaf,
            "subsample": self.subsample,
            "random_state": self.random_state
        }
    
    def set_hyperparameters(self, **params) -> "GBPropensityModel":
        for key, val in params.items():
            if hasattr(self, key):
                setattr(self, key, val)
        return self
    
    @classmethod
    def get_hyperparameter_specs(cls) -> List[HyperparameterSpec]:
        return [
            HyperparameterSpec("n_estimators", 100, 50, 500, dtype=int),
            HyperparameterSpec("max_depth", 5, 2, 15, dtype=int),
            HyperparameterSpec("learning_rate", 0.1, 0.01, 0.5, log_scale=True),
            HyperparameterSpec("min_samples_leaf", 10, 1, 50, dtype=int),
            HyperparameterSpec("subsample", 0.8, 0.5, 1.0),
        ]


# =============================================================================
# Elastic Net / Linear Models
# =============================================================================

class ElasticNetOutcomeModel(OutcomeModel):
    """Elastic Net for outcome regression (useful for high-dim settings)."""
    
    def __init__(
        self,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        max_iter: int = 1000,
        random_state: Optional[int] = None
    ):
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self._model = None
        self._scaler = StandardScaler()
    
    def fit(self, X: NDArray, y: NDArray, **kwargs) -> "ElasticNetOutcomeModel":
        X_scaled = self._scaler.fit_transform(X)
        self._model = ElasticNet(
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            max_iter=self.max_iter,
            random_state=self.random_state
        )
        self._model.fit(X_scaled, y)
        return self
    
    def predict(self, X: NDArray) -> NDArray:
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        X_scaled = self._scaler.transform(X)
        return self._model.predict(X_scaled)
    
    def get_hyperparameters(self) -> Dict[str, float]:
        return {
            "alpha": self.alpha,
            "l1_ratio": self.l1_ratio,
            "max_iter": self.max_iter,
            "random_state": self.random_state
        }
    
    def set_hyperparameters(self, **params) -> "ElasticNetOutcomeModel":
        for key, val in params.items():
            if hasattr(self, key):
                setattr(self, key, val)
        return self
    
    @classmethod
    def get_hyperparameter_specs(cls) -> List[HyperparameterSpec]:
        return [
            HyperparameterSpec("alpha", 1.0, 0.0001, 10.0, log_scale=True),
            HyperparameterSpec("l1_ratio", 0.5, 0.0, 1.0),
        ]


class LogisticPropensityModel(PropensityModel):
    """Logistic Regression for propensity score (regularized)."""
    
    def __init__(
        self,
        C: float = 1.0,
        l1_ratio: float = 0.5,
        max_iter: int = 1000,
        random_state: Optional[int] = None
    ):
        self.C = float(C)
        self.l1_ratio = float(l1_ratio)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self._model = None
        self._scaler = StandardScaler()
        self._clip = 0.01
    
    def fit(self, X: NDArray, y: NDArray, **kwargs) -> "LogisticPropensityModel":
        X_scaled = self._scaler.fit_transform(X)
        self._model = LogisticRegression(
            C=self.C,
            penalty='elasticnet',
            solver='saga',
            l1_ratio=self.l1_ratio,
            max_iter=self.max_iter,
            random_state=self.random_state
        )
        self._model.fit(X_scaled, y)
        return self
    
    def predict(self, X: NDArray) -> NDArray:
        return self.predict_proba(X)
    
    def predict_proba(self, X: NDArray) -> NDArray:
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        X_scaled = self._scaler.transform(X)
        proba = self._model.predict_proba(X_scaled)[:, 1]
        return np.clip(proba, self._clip, 1 - self._clip)
    
    def get_hyperparameters(self) -> Dict[str, float]:
        return {
            "C": self.C,
            "l1_ratio": self.l1_ratio,
            "max_iter": self.max_iter,
            "random_state": self.random_state
        }
    
    def set_hyperparameters(self, **params) -> "LogisticPropensityModel":
        for key, val in params.items():
            if hasattr(self, key):
                setattr(self, key, val)
        return self
    
    @classmethod
    def get_hyperparameter_specs(cls) -> List[HyperparameterSpec]:
        return [
            HyperparameterSpec("C", 1.0, 0.001, 100.0, log_scale=True),
            HyperparameterSpec("l1_ratio", 0.5, 0.0, 1.0),
        ]


# =============================================================================
# Neural Network Models (sklearn-based for simplicity)
# =============================================================================

class MLPOutcomeModel(OutcomeModel):
    """Multi-layer Perceptron for outcome regression."""
    
    def __init__(
        self,
        hidden_layer_sizes: Tuple[int, ...] = (100, 50),
        alpha: float = 0.001,
        learning_rate_init: float = 0.001,
        max_iter: int = 500,
        random_state: Optional[int] = None
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = float(alpha)
        self.learning_rate_init = float(learning_rate_init)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self._model = None
        self._scaler = StandardScaler()
    
    def fit(self, X: NDArray, y: NDArray, **kwargs) -> "MLPOutcomeModel":
        X_scaled = self._scaler.fit_transform(X)
        self._model = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=True,
            validation_fraction=0.1
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model.fit(X_scaled, y)
        return self
    
    def predict(self, X: NDArray) -> NDArray:
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        X_scaled = self._scaler.transform(X)
        return self._model.predict(X_scaled)
    
    def get_hyperparameters(self) -> Dict[str, Any]:
        return {
            "hidden_layer_sizes": self.hidden_layer_sizes,
            "alpha": self.alpha,
            "learning_rate_init": self.learning_rate_init,
            "max_iter": self.max_iter,
            "random_state": self.random_state
        }
    
    def set_hyperparameters(self, **params) -> "MLPOutcomeModel":
        for key, val in params.items():
            if hasattr(self, key):
                setattr(self, key, val)
        return self
    
    @classmethod
    def get_hyperparameter_specs(cls) -> List[HyperparameterSpec]:
        return [
            HyperparameterSpec("alpha", 0.001, 0.00001, 0.1, log_scale=True),
            HyperparameterSpec("learning_rate_init", 0.001, 0.0001, 0.01, log_scale=True),
        ]


class MLPPropensityModel(PropensityModel):
    """Multi-layer Perceptron for propensity score estimation."""
    
    def __init__(
        self,
        hidden_layer_sizes: Tuple[int, ...] = (100, 50),
        alpha: float = 0.001,
        learning_rate_init: float = 0.001,
        max_iter: int = 500,
        random_state: Optional[int] = None
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = float(alpha)
        self.learning_rate_init = float(learning_rate_init)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self._model = None
        self._scaler = StandardScaler()
        self._clip = 0.01
    
    def fit(self, X: NDArray, y: NDArray, **kwargs) -> "MLPPropensityModel":
        X_scaled = self._scaler.fit_transform(X)
        self._model = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=True,
            validation_fraction=0.1
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model.fit(X_scaled, y)
        return self
    
    def predict(self, X: NDArray) -> NDArray:
        return self.predict_proba(X)
    
    def predict_proba(self, X: NDArray) -> NDArray:
        if self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        X_scaled = self._scaler.transform(X)
        proba = self._model.predict_proba(X_scaled)[:, 1]
        return np.clip(proba, self._clip, 1 - self._clip)
    
    def get_hyperparameters(self) -> Dict[str, Any]:
        return {
            "hidden_layer_sizes": self.hidden_layer_sizes,
            "alpha": self.alpha,
            "learning_rate_init": self.learning_rate_init,
            "max_iter": self.max_iter,
            "random_state": self.random_state
        }
    
    def set_hyperparameters(self, **params) -> "MLPPropensityModel":
        for key, val in params.items():
            if hasattr(self, key):
                setattr(self, key, val)
        return self
    
    @classmethod
    def get_hyperparameter_specs(cls) -> List[HyperparameterSpec]:
        return [
            HyperparameterSpec("alpha", 0.001, 0.00001, 0.1, log_scale=True),
            HyperparameterSpec("learning_rate_init", 0.001, 0.0001, 0.01, log_scale=True),
        ]


# =============================================================================
# Model Factory
# =============================================================================

OUTCOME_MODELS = {
    "rf": RFOutcomeModel,
    "gb": GBOutcomeModel,
    "elasticnet": ElasticNetOutcomeModel,
    "mlp": MLPOutcomeModel,
}

PROPENSITY_MODELS = {
    "rf": RFPropensityModel,
    "gb": GBPropensityModel,
    "logistic": LogisticPropensityModel,
    "mlp": MLPPropensityModel,
}


def create_outcome_model(
    model_type: str = "rf",
    random_state: Optional[int] = None,
    **kwargs
) -> OutcomeModel:
    """
    Factory function to create outcome models.
    
    Parameters
    ----------
    model_type : str
        Type of model: "rf", "gb", "elasticnet", "mlp"
    random_state : int, optional
        Random seed
    **kwargs
        Additional hyperparameters
        
    Returns
    -------
    OutcomeModel
        Instantiated model
    """
    if model_type not in OUTCOME_MODELS:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Choose from {list(OUTCOME_MODELS.keys())}")
    return OUTCOME_MODELS[model_type](random_state=random_state, **kwargs)


def create_propensity_model(
    model_type: str = "rf",
    random_state: Optional[int] = None,
    **kwargs
) -> PropensityModel:
    """
    Factory function to create propensity models.
    
    Parameters
    ----------
    model_type : str
        Type of model: "rf", "gb", "logistic", "mlp"
    random_state : int, optional
        Random seed
    **kwargs
        Additional hyperparameters
        
    Returns
    -------
    PropensityModel
        Instantiated model
    """
    if model_type not in PROPENSITY_MODELS:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Choose from {list(PROPENSITY_MODELS.keys())}")
    return PROPENSITY_MODELS[model_type](random_state=random_state, **kwargs)


@dataclass
class NuisancePair:
    """Container for a pair of nuisance models (outcome + propensity)."""
    outcome_model: OutcomeModel
    propensity_model: PropensityModel
    
    def clone(self) -> "NuisancePair":
        """Create fresh copies of both models."""
        return NuisancePair(
            outcome_model=self.outcome_model.clone(),
            propensity_model=self.propensity_model.clone()
        )


def create_nuisance_pair(
    outcome_type: str = "rf",
    propensity_type: str = "rf",
    random_state: Optional[int] = None,
    outcome_kwargs: Optional[Dict] = None,
    propensity_kwargs: Optional[Dict] = None
) -> NuisancePair:
    """
    Create a pair of nuisance models.
    
    Parameters
    ----------
    outcome_type : str
        Type of outcome model
    propensity_type : str
        Type of propensity model
    random_state : int, optional
        Random seed
    outcome_kwargs : dict, optional
        Additional kwargs for outcome model
    propensity_kwargs : dict, optional
        Additional kwargs for propensity model
        
    Returns
    -------
    NuisancePair
        Pair of models
    """
    outcome_kwargs = outcome_kwargs or {}
    propensity_kwargs = propensity_kwargs or {}
    
    return NuisancePair(
        outcome_model=create_outcome_model(
            outcome_type, random_state=random_state, **outcome_kwargs
        ),
        propensity_model=create_propensity_model(
            propensity_type, random_state=random_state, **propensity_kwargs
        )
    )
