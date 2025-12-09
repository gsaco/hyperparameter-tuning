"""
Influence-Function-Based Hyperparameter Tuning for Causal ML
=============================================================

A research codebase implementing EIF-based hyperparameter tuning for 
double machine learning estimators of ATE and CATE.

Modules
-------
data_generation : Simulation designs (DGP1, DGP2, DGP3)
nuisance_models : Flexible nuisance estimators with hyperparameters
estimators : DML estimators and EIF computations
if_tuning : Influence-function-based hyperparameter optimization
baselines : Standard prediction-based tuning and Super Learner
utils : Helper functions for cross-fitting, metrics, etc.
"""

from . import data_generation
from . import nuisance_models
from . import estimators
from . import if_tuning
from . import baselines
from . import utils

__version__ = "0.1.0"
__all__ = [
    "data_generation",
    "nuisance_models", 
    "estimators",
    "if_tuning",
    "baselines",
    "utils",
]
