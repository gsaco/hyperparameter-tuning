# Influence-Function-Based Hyperparameter Tuning for Causal ML

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository implements **influence-function-based hyperparameter tuning** for causal machine learning, as described in `proposal.tex`. The key insight is that hyperparameters for nuisance models (outcome regression, propensity score) should be tuned with respect to the **causal target** (e.g., ATE), not prediction loss.

### Core Idea

Standard DML practice tunes hyperparameters by minimizing prediction error:
- Outcome model: minimize MSE for $\hat{m}(d, x)$
- Propensity model: minimize log-loss for $\hat{e}(x)$

Our approach instead minimizes the **EIF-based risk**:

$$\hat{\mathcal{L}}_{\text{IF}}(\lambda) = \widehat{\text{Var}}(\hat{\psi}_i(\lambda))$$

where $\hat{\psi}_i(\lambda)$ are cross-fitted influence function pseudo-residuals. This directly targets the asymptotic variance of the causal estimator.

## Installation

```bash
# Clone the repository
git clone https://github.com/gsaco/hyperparameter-tuning.git
cd hyperparameter-tuning

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"

# For Bayesian optimization support
pip install -e ".[bayesian]"
```

## Repository Structure

```
hyperparameter-tuning/
├── proposal.tex              # Theoretical proposal (source of truth)
├── pyproject.toml            # Project configuration
├── README.md                 # This file
├── src/                      # Source code
│   ├── __init__.py
│   ├── data_generation.py    # Simulation DGPs (DGP1, DGP2, DGP3)
│   ├── nuisance_models.py    # Flexible ML nuisance estimators
│   ├── estimators.py         # DML estimators and EIF computation
│   ├── if_tuning.py          # IF-based hyperparameter optimization
│   ├── baselines.py          # Baseline methods (prediction CV, etc.)
│   └── utils.py              # Simulation utilities and visualization
├── notebooks/
│   └── main_analysis.ipynb   # Main analysis notebook
├── figures/                  # Generated figures
├── tables/                   # Generated tables
└── results/                  # Saved results
```

## Quick Start

### 1. Generate Data

```python
from src.data_generation import generate_dgp1, generate_dgp2, generate_dgp3

# Standard ATE with mild nonlinearity
data = generate_dgp1(n=2000, seed=42)
print(f"True ATE: {data.ate:.4f}")

# High-dimensional with sparsity
data_hd = generate_dgp2(n=2000, p=100, s=10, seed=42)

# CATE with heterogeneous effects
data_cate = generate_dgp3(n=2000, heterogeneity_type="nonlinear", seed=42)
```

### 2. IF-Based Hyperparameter Tuning

```python
from src.if_tuning import IFHyperparameterTuner

# Create and fit tuner
tuner = IFHyperparameterTuner(
    outcome_type="rf",
    propensity_type="rf",
    n_folds=5,
    optimization="random",
    n_iter=50,
    random_state=42
)
tuner.fit(data.X, data.D, data.Y)

# Get results
print(tuner.result.summary())

# Get estimator with optimal hyperparameters
estimator = tuner.get_best_estimator()
estimator.fit(data.X, data.D, data.Y)
print(f"ATE = {estimator.result.ate:.4f} (SE = {estimator.result.se:.4f})")
```

### 3. Compare with Baselines

```python
from src.baselines import PredictionCVTuner, OracleEstimator

# Prediction-based CV (standard baseline)
pred_cv = PredictionCVTuner(outcome_type="rf", propensity_type="rf")
pred_cv.fit(data.X, data.D, data.Y)
print(f"Prediction CV ATE: {pred_cv.result.ate:.4f}")

# Oracle (theoretical benchmark)
oracle = OracleEstimator()
oracle.fit(data)
print(f"Oracle ATE: {oracle.result.ate:.4f}")
```

### 4. Run Simulation Study

```python
from src.utils import run_simulation_study

summary = run_simulation_study(
    dgp="dgp1",
    n=2000,
    n_reps=100,
    methods=["if_tuned", "prediction_cv", "default", "oracle"],
    verbose=True
)

# View results
print(summary.to_dataframe())
```

## Key Components

### Data Generating Processes

| DGP | Description | Focus |
|-----|-------------|-------|
| DGP1 | Standard ATE with mild nonlinearity | Basic performance |
| DGP2 | High-dimensional (p=100) with sparsity | Regularization selection |
| DGP3 | CATE with heterogeneous effects | Treatment effect heterogeneity |

### Nuisance Models

Supported learners with tunable hyperparameters:
- **Random Forest** (`rf`): n_estimators, max_depth, min_samples_leaf, max_features
- **Gradient Boosting** (`gb`): n_estimators, max_depth, learning_rate, subsample
- **Elastic Net** (`elasticnet`): alpha, l1_ratio
- **Neural Network** (`mlp`): alpha, learning_rate_init

### Optimization Strategies

- **Grid Search**: Exhaustive search over hyperparameter grid
- **Random Search**: Efficient random sampling (recommended)
- **Bayesian Optimization**: GP-based optimization (requires `scikit-optimize`)

## Theoretical Background

The efficient influence function (EIF) for the ATE is:

$$\psi(W; \eta, \theta) = \left\{\frac{D}{e(X)} - \frac{1-D}{1-e(X)}\right\}(Y - m(D,X)) + m(1,X) - m(0,X) - \theta$$

The DML estimator is:

$$\hat{\theta}(\lambda) = \frac{1}{n}\sum_{i=1}^n \hat{\psi}_i(\lambda)$$

We select hyperparameters by:

$$\hat{\lambda} \in \arg\min_{\lambda \in \Lambda} \hat{\mathcal{L}}_{\text{IF}}(\lambda)$$

where $\hat{\mathcal{L}}_{\text{IF}}(\lambda) = \widehat{\text{Var}}(\hat{\psi}(\lambda))$ is the empirical EIF variance.

## Running the Analysis

```bash
# Navigate to notebooks
cd notebooks

# Start Jupyter
jupyter notebook main_analysis.ipynb
```

The main analysis notebook reproduces all results from the proposal:
1. Data exploration and visualization
2. Single-run demonstration
3. EIF risk landscape analysis
4. Full simulation study (DGP1, DGP2, DGP3)
5. Results visualization and tables

## Citation

If you use this code, please cite:

```bibtex
@article{if_hyperparameter_tuning,
  title={Influence-Function-Based Hyperparameter Tuning for Causal Machine Learning},
  author={Author Name},
  year={2024}
}
```

## License

MIT License - see LICENSE file for details