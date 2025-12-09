"""
Utilities Module
================

Helper functions for:
- Simulation runners
- Metrics computation
- Visualization
- Result aggregation
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable
from numpy.typing import NDArray
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings

from .data_generation import CausalData, generate_data
from .estimators import DMLResult, evaluate_ate_estimator
from .if_tuning import IFHyperparameterTuner, IFTuningResult
from .baselines import (
    PredictionCVTuner, SuperLearnerEIF, OracleEstimator,
    DefaultHyperparameterEstimator, BaselineTuningResult
)


@dataclass
class SimulationResult:
    """Container for a single simulation run."""
    seed: int
    true_ate: float
    dgp: str
    n: int
    
    # Results by method
    results: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    def add_result(
        self,
        method: str,
        ate: float,
        se: float,
        eif_variance: float,
        ci_lower: float,
        ci_upper: float
    ):
        """Add result for a method."""
        bias = ate - self.true_ate
        covers = ci_lower <= self.true_ate <= ci_upper
        
        self.results[method] = {
            "ate": ate,
            "se": se,
            "eif_variance": eif_variance,
            "bias": bias,
            "abs_bias": np.abs(bias),
            "squared_error": bias**2,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "coverage": float(covers),
            "ci_length": ci_upper - ci_lower
        }


@dataclass
class SimulationSummary:
    """Aggregated simulation results across replications."""
    dgp: str
    n: int
    n_reps: int
    true_ate: float
    
    # Metrics by method
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert to pandas DataFrame for easy viewing."""
        rows = []
        for method, m in self.metrics.items():
            row = {"method": method, **m}
            rows.append(row)
        df = pd.DataFrame(rows)
        df = df.set_index("method")
        return df


def run_single_simulation(
    dgp: str,
    n: int,
    seed: int,
    outcome_type: str = "rf",
    propensity_type: str = "rf",
    n_folds: int = 5,
    n_tuning_iter: int = 30,
    methods: List[str] = ["if_tuned", "prediction_cv", "default", "oracle"],
    verbose: bool = False
) -> SimulationResult:
    """
    Run a single simulation replication.
    
    Parameters
    ----------
    dgp : str
        Data generating process ("dgp1", "dgp2", "dgp3")
    n : int
        Sample size
    seed : int
        Random seed for this replication
    outcome_type : str
        Type of outcome model
    propensity_type : str
        Type of propensity model
    n_folds : int
        Number of cross-fitting folds
    n_tuning_iter : int
        Number of tuning iterations
    methods : List[str]
        Which methods to run
    verbose : bool
        Print progress
        
    Returns
    -------
    SimulationResult
        Results for this replication
    """
    # Generate data
    data = generate_data(dgp=dgp, n=n, seed=seed)
    
    sim_result = SimulationResult(
        seed=seed,
        true_ate=data.ate,
        dgp=dgp,
        n=n
    )
    
    # IF-tuned estimator (our method)
    if "if_tuned" in methods:
        try:
            tuner = IFHyperparameterTuner(
                outcome_type=outcome_type,
                propensity_type=propensity_type,
                n_folds=n_folds,
                optimization="random",
                n_iter=n_tuning_iter,
                random_state=seed,
                verbose=False
            )
            tuner.fit(data.X, data.D, data.Y)
            estimator = tuner.get_best_estimator()
            estimator.fit(data.X, data.D, data.Y)
            result = estimator.result
            
            sim_result.add_result(
                "if_tuned",
                ate=result.ate,
                se=result.se,
                eif_variance=result.eif_variance,
                ci_lower=result.ci_lower,
                ci_upper=result.ci_upper
            )
        except Exception as e:
            if verbose:
                print(f"IF-tuned failed: {e}")
    
    # Prediction CV baseline
    if "prediction_cv" in methods:
        try:
            tuner = PredictionCVTuner(
                outcome_type=outcome_type,
                propensity_type=propensity_type,
                n_folds=n_folds,
                n_grid_points=3,
                random_state=seed,
                verbose=False
            )
            tuner.fit(data.X, data.D, data.Y)
            result = tuner.result
            
            sim_result.add_result(
                "prediction_cv",
                ate=result.ate,
                se=result.se,
                eif_variance=result.eif_variance,
                ci_lower=result.ate - 1.96 * result.se,
                ci_upper=result.ate + 1.96 * result.se
            )
        except Exception as e:
            if verbose:
                print(f"Prediction CV failed: {e}")
    
    # Super Learner EIF
    if "super_learner" in methods:
        try:
            sl = SuperLearnerEIF(
                outcome_types=[outcome_type, "elasticnet"],
                propensity_types=[propensity_type, "logistic"],
                n_folds=n_folds,
                random_state=seed,
                verbose=False
            )
            sl.fit(data.X, data.D, data.Y)
            result = sl.result
            
            sim_result.add_result(
                "super_learner",
                ate=result.ate,
                se=result.se,
                eif_variance=result.eif_variance,
                ci_lower=result.ate - 1.96 * result.se,
                ci_upper=result.ate + 1.96 * result.se
            )
        except Exception as e:
            if verbose:
                print(f"Super Learner failed: {e}")
    
    # Default hyperparameters
    if "default" in methods:
        try:
            estimator = DefaultHyperparameterEstimator(
                outcome_type=outcome_type,
                propensity_type=propensity_type,
                n_folds=n_folds,
                random_state=seed
            )
            estimator.fit(data.X, data.D, data.Y)
            result = estimator.result
            
            sim_result.add_result(
                "default",
                ate=result.ate,
                se=result.se,
                eif_variance=result.eif_variance,
                ci_lower=result.ate - 1.96 * result.se,
                ci_upper=result.ate + 1.96 * result.se
            )
        except Exception as e:
            if verbose:
                print(f"Default failed: {e}")
    
    # Oracle estimator
    if "oracle" in methods:
        try:
            oracle = OracleEstimator()
            oracle.fit(data)
            result = oracle.result
            
            sim_result.add_result(
                "oracle",
                ate=result.ate,
                se=result.se,
                eif_variance=result.eif_variance,
                ci_lower=result.ci_lower,
                ci_upper=result.ci_upper
            )
        except Exception as e:
            if verbose:
                print(f"Oracle failed: {e}")
    
    return sim_result


def run_simulation_study(
    dgp: str = "dgp1",
    n: int = 2000,
    n_reps: int = 100,
    outcome_type: str = "rf",
    propensity_type: str = "rf",
    n_folds: int = 5,
    n_tuning_iter: int = 30,
    methods: List[str] = ["if_tuned", "prediction_cv", "default", "oracle"],
    n_jobs: int = 1,
    verbose: bool = True,
    base_seed: int = 42
) -> SimulationSummary:
    """
    Run a complete simulation study with multiple replications.
    
    Parameters
    ----------
    dgp : str
        Data generating process
    n : int
        Sample size
    n_reps : int
        Number of replications
    outcome_type : str
        Type of outcome model
    propensity_type : str
        Type of propensity model
    n_folds : int
        Number of cross-fitting folds
    n_tuning_iter : int
        Number of tuning iterations
    methods : List[str]
        Which methods to compare
    n_jobs : int
        Number of parallel jobs (1 = sequential)
    verbose : bool
        Print progress
    base_seed : int
        Base random seed
        
    Returns
    -------
    SimulationSummary
        Aggregated results
    """
    if verbose:
        print(f"Simulation Study: {dgp}, n={n}, {n_reps} replications")
        print("=" * 50)
    
    all_results: List[SimulationResult] = []
    
    # Run simulations
    for i in range(n_reps):
        seed = base_seed + i
        
        if verbose and (i + 1) % max(1, n_reps // 10) == 0:
            print(f"  Replication {i + 1}/{n_reps}")
        
        try:
            result = run_single_simulation(
                dgp=dgp,
                n=n,
                seed=seed,
                outcome_type=outcome_type,
                propensity_type=propensity_type,
                n_folds=n_folds,
                n_tuning_iter=n_tuning_iter,
                methods=methods,
                verbose=False
            )
            all_results.append(result)
        except Exception as e:
            if verbose:
                print(f"  Replication {i} failed: {e}")
    
    # Aggregate results
    true_ate = all_results[0].true_ate if all_results else 0.0
    
    summary = SimulationSummary(
        dgp=dgp,
        n=n,
        n_reps=len(all_results),
        true_ate=true_ate
    )
    
    # Compute metrics for each method
    for method in methods:
        method_results = [
            r.results[method] for r in all_results 
            if method in r.results
        ]
        
        if not method_results:
            continue
        
        # Aggregate metrics
        metrics = {
            "mean_ate": np.mean([r["ate"] for r in method_results]),
            "std_ate": np.std([r["ate"] for r in method_results]),
            "mean_bias": np.mean([r["bias"] for r in method_results]),
            "mean_abs_bias": np.mean([r["abs_bias"] for r in method_results]),
            "rmse": np.sqrt(np.mean([r["squared_error"] for r in method_results])),
            "mean_se": np.mean([r["se"] for r in method_results]),
            "mean_eif_var": np.mean([r["eif_variance"] for r in method_results]),
            "coverage": np.mean([r["coverage"] for r in method_results]),
            "mean_ci_length": np.mean([r["ci_length"] for r in method_results]),
            "n_success": len(method_results)
        }
        
        summary.metrics[method] = metrics
    
    if verbose:
        print("\nResults Summary:")
        print(summary.to_dataframe().round(4))
    
    return summary


# =============================================================================
# Visualization Utilities
# =============================================================================

def plot_simulation_results(
    summary: SimulationSummary,
    figsize: Tuple[int, int] = (12, 8)
):
    """
    Create visualization of simulation results.
    
    Parameters
    ----------
    summary : SimulationSummary
        Aggregated simulation results
    figsize : Tuple[int, int]
        Figure size
        
    Returns
    -------
    matplotlib.figure.Figure
        The figure object
    """
    import matplotlib.pyplot as plt
    
    df = summary.to_dataframe()
    methods = df.index.tolist()
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # 1. RMSE comparison
    ax = axes[0, 0]
    ax.bar(methods, df["rmse"])
    ax.set_ylabel("RMSE")
    ax.set_title("Root Mean Squared Error")
    ax.tick_params(axis='x', rotation=45)
    
    # 2. Coverage
    ax = axes[0, 1]
    ax.bar(methods, df["coverage"])
    ax.axhline(0.95, color='red', linestyle='--', label='Nominal 95%')
    ax.set_ylabel("Coverage")
    ax.set_title("95% CI Coverage")
    ax.tick_params(axis='x', rotation=45)
    ax.legend()
    
    # 3. EIF Variance
    ax = axes[1, 0]
    ax.bar(methods, df["mean_eif_var"])
    ax.set_ylabel("EIF Variance")
    ax.set_title("Mean EIF Variance")
    ax.tick_params(axis='x', rotation=45)
    
    # 4. Bias
    ax = axes[1, 1]
    ax.bar(methods, df["mean_bias"])
    ax.axhline(0, color='black', linestyle='-', alpha=0.3)
    ax.set_ylabel("Bias")
    ax.set_title("Mean Bias")
    ax.tick_params(axis='x', rotation=45)
    
    plt.suptitle(f"Simulation Results: {summary.dgp}, n={summary.n}, {summary.n_reps} reps",
                fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_ate_distributions(
    all_results: List[SimulationResult],
    true_ate: float,
    methods: List[str] = None,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot distributions of ATE estimates across methods.
    
    Parameters
    ----------
    all_results : List[SimulationResult]
        Individual simulation results
    true_ate : float
        True ATE value
    methods : List[str], optional
        Which methods to plot
    figsize : Tuple[int, int]
        Figure size
        
    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    
    if methods is None:
        methods = list(all_results[0].results.keys())
    
    fig, ax = plt.subplots(figsize=figsize)
    
    data_to_plot = []
    labels = []
    
    for method in methods:
        ates = [r.results[method]["ate"] for r in all_results 
                if method in r.results]
        if ates:
            data_to_plot.append(ates)
            labels.append(method)
    
    parts = ax.violinplot(data_to_plot, positions=range(len(labels)), 
                          showmeans=True, showmedians=True)
    
    ax.axhline(true_ate, color='red', linestyle='--', label=f'True ATE = {true_ate:.2f}')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_ylabel("ATE Estimate")
    ax.set_title("Distribution of ATE Estimates")
    ax.legend()
    
    plt.tight_layout()
    return fig


# =============================================================================
# Result Export Utilities
# =============================================================================

def results_to_latex(
    summary: SimulationSummary,
    caption: str = "Simulation Results",
    label: str = "tab:simulation_results"
) -> str:
    """
    Convert simulation results to LaTeX table.
    
    Parameters
    ----------
    summary : SimulationSummary
        Results to convert
    caption : str
        Table caption
    label : str
        LaTeX label
        
    Returns
    -------
    str
        LaTeX table code
    """
    df = summary.to_dataframe()
    
    # Select key columns
    cols = ["rmse", "mean_bias", "coverage", "mean_eif_var"]
    df_subset = df[cols].round(4)
    df_subset.columns = ["RMSE", "Bias", "Coverage", "EIF Var"]
    
    latex = df_subset.to_latex(
        caption=caption,
        label=label,
        escape=False
    )
    
    return latex


def save_results(
    summary: SimulationSummary,
    filepath: str
):
    """Save simulation results to CSV."""
    df = summary.to_dataframe()
    df.to_csv(filepath)
