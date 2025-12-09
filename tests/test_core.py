"""
Tests for the IF-based hyperparameter tuning project.
"""

import numpy as np
import pytest
import sys
sys.path.insert(0, '..')

from src.data_generation import (
    generate_dgp1, generate_dgp2, generate_dgp3, 
    generate_data, CausalData, compute_oracle_eif
)
from src.nuisance_models import (
    create_nuisance_pair, create_outcome_model, create_propensity_model,
    RFOutcomeModel, RFPropensityModel
)
from src.estimators import (
    DMLEstimator, compute_eif_ate, compute_ate_from_eif, CrossFitter
)
from src.if_tuning import (
    IFHyperparameterTuner, IFGridSearchTuner, IFRandomSearchTuner,
    compute_eif_risk
)
from src.baselines import (
    PredictionCVTuner, OracleEstimator, DefaultHyperparameterEstimator
)


class TestDataGeneration:
    """Tests for data generation module."""
    
    def test_dgp1_shape(self):
        """Test DGP1 generates correct shapes."""
        data = generate_dgp1(n=100, p=5, seed=42)
        
        assert data.X.shape == (100, 5)
        assert data.D.shape == (100,)
        assert data.Y.shape == (100,)
        assert data.tau.shape == (100,)
        
    def test_dgp1_treatment_balance(self):
        """Test DGP1 has reasonable treatment balance."""
        data = generate_dgp1(n=1000, seed=42)
        
        prop_treated = np.mean(data.D)
        assert 0.2 < prop_treated < 0.8, "Treatment should be balanced"
        
    def test_dgp2_high_dimensional(self):
        """Test DGP2 generates high-dimensional data."""
        data = generate_dgp2(n=500, p=100, s=10, seed=42)
        
        assert data.X.shape == (500, 100)
        assert data.p == 100
        
    def test_dgp3_heterogeneity(self):
        """Test DGP3 generates heterogeneous effects."""
        data = generate_dgp3(n=1000, heterogeneity_type="nonlinear", seed=42)
        
        # CATE should have substantial variation
        tau_std = np.std(data.tau)
        assert tau_std > 0.1, "CATE should have variation"
        
    def test_factory_function(self):
        """Test factory function works for all DGPs."""
        for dgp in ["dgp1", "dgp2", "dgp3"]:
            data = generate_data(dgp=dgp, n=100, seed=42)
            assert isinstance(data, CausalData)
            
    def test_oracle_eif(self):
        """Test oracle EIF computation."""
        data = generate_dgp1(n=500, seed=42)
        eif = compute_oracle_eif(data)
        
        assert eif.shape == (500,)
        # EIF should be centered around 0
        assert np.abs(np.mean(eif)) < 0.5


class TestNuisanceModels:
    """Tests for nuisance models module."""
    
    def test_rf_outcome_model(self):
        """Test Random Forest outcome model."""
        np.random.seed(42)
        X = np.random.randn(200, 5)
        y = X[:, 0] + 0.5 * X[:, 1] + np.random.randn(200) * 0.1
        
        model = RFOutcomeModel(n_estimators=50, max_depth=5, random_state=42)
        model.fit(X, y)
        pred = model.predict(X)
        
        assert pred.shape == (200,)
        # Should fit reasonably well
        mse = np.mean((pred - y)**2)
        assert mse < 1.0
        
    def test_rf_propensity_model(self):
        """Test Random Forest propensity model."""
        np.random.seed(42)
        X = np.random.randn(200, 5)
        d = (X[:, 0] > 0).astype(int)
        
        model = RFPropensityModel(n_estimators=50, max_depth=5, random_state=42)
        model.fit(X, d)
        proba = model.predict_proba(X)
        
        assert proba.shape == (200,)
        assert np.all(proba >= 0.01) and np.all(proba <= 0.99)
        
    def test_nuisance_pair_creation(self):
        """Test nuisance pair factory."""
        pair = create_nuisance_pair(
            outcome_type="rf",
            propensity_type="rf",
            random_state=42
        )
        
        assert pair.outcome_model is not None
        assert pair.propensity_model is not None
        
    def test_hyperparameter_specs(self):
        """Test hyperparameter specifications."""
        model = RFOutcomeModel()
        specs = model.get_hyperparameter_specs()
        
        assert len(specs) > 0
        for spec in specs:
            assert spec.low <= spec.default <= spec.high


class TestEstimators:
    """Tests for estimators module."""
    
    def test_eif_computation(self):
        """Test EIF computation."""
        np.random.seed(42)
        n = 100
        Y = np.random.randn(n)
        D = np.random.binomial(1, 0.5, n)
        X = np.random.randn(n, 5)
        m1_pred = np.random.randn(n)
        m0_pred = np.random.randn(n)
        e_pred = np.clip(np.random.uniform(0.2, 0.8, n), 0.01, 0.99)
        
        eif = compute_eif_ate(Y, D, X, m1_pred, m0_pred, e_pred)
        
        assert eif.shape == (n,)
        assert not np.any(np.isnan(eif))
        
    def test_ate_from_eif(self):
        """Test ATE computation from EIF."""
        np.random.seed(42)
        eif = np.random.randn(100)
        
        ate, se, ci_lower, ci_upper = compute_ate_from_eif(eif)
        
        assert isinstance(ate, float)
        assert se > 0
        assert ci_lower < ate < ci_upper
        
    def test_cross_fitter(self):
        """Test cross-fitting functionality."""
        cf = CrossFitter(n_folds=5, random_state=42)
        folds = cf.create_folds(100)
        
        assert len(folds) == 5
        
        # Check all indices are covered
        all_val_idx = np.concatenate([f[1] for f in folds])
        assert len(np.unique(all_val_idx)) == 100
        
    def test_dml_estimator(self):
        """Test full DML estimator."""
        data = generate_dgp1(n=500, seed=42)
        
        estimator = DMLEstimator(
            outcome_type="rf",
            propensity_type="rf",
            n_folds=3,
            random_state=42
        )
        estimator.fit(data.X, data.D, data.Y)
        result = estimator.result
        
        assert result.ate is not None
        assert result.se > 0
        assert result.eif_values.shape == (500,)
        
        # Check bias is reasonable
        bias = np.abs(result.ate - data.ate)
        assert bias < 1.0


class TestIFTuning:
    """Tests for IF-based hyperparameter tuning."""
    
    def test_eif_risk_computation(self):
        """Test EIF risk computation."""
        data = generate_dgp1(n=300, seed=42)
        nuisance_pair = create_nuisance_pair("rf", "rf", random_state=42)
        
        risk = compute_eif_risk(
            data.X, data.D, data.Y, nuisance_pair,
            n_folds=3, random_state=42
        )
        
        assert risk > 0
        assert not np.isnan(risk)
        
    def test_if_random_search(self):
        """Test IF random search tuner."""
        data = generate_dgp1(n=300, seed=42)
        
        tuner = IFRandomSearchTuner(
            outcome_type="rf",
            propensity_type="rf",
            n_folds=3,
            n_iter=5,
            random_state=42,
            verbose=False
        )
        tuner.fit(data.X, data.D, data.Y)
        result = tuner.result
        
        assert result.best_eif_variance > 0
        assert result.best_hyperparameters is not None
        
    def test_if_hyperparameter_tuner(self):
        """Test high-level IF tuner API."""
        data = generate_dgp1(n=300, seed=42)
        
        tuner = IFHyperparameterTuner(
            outcome_type="rf",
            propensity_type="rf",
            n_folds=3,
            optimization="random",
            n_iter=5,
            random_state=42,
            verbose=False
        )
        tuner.fit(data.X, data.D, data.Y)
        
        estimator = tuner.get_best_estimator()
        assert estimator is not None


class TestBaselines:
    """Tests for baseline methods."""
    
    def test_prediction_cv_tuner(self):
        """Test prediction-based CV tuner."""
        data = generate_dgp1(n=300, seed=42)
        
        tuner = PredictionCVTuner(
            outcome_type="rf",
            propensity_type="rf",
            n_folds=3,
            n_grid_points=2,
            random_state=42,
            verbose=False
        )
        tuner.fit(data.X, data.D, data.Y)
        result = tuner.result
        
        assert result.method == "prediction_cv"
        assert result.ate is not None
        
    def test_oracle_estimator(self):
        """Test oracle estimator."""
        data = generate_dgp1(n=500, seed=42)
        
        oracle = OracleEstimator()
        oracle.fit(data)
        result = oracle.result
        
        assert result.ate is not None
        # Oracle should be close to true ATE
        assert np.abs(result.ate - data.ate) < 0.3
        
    def test_default_estimator(self):
        """Test default hyperparameter estimator."""
        data = generate_dgp1(n=300, seed=42)
        
        estimator = DefaultHyperparameterEstimator(
            outcome_type="rf",
            propensity_type="rf",
            n_folds=3,
            random_state=42
        )
        estimator.fit(data.X, data.D, data.Y)
        result = estimator.result
        
        assert result.method == "default"
        assert result.ate is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
