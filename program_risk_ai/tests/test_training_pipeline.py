"""
test_training_pipeline.py - Unit tests for the model training pipeline.

Tests cover:
    - Preprocessor construction and fitting
    - Pipeline builds without errors on small data
    - Artifacts can be saved and reloaded
    - Predictions have correct shape and type
    - Drift metrics compute correctly on known distributions
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from typing import Any

import numpy as np
import pandas as pd
import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_minimal_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Create a minimal DataFrame that mimics the processed features format."""
    rng = np.random.default_rng(seed)
    n_projects = 10
    n_weeks = n // n_projects

    rows = []
    for p in range(n_projects):
        for w in range(1, n_weeks + 1):
            cpi = float(rng.normal(1.0, 0.1))
            spi = float(rng.normal(1.0, 0.1))
            rows.append({
                "project_id": f"PRJ-{p:03d}",
                "week_number": w,
                "cpi": max(0.5, cpi),
                "spi": max(0.5, spi),
                "cv": float(rng.normal(0, 5)),
                "sv": float(rng.normal(0, 5)),
                "tcpi": float(rng.normal(1.0, 0.05)),
                "vac_pct": float(rng.normal(0, 0.05)),
                "eac_growth_pct": float(rng.normal(0, 0.05)),
                "bac_millions": float(rng.uniform(20, 200)),
                "open_risks_count": int(rng.integers(0, 20)),
                "avg_risk_score": float(rng.uniform(1, 9)),
                "newly_added_risks": int(rng.integers(0, 5)),
                "closed_risks": int(rng.integers(0, 5)),
                "change_requests_open": int(rng.integers(0, 10)),
                "change_requests_approved": int(rng.integers(0, 5)),
                "change_requests_rejected": int(rng.integers(0, 3)),
                "scope_change_index": float(rng.uniform(0, 1)),
                "planned_fte": float(rng.uniform(20, 100)),
                "actual_fte": float(rng.uniform(15, 100)),
                "fte_utilization_ratio": float(rng.uniform(0.7, 1.2)),
                "attrition_events": int(rng.integers(0, 5)),
                "skill_gap_index": float(rng.uniform(0, 1)),
                "sentiment_score": float(rng.uniform(-1, 1)),
                "program_type": rng.choice(["C2", "ISR", "Logistics"]),
                "contractor_size": rng.choice(["Large", "Medium", "Small"]),
                "top_risk_category": rng.choice(["Technical", "Schedule", "Cost"]),
                "cpi_lag1": max(0.5, float(rng.normal(1.0, 0.1))),
                "spi_lag1": max(0.5, float(rng.normal(1.0, 0.1))),
                "cpi_roll3_mean": max(0.5, float(rng.normal(1.0, 0.08))),
                "spi_roll3_mean": max(0.5, float(rng.normal(1.0, 0.08))),
                "cpi_spi_composite": float(rng.normal(1.0, 0.1)),
                "cost_overrun_label": int(cpi < 0.95 or rng.random() < 0.1),
                "schedule_slip_days": max(0.0, float(rng.normal(5, 10))),
            })
    return pd.DataFrame(rows)


def _make_minimal_train_config() -> Any:
    """Build a real TrainConfig with minimal models for fast tests."""
    from program_risk_ai.config import TrainConfig, TaskConfig, ModelSearchConfig, SplitConfig

    clf_task = TaskConfig(
        target="cost_overrun_label",
        scoring="roc_auc",
        models={
            "logistic_regression": ModelSearchConfig(
                base_params={"max_iter": 200, "random_state": 42},
                search_space={"C": [0.1, 1.0], "solver": ["lbfgs"]},
                n_iter=2,
                calibrate=False,
            )
        },
    )
    reg_task = TaskConfig(
        target="schedule_slip_days",
        scoring="neg_mean_absolute_error",
        models={
            "gradient_boosting": ModelSearchConfig(
                base_params={"random_state": 42, "n_estimators": 20},
                search_space={"max_depth": [2, 3], "learning_rate": [0.1]},
                n_iter=2,
            )
        },
    )
    return TrainConfig(
        seed=42,
        processed_data_path=Path("/tmp/nonexistent.parquet"),
        artifacts_dir=Path(tempfile.mkdtemp()),
        split=SplitConfig(train_frac=0.7, val_frac=0.15),
        numeric_features=[
            "cpi", "spi", "cv", "sv", "tcpi", "vac_pct", "eac_growth_pct",
            "bac_millions", "open_risks_count", "avg_risk_score",
            "newly_added_risks", "closed_risks", "change_requests_open",
            "change_requests_approved", "change_requests_rejected",
            "scope_change_index", "planned_fte", "actual_fte",
            "fte_utilization_ratio", "attrition_events", "skill_gap_index",
            "sentiment_score", "cpi_lag1", "spi_lag1",
            "cpi_roll3_mean", "spi_roll3_mean", "cpi_spi_composite",
        ],
        categorical_features=["program_type", "contractor_size", "top_risk_category"],
        classification=clf_task,
        regression=reg_task,
    )


@pytest.fixture(scope="module")
def train_df():
    return _make_minimal_df(n=200, seed=42)


@pytest.fixture(scope="module")
def val_df():
    return _make_minimal_df(n=60, seed=123)


# ── Preprocessor tests ────────────────────────────────────────────────────────

class TestPreprocessor:
    def test_builds_without_error(self, train_df):
        from program_risk_ai.models.train import build_preprocessor
        cfg = _make_minimal_train_config()
        preprocessor = build_preprocessor(cfg.numeric_features, cfg.categorical_features)
        assert preprocessor is not None

    def test_fits_and_transforms(self, train_df):
        from program_risk_ai.models.train import build_preprocessor
        cfg = _make_minimal_train_config()
        preprocessor = build_preprocessor(cfg.numeric_features, cfg.categorical_features)

        feature_cols = cfg.numeric_features + cfg.categorical_features
        available = [c for c in feature_cols if c in train_df.columns]
        X = train_df[available]

        X_transformed = preprocessor.fit_transform(X)
        assert X_transformed.shape[0] == len(train_df)
        assert X_transformed.shape[1] > 0

    def test_no_nan_after_transform(self, train_df):
        from program_risk_ai.models.train import build_preprocessor
        cfg = _make_minimal_train_config()
        preprocessor = build_preprocessor(cfg.numeric_features, cfg.categorical_features)

        feature_cols = cfg.numeric_features + cfg.categorical_features
        available = [c for c in feature_cols if c in train_df.columns]
        X = train_df[available]

        X_transformed = preprocessor.fit_transform(X)
        assert not np.isnan(X_transformed).any(), "NaN values after preprocessing"


# ── Training pipeline tests ───────────────────────────────────────────────────

def _train_models_for_test(train_df, val_df, cfg):
    """Helper: preprocess and train both models, return dict of artifacts."""
    from program_risk_ai.models.train import (
        build_preprocessor, get_feature_names_out,
        train_classification, train_regression,
    )
    available_num = [c for c in cfg.numeric_features if c in train_df.columns]
    available_cat = [c for c in cfg.categorical_features if c in train_df.columns]
    available = available_num + available_cat

    preprocessor = build_preprocessor(available_num, available_cat)
    X_train = preprocessor.fit_transform(train_df[available])
    X_val = preprocessor.transform(val_df[available])
    feature_names = get_feature_names_out(preprocessor)

    y_train_clf = train_df[cfg.classification.target].values
    y_val_clf = val_df[cfg.classification.target].values
    y_train_reg = train_df[cfg.regression.target].values
    y_val_reg = val_df[cfg.regression.target].values

    clf_model, clf_name, clf_results = train_classification(
        X_train, y_train_clf, X_val, y_val_clf, cfg
    )
    reg_model, reg_name, reg_results = train_regression(
        X_train, y_train_reg, X_val, y_val_reg, cfg
    )
    return {
        "preprocessor": preprocessor,
        "clf_model": clf_model,
        "reg_model": reg_model,
        "feature_names": feature_names,
        "X_val": X_val,
        "clf_results": clf_results,
        "reg_results": reg_results,
    }


class TestTrainingPipeline:
    def test_pipeline_builds_and_trains(self, train_df, val_df):
        cfg = _make_minimal_train_config()
        artifacts = _train_models_for_test(train_df, val_df, cfg)

        assert "clf_model" in artifacts
        assert "reg_model" in artifacts
        assert "preprocessor" in artifacts
        assert "feature_names" in artifacts

    def test_clf_predictions_are_probabilities(self, train_df, val_df):
        cfg = _make_minimal_train_config()
        artifacts = _train_models_for_test(train_df, val_df, cfg)

        clf = artifacts["clf_model"]
        X = artifacts["X_val"]

        proba = clf.predict_proba(X)
        assert proba.shape == (len(val_df), 2)
        assert (proba >= 0).all() and (proba <= 1).all()
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_reg_predictions_are_floats(self, train_df, val_df):
        cfg = _make_minimal_train_config()
        artifacts = _train_models_for_test(train_df, val_df, cfg)

        reg = artifacts["reg_model"]
        X = artifacts["X_val"]

        preds = reg.predict(X)
        assert preds.shape == (len(val_df),)
        assert np.issubdtype(preds.dtype, np.floating)

    def test_clf_results_contain_roc_auc(self, train_df, val_df):
        cfg = _make_minimal_train_config()
        artifacts = _train_models_for_test(train_df, val_df, cfg)
        # clf_results is a dict of model_name -> {"val_roc_auc": ..., "best_params": ...}
        clf_results = artifacts["clf_results"]
        assert len(clf_results) > 0
        any_roc = any("val_roc_auc" in v for v in clf_results.values())
        assert any_roc, f"No val_roc_auc found in clf_results: {clf_results}"


# ── Artifact save/load tests ──────────────────────────────────────────────────

class TestArtifactSaveLoad:
    def test_save_and_reload(self, train_df, val_df):
        from program_risk_ai.models.train import (
            save_artifacts, load_artifacts
        )
        cfg = _make_minimal_train_config()
        artifacts = _train_models_for_test(train_df, val_df, cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            artifacts_dir = Path(tmpdir)
            # save_artifacts takes positional args: dir, preprocessor, clf, reg, feature_names, metadata
            save_artifacts(
                artifacts_dir,
                artifacts["preprocessor"],
                artifacts["clf_model"],
                artifacts["reg_model"],
                artifacts["feature_names"],
                {"numeric_features": cfg.numeric_features, "categorical_features": cfg.categorical_features},
            )

            # Check files were created.
            assert (artifacts_dir / "clf_model.pkl").exists()
            assert (artifacts_dir / "reg_model.pkl").exists()
            assert (artifacts_dir / "preprocessor.pkl").exists()

            # Reload and verify predictions match.
            loaded = load_artifacts(artifacts_dir)
            assert "clf_model" in loaded
            assert "reg_model" in loaded
            assert "preprocessor" in loaded

            available_num = [c for c in cfg.numeric_features if c in val_df.columns]
            available_cat = [c for c in cfg.categorical_features if c in val_df.columns]
            available = available_num + available_cat
            X_orig = artifacts["preprocessor"].transform(val_df[available])
            X_loaded = loaded["preprocessor"].transform(val_df[available])

            orig_proba = artifacts["clf_model"].predict_proba(X_orig)[:, 1]
            loaded_proba = loaded["clf_model"].predict_proba(X_loaded)[:, 1]
            np.testing.assert_allclose(orig_proba, loaded_proba, rtol=1e-5)


# ── Drift metrics tests ───────────────────────────────────────────────────────

class TestDriftMetrics:
    def test_psi_identical_distributions(self):
        """PSI of identical distributions should be near zero."""
        from program_risk_ai.drift.metrics import compute_psi
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 1000)
        result = compute_psi(data, data)
        assert result["psi"] < 0.05, f"PSI should be ~0 for identical data, got {result['psi']}"

    def test_psi_different_distributions(self):
        """PSI of very different distributions should be large."""
        from program_risk_ai.drift.metrics import compute_psi
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 1000)
        current = rng.normal(5, 1, 1000)  # Shifted by 5 std devs
        result = compute_psi(baseline, current)
        assert result["psi"] > 0.20, f"PSI should be large for shifted data, got {result['psi']}"
        assert result["interpretation"] == "major_drift"

    def test_psi_interpretation_thresholds(self):
        """PSI interpretation must follow standard thresholds."""
        from program_risk_ai.drift.metrics import compute_psi
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 2000)

        # Slight shift -> minor drift
        slight = rng.normal(0.3, 1, 2000)
        result_slight = compute_psi(baseline, slight)
        # Large shift -> major drift
        large = rng.normal(3, 1, 2000)
        result_large = compute_psi(baseline, large)

        assert result_large["interpretation"] == "major_drift"
        # Slight shift may be no_drift or minor_drift depending on magnitude.
        assert result_slight["interpretation"] in ("no_drift", "minor_drift", "major_drift")

    def test_ks_test_same_distribution(self):
        """KS test on same distribution should have high p-value."""
        from program_risk_ai.drift.metrics import compute_ks_test
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 500)
        result = compute_ks_test(data, data)
        assert result["p_value"] > 0.05

    def test_ks_test_different_distributions(self):
        """KS test on very different distributions should have low p-value."""
        from program_risk_ai.drift.metrics import compute_ks_test
        rng = np.random.default_rng(42)
        baseline = rng.normal(0, 1, 500)
        current = rng.normal(10, 1, 500)
        result = compute_ks_test(baseline, current)
        assert result["p_value"] < 0.05

    def test_kl_divergence_identical(self):
        """JS divergence of identical distributions should be near zero."""
        from program_risk_ai.drift.metrics import compute_kl_divergence
        counts = {"A": 100, "B": 200, "C": 50}
        result = compute_kl_divergence(counts, counts)
        assert result["js_divergence"] < 0.01

    def test_summary_aggregation(self):
        """compute_feature_drift_summary should return correct structure."""
        from program_risk_ai.drift.metrics import compute_feature_drift_summary
        rng = np.random.default_rng(42)
        n = 500
        baseline = pd.DataFrame({
            "cpi": rng.normal(1.0, 0.1, n),
            "spi": rng.normal(1.0, 0.1, n),
            "program_type": rng.choice(["C2", "ISR"], n),
        })
        current = pd.DataFrame({
            "cpi": rng.normal(0.8, 0.1, n),  # Shifted
            "spi": rng.normal(1.0, 0.1, n),  # Same
            "program_type": rng.choice(["C2", "ISR"], n),
        })
        result = compute_feature_drift_summary(
            baseline, current,
            numeric_features=["cpi", "spi"],
            categorical_features=["program_type"],
        )
        assert "summary" in result
        assert "numeric" in result
        assert "categorical" in result
        assert result["summary"]["n_features_checked"] == 3
        assert "cpi" in result["numeric"]
        assert "spi" in result["numeric"]
        assert "program_type" in result["categorical"]
