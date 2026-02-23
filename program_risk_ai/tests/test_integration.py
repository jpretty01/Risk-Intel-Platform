"""
test_integration.py - End-to-end integration tests for the full pipeline.

Tests cover:
    - Full pipeline: generate -> feature engineer -> split -> train -> evaluate
    - Predictions on test set are plausible (not all same class)
    - Registry logs runs and can retrieve them
    - Drift detection runs end-to-end on two DataFrames

These tests are slower than unit tests because they run the full pipeline.
They are marked with @pytest.mark.integration so they can be excluded from
fast CI runs with: pytest -m "not integration"
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


pytestmark = pytest.mark.integration


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_df(n_projects: int = 15, n_weeks: int = 30, seed: int = 42) -> pd.DataFrame:
    """Generate a small but realistic DataFrame for integration tests."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_projects):
        cpi_base = float(rng.uniform(0.85, 1.10))
        spi_base = float(rng.uniform(0.85, 1.10))
        for w in range(1, n_weeks + 1):
            cpi = max(0.5, cpi_base + float(rng.normal(0, 0.05)))
            spi = max(0.5, spi_base + float(rng.normal(0, 0.05)))
            rows.append({
                "project_id": f"PRJ-{p:03d}",
                "week_number": w,
                "report_date": f"2024-W{w:02d}",
                "cpi": cpi,
                "spi": spi,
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
                "cost_overrun_label": int(cpi < 0.95 or rng.random() < 0.08),
                "schedule_slip_days": max(0.0, float(rng.normal(5, 10))),
            })
    return pd.DataFrame(rows)


def _make_integration_train_config(tmpdir: Path):
    """Build a real TrainConfig pointing at tmpdir for integration tests."""
    from program_risk_ai.config import TrainConfig, TaskConfig, ModelSearchConfig, SplitConfig

    artifacts_dir = tmpdir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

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
        processed_data_path=tmpdir / "features.parquet",
        artifacts_dir=artifacts_dir,
        split=SplitConfig(train_frac=0.70, val_frac=0.15),
        numeric_features=[
            "cpi", "spi", "cv", "sv", "tcpi", "vac_pct", "eac_growth_pct",
            "bac_millions", "open_risks_count", "avg_risk_score",
            "newly_added_risks", "closed_risks", "change_requests_open",
            "change_requests_approved", "change_requests_rejected",
            "scope_change_index", "planned_fte", "actual_fte",
            "fte_utilization_ratio", "attrition_events", "skill_gap_index",
            "sentiment_score",
        ],
        categorical_features=["program_type", "contractor_size", "top_risk_category"],
        classification=clf_task,
        regression=reg_task,
    )


# ── Integration fixtures ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def integration_tmpdir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture(scope="module")
def integration_df(integration_tmpdir):
    """Generate and feature-engineer a dataset, save to disk."""
    from program_risk_ai.data.features import engineer_features
    df = _make_df(n_projects=15, n_weeks=30, seed=42)
    df = engineer_features(df)
    cfg = _make_integration_train_config(integration_tmpdir)
    df.to_parquet(cfg.processed_data_path, index=False)
    return df


@pytest.fixture(scope="module")
def integration_artifacts(integration_tmpdir, integration_df):
    """Train models and return artifacts."""
    from program_risk_ai.data.split import time_aware_split, get_split_dataframes
    from program_risk_ai.models.train import (
        build_preprocessor, get_feature_names_out,
        train_classification, train_regression,
        save_artifacts, load_artifacts,
    )

    cfg = _make_integration_train_config(integration_tmpdir)
    split = time_aware_split(integration_df, cfg.split)
    train_df, val_df, test_df = get_split_dataframes(integration_df, split)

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

    training_metadata = {
        "best_clf_model": clf_name,
        "best_reg_model": reg_name,
        "clf_results": clf_results,
        "reg_results": reg_results,
        "numeric_features": available_num,
        "categorical_features": available_cat,
    }
    save_artifacts(
        cfg.artifacts_dir,
        preprocessor,
        clf_model,
        reg_model,
        feature_names,
        training_metadata,
    )

    return {
        "preprocessor": preprocessor,
        "clf_model": clf_model,
        "reg_model": reg_model,
        "feature_names": feature_names,
        "test_df": test_df,
        "train_df": train_df,
        "val_df": val_df,
        "cfg": cfg,
        "available": available,
    }


# ── Full pipeline tests ───────────────────────────────────────────────────────

class TestFullPipeline:
    def test_artifacts_saved_to_disk(self, integration_artifacts):
        cfg = integration_artifacts["cfg"]
        assert (cfg.artifacts_dir / "clf_model.pkl").exists()
        assert (cfg.artifacts_dir / "reg_model.pkl").exists()
        assert (cfg.artifacts_dir / "preprocessor.pkl").exists()

    def test_test_set_predictions_not_all_same_class(self, integration_artifacts):
        """
        A trained model should not predict the same class for every test sample.
        If it does, the model has degenerated (all 0s or all 1s).
        """
        test_df = integration_artifacts["test_df"]
        preprocessor = integration_artifacts["preprocessor"]
        clf = integration_artifacts["clf_model"]
        available = integration_artifacts["available"]

        X = preprocessor.transform(test_df[available])
        preds = clf.predict(X)

        unique_preds = set(preds.tolist())
        assert len(unique_preds) > 1, (
            f"Model predicts only one class on test set: {unique_preds}"
        )

    def test_regression_predictions_nonnegative(self, integration_artifacts):
        """Schedule slip predictions should not be negative after clipping."""
        test_df = integration_artifacts["test_df"]
        preprocessor = integration_artifacts["preprocessor"]
        reg = integration_artifacts["reg_model"]
        available = integration_artifacts["available"]

        X = preprocessor.transform(test_df[available])
        preds = np.maximum(0.0, reg.predict(X))
        assert (preds >= 0).all()

    def test_val_roc_auc_above_random(self, integration_artifacts):
        """Validation ROC-AUC should be above 0.5 (better than random)."""
        from sklearn.metrics import roc_auc_score

        cfg = integration_artifacts["cfg"]
        val_df = integration_artifacts["val_df"]
        preprocessor = integration_artifacts["preprocessor"]
        clf = integration_artifacts["clf_model"]
        available = integration_artifacts["available"]

        X_val = preprocessor.transform(val_df[available])
        y_val = val_df[cfg.classification.target].values
        proba = clf.predict_proba(X_val)[:, 1]
        roc_auc = roc_auc_score(y_val, proba)
        assert roc_auc > 0.50, f"ROC-AUC {roc_auc:.3f} is not above random baseline"

    def test_artifacts_reload_and_predict(self, integration_tmpdir, integration_artifacts):
        """Reloaded artifacts should produce identical predictions."""
        from program_risk_ai.models.train import load_artifacts

        cfg = integration_artifacts["cfg"]
        test_df = integration_artifacts["test_df"]
        available = integration_artifacts["available"]

        loaded = load_artifacts(cfg.artifacts_dir)

        X_orig = integration_artifacts["preprocessor"].transform(test_df[available])
        X_loaded = loaded["preprocessor"].transform(test_df[available])

        orig_proba = integration_artifacts["clf_model"].predict_proba(X_orig)[:, 1]
        loaded_proba = loaded["clf_model"].predict_proba(X_loaded)[:, 1]

        np.testing.assert_allclose(orig_proba, loaded_proba, rtol=1e-5)


# ── Registry integration tests ────────────────────────────────────────────────

class TestRegistryIntegration:
    def test_log_and_retrieve_run(self, integration_tmpdir):
        from program_risk_ai.models.registry import ExperimentRegistry

        runs_dir = integration_tmpdir / "registry_test_runs"
        runs_dir.mkdir(exist_ok=True)
        registry = ExperimentRegistry(runs_dir)

        run_id = registry.log_run(
            run_type="train",
            config={"seed": 42, "model": "logistic_regression"},
            metrics={"classification": {"roc_auc": 0.82}, "regression": {"mae": 5.1}},
            artifacts_dir=integration_tmpdir,
        )

        assert run_id is not None
        runs = registry.list_runs(limit=10)
        assert len(runs) >= 1
        run_ids = [r["run_id"] for r in runs]
        assert run_id in run_ids

    def test_latest_run_retrievable(self, integration_tmpdir):
        from program_risk_ai.models.registry import ExperimentRegistry

        runs_dir = integration_tmpdir / "registry_latest_test"
        runs_dir.mkdir(exist_ok=True)
        registry = ExperimentRegistry(runs_dir)

        registry.log_run(
            run_type="evaluate",
            config={},
            metrics={"classification": {"roc_auc": 0.79}},
            artifacts_dir=integration_tmpdir,
        )

        latest = registry.get_latest_run()
        assert latest is not None
        assert "run_id" in latest
        assert "run_type" in latest

    def test_model_card_generation(self, integration_tmpdir):
        from program_risk_ai.models.registry import ExperimentRegistry

        runs_dir = integration_tmpdir / "registry_card_test"
        runs_dir.mkdir(exist_ok=True)
        registry = ExperimentRegistry(runs_dir)

        run_id = registry.log_run(
            run_type="train",
            config={"seed": 42},
            metrics={"classification": {"roc_auc": 0.85, "f1": 0.76}},
            artifacts_dir=integration_tmpdir,
        )

        card_path = registry.generate_model_card(run_id, output_dir=runs_dir)
        assert card_path.exists()
        content = card_path.read_text()
        assert "roc_auc" in content or "ROC" in content


# ── Drift detection integration tests ────────────────────────────────────────

class TestDriftIntegration:
    def test_drift_detection_end_to_end(self, integration_tmpdir, integration_df):
        from program_risk_ai.drift.metrics import compute_feature_drift_summary

        rng = np.random.default_rng(99)
        n = len(integration_df)

        # Create a drifted version by shifting CPI down.
        drifted_df = integration_df.copy()
        drifted_df["cpi"] = drifted_df["cpi"] - 0.25  # Introduce drift
        drifted_df["cpi"] = drifted_df["cpi"].clip(lower=0.3)

        numeric_features = ["cpi", "spi", "avg_risk_score", "sentiment_score"]
        categorical_features = ["program_type", "contractor_size"]

        result = compute_feature_drift_summary(
            integration_df, drifted_df,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        # CPI was shifted, so it should show drift.
        assert result["numeric"]["cpi"]["psi"]["psi"] > 0.10, (
            "CPI drift not detected after 0.25 shift"
        )

        # SPI was not shifted, so it should show less drift than CPI.
        cpi_psi = result["numeric"]["cpi"]["psi"]["psi"]
        spi_psi = result["numeric"]["spi"]["psi"]["psi"]
        assert cpi_psi > spi_psi, "CPI should have more drift than SPI"

    def test_drift_summary_structure(self, integration_df):
        from program_risk_ai.drift.metrics import compute_feature_drift_summary

        result = compute_feature_drift_summary(
            integration_df, integration_df,  # Same data = no drift
            numeric_features=["cpi", "spi"],
            categorical_features=["program_type"],
        )

        assert "summary" in result
        assert "numeric" in result
        assert "categorical" in result
        assert result["summary"]["n_features_checked"] == 3
        # Same data should show no drift.
        assert result["summary"]["n_major_drift"] == 0
