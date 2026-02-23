"""
train.py - Model training pipeline for Program Risk AI.

Why this module exists:
    Centralizes all training logic: preprocessing, hyperparameter search,
    model selection, and artifact persistence. A single call to run_training()
    produces all artifacts needed for evaluation, explainability, and serving.

Design decisions:
    - We use sklearn Pipelines to bundle preprocessing and model together.
      This prevents the common mistake of fitting the scaler on all data
      before splitting, which leaks statistics into the test set.
    - CalibratedClassifierCV wraps the logistic regression to produce
      reliable probability estimates. Calibration is critical for risk
      scoring because stakeholders interpret probabilities as actual risk levels.
    - RandomizedSearchCV is used instead of GridSearchCV because the search
      space is large enough that exhaustive search would be slow. With a fixed
      seed, results are reproducible.
    - We train both classification and regression models and save the best
      of each type. The "best" is determined by the scoring metric in the config.
    - All artifacts are saved to a versioned run directory AND to a "latest"
      symlink-style copy so the API always loads the most recent model.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..config import TrainConfig
from ..data.features import load_processed
from ..data.split import get_split_dataframes, time_aware_split
from ..utils import ensure_dir, save_json, utc_now_iso

logger = logging.getLogger(__name__)


# ── Preprocessor construction ─────────────────────────────────────────────────

def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """
    Build a sklearn ColumnTransformer that handles numeric and categorical features.

    Numeric pipeline:
        1. SimpleImputer with median strategy: robust to outliers and handles
           any NaN values that slipped through feature engineering.
        2. StandardScaler: normalizes features to zero mean and unit variance.
           Required for logistic regression; harmless for tree models.

    Categorical pipeline:
        1. SimpleImputer with most_frequent strategy: fills missing categories.
        2. OneHotEncoder: converts string categories to binary indicator columns.
           handle_unknown='ignore' prevents errors on unseen categories at inference.

    Args:
        numeric_features: List of numeric column names.
        categorical_features: List of categorical column names.

    Returns:
        Fitted-ready ColumnTransformer.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",  # Drop any columns not explicitly listed
        verbose_feature_names_out=True,
    )
    return preprocessor


def get_feature_names_out(preprocessor: ColumnTransformer) -> list[str]:
    """
    Extract the output feature names from a fitted ColumnTransformer.

    This is needed for SHAP plots and error analysis to map feature
    indices back to human-readable names.

    Args:
        preprocessor: A fitted ColumnTransformer.

    Returns:
        List of output feature names.
    """
    return list(preprocessor.get_feature_names_out())


# ── Model builders ────────────────────────────────────────────────────────────

def _build_classification_models(config: TrainConfig) -> dict[str, Any]:
    """
    Build classification model instances from config.

    Returns a dict mapping model name to (estimator, param_distributions, n_iter).
    """
    models = {}

    clf_config = config.classification.models

    # Logistic Regression with calibration.
    if "logistic_regression" in clf_config:
        lr_cfg = clf_config["logistic_regression"]
        base_lr = LogisticRegression(**lr_cfg.base_params)
        if lr_cfg.calibrate:
            # CalibratedClassifierCV uses cross-validation to fit calibration
            # parameters, which produces better probability estimates than
            # Platt scaling on the training set alone.
            estimator = CalibratedClassifierCV(base_lr, cv=3, method="sigmoid")
            # For calibrated models, we search over the base estimator's params.
            # sklearn's RandomizedSearchCV supports nested param names with __.
            param_dist = {
                f"base_estimator__C": lr_cfg.search_space.get("C", [1.0]),
                f"base_estimator__solver": lr_cfg.search_space.get("solver", ["lbfgs"]),
            }
        else:
            estimator = base_lr
            param_dist = {
                "C": lr_cfg.search_space.get("C", [1.0]),
                "solver": lr_cfg.search_space.get("solver", ["lbfgs"]),
            }
        models["logistic_regression"] = (estimator, param_dist, lr_cfg.n_iter)

    # Gradient Boosting Classifier.
    if "gradient_boosting" in clf_config:
        gb_cfg = clf_config["gradient_boosting"]
        estimator = GradientBoostingClassifier(**gb_cfg.base_params)
        param_dist = {k: v for k, v in gb_cfg.search_space.items()}
        models["gradient_boosting"] = (estimator, param_dist, gb_cfg.n_iter)

    return models


def _build_regression_models(config: TrainConfig) -> dict[str, Any]:
    """
    Build regression model instances from config.

    Returns a dict mapping model name to (estimator, param_distributions, n_iter).
    """
    models = {}

    reg_config = config.regression.models

    # Random Forest Regressor.
    if "random_forest" in reg_config:
        rf_cfg = reg_config["random_forest"]
        estimator = RandomForestRegressor(**rf_cfg.base_params)
        # Handle null max_depth (None means unlimited depth).
        param_dist = {}
        for k, v in rf_cfg.search_space.items():
            param_dist[k] = [None if x is None else x for x in v]
        models["random_forest"] = (estimator, param_dist, rf_cfg.n_iter)

    # Gradient Boosting Regressor.
    if "gradient_boosting" in reg_config:
        gb_cfg = reg_config["gradient_boosting"]
        estimator = GradientBoostingRegressor(**gb_cfg.base_params)
        param_dist = {k: v for k, v in gb_cfg.search_space.items()}
        models["gradient_boosting"] = (estimator, param_dist, gb_cfg.n_iter)

    return models


# ── Training functions ────────────────────────────────────────────────────────

def _run_search(
    estimator: Any,
    param_dist: dict[str, list[Any]],
    n_iter: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    scoring: str,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    """
    Run RandomizedSearchCV and return the best estimator and its parameters.

    We use 3-fold cross-validation on the training set. Using the validation
    set for hyperparameter selection would constitute another form of leakage.

    Args:
        estimator: sklearn estimator instance.
        param_dist: Parameter distributions for random search.
        n_iter: Number of parameter combinations to try.
        X_train: Training features (already preprocessed).
        y_train: Training labels.
        scoring: Scoring metric string.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (best_estimator, best_params).
    """
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring=scoring,
        cv=3,
        random_state=seed,
        n_jobs=-1,
        refit=True,  # Refit on full training data with best params
        verbose=0,
    )
    search.fit(X_train, y_train)
    logger.info(
        "  Best score (CV %s): %.4f | Params: %s",
        scoring, search.best_score_, search.best_params_,
    )
    return search.best_estimator_, search.best_params_


def train_classification(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig,
) -> tuple[Any, str, dict[str, Any]]:
    """
    Train all classification models and return the best one.

    Args:
        X_train, y_train: Training data (preprocessed features, labels).
        X_val, y_val: Validation data for final model selection.
        config: Training configuration.

    Returns:
        Tuple of (best_model, best_model_name, training_metadata).
    """
    from sklearn.metrics import roc_auc_score

    clf_models = _build_classification_models(config)
    best_model = None
    best_name = ""
    best_val_score = -np.inf
    all_results = {}

    for name, (estimator, param_dist, n_iter) in clf_models.items():
        logger.info("Training classification model: %s", name)
        best_est, best_params = _run_search(
            estimator, param_dist, n_iter,
            X_train, y_train,
            config.classification.scoring, config.seed,
        )

        # Evaluate on validation set.
        val_proba = best_est.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_proba)
        logger.info("  Validation ROC-AUC: %.4f", val_auc)

        all_results[name] = {
            "val_roc_auc": float(val_auc),
            "best_params": best_params,
        }

        if val_auc > best_val_score:
            best_val_score = val_auc
            best_model = best_est
            best_name = name

    logger.info("Best classification model: %s (val ROC-AUC=%.4f)", best_name, best_val_score)
    return best_model, best_name, all_results


def train_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig,
) -> tuple[Any, str, dict[str, Any]]:
    """
    Train all regression models and return the best one.

    Args:
        X_train, y_train: Training data.
        X_val, y_val: Validation data.
        config: Training configuration.

    Returns:
        Tuple of (best_model, best_model_name, training_metadata).
    """
    from sklearn.metrics import mean_absolute_error

    reg_models = _build_regression_models(config)
    best_model = None
    best_name = ""
    best_val_mae = np.inf
    all_results = {}

    for name, (estimator, param_dist, n_iter) in reg_models.items():
        logger.info("Training regression model: %s", name)
        best_est, best_params = _run_search(
            estimator, param_dist, n_iter,
            X_train, y_train,
            config.regression.scoring, config.seed,
        )

        val_pred = best_est.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_pred)
        logger.info("  Validation MAE: %.4f days", val_mae)

        all_results[name] = {
            "val_mae": float(val_mae),
            "best_params": best_params,
        }

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_model = best_est
            best_name = name

    logger.info("Best regression model: %s (val MAE=%.4f days)", best_name, best_val_mae)
    return best_model, best_name, all_results


# ── Artifact persistence ──────────────────────────────────────────────────────

def save_artifacts(
    artifacts_dir: Path,
    preprocessor: ColumnTransformer,
    clf_model: Any,
    reg_model: Any,
    feature_names: list[str],
    training_metadata: dict[str, Any],
) -> None:
    """
    Save all training artifacts to the artifacts directory.

    Artifacts saved:
        - preprocessor.pkl: Fitted ColumnTransformer
        - clf_model.pkl: Best classification model
        - reg_model.pkl: Best regression model
        - feature_names.json: Output feature names after preprocessing
        - training_metadata.json: Run metadata, best params, validation scores

    Args:
        artifacts_dir: Directory to save artifacts.
        preprocessor: Fitted preprocessor.
        clf_model: Best classification model.
        reg_model: Best regression model.
        feature_names: List of feature names after preprocessing.
        training_metadata: Dictionary of training metadata.
    """
    ensure_dir(artifacts_dir)

    # Save preprocessor.
    with open(artifacts_dir / "preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)
    logger.info("Saved preprocessor.pkl")

    # Save classification model.
    with open(artifacts_dir / "clf_model.pkl", "wb") as f:
        pickle.dump(clf_model, f)
    logger.info("Saved clf_model.pkl")

    # Save regression model.
    with open(artifacts_dir / "reg_model.pkl", "wb") as f:
        pickle.dump(reg_model, f)
    logger.info("Saved reg_model.pkl")

    # Save feature names for SHAP and error analysis.
    save_json({"feature_names": feature_names}, artifacts_dir / "feature_names.json")
    logger.info("Saved feature_names.json")

    # Save training metadata.
    save_json(training_metadata, artifacts_dir / "training_metadata.json")
    logger.info("Saved training_metadata.json")


def load_artifacts(artifacts_dir: Path) -> dict[str, Any]:
    """
    Load all training artifacts from the artifacts directory.

    Args:
        artifacts_dir: Directory containing saved artifacts.

    Returns:
        Dictionary with keys: preprocessor, clf_model, reg_model,
        feature_names, training_metadata.

    Raises:
        FileNotFoundError: If required artifacts are missing.
    """
    required = ["preprocessor.pkl", "clf_model.pkl", "reg_model.pkl", "feature_names.json"]
    for fname in required:
        if not (artifacts_dir / fname).exists():
            raise FileNotFoundError(
                f"Required artifact not found: {artifacts_dir / fname}\n"
                "Run 'python -m program_risk_ai.cli train' first."
            )

    with open(artifacts_dir / "preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)

    with open(artifacts_dir / "clf_model.pkl", "rb") as f:
        clf_model = pickle.load(f)

    with open(artifacts_dir / "reg_model.pkl", "rb") as f:
        reg_model = pickle.load(f)

    from ..utils import load_json
    feature_names_data = load_json(artifacts_dir / "feature_names.json")
    feature_names = feature_names_data["feature_names"]

    training_metadata = {}
    meta_path = artifacts_dir / "training_metadata.json"
    if meta_path.exists():
        training_metadata = load_json(meta_path)

    return {
        "preprocessor": preprocessor,
        "clf_model": clf_model,
        "reg_model": reg_model,
        "feature_names": feature_names,
        "training_metadata": training_metadata,
    }


# ── Main training entry point ─────────────────────────────────────────────────

def run_training(config: TrainConfig) -> dict[str, Any]:
    """
    Execute the full training pipeline.

    Steps:
        1. Load processed feature data.
        2. Perform time-aware train/val/test split.
        3. Build and fit the preprocessor on training data only.
        4. Train classification models with hyperparameter search.
        5. Train regression models with hyperparameter search.
        6. Save all artifacts.
        7. Return training metadata.

    Args:
        config: Training configuration.

    Returns:
        Dictionary of training metadata including model names, params, and scores.
    """
    logger.info("Starting training pipeline...")
    start_time = utc_now_iso()

    # Step 1: Load data.
    df = load_processed(config.processed_data_path)

    # Step 2: Time-aware split.
    split = time_aware_split(df, config.split)
    train_df, val_df, test_df = get_split_dataframes(df, split)

    logger.info(
        "Split sizes: train=%d, val=%d, test=%d",
        len(train_df), len(val_df), len(test_df),
    )

    # Determine available features (some engineered features may not be in config).
    all_available = set(df.columns)
    numeric_features = [f for f in config.numeric_features if f in all_available]
    categorical_features = [f for f in config.categorical_features if f in all_available]

    # Also include engineered lag/rolling features if present.
    engineered_numeric = [
        c for c in df.columns
        if any(c.startswith(p) for p in [
            "cpi_lag", "spi_lag", "avg_risk_score_lag",
            "cpi_roll", "spi_roll", "cpi_trend", "spi_trend",
            "cpi_spi_composite", "risk_net_change", "risk_cumulative_pressure",
        ])
    ]
    numeric_features = list(dict.fromkeys(numeric_features + engineered_numeric))

    logger.info(
        "Features: %d numeric, %d categorical",
        len(numeric_features), len(categorical_features),
    )

    # Step 3: Build and fit preprocessor on training data only.
    preprocessor = build_preprocessor(numeric_features, categorical_features)

    clf_target = config.classification.target
    reg_target = config.regression.target

    X_train_raw = train_df[numeric_features + categorical_features]
    X_val_raw = val_df[numeric_features + categorical_features]

    y_train_clf = train_df[clf_target].values
    y_val_clf = val_df[clf_target].values
    y_train_reg = train_df[reg_target].values
    y_val_reg = val_df[reg_target].values

    logger.info("Fitting preprocessor on training data...")
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)

    feature_names = get_feature_names_out(preprocessor)
    logger.info("Preprocessed feature count: %d", len(feature_names))

    # Step 4: Train classification models.
    logger.info("--- Classification Training ---")
    clf_model, clf_name, clf_results = train_classification(
        X_train, y_train_clf, X_val, y_val_clf, config
    )

    # Step 5: Train regression models.
    logger.info("--- Regression Training ---")
    reg_model, reg_name, reg_results = train_regression(
        X_train, y_train_reg, X_val, y_val_reg, config
    )

    # Step 6: Save artifacts.
    training_metadata = {
        "training_started_at": start_time,
        "training_completed_at": utc_now_iso(),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "n_features": len(feature_names),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "clf_target": clf_target,
        "reg_target": reg_target,
        "best_clf_model": clf_name,
        "best_reg_model": reg_name,
        "clf_results": clf_results,
        "reg_results": reg_results,
        "config_seed": config.seed,
    }

    save_artifacts(
        config.artifacts_dir,
        preprocessor,
        clf_model,
        reg_model,
        feature_names,
        training_metadata,
    )

    logger.info("Training pipeline complete. Artifacts saved to: %s", config.artifacts_dir)
    return training_metadata
