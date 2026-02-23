"""
explain.py - SHAP-based explainability for trained models.

Why this module exists:
    Black-box predictions are insufficient for defense acquisition programs
    where program managers need to understand WHY a program is flagged as
    high risk. SHAP (SHapley Additive exPlanations) provides a theoretically
    grounded, model-agnostic explanation framework that assigns each feature
    a contribution score for each prediction.

Design decisions:
    - We use TreeExplainer for tree-based models (GradientBoosting, RandomForest)
      because it is exact and fast (O(TLD) where T=trees, L=leaves, D=depth).
    - For non-tree models (LogisticRegression), we use LinearExplainer which
      is exact for linear models.
    - SHAP values are computed on a sample of the test set to keep runtime
      manageable. The sample is deterministically selected.
    - Summary plots are saved as PNG files for embedding in reports and the web UI.
    - Per-prediction explanations (top features for a single row) are returned
      as JSON-serializable dicts for the inference API.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils import ensure_dir

logger = logging.getLogger(__name__)

plt.style.use("seaborn-v0_8-whitegrid")


def _get_explainer(model: Any, X_background: np.ndarray) -> Any:
    """
    Select and instantiate the appropriate SHAP explainer for a model.

    We check the model type to choose the most efficient explainer:
    - Tree-based models: TreeExplainer (fast, exact)
    - Linear models: LinearExplainer (fast, exact)
    - Other models: KernelExplainer (slow, approximate) - fallback

    Args:
        model: Trained sklearn estimator.
        X_background: Background dataset for KernelExplainer (ignored for others).

    Returns:
        SHAP Explainer instance.
    """
    import shap
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression

    # Unwrap CalibratedClassifierCV to get the underlying estimator.
    # SHAP needs the raw model, not the calibration wrapper.
    actual_model = model
    if isinstance(model, CalibratedClassifierCV):
        # CalibratedClassifierCV stores calibrated classifiers per fold.
        # We use the first calibrated classifier's base estimator.
        if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
            actual_model = model.calibrated_classifiers_[0].estimator
        else:
            actual_model = model

    if isinstance(actual_model, (GradientBoostingClassifier, GradientBoostingRegressor,
                                  RandomForestRegressor)):
        logger.info("Using SHAP TreeExplainer.")
        return shap.TreeExplainer(actual_model)

    if isinstance(actual_model, LogisticRegression):
        logger.info("Using SHAP LinearExplainer.")
        return shap.LinearExplainer(actual_model, X_background)

    # Fallback: KernelExplainer works for any model but is slow.
    logger.info("Using SHAP KernelExplainer (slow fallback).")
    # Use a small background sample to keep KernelExplainer tractable.
    background = shap.sample(X_background, min(50, len(X_background)))
    return shap.KernelExplainer(
        model.predict_proba if hasattr(model, "predict_proba") else model.predict,
        background,
    )


def compute_shap_values(
    model: Any,
    X_explain: np.ndarray,
    X_background: np.ndarray,
    is_classifier: bool = True,
) -> np.ndarray:
    """
    Compute SHAP values for a set of samples.

    For classifiers, we return SHAP values for the positive class (index 1).
    For regressors, we return the raw SHAP values.

    Args:
        model: Trained sklearn estimator.
        X_explain: Samples to explain (preprocessed features).
        X_background: Background dataset for explainer initialization.
        is_classifier: Whether the model is a classifier.

    Returns:
        SHAP values array of shape (n_samples, n_features).
    """
    import shap

    explainer = _get_explainer(model, X_background)

    try:
        shap_values = explainer.shap_values(X_explain)
    except Exception as e:
        logger.warning("SHAP computation failed: %s. Returning zeros.", e)
        return np.zeros_like(X_explain)

    # For classifiers, shap_values may be a list [class_0_values, class_1_values].
    # We want the positive class values.
    if isinstance(shap_values, list):
        if len(shap_values) == 2:
            return shap_values[1]  # Positive class
        return shap_values[0]

    return shap_values


def save_shap_summary_plot(
    shap_values: np.ndarray,
    X_explain: np.ndarray,
    feature_names: list[str],
    output_path: Path,
    title: str = "SHAP Feature Importance",
    top_n: int = 15,
) -> None:
    """
    Save a SHAP summary bar plot showing mean absolute SHAP values per feature.

    The bar plot shows the average impact of each feature across all explained
    samples. This is the most interpretable view for stakeholders who want to
    understand which features drive predictions overall.

    Args:
        shap_values: SHAP values array (n_samples, n_features).
        X_explain: Feature matrix used for explanation.
        feature_names: List of feature names.
        output_path: Path to save the PNG plot.
        title: Plot title.
        top_n: Number of top features to show.
    """
    import shap

    ensure_dir(output_path.parent)

    # Compute mean absolute SHAP values per feature.
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    # Select top N features.
    top_indices = np.argsort(mean_abs_shap)[-top_n:][::-1]
    top_names = [_clean_feature_name(feature_names[i]) for i in top_indices]
    top_values = mean_abs_shap[top_indices]

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
    bars = ax.barh(range(len(top_names)), top_values[::-1], color="steelblue", alpha=0.8)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved SHAP summary plot: %s", output_path)


def save_shap_beeswarm_plot(
    shap_values: np.ndarray,
    X_explain: np.ndarray,
    feature_names: list[str],
    output_path: Path,
    title: str = "SHAP Beeswarm Plot",
    top_n: int = 15,
) -> None:
    """
    Save a SHAP beeswarm plot showing distribution of SHAP values per feature.

    The beeswarm plot shows both the magnitude and direction of each feature's
    impact. Color encodes feature value (red=high, blue=low), so you can see
    whether high CPI values push predictions up or down.

    Args:
        shap_values: SHAP values array (n_samples, n_features).
        X_explain: Feature matrix (n_samples, n_features).
        feature_names: List of feature names.
        output_path: Path to save the PNG plot.
        title: Plot title.
        top_n: Number of top features to show.
    """
    import shap

    ensure_dir(output_path.parent)

    # Select top N features by mean absolute SHAP value.
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[-top_n:]

    shap_top = shap_values[:, top_indices]
    X_top = X_explain[:, top_indices]
    names_top = [_clean_feature_name(feature_names[i]) for i in top_indices]

    # Create an Explanation object for the shap library's plotting functions.
    explanation = shap.Explanation(
        values=shap_top,
        data=X_top,
        feature_names=names_top,
    )

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.5)))
    shap.plots.beeswarm(explanation, max_display=top_n, show=False, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved SHAP beeswarm plot: %s", output_path)


def get_top_features_for_prediction(
    shap_values_row: np.ndarray,
    feature_names: list[str],
    feature_values: np.ndarray,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """
    Extract the top contributing features for a single prediction.

    Used by the inference API to provide per-prediction explanations.
    Returns features sorted by absolute SHAP value (most impactful first).

    Args:
        shap_values_row: SHAP values for a single sample (n_features,).
        feature_names: List of feature names.
        feature_values: Feature values for the sample (n_features,).
        top_n: Number of top features to return.

    Returns:
        List of dicts with keys: feature, shap_value, feature_value, direction.
    """
    # Sort by absolute SHAP value descending.
    abs_shap = np.abs(shap_values_row)
    top_indices = np.argsort(abs_shap)[-top_n:][::-1]

    result = []
    for idx in top_indices:
        shap_val = float(shap_values_row[idx])
        feat_val = float(feature_values[idx]) if not np.isnan(feature_values[idx]) else None
        result.append({
            "feature": _clean_feature_name(feature_names[idx]),
            "shap_value": round(shap_val, 4),
            "feature_value": round(feat_val, 4) if feat_val is not None else None,
            "direction": "increases_risk" if shap_val > 0 else "decreases_risk",
        })

    return result


def _clean_feature_name(name: str) -> str:
    """
    Clean a feature name for display by removing sklearn pipeline prefixes.

    sklearn's ColumnTransformer adds prefixes like 'num__' and 'cat__' to
    feature names. We strip these for readability in plots and reports.

    Args:
        name: Raw feature name from ColumnTransformer.

    Returns:
        Cleaned feature name.
    """
    # Remove common prefixes added by ColumnTransformer.
    for prefix in ("num__", "cat__", "remainder__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def run_explainability(
    config: Any,
    artifacts_dir: Path | None = None,
) -> None:
    """
    Execute the full SHAP explainability pipeline.

    Generates and saves SHAP summary plots for both the classification
    and regression models.

    Args:
        config: TrainConfig instance.
        artifacts_dir: Override artifacts directory.
    """
    from ..data.features import load_processed
    from ..data.split import get_split_dataframes, time_aware_split
    from .train import load_artifacts

    artifacts_dir = artifacts_dir or config.artifacts_dir
    ensure_dir(artifacts_dir)

    logger.info("Starting SHAP explainability pipeline...")

    # Load data and recreate the same split.
    df = load_processed(config.processed_data_path)
    split = time_aware_split(df, config.split)
    train_df, _, test_df = get_split_dataframes(df, split)

    # Determine feature columns.
    all_available = set(df.columns)
    numeric_features = [f for f in config.numeric_features if f in all_available]
    categorical_features = [f for f in config.categorical_features if f in all_available]
    engineered_numeric = [
        c for c in df.columns
        if any(c.startswith(p) for p in [
            "cpi_lag", "spi_lag", "avg_risk_score_lag",
            "cpi_roll", "spi_roll", "cpi_trend", "spi_trend",
            "cpi_spi_composite", "risk_net_change", "risk_cumulative_pressure",
        ])
    ]
    numeric_features = list(dict.fromkeys(numeric_features + engineered_numeric))
    all_features = numeric_features + categorical_features

    # Load artifacts.
    artifacts = load_artifacts(artifacts_dir)
    preprocessor = artifacts["preprocessor"]
    clf_model = artifacts["clf_model"]
    reg_model = artifacts["reg_model"]
    feature_names = artifacts["feature_names"]

    # Preprocess data.
    X_train_raw = train_df[all_features]
    X_test_raw = test_df[all_features]
    X_train = preprocessor.transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    # Sample for SHAP (to keep runtime manageable).
    rng = np.random.default_rng(config.seed)
    n_explain = min(config.shap.n_explain_samples, len(X_test))
    n_background = min(config.shap.n_background_samples, len(X_train))

    explain_idx = rng.choice(len(X_test), size=n_explain, replace=False)
    background_idx = rng.choice(len(X_train), size=n_background, replace=False)

    X_explain = X_test[explain_idx]
    X_background = X_train[background_idx]

    # ── Classification SHAP ───────────────────────────────────────────────────
    logger.info("Computing SHAP values for classification model...")
    clf_shap = compute_shap_values(clf_model, X_explain, X_background, is_classifier=True)

    save_shap_summary_plot(
        clf_shap, X_explain, feature_names,
        artifacts_dir / "shap_clf_summary.png",
        title="SHAP Feature Importance - Cost Overrun Classification",
        top_n=config.shap.top_n_features,
    )

    try:
        save_shap_beeswarm_plot(
            clf_shap, X_explain, feature_names,
            artifacts_dir / "shap_clf_beeswarm.png",
            title="SHAP Beeswarm - Cost Overrun Classification",
            top_n=config.shap.top_n_features,
        )
    except Exception as e:
        logger.warning("Beeswarm plot failed (non-critical): %s", e)

    # ── Regression SHAP ───────────────────────────────────────────────────────
    logger.info("Computing SHAP values for regression model...")
    reg_shap = compute_shap_values(reg_model, X_explain, X_background, is_classifier=False)

    save_shap_summary_plot(
        reg_shap, X_explain, feature_names,
        artifacts_dir / "shap_reg_summary.png",
        title="SHAP Feature Importance - Schedule Slip Regression",
        top_n=config.shap.top_n_features,
    )

    logger.info("SHAP explainability pipeline complete.")
