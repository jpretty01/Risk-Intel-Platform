"""
service.py - Inference logic: preprocessing, prediction, and explanation.

Why this module exists:
    Separates the inference business logic from the FastAPI route handlers.
    This makes the prediction logic testable without spinning up an HTTP server
    and allows the same logic to be called from the CLI or batch jobs.

Design decisions:
    - The InferenceService class loads model artifacts once at startup and
      holds them in memory. This avoids the latency of loading pickle files
      on every request.
    - SHAP explanations are computed per-prediction using the loaded explainer.
      For tree models this is fast enough for real-time use.
    - The service converts the Pydantic request model to a DataFrame row
      so it can be passed through the same preprocessor used during training.
    - Risk level thresholds are configurable constants at the top of this file.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils import generate_run_id, utc_now_iso
from .schemas import FeatureContribution, PredictionRequest, PredictionResponse

logger = logging.getLogger(__name__)

# ── Risk level thresholds ─────────────────────────────────────────────────────
# These thresholds map cost overrun probability to a human-readable risk level.
# They are intentionally conservative to err on the side of flagging risk.
RISK_THRESHOLDS = {
    "LOW": 0.30,       # < 30% probability = LOW
    "MEDIUM": 0.55,    # 30-55% = MEDIUM
    "HIGH": 0.75,      # 55-75% = HIGH
    # >= 75% = CRITICAL
}


def probability_to_risk_level(prob: float) -> str:
    """
    Convert a probability to a human-readable risk level.

    Args:
        prob: Cost overrun probability in [0.0, 1.0].

    Returns:
        Risk level string: LOW, MEDIUM, HIGH, or CRITICAL.
    """
    if prob < RISK_THRESHOLDS["LOW"]:
        return "LOW"
    elif prob < RISK_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    elif prob < RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    else:
        return "CRITICAL"


class InferenceService:
    """
    Holds loaded model artifacts and provides prediction methods.

    This class is instantiated once at API startup and shared across all
    request handlers via FastAPI's dependency injection system.

    Attributes:
        preprocessor: Fitted sklearn ColumnTransformer.
        clf_model: Trained classification model.
        reg_model: Trained regression model.
        feature_names: List of feature names after preprocessing.
        numeric_features: List of numeric input feature names.
        categorical_features: List of categorical input feature names.
        clf_explainer: SHAP explainer for the classification model.
        reg_explainer: SHAP explainer for the regression model.
        is_loaded: Whether artifacts have been successfully loaded.
    """

    def __init__(self) -> None:
        self.preprocessor: Any = None
        self.clf_model: Any = None
        self.reg_model: Any = None
        self.feature_names: list[str] = []
        self.numeric_features: list[str] = []
        self.categorical_features: list[str] = []
        self.clf_explainer: Any = None
        self.reg_explainer: Any = None
        self.is_loaded: bool = False
        self._background_data: np.ndarray | None = None

    def load(self, artifacts_dir: Path, train_config: Any | None = None) -> None:
        """
        Load model artifacts from disk.

        Args:
            artifacts_dir: Directory containing pkl and json artifacts.
            train_config: Optional TrainConfig for feature list resolution.

        Raises:
            FileNotFoundError: If required artifacts are missing.
        """
        from ..models.train import load_artifacts

        logger.info("Loading model artifacts from: %s", artifacts_dir)
        artifacts = load_artifacts(artifacts_dir)

        self.preprocessor = artifacts["preprocessor"]
        self.clf_model = artifacts["clf_model"]
        self.reg_model = artifacts["reg_model"]
        self.feature_names = artifacts["feature_names"]

        # Determine feature columns from training metadata or config.
        training_meta = artifacts.get("training_metadata", {})
        self.numeric_features = training_meta.get("numeric_features", [])
        self.categorical_features = training_meta.get("categorical_features", [])

        # If not in metadata, fall back to config.
        if not self.numeric_features and train_config:
            self.numeric_features = list(train_config.numeric_features)
            self.categorical_features = list(train_config.categorical_features)

        self.is_loaded = True
        logger.info(
            "Model artifacts loaded. Features: %d numeric, %d categorical",
            len(self.numeric_features), len(self.categorical_features),
        )

        # Pre-initialize SHAP explainers (lazy, done on first prediction).
        # We defer this to avoid slow startup when models are large.

    def _ensure_explainers(self) -> None:
        """
        Initialize SHAP explainers if not already done.

        We use a small background dataset sampled from the training data
        for KernelExplainer. For TreeExplainer, no background is needed.
        This is called lazily on the first prediction request.
        """
        if self.clf_explainer is not None:
            return

        try:
            import shap
            from ..models.explain import _get_explainer

            # Use a small dummy background if no training data is available.
            n_features = len(self.feature_names)
            dummy_background = np.zeros((10, n_features))

            self.clf_explainer = _get_explainer(self.clf_model, dummy_background)
            self.reg_explainer = _get_explainer(self.reg_model, dummy_background)
            logger.info("SHAP explainers initialized.")
        except Exception as e:
            logger.warning("Could not initialize SHAP explainers: %s", e)
            self.clf_explainer = None
            self.reg_explainer = None

    def _request_to_dataframe(self, request: PredictionRequest) -> pd.DataFrame:
        """
        Convert a PredictionRequest to a single-row DataFrame.

        The DataFrame must have the same columns as the training data
        so the preprocessor can transform it correctly.

        Args:
            request: Validated prediction request.

        Returns:
            Single-row DataFrame with all feature columns.
        """
        row = request.model_dump()
        df = pd.DataFrame([row])

        # Ensure all expected feature columns are present.
        # Fill missing columns with 0 (numeric) or "unknown" (categorical).
        for col in self.numeric_features:
            if col not in df.columns:
                df[col] = 0.0

        for col in self.categorical_features:
            if col not in df.columns:
                df[col] = "unknown"

        return df

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        """
        Run inference for a single prediction request.

        Steps:
            1. Convert request to DataFrame.
            2. Preprocess features.
            3. Run classification model.
            4. Run regression model.
            5. Compute SHAP explanations.
            6. Build and return response.

        Args:
            request: Validated PredictionRequest.

        Returns:
            PredictionResponse with predictions and explanations.

        Raises:
            RuntimeError: If models are not loaded.
        """
        if not self.is_loaded:
            raise RuntimeError(
                "Model artifacts not loaded. Call load() before predict()."
            )

        run_id = generate_run_id()
        logger.info("Prediction request run_id=%s", run_id)

        # Convert request to DataFrame.
        df = self._request_to_dataframe(request)

        # Select only the columns the preprocessor expects.
        all_features = self.numeric_features + self.categorical_features
        # Filter to columns that exist in the DataFrame.
        available_features = [f for f in all_features if f in df.columns]
        X_raw = df[available_features]

        # Preprocess.
        try:
            X_processed = self.preprocessor.transform(X_raw)
        except Exception as e:
            logger.error("Preprocessing failed: %s", e)
            raise RuntimeError(f"Feature preprocessing failed: {e}") from e

        # Classification prediction.
        try:
            clf_proba = float(self.clf_model.predict_proba(X_processed)[0, 1])
            clf_label = int(clf_proba >= 0.5)
        except Exception as e:
            logger.error("Classification prediction failed: %s", e)
            raise RuntimeError(f"Classification prediction failed: {e}") from e

        # Regression prediction.
        try:
            reg_pred = float(self.reg_model.predict(X_processed)[0])
            reg_pred = max(0.0, reg_pred)  # Slip cannot be negative
        except Exception as e:
            logger.error("Regression prediction failed: %s", e)
            raise RuntimeError(f"Regression prediction failed: {e}") from e

        # SHAP explanations.
        top_features_clf: list[FeatureContribution] = []
        top_features_reg: list[FeatureContribution] = []

        try:
            self._ensure_explainers()
            if self.clf_explainer is not None:
                from ..models.explain import (
                    compute_shap_values,
                    get_top_features_for_prediction,
                )

                clf_shap = compute_shap_values(
                    self.clf_model, X_processed,
                    X_processed,  # Use the same row as background for single predictions
                    is_classifier=True,
                )
                reg_shap = compute_shap_values(
                    self.reg_model, X_processed,
                    X_processed,
                    is_classifier=False,
                )

                clf_top = get_top_features_for_prediction(
                    clf_shap[0], self.feature_names, X_processed[0], top_n=10
                )
                reg_top = get_top_features_for_prediction(
                    reg_shap[0], self.feature_names, X_processed[0], top_n=10
                )

                top_features_clf = [FeatureContribution(**f) for f in clf_top]
                top_features_reg = [FeatureContribution(**f) for f in reg_top]

        except Exception as e:
            logger.warning("SHAP explanation failed (non-critical): %s", e)
            # Return empty explanations rather than failing the prediction.

        risk_level = probability_to_risk_level(clf_proba)

        logger.info(
            "Prediction complete: run_id=%s, overrun_prob=%.3f, risk=%s, slip=%.1f days",
            run_id, clf_proba, risk_level, reg_pred,
        )

        return PredictionResponse(
            run_id=run_id,
            cost_overrun_probability=round(clf_proba, 4),
            cost_overrun_label=clf_label,
            schedule_slip_days_pred=round(reg_pred, 2),
            risk_level=risk_level,
            top_features_clf=top_features_clf,
            top_features_reg=top_features_reg,
            model_version="1.0.0",
            timestamp=utc_now_iso(),
        )


# Module-level singleton service instance.
# Initialized at API startup via the lifespan event.
inference_service = InferenceService()
