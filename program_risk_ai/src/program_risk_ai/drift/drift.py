"""
drift.py - Drift detection orchestration module.

Why this module exists:
    Orchestrates the full drift detection workflow: loading baseline and
    current data, computing drift metrics, and triggering report generation.
    Separating orchestration from metric computation keeps each module
    focused and testable.

Design decisions:
    - The "baseline" dataset is the training data used to fit the model.
    - The "current" dataset is simulated by re-running the generator with
      drift parameters applied. In a real deployment, this would be replaced
      with actual production data.
    - We compare distributions at the feature level, not the prediction level,
      because feature drift is detectable earlier and more actionable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import GeneratorConfig, TrainConfig
from ..utils import ensure_dir, save_json, utc_now_iso

logger = logging.getLogger(__name__)


def load_or_generate_drifted_data(
    gen_config: GeneratorConfig,
    drifted_path: Path,
) -> pd.DataFrame:
    """
    Load drifted data from disk if it exists, otherwise generate it.

    Args:
        gen_config: Generator configuration (drift params will be applied).
        drifted_path: Path to save/load the drifted dataset.

    Returns:
        DataFrame of drifted data.
    """
    if drifted_path.exists():
        logger.info("Loading existing drifted dataset: %s", drifted_path)
        return pd.read_parquet(drifted_path)

    logger.info("Generating drifted dataset...")
    from ..data.generator import generate_dataset
    from ..data.features import engineer_features

    # Generate with drift=True to apply distribution shift.
    drifted_df = generate_dataset(gen_config, drifted=True, output_suffix="_drifted")
    drifted_df = engineer_features(drifted_df)
    return drifted_df


def run_drift_detection(
    train_config: TrainConfig,
    gen_config: GeneratorConfig,
    output_dir: Path,
) -> dict[str, Any]:
    """
    Execute the full drift detection pipeline.

    Steps:
        1. Load baseline (training) data.
        2. Load or generate drifted (current) data.
        3. Compute drift metrics for all features.
        4. Save drift results JSON.
        5. Return results for report generation.

    Args:
        train_config: Training configuration (for feature lists and data paths).
        gen_config: Generator configuration (for drift parameters).
        output_dir: Directory to save drift results.

    Returns:
        Dictionary of drift detection results.
    """
    from ..data.features import load_processed
    from ..data.split import get_split_dataframes, time_aware_split
    from .metrics import compute_feature_drift_summary

    ensure_dir(output_dir)

    logger.info("Starting drift detection pipeline...")

    # Load baseline data (training split only).
    df = load_processed(train_config.processed_data_path)
    split = time_aware_split(df, train_config.split)
    train_df, _, _ = get_split_dataframes(df, split)

    logger.info("Baseline (training) data: %d rows", len(train_df))

    # Load or generate drifted data.
    drifted_path = gen_config.output_dir / "program_data_drifted.parquet"
    current_df = load_or_generate_drifted_data(gen_config, drifted_path)

    # Apply feature engineering to drifted data if not already done.
    if "cpi_lag1" not in current_df.columns:
        from ..data.features import engineer_features
        current_df = engineer_features(current_df)

    logger.info("Current (drifted) data: %d rows", len(current_df))

    # Determine feature columns.
    all_available = set(df.columns)
    numeric_features = [f for f in train_config.numeric_features if f in all_available]
    categorical_features = [f for f in train_config.categorical_features if f in all_available]

    # Add engineered features.
    engineered_numeric = [
        c for c in df.columns
        if any(c.startswith(p) for p in [
            "cpi_lag", "spi_lag", "cpi_roll", "spi_roll",
            "cpi_spi_composite", "risk_net_change",
        ])
    ]
    numeric_features = list(dict.fromkeys(numeric_features + engineered_numeric))

    # Compute drift metrics.
    logger.info(
        "Computing drift for %d numeric and %d categorical features...",
        len(numeric_features), len(categorical_features),
    )
    drift_results = compute_feature_drift_summary(
        train_df, current_df, numeric_features, categorical_features
    )

    # Add metadata.
    drift_results["metadata"] = {
        "computed_at": utc_now_iso(),
        "baseline_n_rows": len(train_df),
        "current_n_rows": len(current_df),
        "n_numeric_features": len(numeric_features),
        "n_categorical_features": len(categorical_features),
    }

    # Save results.
    save_json(drift_results, output_dir / "drift_results.json")
    logger.info("Saved drift_results.json to %s", output_dir)

    # Log summary.
    summary = drift_results["summary"]
    logger.info(
        "Drift summary: %d features checked, %d major drift, %d minor drift, %d no drift",
        summary["n_features_checked"],
        summary["n_major_drift"],
        summary["n_minor_drift"],
        summary["n_no_drift"],
    )

    return drift_results
