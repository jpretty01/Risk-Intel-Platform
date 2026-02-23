"""
features.py - Feature engineering transformations applied post-generation.

Why this module exists:
    The raw generated data contains all necessary columns, but some derived
    features benefit from additional transformations before modeling:
    - Lag features capture temporal trends (e.g., CPI trend over last 4 weeks).
    - Rolling statistics smooth noisy signals.
    - Interaction terms encode domain knowledge (e.g., CPI * SPI composite).

    Separating feature engineering from data generation keeps the generator
    simple and makes it easy to experiment with new features without
    regenerating the raw data.

Design decisions:
    - All transformations are applied per-project (grouped by project_id)
      to prevent information leakage across projects.
    - NaN values introduced by lag/rolling operations are filled with
      forward-fill then backward-fill within each project group, then
      with the column mean for any remaining NaNs. This is safe because
      the training pipeline also handles missing values, but we want the
      processed file to be as complete as possible.
    - The processed output is saved to data/processed/ separately from
      the raw data so the raw data is never modified.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import ensure_dir

logger = logging.getLogger(__name__)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering transformations to the raw dataset.

    Transformations applied:
        1. Sort by project_id and week_number (required for lag features).
        2. Lag features: CPI, SPI, avg_risk_score at lag 1, 2, 4 weeks.
        3. Rolling mean: CPI and SPI over 4-week window.
        4. Rolling std: CPI and SPI over 4-week window (volatility signal).
        5. Interaction: cpi_spi_composite = CPI * SPI.
        6. Trend: cpi_trend = CPI - CPI_lag4 (direction of cost performance).
        7. Risk momentum: newly_added_risks - closed_risks (net risk change).
        8. Fill NaN values introduced by lag/rolling operations.

    Args:
        df: Raw dataset DataFrame from the generator.

    Returns:
        DataFrame with additional engineered feature columns.
    """
    logger.info("Engineering features on %d rows...", len(df))

    # Sort is critical: lag features assume chronological order within project.
    df = df.sort_values(["project_id", "week_number"]).reset_index(drop=True)

    # Group by project for all per-project transformations.
    grouped = df.groupby("project_id", sort=False)

    # ── Lag features ──────────────────────────────────────────────────────────
    # Lag features capture the historical trajectory of key metrics.
    # A model that sees CPI declining over the past 4 weeks can make better
    # predictions than one that only sees the current CPI value.
    for lag in [1, 2, 4]:
        df[f"cpi_lag{lag}"] = grouped["cpi"].shift(lag)
        df[f"spi_lag{lag}"] = grouped["spi"].shift(lag)
        df[f"avg_risk_score_lag{lag}"] = grouped["avg_risk_score"].shift(lag)

    # ── Rolling statistics ────────────────────────────────────────────────────
    # Rolling mean smooths out week-to-week noise in performance indices.
    # Rolling std captures volatility, which is itself a risk signal.
    for window in [4, 8]:
        df[f"cpi_roll_mean_{window}w"] = (
            grouped["cpi"]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        df[f"spi_roll_mean_{window}w"] = (
            grouped["spi"]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        df[f"cpi_roll_std_{window}w"] = (
            grouped["cpi"]
            .transform(lambda x: x.rolling(window, min_periods=2).std())
        )
        df[f"spi_roll_std_{window}w"] = (
            grouped["spi"]
            .transform(lambda x: x.rolling(window, min_periods=2).std())
        )

    # ── Interaction features ──────────────────────────────────────────────────
    # The product of CPI and SPI captures joint cost-schedule performance.
    # A program with CPI=0.9 and SPI=0.9 is in worse shape than one with
    # CPI=0.9 and SPI=1.1, and this composite captures that interaction.
    df["cpi_spi_composite"] = df["cpi"] * df["spi"]

    # ── Trend features ────────────────────────────────────────────────────────
    # CPI trend over 4 weeks: positive = improving, negative = degrading.
    df["cpi_trend_4w"] = df["cpi"] - df["cpi_lag4"].fillna(df["cpi"])
    df["spi_trend_4w"] = df["spi"] - df["spi_lag4"].fillna(df["spi"])

    # ── Risk momentum ─────────────────────────────────────────────────────────
    # Net change in risk register: positive = risks accumulating faster than closing.
    df["risk_net_change"] = df["newly_added_risks"] - df["closed_risks"]

    # Cumulative risk pressure: rolling sum of net risk changes.
    df["risk_cumulative_pressure"] = (
        grouped["risk_net_change"]
        .transform(lambda x: x.rolling(4, min_periods=1).sum())
    )

    # ── Fill NaN values ───────────────────────────────────────────────────────
    # Lag features produce NaN for the first N rows of each project.
    # We fill these with the project's own values (forward then backward fill)
    # to avoid introducing artificial missingness patterns.
    lag_and_roll_cols = [c for c in df.columns if any(
        c.startswith(prefix) for prefix in ["cpi_lag", "spi_lag", "avg_risk_score_lag",
                                             "cpi_roll", "spi_roll", "cpi_trend", "spi_trend"]
    )]

    for col in lag_and_roll_cols:
        # Fill within each project group.
        df[col] = grouped[col].transform(lambda x: x.ffill().bfill())
        # Fill any remaining NaNs with the global column mean.
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mean())

    logger.info(
        "Feature engineering complete. DataFrame now has %d columns.", len(df.columns)
    )
    return df


def save_processed(
    df: pd.DataFrame,
    output_dir: Path,
    filename: str = "features.parquet",
) -> Path:
    """
    Save the processed (feature-engineered) DataFrame to disk.

    Args:
        df: Processed DataFrame.
        output_dir: Directory to save the file.
        filename: Output filename.

    Returns:
        Path to the saved file.
    """
    ensure_dir(output_dir)
    output_path = output_dir / filename
    df.to_parquet(output_path, index=False)
    logger.info("Saved processed features: %s (%d rows)", output_path, len(df))
    return output_path


def load_processed(path: Path) -> pd.DataFrame:
    """
    Load the processed feature DataFrame from a Parquet file.

    Args:
        path: Path to the Parquet file.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist, with a helpful message
                           telling the user to run the generate-data command first.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Processed data file not found: {path}\n"
            "Run 'python -m program_risk_ai.cli generate-data' first to generate the dataset."
        )
    df = pd.read_parquet(path)
    logger.info("Loaded processed data: %s (%d rows, %d cols)", path, len(df), len(df.columns))
    return df
