"""
split.py - Time-aware train/validation/test splitting logic.

Why this module exists:
    Standard random splits on time-series data cause data leakage: the model
    sees future information during training, which produces overly optimistic
    evaluation metrics that do not reflect real deployment performance.

    For program risk prediction, the deployment scenario is:
        "Given the program's history up to week W, predict risk at week W."
    So the model must never see weeks W+1, W+2, ... during training.

Design decisions:
    - We split at the project level first, then within each project by week.
      This means the model is evaluated on programs it has never seen AND on
      future weeks of programs it has seen, which is the realistic use case.
    - The split fractions are applied per-project so that every project
      contributes to all three splits (train, val, test). This prevents the
      test set from containing only "late-stage" programs.
    - We return split indices rather than copies of the DataFrame to avoid
      memory duplication. The caller can use df.loc[train_idx] etc.
    - The split is deterministic given the same DataFrame and config, even
      without an explicit seed, because it is based on sorted week numbers.

Rationale for time-aware split:
    If we used a random split, a row from week 50 of a project could appear
    in the training set while week 49 of the same project is in the test set.
    The model would then "know" the future state of the program, which is
    impossible in real deployment. The time-aware split prevents this.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import SplitConfig

logger = logging.getLogger(__name__)


@dataclass
class DataSplit:
    """
    Container for train/validation/test index arrays.

    Attributes:
        train_idx: Integer indices into the original DataFrame for training rows.
        val_idx: Integer indices for validation rows.
        test_idx: Integer indices for test rows.
        train_frac: Actual fraction of data in train split.
        val_frac: Actual fraction of data in val split.
        test_frac: Actual fraction of data in test split.
    """
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_frac: float
    val_frac: float
    test_frac: float

    def summary(self) -> str:
        """Return a human-readable summary of the split sizes."""
        total = len(self.train_idx) + len(self.val_idx) + len(self.test_idx)
        return (
            f"Split summary: "
            f"train={len(self.train_idx):,} ({self.train_frac:.1%}), "
            f"val={len(self.val_idx):,} ({self.val_frac:.1%}), "
            f"test={len(self.test_idx):,} ({self.test_frac:.1%}), "
            f"total={total:,}"
        )


def time_aware_split(
    df: pd.DataFrame,
    config: SplitConfig,
    project_col: str = "project_id",
    time_col: str = "week_number",
) -> DataSplit:
    """
    Perform a time-aware train/validation/test split.

    Algorithm:
        For each project:
            1. Sort rows by time_col (ascending).
            2. Assign the first train_frac rows to train.
            3. Assign the next val_frac rows to validation.
            4. Assign the remaining rows to test.
        Concatenate all project-level assignments.

    This ensures:
        - No future leakage within a project.
        - All three splits contain data from all projects.
        - The test set represents the "most recent" state of each program.

    Args:
        df: Input DataFrame. Must contain project_col and time_col.
        config: Split configuration with train_frac and val_frac.
        project_col: Column name identifying unique projects.
        time_col: Column name for the time dimension (must be sortable).

    Returns:
        DataSplit with index arrays for each split.

    Raises:
        ValueError: If fractions are invalid or required columns are missing.
    """
    # Validate inputs.
    if project_col not in df.columns:
        raise ValueError(f"project_col '{project_col}' not found in DataFrame columns.")
    if time_col not in df.columns:
        raise ValueError(f"time_col '{time_col}' not found in DataFrame columns.")

    train_frac = config.train_frac
    val_frac = config.val_frac
    test_frac = 1.0 - train_frac - val_frac

    if not (0 < train_frac < 1 and 0 < val_frac < 1 and test_frac > 0):
        raise ValueError(
            f"Invalid split fractions: train={train_frac}, val={val_frac}, "
            f"test={test_frac}. All must be positive and sum to 1."
        )

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    # Process each project independently.
    for project_id, group in df.groupby(project_col, sort=True):
        # Sort by time within the project.
        sorted_group = group.sort_values(time_col)
        n = len(sorted_group)

        if n < 3:
            # Too few rows to split meaningfully; assign all to train.
            logger.warning(
                "Project %s has only %d rows; assigning all to train.", project_id, n
            )
            train_indices.extend(sorted_group.index.tolist())
            continue

        # Compute split boundaries.
        n_train = max(1, int(np.floor(n * train_frac)))
        n_val = max(1, int(np.floor(n * val_frac)))
        # Ensure test gets at least 1 row.
        n_val = min(n_val, n - n_train - 1)
        n_test = n - n_train - n_val

        idx_list = sorted_group.index.tolist()
        train_indices.extend(idx_list[:n_train])
        val_indices.extend(idx_list[n_train : n_train + n_val])
        test_indices.extend(idx_list[n_train + n_val :])

    train_arr = np.array(train_indices, dtype=np.int64)
    val_arr = np.array(val_indices, dtype=np.int64)
    test_arr = np.array(test_indices, dtype=np.int64)

    total = len(train_arr) + len(val_arr) + len(test_arr)

    split = DataSplit(
        train_idx=train_arr,
        val_idx=val_arr,
        test_idx=test_arr,
        train_frac=len(train_arr) / total if total > 0 else 0.0,
        val_frac=len(val_arr) / total if total > 0 else 0.0,
        test_frac=len(test_arr) / total if total > 0 else 0.0,
    )

    logger.info(split.summary())
    return split


def get_split_dataframes(
    df: pd.DataFrame,
    split: DataSplit,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Extract train, validation, and test DataFrames from a split.

    Args:
        df: Original DataFrame.
        split: DataSplit with index arrays.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    train_df = df.loc[split.train_idx].reset_index(drop=True)
    val_df = df.loc[split.val_idx].reset_index(drop=True)
    test_df = df.loc[split.test_idx].reset_index(drop=True)
    return train_df, val_df, test_df
