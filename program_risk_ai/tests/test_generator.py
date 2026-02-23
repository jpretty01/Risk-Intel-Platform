"""
test_generator.py - Unit tests for the synthetic data generator.

Tests cover:
    - Deterministic output with fixed seed
    - Correct shape (n_projects * n_weeks rows)
    - Required columns present
    - Label distributions within expected ranges
    - Feature engineering produces expected lag/rolling columns
    - Time-aware split produces non-overlapping sets
"""

from __future__ import annotations

import pandas as pd
import pytest

import tempfile
from pathlib import Path

from program_risk_ai.data.generator import generate_dataset
from program_risk_ai.data.features import engineer_features
from program_risk_ai.data.split import time_aware_split, get_split_dataframes
from program_risk_ai.data.sentiment import score_narrative


# ── Fixtures ──────────────────────────────────────────────────────────────────

_PROGRAM_TYPE_NAMES = ["C2", "ISR", "Logistics"]
_CONTRACTOR_SIZE_NAMES = ["Large", "Medium", "Small"]


def _make_gen_config(seed: int = 42) -> object:
    """Build a real GeneratorConfig with minimal settings for fast tests."""
    from program_risk_ai.config import (
        GeneratorConfig, ProgramTypeConfig, ContractorSizeConfig, RangeConfig,
    )
    return GeneratorConfig(
        seed=seed,
        n_projects=10,
        n_weeks=20,
        output_dir=Path(tempfile.mkdtemp()),
        program_types=[
            ProgramTypeConfig(name="C2", weight=0.4),
            ProgramTypeConfig(name="ISR", weight=0.35),
            ProgramTypeConfig(name="Logistics", weight=0.25),
        ],
        contractor_sizes=[
            ContractorSizeConfig(name="Large", weight=0.5),
            ContractorSizeConfig(name="Medium", weight=0.35),
            ContractorSizeConfig(name="Small", weight=0.15),
        ],
        bac_range=RangeConfig(min=20.0, max=200.0),
        initial_cpi_range=RangeConfig(min=0.85, max=1.15),
        initial_spi_range=RangeConfig(min=0.85, max=1.15),
        risk_categories=["Technical", "Schedule", "Cost"],
    )


class _MinimalSplitConfig:
    train_frac: float = 0.7
    val_frac: float = 0.15
    test_frac: float = 0.15
    split_by: str = "week"


@pytest.fixture(scope="module")
def small_df():
    """Generate a small dataset for testing."""
    cfg = _make_gen_config()
    return generate_dataset(cfg)


@pytest.fixture(scope="module")
def features_df(small_df):
    return engineer_features(small_df)


# ── Generator tests ───────────────────────────────────────────────────────────

class TestGenerateDataset:
    def test_row_count(self, small_df):
        """Dataset should have n_projects * n_weeks rows."""
        assert len(small_df) == 10 * 20

    def test_required_columns_present(self, small_df):
        required = [
            "project_id", "week_number", "cpi", "spi", "cv", "sv",
            "open_risks_count", "avg_risk_score", "sentiment_score",
            "cost_overrun_label", "schedule_slip_days",
        ]
        for col in required:
            assert col in small_df.columns, f"Missing column: {col}"

    def test_deterministic_with_seed(self):
        """Same seed must produce identical output."""
        df1 = generate_dataset(_make_gen_config(seed=42))
        df2 = generate_dataset(_make_gen_config(seed=42))
        pd.testing.assert_frame_equal(df1.reset_index(drop=True), df2.reset_index(drop=True))

    def test_different_seeds_differ(self):
        """Different seeds must produce different output."""
        df1 = generate_dataset(_make_gen_config(seed=42))
        df2 = generate_dataset(_make_gen_config(seed=99))
        assert not df1["cpi"].equals(df2["cpi"])

    def test_cpi_range(self, small_df):
        """CPI values should be positive and within a plausible range."""
        assert (small_df["cpi"] > 0).all()
        assert (small_df["cpi"] < 5.0).all()

    def test_spi_range(self, small_df):
        assert (small_df["spi"] > 0).all()
        assert (small_df["spi"] < 5.0).all()

    def test_label_is_binary(self, small_df):
        """cost_overrun_label must be 0 or 1."""
        assert set(small_df["cost_overrun_label"].unique()).issubset({0, 1})

    def test_label_prevalence(self, small_df):
        """Label prevalence should be between 10% and 70% (not degenerate)."""
        prevalence = small_df["cost_overrun_label"].mean()
        assert 0.10 <= prevalence <= 0.70, f"Unexpected prevalence: {prevalence:.3f}"

    def test_schedule_slip_nonnegative(self, small_df):
        """Schedule slip days should not be negative."""
        assert (small_df["schedule_slip_days"] >= 0).all()

    def test_sentiment_score_range(self, small_df):
        """Sentiment scores must be in [-1, 1]."""
        assert (small_df["sentiment_score"] >= -1.0).all()
        assert (small_df["sentiment_score"] <= 1.0).all()

    def test_project_ids_unique_per_project(self, small_df):
        """Each project_id should appear exactly n_weeks times."""
        counts = small_df.groupby("project_id").size()
        assert (counts == 20).all()

    def test_week_numbers_sequential(self, small_df):
        """Week numbers within each project should be 1..n_weeks."""
        for pid, grp in small_df.groupby("project_id"):
            weeks = sorted(grp["week_number"].tolist())
            assert weeks == list(range(1, 21)), f"Bad weeks for {pid}"

    def test_program_type_values(self, small_df):
        assert set(small_df["program_type"].unique()).issubset(set(_PROGRAM_TYPE_NAMES))

    def test_contractor_size_values(self, small_df):
        assert set(small_df["contractor_size"].unique()).issubset(set(_CONTRACTOR_SIZE_NAMES))


# ── Feature engineering tests ─────────────────────────────────────────────────

class TestFeatureEngineering:
    def test_lag_columns_created(self, features_df):
        """Lag columns should be present after feature engineering."""
        assert "cpi_lag1" in features_df.columns
        assert "spi_lag1" in features_df.columns

    def test_rolling_columns_created(self, features_df):
        assert "cpi_roll_mean_4w" in features_df.columns
        assert "spi_roll_mean_4w" in features_df.columns

    def test_composite_feature_created(self, features_df):
        assert "cpi_spi_composite" in features_df.columns

    def test_no_negative_infinity(self, features_df):
        """Feature engineering should not introduce -inf values."""
        import numpy as np
        numeric = features_df.select_dtypes(include="number")
        assert not (numeric == -np.inf).any().any()

    def test_row_count_preserved(self, small_df, features_df):
        """Feature engineering must not change the number of rows."""
        assert len(features_df) == len(small_df)


# ── Sentiment tests ───────────────────────────────────────────────────────────

class TestSentiment:
    def test_positive_narrative(self):
        score = score_narrative("Program is on track and performing well ahead of schedule.")
        assert score > 0.0

    def test_negative_narrative(self):
        score = score_narrative("Critical issues and severe delays are causing major problems.")
        assert score < 0.0

    def test_neutral_narrative(self):
        score = score_narrative("The program reported status this week.")
        assert -0.5 <= score <= 0.5

    def test_score_range(self):
        for text in [
            "excellent performance outstanding results",
            "critical failure severe risk unacceptable",
            "",
            "normal reporting period",
        ]:
            score = score_narrative(text)
            assert -1.0 <= score <= 1.0, f"Score out of range for: '{text}'"


# ── Split tests ───────────────────────────────────────────────────────────────

class TestTimeAwareSplit:
    def test_no_overlap(self, features_df):
        """Train, val, and test sets must not share any (project, week) pairs."""
        split_cfg = _MinimalSplitConfig()
        split = time_aware_split(features_df, split_cfg)
        train_df, val_df, test_df = get_split_dataframes(features_df, split)

        train_keys = set(zip(train_df["project_id"], train_df["week_number"]))
        val_keys = set(zip(val_df["project_id"], val_df["week_number"]))
        test_keys = set(zip(test_df["project_id"], test_df["week_number"]))

        assert len(train_keys & val_keys) == 0, "Train/val overlap detected"
        assert len(train_keys & test_keys) == 0, "Train/test overlap detected"
        assert len(val_keys & test_keys) == 0, "Val/test overlap detected"

    def test_train_comes_before_test(self, features_df):
        """All training weeks should be earlier than test weeks."""
        split_cfg = _MinimalSplitConfig()
        split = time_aware_split(features_df, split_cfg)
        train_df, _, test_df = get_split_dataframes(features_df, split)

        max_train_week = train_df["week_number"].max()
        min_test_week = test_df["week_number"].min()
        assert max_train_week < min_test_week, (
            f"Train max week {max_train_week} >= test min week {min_test_week}"
        )

    def test_total_rows_preserved(self, features_df):
        """Sum of split sizes should equal total rows."""
        split_cfg = _MinimalSplitConfig()
        split = time_aware_split(features_df, split_cfg)
        train_df, val_df, test_df = get_split_dataframes(features_df, split)
        assert len(train_df) + len(val_df) + len(test_df) == len(features_df)

    def test_fractions_approximately_correct(self, features_df):
        """Split fractions should be within 10% of configured values."""
        split_cfg = _MinimalSplitConfig()
        split = time_aware_split(features_df, split_cfg)
        train_df, val_df, test_df = get_split_dataframes(features_df, split)
        total = len(features_df)

        train_frac = len(train_df) / total
        assert abs(train_frac - split_cfg.train_frac) < 0.15, (
            f"Train fraction {train_frac:.3f} too far from {split_cfg.train_frac}"
        )
