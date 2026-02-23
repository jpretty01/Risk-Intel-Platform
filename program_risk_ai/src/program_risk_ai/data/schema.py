"""
schema.py - Column definitions and DATA_SCHEMA.json generation.

Why this module exists:
    A machine-readable schema serves as the contract between the data generator,
    the feature engineering pipeline, and the model training code. If a column
    is renamed or its type changes, the schema catches the mismatch early.
    It also provides governance documentation: auditors can inspect DATA_SCHEMA.json
    to understand exactly what data the model was trained on.

Design decisions:
    - We define the schema as Python dataclasses rather than a raw dict so that
      IDE autocomplete and mypy can catch typos in column names.
    - The schema is exported to JSON at data generation time so it lives alongside
      the data files and is versioned together with them.
    - Column descriptions are written for a non-technical audience (program managers)
      because the governance artifacts may be reviewed by people who are not ML engineers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ColumnDef:
    """
    Definition of a single column in the dataset.

    Attributes:
        name: Column name as it appears in the DataFrame.
        dtype: Python/pandas type string (e.g., "float64", "int64", "object", "bool").
        description: Human-readable description of what the column represents.
        unit: Unit of measurement, if applicable (e.g., "millions USD", "days", "ratio").
        nullable: Whether the column can contain null/NaN values.
        is_feature: Whether this column is used as a model input feature.
        is_label: Whether this column is a prediction target.
        is_metadata: Whether this column is metadata (not used in modeling).
        source: Where the value comes from ("generated", "derived", "label").
    """
    name: str
    dtype: str
    description: str
    unit: str = ""
    nullable: bool = False
    is_feature: bool = False
    is_label: bool = False
    is_metadata: bool = False
    source: str = "generated"


@dataclass
class DataSchema:
    """
    Complete schema for the program risk dataset.
    Contains all column definitions and dataset-level metadata.
    """
    version: str
    description: str
    columns: list[ColumnDef] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "version": self.version,
            "description": self.description,
            "columns": [asdict(c) for c in self.columns],
            "feature_columns": [c.name for c in self.columns if c.is_feature],
            "label_columns": [c.name for c in self.columns if c.is_label],
            "metadata_columns": [c.name for c in self.columns if c.is_metadata],
        }

    def save(self, path: Path) -> None:
        """Save the schema to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def get_feature_names(self) -> list[str]:
        """Return list of all feature column names."""
        return [c.name for c in self.columns if c.is_feature]

    def get_label_names(self) -> list[str]:
        """Return list of all label column names."""
        return [c.name for c in self.columns if c.is_label]

    def validate_dataframe_columns(self, df_columns: list[str]) -> list[str]:
        """
        Check that all expected columns are present in a DataFrame.

        Args:
            df_columns: List of column names from the DataFrame.

        Returns:
            List of missing column names. Empty means all present.
        """
        expected = {c.name for c in self.columns}
        actual = set(df_columns)
        return sorted(expected - actual)


def build_schema() -> DataSchema:
    """
    Build and return the complete dataset schema.

    This is the single source of truth for all column definitions.
    Any change to the data generator must be reflected here.

    Returns:
        Fully populated DataSchema instance.
    """
    columns = [
        # ── Metadata columns ──────────────────────────────────────────────────
        ColumnDef(
            name="project_id",
            dtype="object",
            description="Unique identifier for the program/project.",
            is_metadata=True,
            source="generated",
        ),
        ColumnDef(
            name="week_number",
            dtype="int64",
            description="Reporting week number within the program lifecycle (1-indexed).",
            unit="weeks",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="report_date",
            dtype="object",
            description="ISO 8601 date string for the reporting period end date.",
            is_metadata=True,
            source="generated",
        ),
        ColumnDef(
            name="program_type",
            dtype="object",
            description=(
                "Program mission category: C2, ISR, Logistics, Cyber, Training, or Sustainment."
            ),
            is_feature=True,
            is_metadata=True,
            source="generated",
        ),
        ColumnDef(
            name="contractor_size",
            dtype="object",
            description="Prime contractor size category: Large, Medium, or Small.",
            is_feature=True,
            is_metadata=True,
            source="generated",
        ),

        # ── EVM (Earned Value Management) columns ─────────────────────────────
        ColumnDef(
            name="bac_millions",
            dtype="float64",
            description=(
                "Budget at Completion in millions of dollars. "
                "The total authorized budget for the program."
            ),
            unit="millions USD",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="pv",
            dtype="float64",
            description=(
                "Planned Value (BCWS): The authorized budget for work scheduled "
                "to be accomplished by the reporting date."
            ),
            unit="millions USD",
            is_feature=False,
            source="generated",
        ),
        ColumnDef(
            name="ev",
            dtype="float64",
            description=(
                "Earned Value (BCWP): The authorized budget for work actually "
                "accomplished by the reporting date."
            ),
            unit="millions USD",
            is_feature=False,
            source="generated",
        ),
        ColumnDef(
            name="ac",
            dtype="float64",
            description=(
                "Actual Cost (ACWP): The actual cost incurred for work accomplished "
                "by the reporting date."
            ),
            unit="millions USD",
            is_feature=False,
            source="generated",
        ),
        ColumnDef(
            name="cpi",
            dtype="float64",
            description=(
                "Cost Performance Index: EV / AC. "
                "Values < 1.0 indicate cost overrun; > 1.0 indicates cost underrun."
            ),
            unit="ratio",
            is_feature=True,
            source="derived",
        ),
        ColumnDef(
            name="spi",
            dtype="float64",
            description=(
                "Schedule Performance Index: EV / PV. "
                "Values < 1.0 indicate schedule delay; > 1.0 indicates ahead of schedule."
            ),
            unit="ratio",
            is_feature=True,
            source="derived",
        ),
        ColumnDef(
            name="cv",
            dtype="float64",
            description="Cost Variance: EV - AC. Negative values indicate cost overrun.",
            unit="millions USD",
            is_feature=True,
            source="derived",
        ),
        ColumnDef(
            name="sv",
            dtype="float64",
            description="Schedule Variance: EV - PV. Negative values indicate schedule delay.",
            unit="millions USD",
            is_feature=True,
            source="derived",
        ),
        ColumnDef(
            name="eac",
            dtype="float64",
            description=(
                "Estimate at Completion: BAC / CPI. "
                "The projected total cost at program completion."
            ),
            unit="millions USD",
            is_feature=False,
            source="derived",
        ),
        ColumnDef(
            name="etc",
            dtype="float64",
            description="Estimate to Complete: EAC - AC. Remaining cost to finish the program.",
            unit="millions USD",
            is_feature=False,
            source="derived",
        ),
        ColumnDef(
            name="vac",
            dtype="float64",
            description="Variance at Completion: BAC - EAC. Negative indicates projected overrun.",
            unit="millions USD",
            is_feature=False,
            source="derived",
        ),
        ColumnDef(
            name="vac_pct",
            dtype="float64",
            description="VAC as a percentage of BAC: (BAC - EAC) / BAC.",
            unit="ratio",
            is_feature=True,
            source="derived",
        ),
        ColumnDef(
            name="tcpi",
            dtype="float64",
            description=(
                "To-Complete Performance Index: (BAC - EV) / (BAC - AC). "
                "The cost efficiency required to complete within budget."
            ),
            unit="ratio",
            is_feature=True,
            source="derived",
        ),
        ColumnDef(
            name="eac_growth_pct",
            dtype="float64",
            description="EAC growth as a fraction of BAC: (EAC - BAC) / BAC.",
            unit="ratio",
            is_feature=True,
            source="derived",
        ),

        # ── Risk register columns ─────────────────────────────────────────────
        ColumnDef(
            name="open_risks_count",
            dtype="int64",
            description="Number of open risk items in the program risk register.",
            unit="count",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="avg_risk_score",
            dtype="float64",
            description=(
                "Average risk score across all open risks (1-9 scale, "
                "where 9 is highest risk)."
            ),
            unit="score",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="newly_added_risks",
            dtype="int64",
            description="Number of new risks added to the register this reporting period.",
            unit="count",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="closed_risks",
            dtype="int64",
            description="Number of risks closed/retired this reporting period.",
            unit="count",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="top_risk_category",
            dtype="object",
            description=(
                "The risk category with the highest total score this period: "
                "Technical, Schedule, Cost, Programmatic, or External."
            ),
            is_feature=True,
            source="generated",
        ),

        # ── Change control columns ────────────────────────────────────────────
        ColumnDef(
            name="change_requests_open",
            dtype="int64",
            description="Number of change requests currently open and under review.",
            unit="count",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="change_requests_approved",
            dtype="int64",
            description="Number of change requests approved this reporting period.",
            unit="count",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="change_requests_rejected",
            dtype="int64",
            description="Number of change requests rejected this reporting period.",
            unit="count",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="scope_change_index",
            dtype="float64",
            description=(
                "Normalized index (0-1) representing cumulative scope change pressure. "
                "Higher values indicate more scope instability."
            ),
            unit="index",
            is_feature=True,
            source="generated",
        ),

        # ── Staffing columns ──────────────────────────────────────────────────
        ColumnDef(
            name="planned_fte",
            dtype="float64",
            description="Number of full-time equivalent staff planned for this period.",
            unit="FTE",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="actual_fte",
            dtype="float64",
            description="Number of full-time equivalent staff actually on the program.",
            unit="FTE",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="fte_utilization_ratio",
            dtype="float64",
            description="Actual FTE divided by planned FTE. Values < 1.0 indicate understaffing.",
            unit="ratio",
            is_feature=True,
            source="derived",
        ),
        ColumnDef(
            name="attrition_events",
            dtype="int64",
            description="Number of staff departures recorded this reporting period.",
            unit="count",
            is_feature=True,
            source="generated",
        ),
        ColumnDef(
            name="skill_gap_index",
            dtype="float64",
            description=(
                "Normalized index (0-1) representing the gap between required and "
                "available skill sets. Higher values indicate greater skill shortfall."
            ),
            unit="index",
            is_feature=True,
            source="generated",
        ),

        # ── Qualitative signal columns ────────────────────────────────────────
        ColumnDef(
            name="status_narrative",
            dtype="object",
            description=(
                "Free-text status narrative from the program manager's weekly report. "
                "Used to derive sentiment_score."
            ),
            is_metadata=True,
            source="generated",
        ),
        ColumnDef(
            name="sentiment_score",
            dtype="float64",
            description=(
                "Lexicon-based sentiment score derived from the status narrative. "
                "Range: -1.0 (very negative) to +1.0 (very positive)."
            ),
            unit="score",
            is_feature=True,
            source="derived",
        ),

        # ── Label columns ─────────────────────────────────────────────────────
        ColumnDef(
            name="cost_overrun_label",
            dtype="int64",
            description=(
                "Binary classification target: 1 if the program is projected to "
                "exceed its budget at completion, 0 otherwise."
            ),
            is_label=True,
            source="label",
        ),
        ColumnDef(
            name="schedule_slip_days",
            dtype="float64",
            description=(
                "Regression target: projected number of days the program will slip "
                "past its planned completion date. 0 means on schedule or ahead."
            ),
            unit="days",
            is_label=True,
            source="label",
        ),
    ]

    return DataSchema(
        version="1.0.0",
        description=(
            "Synthetic program control dataset simulating DoD acquisition program "
            "reporting data. Contains EVM metrics, risk register signals, change "
            "control activity, staffing indicators, and qualitative sentiment scores "
            "for N programs over W weekly reporting periods."
        ),
        columns=columns,
    )


# Module-level schema instance for import convenience.
SCHEMA: DataSchema = build_schema()
