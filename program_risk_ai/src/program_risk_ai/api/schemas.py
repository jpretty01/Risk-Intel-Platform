"""
schemas.py - Pydantic request and response models for the prediction API.

Why this module exists:
    Pydantic models provide automatic input validation, serialization, and
    OpenAPI documentation generation. Defining schemas separately from the
    route handlers keeps the API contract explicit and testable.

Design decisions:
    - All numeric fields have explicit min/max validators based on domain
      knowledge. For example, CPI cannot be negative, and sentiment_score
      must be in [-1.0, 1.0]. This prevents nonsensical predictions from
      being served.
    - Fields have default values where reasonable so callers do not need to
      provide every field for a basic prediction.
    - The response schema includes both the prediction and the explanation
      so clients get everything they need in a single API call.
    - We use Field(description=...) for all fields so the auto-generated
      OpenAPI docs are useful to API consumers.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    """
    Input features for a single program risk prediction.

    All EVM metrics, risk register signals, staffing indicators, and
    qualitative signals for one weekly reporting period.
    """

    # ── EVM metrics ───────────────────────────────────────────────────────────
    cpi: float = Field(
        default=1.0,
        ge=0.1, le=3.0,
        description="Cost Performance Index (EV/AC). Values < 1.0 indicate cost overrun.",
    )
    spi: float = Field(
        default=1.0,
        ge=0.1, le=3.0,
        description="Schedule Performance Index (EV/PV). Values < 1.0 indicate schedule delay.",
    )
    cv: float = Field(
        default=0.0,
        description="Cost Variance (EV - AC) in millions USD. Negative = overrun.",
    )
    sv: float = Field(
        default=0.0,
        description="Schedule Variance (EV - PV) in millions USD. Negative = behind schedule.",
    )
    tcpi: float = Field(
        default=1.0,
        ge=0.0, le=10.0,
        description="To-Complete Performance Index. Values > 1.0 indicate required efficiency gain.",
    )
    vac_pct: float = Field(
        default=0.0,
        description="Variance at Completion as fraction of BAC. Negative = projected overrun.",
    )
    eac_growth_pct: float = Field(
        default=0.0,
        description="EAC growth as fraction of BAC. Positive = cost growth.",
    )
    bac_millions: float = Field(
        default=50.0,
        gt=0.0,
        description="Budget at Completion in millions USD.",
    )

    # ── Risk register ─────────────────────────────────────────────────────────
    open_risks_count: int = Field(
        default=5,
        ge=0, le=200,
        description="Number of open risks in the risk register.",
    )
    avg_risk_score: float = Field(
        default=5.0,
        ge=1.0, le=9.0,
        description="Average risk score (1-9 scale, 9 = highest risk).",
    )
    newly_added_risks: int = Field(
        default=1,
        ge=0,
        description="New risks added this reporting period.",
    )
    closed_risks: int = Field(
        default=1,
        ge=0,
        description="Risks closed this reporting period.",
    )

    # ── Change control ────────────────────────────────────────────────────────
    change_requests_open: int = Field(
        default=3,
        ge=0,
        description="Open change requests under review.",
    )
    change_requests_approved: int = Field(
        default=1,
        ge=0,
        description="Change requests approved this period.",
    )
    change_requests_rejected: int = Field(
        default=0,
        ge=0,
        description="Change requests rejected this period.",
    )
    scope_change_index: float = Field(
        default=0.1,
        ge=0.0, le=1.0,
        description="Normalized scope change pressure index (0-1).",
    )

    # ── Staffing ──────────────────────────────────────────────────────────────
    planned_fte: float = Field(
        default=50.0,
        gt=0.0,
        description="Planned full-time equivalent staff count.",
    )
    actual_fte: float = Field(
        default=48.0,
        gt=0.0,
        description="Actual full-time equivalent staff count.",
    )
    fte_utilization_ratio: float = Field(
        default=0.96,
        ge=0.0, le=2.0,
        description="Actual FTE / Planned FTE. Values < 1.0 indicate understaffing.",
    )
    attrition_events: int = Field(
        default=0,
        ge=0,
        description="Staff departures this reporting period.",
    )
    skill_gap_index: float = Field(
        default=0.1,
        ge=0.0, le=1.0,
        description="Normalized skill gap severity index (0-1).",
    )

    # ── Qualitative ───────────────────────────────────────────────────────────
    sentiment_score: float = Field(
        default=0.3,
        ge=-1.0, le=1.0,
        description="Lexicon-based sentiment score from status narrative (-1 to +1).",
    )

    # ── Program metadata ──────────────────────────────────────────────────────
    week_number: int = Field(
        default=26,
        ge=1, le=520,
        description="Reporting week number within the program lifecycle.",
    )
    program_type: str = Field(
        default="C2",
        description="Program mission category (C2, ISR, Logistics, Cyber, Training, Sustainment).",
    )
    contractor_size: str = Field(
        default="Large",
        description="Prime contractor size (Large, Medium, Small).",
    )
    top_risk_category: str = Field(
        default="Technical",
        description="Dominant risk category (Technical, Schedule, Cost, Programmatic, External).",
    )

    @field_validator("program_type")
    @classmethod
    def validate_program_type(cls, v: str) -> str:
        valid = {"C2", "ISR", "Logistics", "Cyber", "Training", "Sustainment"}
        if v not in valid:
            raise ValueError(f"program_type must be one of {sorted(valid)}, got '{v}'")
        return v

    @field_validator("contractor_size")
    @classmethod
    def validate_contractor_size(cls, v: str) -> str:
        valid = {"Large", "Medium", "Small"}
        if v not in valid:
            raise ValueError(f"contractor_size must be one of {sorted(valid)}, got '{v}'")
        return v

    @field_validator("top_risk_category")
    @classmethod
    def validate_risk_category(cls, v: str) -> str:
        valid = {"Technical", "Schedule", "Cost", "Programmatic", "External"}
        if v not in valid:
            raise ValueError(f"top_risk_category must be one of {sorted(valid)}, got '{v}'")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "cpi": 0.92,
                "spi": 0.88,
                "cv": -4.2,
                "sv": -6.1,
                "tcpi": 1.09,
                "vac_pct": -0.08,
                "eac_growth_pct": 0.09,
                "bac_millions": 120.0,
                "open_risks_count": 12,
                "avg_risk_score": 6.5,
                "newly_added_risks": 3,
                "closed_risks": 1,
                "change_requests_open": 5,
                "change_requests_approved": 2,
                "change_requests_rejected": 1,
                "scope_change_index": 0.35,
                "planned_fte": 85.0,
                "actual_fte": 72.0,
                "fte_utilization_ratio": 0.847,
                "attrition_events": 2,
                "skill_gap_index": 0.28,
                "sentiment_score": -0.4,
                "week_number": 34,
                "program_type": "ISR",
                "contractor_size": "Large",
                "top_risk_category": "Technical",
            }
        }
    }


class FeatureContribution(BaseModel):
    """A single feature's contribution to a prediction."""
    feature: str = Field(description="Feature name.")
    shap_value: float = Field(description="SHAP value (positive = increases risk).")
    feature_value: float | None = Field(description="Actual feature value for this prediction.")
    direction: str = Field(description="'increases_risk' or 'decreases_risk'.")


class PredictionResponse(BaseModel):
    """
    Response from the prediction API.

    Contains both predictions and explanations so clients get a complete
    picture in a single API call.
    """
    run_id: str = Field(description="Unique identifier for this prediction request.")
    cost_overrun_probability: float = Field(
        description="Predicted probability of cost overrun (0.0 to 1.0).",
    )
    cost_overrun_label: int = Field(
        description="Binary prediction: 1 = cost overrun predicted, 0 = on budget.",
    )
    schedule_slip_days_pred: float = Field(
        description="Predicted schedule slip in days. 0 = on schedule.",
    )
    risk_level: str = Field(
        description="Human-readable risk level: LOW, MEDIUM, HIGH, CRITICAL.",
    )
    top_features_clf: list[FeatureContribution] = Field(
        description="Top features driving the cost overrun prediction.",
    )
    top_features_reg: list[FeatureContribution] = Field(
        description="Top features driving the schedule slip prediction.",
    )
    model_version: str = Field(
        default="1.0.0",
        description="Version of the model used for this prediction.",
    )
    timestamp: str = Field(description="ISO 8601 UTC timestamp of the prediction.")


class HealthResponse(BaseModel):
    """Response from the /health endpoint."""
    status: str
    model_loaded: bool
    version: str


class ErrorResponse(BaseModel):
    """Standard error response body."""
    error: str
    detail: str | None = None
    run_id: str | None = None
