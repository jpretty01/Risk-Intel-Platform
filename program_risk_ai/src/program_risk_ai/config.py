"""
config.py - Configuration loading and validation for Program Risk AI.

Why this module exists:
    Configuration is scattered across YAML files, environment variables, and
    command-line arguments. This module provides a single, typed interface to
    all configuration so that every other module can import one object and
    trust that values are validated and have sensible defaults.

Design decisions:
    - Pydantic BaseSettings is used so environment variables automatically
      override YAML defaults. This follows the 12-factor app principle without
      requiring a cloud config service.
    - YAML files are loaded first, then Pydantic validates and merges env vars.
    - All path fields are resolved to absolute paths at load time so modules
      never need to worry about relative vs absolute path issues.
    - The config is intentionally NOT a singleton at module level because tests
      need to instantiate fresh configs with different parameters.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# ── Helper to locate the project root ────────────────────────────────────────

def find_project_root() -> Path:
    """
    Walk up from this file's location to find the directory containing
    pyproject.toml. This is more robust than relying on the current working
    directory, which changes depending on how the CLI is invoked.
    """
    current = Path(__file__).resolve().parent
    for parent in [current, *current.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    # Fallback: use the directory two levels up from src/program_risk_ai/
    return Path(__file__).resolve().parent.parent.parent


PROJECT_ROOT: Path = find_project_root()


# ── Sub-configuration models ──────────────────────────────────────────────────

class ProgramTypeConfig(BaseModel):
    name: str
    weight: float


class ContractorSizeConfig(BaseModel):
    name: str
    weight: float


class RangeConfig(BaseModel):
    min: float
    max: float


class DriftConfig(BaseModel):
    cpi_drift_std_multiplier: float = 2.5
    avg_risk_score_multiplier: float = 1.4
    fte_ratio_mean_shift: float = -0.10


class GeneratorConfig(BaseModel):
    """
    Typed representation of configs/generator.yaml.
    All fields have defaults so the config is usable even if the YAML is
    partially specified.
    """
    seed: int = 42
    n_projects: int = 200
    n_weeks: int = 52
    output_dir: Path = Path("data/raw")

    program_types: list[ProgramTypeConfig] = Field(default_factory=list)
    contractor_sizes: list[ContractorSizeConfig] = Field(default_factory=list)

    bac_range: RangeConfig = RangeConfig(min=5.0, max=500.0)
    initial_cpi_range: RangeConfig = RangeConfig(min=0.85, max=1.15)
    initial_spi_range: RangeConfig = RangeConfig(min=0.85, max=1.15)
    cpi_drift_std: float = 0.02
    spi_drift_std: float = 0.02

    max_open_risks: int = 30
    avg_risk_score_range: RangeConfig = RangeConfig(min=1.0, max=9.0)
    risk_categories: list[str] = Field(
        default_factory=lambda: ["Technical", "Schedule", "Cost", "Programmatic", "External"]
    )

    max_change_requests_open: int = 20
    scope_change_index_range: RangeConfig = RangeConfig(min=0.0, max=1.0)

    planned_fte_range: RangeConfig = RangeConfig(min=10.0, max=500.0)
    fte_ratio_mean: float = 0.95
    fte_ratio_std: float = 0.08

    cost_overrun_cpi_threshold: float = 0.95
    cost_overrun_noise_std: float = 0.10
    schedule_slip_base_days: float = 14.0
    schedule_slip_spi_threshold: float = 0.95
    schedule_slip_noise_std: float = 5.0

    drift: DriftConfig = Field(default_factory=DriftConfig)

    @field_validator("output_dir", mode="before")
    @classmethod
    def resolve_output_dir(cls, v: Any) -> Path:
        p = Path(v)
        if not p.is_absolute():
            return PROJECT_ROOT / p
        return p


class SplitConfig(BaseModel):
    train_frac: float = 0.60
    val_frac: float = 0.20


class ModelSearchConfig(BaseModel):
    base_params: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, list[Any]] = Field(default_factory=dict)
    n_iter: int = 10
    calibrate: bool = False


class TaskConfig(BaseModel):
    target: str
    models: dict[str, ModelSearchConfig] = Field(default_factory=dict)
    scoring: str = "roc_auc"


class ShapConfig(BaseModel):
    n_background_samples: int = 100
    n_explain_samples: int = 200
    top_n_features: int = 15


class TrainConfig(BaseModel):
    """
    Typed representation of configs/train.yaml.
    """
    seed: int = 42
    processed_data_path: Path = Path("data/processed/features.parquet")
    artifacts_dir: Path = Path("data/processed/artifacts")

    split: SplitConfig = Field(default_factory=SplitConfig)

    numeric_features: list[str] = Field(default_factory=list)
    categorical_features: list[str] = Field(default_factory=list)

    classification: TaskConfig = Field(
        default_factory=lambda: TaskConfig(target="cost_overrun_label")
    )
    regression: TaskConfig = Field(
        default_factory=lambda: TaskConfig(target="schedule_slip_days")
    )
    shap: ShapConfig = Field(default_factory=ShapConfig)

    @field_validator("processed_data_path", "artifacts_dir", mode="before")
    @classmethod
    def resolve_paths(cls, v: Any) -> Path:
        p = Path(v)
        if not p.is_absolute():
            return PROJECT_ROOT / p
        return p


class RateLimitConfig(BaseModel):
    max_requests: int = 60
    window_seconds: int = 60


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    workers: int = 1
    log_level: str = "info"
    reload: bool = True


class SessionConfig(BaseModel):
    cookie_name: str = "program_risk_session"
    max_age: int = 86400
    https_only: bool = False


class AppConfig(BaseModel):
    """
    Typed representation of configs/app.yaml plus environment overrides.
    """
    api: ServerConfig = Field(default_factory=lambda: ServerConfig(port=8000))
    web: ServerConfig = Field(default_factory=lambda: ServerConfig(port=8080))
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    artifacts_dir: Path = Path("data/processed/artifacts")
    runs_dir: Path = Path("runs")
    data_dir: Path = Path("data")
    session: SessionConfig = Field(default_factory=SessionConfig)

    # These are read from environment variables (via .env or shell).
    secret_key: str = "dev-secret-key-change-in-production"
    app_env: str = "development"

    @field_validator("artifacts_dir", "runs_dir", "data_dir", mode="before")
    @classmethod
    def resolve_paths(cls, v: Any) -> Path:
        p = Path(v)
        if not p.is_absolute():
            return PROJECT_ROOT / p
        return p

    @model_validator(mode="after")
    def apply_env_overrides(self) -> "AppConfig":
        # Allow environment variables to override specific fields.
        # This is the "environment wins" principle for 12-factor apps.
        if secret_key := os.environ.get("SECRET_KEY"):
            self.secret_key = secret_key
        if app_env := os.environ.get("APP_ENV"):
            self.app_env = app_env
        if api_host := os.environ.get("API_HOST"):
            self.api.host = api_host
        if api_port := os.environ.get("API_PORT"):
            self.api.port = int(api_port)
        if web_host := os.environ.get("WEB_HOST"):
            self.web.host = web_host
        if web_port := os.environ.get("WEB_PORT"):
            self.web.port = int(web_port)
        return self


# ── Public loader functions ───────────────────────────────────────────────────

def load_yaml(path: Path) -> dict[str, Any]:
    """
    Load a YAML file and return its contents as a dict.
    Returns an empty dict if the file does not exist, so callers get
    Pydantic defaults rather than a hard crash.
    """
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_generator_config(path: Path | None = None) -> GeneratorConfig:
    """
    Load and validate the generator configuration.

    Args:
        path: Path to generator.yaml. Defaults to configs/generator.yaml
              relative to the project root.

    Returns:
        Validated GeneratorConfig instance.
    """
    config_path = path or (PROJECT_ROOT / "configs" / "generator.yaml")
    raw = load_yaml(config_path)
    return GeneratorConfig(**raw)


def load_train_config(path: Path | None = None) -> TrainConfig:
    """
    Load and validate the training configuration.

    Args:
        path: Path to train.yaml. Defaults to configs/train.yaml.

    Returns:
        Validated TrainConfig instance.
    """
    config_path = path or (PROJECT_ROOT / "configs" / "train.yaml")
    raw = load_yaml(config_path)
    return TrainConfig(**raw)


def load_app_config(path: Path | None = None) -> AppConfig:
    """
    Load and validate the application configuration.
    Environment variables are applied after YAML loading.

    Args:
        path: Path to app.yaml. Defaults to configs/app.yaml.

    Returns:
        Validated AppConfig instance.
    """
    config_path = path or (PROJECT_ROOT / "configs" / "app.yaml")
    raw = load_yaml(config_path)

    # Flatten nested api/web dicts if present.
    return AppConfig(**raw)
