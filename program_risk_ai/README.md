# Program Risk AI

An AI-enabled program risk intelligence platform that predicts cost overrun probability and schedule slip days for DoD-style acquisition programs using EVM metrics, risk register signals, staffing indicators, and qualitative sentiment.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Workflow](#workflow)
- [CLI Reference](#cli-reference)
- [API Reference](#api-reference)
- [Web UI](#web-ui)
- [Testing](#testing)
- [Configuration](#configuration)
- [Design Decisions](#design-decisions)

---

## Overview

**Program Risk AI** generates synthetic program control data resembling DoD contractor environments, trains scikit-learn classification and regression models, provides SHAP-based explainability, monitors feature drift, and exposes predictions via a FastAPI REST API and a Jinja2-templated web UI.

**Key capabilities:**

- Synthetic data generation with configurable EVM random walks, risk register, change control, staffing, and narrative sentiment
- Time-aware train/val/test split (no future leakage)
- Calibrated logistic regression, gradient boosting, and random forest with hyperparameter tuning
- SHAP explainability (TreeExplainer / LinearExplainer / KernelExplainer fallback)
- Drift detection: PSI, KL divergence, KS test, chi-squared test
- Lightweight local experiment registry and model card generation
- FastAPI prediction API with Pydantic validation and sliding-window rate limiting
- Server-side rendered web UI with Chart.js visualizations

---

## Repository Structure

```
program_risk_ai/
├── configs/
│   ├── generator.yaml      # Synthetic data generation config
│   ├── train.yaml          # Model training config
│   └── app.yaml            # API and web server config
├── data/
│   ├── raw/                # Raw generated parquet files
│   └── processed/
│       ├── features.parquet
│       ├── schema.json
│       └── artifacts/      # Model pkl files, plots, metrics.json
├── runs/                   # Experiment registry and drift reports
├── src/program_risk_ai/
│   ├── __init__.py
│   ├── cli.py              # CLI entry point
│   ├── config.py           # Pydantic config loading
│   ├── logging_utils.py    # Structured logging
│   ├── utils.py            # Shared utilities
│   ├── data/
│   │   ├── schema.py       # Dataset schema definition
│   │   ├── generator.py    # Synthetic data generator
│   │   ├── sentiment.py    # Lexicon-based sentiment scoring
│   │   ├── features.py     # Feature engineering
│   │   └── split.py        # Time-aware train/val/test split
│   ├── models/
│   │   ├── train.py        # Training pipeline
│   │   ├── evaluate.py     # Evaluation metrics and reports
│   │   ├── explain.py      # SHAP explainability
│   │   └── registry.py     # Experiment tracker and model card
│   ├── drift/
│   │   ├── metrics.py      # PSI, KL divergence, KS, chi-squared
│   │   ├── drift.py        # Drift detection orchestration
│   │   └── report.py       # Drift report generation
│   ├── api/
│   │   ├── main.py         # FastAPI app factory and routes
│   │   ├── schemas.py      # Pydantic request/response models
│   │   ├── service.py      # Inference logic
│   │   └── rate_limit.py   # Sliding-window rate limiter
│   └── web/
│       ├── server.py       # Web UI FastAPI app
│       ├── templates/      # Jinja2 HTML templates
│       └── static/         # CSS and JS
├── tests/
│   ├── test_generator.py
│   ├── test_training_pipeline.py
│   ├── test_api.py
│   └── test_integration.py
├── pyproject.toml
├── .env.example
├── MODEL_CARD.md
└── RUNBOOK.md
```

---

## Setup

### Prerequisites

- Python 3.11+
- pip or uv

### Install

```bash
# Clone the repository
git clone <repo-url>
cd program_risk_ai

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

# Install with all dependencies
pip install -e ".[dev]"
```

### Environment variables

```bash
cp .env.example .env
# Edit .env as needed (defaults work for local development)
```

---

## Workflow

Run each step in order. Each step depends on the previous one.

### 1. Generate synthetic data

```bash
python -m program_risk_ai.cli generate-data
```

Generates `data/raw/program_data.parquet` and `data/processed/features.parquet`.

Options:
```bash
python -m program_risk_ai.cli generate-data --seed 42
python -m program_risk_ai.cli generate-data --config configs/generator.yaml
```

### 2. Train models

```bash
python -m program_risk_ai.cli train
```

Trains a classification model (cost overrun) and regression model (schedule slip days). Saves artifacts to `data/processed/artifacts/`.

### 3. Evaluate models

```bash
python -m program_risk_ai.cli evaluate
```

Generates `metrics.json`, ROC curve, confusion matrix, calibration curve, residual plot, SHAP summary plots, and an error analysis report in `data/processed/artifacts/`.

### 4. Generate drift report

```bash
python -m program_risk_ai.cli drift-report
```

Simulates distribution drift and generates `runs/drift/drift_report.md` and `runs/drift/drift_results.json`.

### 5. Start the API server

```bash
python -m program_risk_ai.cli serve-api
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 6. Start the web UI

```bash
python -m program_risk_ai.cli serve-web
# Web UI available at http://localhost:8080
```

---

## CLI Reference

```
python -m program_risk_ai.cli <command> [options]

Commands:
  generate-data   Generate synthetic program data
  train           Train classification and regression models
  evaluate        Evaluate models and generate reports
  drift-report    Run drift detection and generate drift report
  serve-api       Start the FastAPI prediction API (port 8000)
  serve-web       Start the web UI server (port 8080)

Global options:
  -v, --verbose   Enable debug logging

serve-api / serve-web options:
  --host HOST     Bind host (default: 127.0.0.1)
  --port PORT     Bind port
  --reload        Enable auto-reload (development mode)
```

---

## API Reference

Base URL: `http://localhost:8000`

### `GET /health`

Returns API health and model load status.

```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "1.0.0"
}
```

### `POST /api/predict`

Predict cost overrun probability and schedule slip for a program reporting period.

**Request body** (all fields have defaults):

```json
{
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
  "top_risk_category": "Technical"
}
```

**Response:**

```json
{
  "run_id": "20250101-120000-abc123",
  "cost_overrun_probability": 0.7234,
  "cost_overrun_label": 1,
  "schedule_slip_days_pred": 14.5,
  "risk_level": "HIGH",
  "top_features_clf": [...],
  "top_features_reg": [...],
  "model_version": "1.0.0",
  "timestamp": "2025-01-01T12:00:00Z"
}
```

Risk levels: `LOW` (< 30%), `MEDIUM` (30–55%), `HIGH` (55–75%), `CRITICAL` (≥ 75%).

### `GET /api/metrics`

Returns the latest evaluation metrics JSON.

### `GET /api/drift`

Returns the latest drift detection results JSON.

### `GET /api/projects`

Returns a paginated list of projects. Query params: `limit`, `offset`, `program_type`, `contractor_size`.

### `GET /api/projects/{project_id}`

Returns full time-series data for a specific project.

### `GET /api/runs`

Returns recent experiment runs from the registry.

Full interactive docs: `http://localhost:8000/docs`

---

## Web UI

Available at `http://localhost:8080` after running `serve-web`.

| Page | URL | Description |
|------|-----|-------------|
| Home | `/` | Summary stats, system status, recent runs |
| Projects | `/projects` | Browse and filter all programs |
| Project Detail | `/projects/{id}` | Time-series charts, run prediction |
| Predict | `/predict` | Interactive prediction form with SHAP |
| Metrics | `/metrics` | Model evaluation plots and tables |
| Drift | `/drift` | Feature drift PSI charts and tables |

---

## Testing

```bash
# Run all unit tests (fast)
pytest tests/ -m "not integration" -v

# Run integration tests (slower, requires no pre-trained models)
pytest tests/ -m integration -v

# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=program_risk_ai --cov-report=term-missing
```

---

## Configuration

### `configs/generator.yaml`

Controls synthetic data generation: number of projects, weeks, seed, EVM parameters, drift simulation, label noise.

### `configs/train.yaml`

Controls model training: feature lists, model types, hyperparameter search space, split fractions, SHAP settings.

### `configs/app.yaml`

Controls API and web server: ports, rate limiting, session settings, artifacts directory.

### Environment variables (`.env`)

```
PROGRAM_RISK_SEED=42
PROGRAM_RISK_LOG_LEVEL=INFO
PROGRAM_RISK_API_PORT=8000
PROGRAM_RISK_WEB_PORT=8080
PROGRAM_RISK_RATE_LIMIT_MAX=60
PROGRAM_RISK_RATE_LIMIT_WINDOW=60
```

---

## Design Decisions

- **Time-aware split**: Data is split by week number, not randomly, to prevent future data leakage within projects.
- **Calibrated models**: Classification models are wrapped with `CalibratedClassifierCV` so predicted probabilities are meaningful.
- **Local sentiment scoring**: Lexicon-based scoring avoids external API calls and is fully deterministic.
- **Sliding-window rate limiter**: More accurate than fixed-window; prevents boundary-burst attacks.
- **SHAP fallback chain**: TreeExplainer → LinearExplainer → KernelExplainer ensures explanations work for any model type.
- **Seed 42 everywhere**: All random operations use `seed=42` by default for reproducible runs.
- **Local experiment registry**: JSON-based registry avoids MLflow/W&B dependencies for a self-contained demo.
