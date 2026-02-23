# Runbook: Program Risk AI

Operational procedures for running, maintaining, and troubleshooting the platform.

---

## Quick Start (First Time)

```bash
# 1. Install dependencies
pip install -e ".[dev]"

# 2. Copy environment config
cp .env.example .env

# 3. Generate synthetic data
python -m program_risk_ai.cli generate-data

# 4. Train models
python -m program_risk_ai.cli train

# 5. Evaluate models
python -m program_risk_ai.cli evaluate

# 6. Generate drift report
python -m program_risk_ai.cli drift-report

# 7. Start API server (background)
python -m program_risk_ai.cli serve-api &

# 8. Start web UI
python -m program_risk_ai.cli serve-web
```

---

## Daily Operations

### Check system health

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{"status": "ok", "model_loaded": true, "version": "1.0.0"}
```

### Run a test prediction

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "cpi": 0.92, "spi": 0.88, "bac_millions": 120.0,
    "avg_risk_score": 6.5, "sentiment_score": -0.4,
    "program_type": "ISR", "contractor_size": "Large",
    "top_risk_category": "Technical"
  }'
```

### Check latest metrics

```bash
curl http://localhost:8000/api/metrics | python -m json.tool
```

### Check drift status

```bash
curl http://localhost:8000/api/drift | python -m json.tool
```

---

## Retraining Procedure

Run when drift is detected (PSI ≥ 0.20 on any feature) or on a scheduled cadence.

```bash
# Stop the API server first if running
kill $(lsof -ti:8000)

# Regenerate data (or replace with real data pipeline)
python -m program_risk_ai.cli generate-data

# Retrain
python -m program_risk_ai.cli train

# Evaluate and verify performance did not degrade
python -m program_risk_ai.cli evaluate

# Regenerate drift report with new baseline
python -m program_risk_ai.cli drift-report

# Restart API server
python -m program_risk_ai.cli serve-api &
```

---

## Troubleshooting

### "Model artifacts not found"

**Symptom**: API returns 503 or CLI shows "Model artifacts not found".

**Cause**: Models have not been trained yet, or artifacts directory is wrong.

**Fix**:
```bash
python -m program_risk_ai.cli train
```

Verify artifacts exist:
```bash
ls data/processed/artifacts/
# Should show: clf_model.pkl, reg_model.pkl, preprocessor.pkl, metrics.json
```

---

### "Data not found at ... Run generate-data first"

**Symptom**: `train` or `evaluate` command fails with data not found error.

**Fix**:
```bash
python -m program_risk_ai.cli generate-data
```

---

### "Rate limit exceeded" (HTTP 429)

**Symptom**: API returns 429 with `retry_after_seconds`.

**Cause**: Client has exceeded the configured rate limit (default: 60 requests/60s).

**Fix for development**: Increase limit in `configs/app.yaml`:
```yaml
rate_limit:
  max_requests: 1000
  window_seconds: 60
```

Or wait for the window to reset (check `retry_after_seconds` in the response).

---

### SHAP explanations missing from predictions

**Symptom**: `top_features_clf` and `top_features_reg` are empty lists.

**Cause**: SHAP explainer initialization failed (usually a model type mismatch or memory issue).

**Fix**: Check API server logs for SHAP warnings:
```bash
# Look for lines like: "SHAP explanation failed (non-critical): ..."
```

This is non-critical — predictions still work without SHAP. To fix, ensure the model type supports the available explainer (TreeExplainer for GBM/RF, LinearExplainer for logistic regression).

---

### Web UI shows "API Offline"

**Symptom**: Navbar shows red dot and "API Offline".

**Cause**: API server is not running or not reachable on port 8000.

**Fix**:
```bash
python -m program_risk_ai.cli serve-api
```

If the port is already in use:
```bash
lsof -ti:8000 | xargs kill -9
python -m program_risk_ai.cli serve-api
```

---

### Drift report shows all features as "major_drift"

**Symptom**: Every feature shows PSI ≥ 0.20.

**Cause**: The drifted dataset was generated with very high `drift_magnitude` in `configs/generator.yaml`, or the baseline and current datasets are from completely different distributions.

**Fix**: Reduce `drift_magnitude` in `configs/generator.yaml`:
```yaml
drift_magnitude: 0.15  # Default is 0.3
```

Then regenerate:
```bash
python -m program_risk_ai.cli drift-report
```

---

### Tests fail with import errors

**Symptom**: `pytest` fails with `ModuleNotFoundError: No module named 'program_risk_ai'`.

**Fix**: Ensure the package is installed in editable mode:
```bash
pip install -e ".[dev]"
```

---

### Out of memory during SHAP computation

**Symptom**: Process killed or MemoryError during `evaluate`.

**Fix**: Reduce the SHAP sample size in `configs/train.yaml`:
```yaml
shap:
  max_samples: 100  # Reduce from default 500
```

---

## Log Locations

| Component | Log output |
|-----------|-----------|
| API server | stdout (structured JSON) |
| Web UI server | stdout |
| CLI commands | stdout |
| Experiment runs | `runs/registry/` |
| Drift results | `runs/drift/` |

To enable debug logging:
```bash
python -m program_risk_ai.cli --verbose <command>
```

Or set in `.env`:
```
PROGRAM_RISK_LOG_LEVEL=DEBUG
```

---

## Port Reference

| Service | Default Port | Config Key |
|---------|-------------|------------|
| API server | 8000 | `app.yaml: api.port` |
| Web UI | 8080 | `app.yaml: web.port` |

Change ports:
```bash
python -m program_risk_ai.cli serve-api --port 9000
python -m program_risk_ai.cli serve-web --port 9080
```

---

## File Cleanup

To reset the platform to a clean state:

```bash
# Remove generated data and artifacts (keeps configs and source)
rm -rf data/raw/ data/processed/ runs/

# Regenerate from scratch
python -m program_risk_ai.cli generate-data
python -m program_risk_ai.cli train
python -m program_risk_ai.cli evaluate
python -m program_risk_ai.cli drift-report
```

---

## Running Tests

```bash
# Fast unit tests only (no integration)
pytest tests/ -m "not integration" -v

# All tests including integration
pytest tests/ -v

# Single test file
pytest tests/test_api.py -v

# With coverage report
pytest tests/ --cov=program_risk_ai --cov-report=term-missing --cov-report=html

# Run linting
ruff check src/ tests/
black --check src/ tests/
mypy src/program_risk_ai/
```
