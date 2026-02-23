"""
test_api.py - Unit and integration tests for the FastAPI prediction API.

Tests cover:
    - /health endpoint returns correct structure
    - /api/predict returns correct response schema
    - /api/predict validates input (rejects bad values)
    - Rate limiter blocks after exceeding limit
    - PredictionRequest Pydantic validation
    - probability_to_risk_level thresholds
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from program_risk_ai.api.schemas import PredictionRequest, PredictionResponse
from program_risk_ai.api.rate_limit import SlidingWindowRateLimiter
from program_risk_ai.api.service import probability_to_risk_level


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def api_client():
    """
    Create a TestClient for the API app with model loading mocked out.

    We mock InferenceService.load so the test does not require trained
    model artifacts on disk.
    """
    from program_risk_ai.api.main import create_api_app
    from program_risk_ai.api import service as svc_module

    # Build a mock inference service that returns a canned prediction.
    mock_service = MagicMock()
    mock_service.is_loaded = True
    mock_service.predict.return_value = PredictionResponse(
        run_id="test-run-001",
        cost_overrun_probability=0.72,
        cost_overrun_label=1,
        schedule_slip_days_pred=14.5,
        risk_level="HIGH",
        top_features_clf=[],
        top_features_reg=[],
        model_version="1.0.0",
        timestamp="2025-01-01T00:00:00Z",
    )

    # Patch the name in main.py (where it was imported via `from .service import inference_service`).
    # We must patch the reference in the module that *uses* it, not the source module.
    with patch("program_risk_ai.api.main.inference_service", mock_service):
        app = create_api_app()
        with TestClient(app, raise_server_exceptions=True) as client:
            yield client


@pytest.fixture
def valid_payload():
    """A valid prediction request payload."""
    return {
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


# ── Health endpoint tests ─────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_returns_200(self, api_client):
        response = api_client.get("/health")
        assert response.status_code == 200

    def test_response_schema(self, api_client):
        response = api_client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data

    def test_status_is_ok(self, api_client):
        response = api_client.get("/health")
        assert response.json()["status"] == "ok"


# ── Predict endpoint tests ────────────────────────────────────────────────────

class TestPredictEndpoint:
    def test_valid_request_returns_200(self, api_client, valid_payload):
        response = api_client.post("/api/predict", json=valid_payload)
        assert response.status_code == 200

    def test_response_has_required_fields(self, api_client, valid_payload):
        response = api_client.post("/api/predict", json=valid_payload)
        data = response.json()
        required_fields = [
            "run_id", "cost_overrun_probability", "cost_overrun_label",
            "schedule_slip_days_pred", "risk_level",
            "top_features_clf", "top_features_reg",
            "model_version", "timestamp",
        ]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"

    def test_probability_is_in_range(self, api_client, valid_payload):
        response = api_client.post("/api/predict", json=valid_payload)
        prob = response.json()["cost_overrun_probability"]
        assert 0.0 <= prob <= 1.0

    def test_label_is_binary(self, api_client, valid_payload):
        response = api_client.post("/api/predict", json=valid_payload)
        label = response.json()["cost_overrun_label"]
        assert label in (0, 1)

    def test_risk_level_is_valid(self, api_client, valid_payload):
        response = api_client.post("/api/predict", json=valid_payload)
        risk_level = response.json()["risk_level"]
        assert risk_level in ("LOW", "MEDIUM", "HIGH", "CRITICAL")

    def test_invalid_cpi_rejected(self, api_client, valid_payload):
        """CPI below minimum (0.1) should be rejected with 422."""
        bad_payload = {**valid_payload, "cpi": -0.5}
        response = api_client.post("/api/predict", json=bad_payload)
        assert response.status_code == 422

    def test_invalid_program_type_rejected(self, api_client, valid_payload):
        """Unknown program_type should be rejected with 422."""
        bad_payload = {**valid_payload, "program_type": "UNKNOWN_TYPE"}
        response = api_client.post("/api/predict", json=bad_payload)
        assert response.status_code == 422

    def test_invalid_contractor_size_rejected(self, api_client, valid_payload):
        bad_payload = {**valid_payload, "contractor_size": "Mega"}
        response = api_client.post("/api/predict", json=bad_payload)
        assert response.status_code == 422

    def test_invalid_sentiment_out_of_range(self, api_client, valid_payload):
        """Sentiment score outside [-1, 1] should be rejected."""
        bad_payload = {**valid_payload, "sentiment_score": 2.5}
        response = api_client.post("/api/predict", json=bad_payload)
        assert response.status_code == 422

    def test_missing_required_field_uses_default(self, api_client, valid_payload):
        """
        Fields with defaults should not cause 422 when omitted.
        bac_millions has a default of 50.0.
        """
        payload_without_bac = {k: v for k, v in valid_payload.items() if k != "bac_millions"}
        response = api_client.post("/api/predict", json=payload_without_bac)
        # Should succeed because bac_millions has a default.
        assert response.status_code == 200

    def test_request_id_in_response_headers(self, api_client, valid_payload):
        """Every response should include X-Request-ID header."""
        response = api_client.post("/api/predict", json=valid_payload)
        assert "x-request-id" in response.headers or "X-Request-ID" in response.headers


# ── Rate limiter tests ────────────────────────────────────────────────────────

class TestSlidingWindowRateLimiter:
    def test_allows_requests_within_limit(self):
        limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=60)
        for _ in range(5):
            allowed, remaining = limiter.is_allowed("client-1")
            assert allowed

    def test_blocks_after_limit_exceeded(self):
        limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=60)
        for _ in range(3):
            limiter.is_allowed("client-2")
        allowed, remaining = limiter.is_allowed("client-2")
        assert not allowed
        assert remaining == 0

    def test_different_clients_independent(self):
        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
        # Exhaust client-A.
        limiter.is_allowed("client-A")
        limiter.is_allowed("client-A")
        blocked, _ = limiter.is_allowed("client-A")
        assert not blocked

        # client-B should still be allowed.
        allowed, _ = limiter.is_allowed("client-B")
        assert allowed

    def test_remaining_decrements(self):
        limiter = SlidingWindowRateLimiter(max_requests=10, window_seconds=60)
        _, r1 = limiter.is_allowed("client-C")
        _, r2 = limiter.is_allowed("client-C")
        assert r2 == r1 - 1

    def test_window_resets_after_expiry(self):
        """Requests older than window_seconds should be evicted."""
        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=1)
        limiter.is_allowed("client-D")
        limiter.is_allowed("client-D")
        blocked, _ = limiter.is_allowed("client-D")
        assert not blocked

        # Wait for window to expire.
        time.sleep(1.1)
        allowed, _ = limiter.is_allowed("client-D")
        assert allowed


# ── Pydantic schema tests ─────────────────────────────────────────────────────

class TestPredictionRequestSchema:
    def test_valid_request_parses(self, valid_payload):
        req = PredictionRequest(**valid_payload)
        assert req.cpi == 0.92
        assert req.program_type == "ISR"

    def test_default_values_applied(self):
        """Minimal request with only required fields should use defaults."""
        req = PredictionRequest()
        assert req.cpi == 1.0
        assert req.spi == 1.0
        assert req.bac_millions == 50.0
        assert req.program_type == "C2"

    def test_invalid_program_type_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            PredictionRequest(program_type="INVALID")

    def test_invalid_contractor_size_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            PredictionRequest(contractor_size="Giant")

    def test_cpi_below_minimum_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            PredictionRequest(cpi=0.0)

    def test_sentiment_above_maximum_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            PredictionRequest(sentiment_score=1.5)


# ── Risk level threshold tests ────────────────────────────────────────────────

class TestProbabilityToRiskLevel:
    @pytest.mark.parametrize("prob,expected", [
        (0.0, "LOW"),
        (0.15, "LOW"),
        (0.29, "LOW"),
        (0.30, "MEDIUM"),
        (0.45, "MEDIUM"),
        (0.54, "MEDIUM"),
        (0.55, "HIGH"),
        (0.70, "HIGH"),
        (0.74, "HIGH"),
        (0.75, "CRITICAL"),
        (0.99, "CRITICAL"),
        (1.0, "CRITICAL"),
    ])
    def test_thresholds(self, prob, expected):
        assert probability_to_risk_level(prob) == expected
