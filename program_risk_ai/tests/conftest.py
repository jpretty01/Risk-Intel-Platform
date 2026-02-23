"""
conftest.py - Shared pytest configuration and fixtures.

Registers the 'integration' marker so tests can be filtered with:
    pytest -m "not integration"   # fast unit tests only
    pytest -m integration         # slow end-to-end tests only
"""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "integration: marks tests as integration tests (slower, run full pipeline)",
    )
