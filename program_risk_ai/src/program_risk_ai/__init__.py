"""
Program Risk AI - AI-Enabled Program Risk Intelligence Platform.

This package provides end-to-end tooling for predicting cost overrun risk
and schedule slip risk on DoD-style acquisition programs using Earned Value
Management (EVM) metrics, risk register signals, staffing volatility, and
change request activity.

Modules:
    cli         - Command-line interface entry points
    config      - Configuration loading and validation
    logging_utils - Structured logging setup
    utils       - Shared utility functions
    data        - Synthetic data generation and feature engineering
    models      - Model training, evaluation, and explainability
    drift       - Distribution drift monitoring
    api         - FastAPI prediction service
    web         - Web UI server
"""

__version__ = "0.1.0"
__author__ = "Program Risk AI Team"
