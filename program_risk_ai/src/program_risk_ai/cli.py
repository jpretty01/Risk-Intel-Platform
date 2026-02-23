"""
cli.py - Command-line interface for the Program Risk AI platform.

Provides commands for every stage of the ML pipeline:
    generate-data   Generate synthetic program data
    train           Train classification and regression models
    evaluate        Evaluate models and generate reports
    drift-report    Run drift detection and generate report
    serve-api       Start the FastAPI prediction API server
    serve-web       Start the web UI server

Usage:
    python -m program_risk_ai.cli <command> [options]
    or via the installed entry point:
    program-risk-ai <command> [options]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .logging_utils import setup_logging

logger = logging.getLogger(__name__)


# ── Subcommand implementations ────────────────────────────────────────────────

def cmd_generate_data(args: argparse.Namespace) -> int:
    """Generate synthetic program data."""
    setup_logging(level="DEBUG" if args.verbose else "INFO")
    logger.info("Starting data generation...")

    from .config import load_generator_config
    from .data.generator import generate_dataset
    from .data.features import engineer_features
    from .data.schema import build_schema, save_schema
    from .utils import ensure_dir

    gen_config = load_generator_config(Path(args.config) if args.config else None)

    # Override seed if provided.
    if args.seed is not None:
        gen_config.seed = args.seed

    logger.info(
        "Generating %d projects x %d weeks (seed=%d)...",
        gen_config.n_projects, gen_config.n_weeks, gen_config.seed,
    )

    df = generate_dataset(gen_config)
    logger.info("Raw dataset: %d rows, %d columns", len(df), len(df.columns))

    # Engineer features.
    df_features = engineer_features(df)
    logger.info("After feature engineering: %d columns", len(df_features.columns))

    # Save processed features.
    processed_dir = gen_config.output_dir.parent / "processed"
    ensure_dir(processed_dir)
    features_path = processed_dir / "features.parquet"
    df_features.to_parquet(features_path, index=False)
    logger.info("Saved features to: %s", features_path)

    # Save schema.
    schema = build_schema()
    schema_path = processed_dir / "schema.json"
    save_schema(schema, schema_path)
    logger.info("Saved schema to: %s", schema_path)

    print(f"\nData generation complete.")
    print(f"  Rows:     {len(df_features):,}")
    print(f"  Projects: {df_features['project_id'].nunique():,}")
    print(f"  Weeks:    {df_features['week_number'].max()}")
    print(f"  Output:   {features_path}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Train classification and regression models."""
    setup_logging(level="DEBUG" if args.verbose else "INFO")
    logger.info("Starting model training...")

    from .config import load_train_config, load_app_config
    from .models.train import run_training
    from .models.registry import ExperimentRegistry

    train_config = load_train_config(Path(args.config) if args.config else None)
    app_config = load_app_config()

    # Override processed_data_path if --data provided.
    if args.data:
        train_config = train_config.model_copy(
            update={"processed_data_path": Path(args.data)}
        )

    if not train_config.processed_data_path.exists():
        logger.error(
            "Data not found at %s. Run 'generate-data' first.",
            train_config.processed_data_path,
        )
        return 1

    # Run the full training pipeline.
    training_metadata = run_training(train_config)

    # Register run.
    registry = ExperimentRegistry(app_config.runs_dir)
    run_id = registry.log_run(
        run_type="train",
        config=train_config.model_dump() if hasattr(train_config, "model_dump") else {},
        metrics={
            "classification": training_metadata.get("clf_results", {}).get(
                training_metadata.get("best_clf_model", ""), {}
            ),
        },
        artifacts_dir=train_config.artifacts_dir,
    )
    logger.info("Run registered: %s", run_id)

    print(f"\nTraining complete.")
    print(f"  Run ID:    {run_id}")
    print(f"  Artifacts: {train_config.artifacts_dir}")
    print(f"  Best clf:  {training_metadata.get('best_clf_model', '--')}")
    print(f"  Best reg:  {training_metadata.get('best_reg_model', '--')}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Evaluate trained models and generate reports."""
    setup_logging(level="DEBUG" if args.verbose else "INFO")
    logger.info("Starting model evaluation...")

    from .config import load_train_config
    from .models.evaluate import run_evaluation
    from .models.explain import run_explainability

    train_config = load_train_config(Path(args.config) if args.config else None)

    if args.data:
        train_config = train_config.model_copy(
            update={"processed_data_path": Path(args.data)}
        )

    if not train_config.processed_data_path.exists():
        logger.error("Data not found at %s. Run 'generate-data' first.",
                     train_config.processed_data_path)
        return 1

    if not (train_config.artifacts_dir / "clf_model.pkl").exists():
        logger.error("Model artifacts not found at %s. Run 'train' first.",
                     train_config.artifacts_dir)
        return 1

    # Run evaluation.
    metrics = run_evaluation(train_config)

    # Run SHAP analysis.
    try:
        run_explainability(train_config)
    except Exception as e:
        logger.warning("SHAP analysis failed (non-critical): %s", e)

    print(f"\nEvaluation complete.")
    clf = metrics.get("classification", {})
    reg = metrics.get("regression", {})
    if clf:
        print(f"  ROC-AUC:  {clf.get('roc_auc', '--')}")
        print(f"  F1:       {clf.get('f1', '--')}")
        print(f"  PR-AUC:   {clf.get('pr_auc', '--')}")
    if reg:
        print(f"  MAE:      {reg.get('mae', '--')} days")
        print(f"  RMSE:     {reg.get('rmse', '--')} days")
        print(f"  R2:       {reg.get('r2', '--')}")
    print(f"  Reports:  {train_config.artifacts_dir}")
    return 0


def cmd_drift_report(args: argparse.Namespace) -> int:
    """Run drift detection and generate drift report."""
    setup_logging(level="DEBUG" if args.verbose else "INFO")
    logger.info("Starting drift detection...")

    from .config import load_generator_config, load_train_config, load_app_config
    from .data.features import load_processed
    from .data.split import get_split_dataframes, time_aware_split
    from .drift.drift import run_drift_detection
    from .drift.report import run_drift_report
    from .utils import ensure_dir

    train_config = load_train_config(Path(args.config) if args.config else None)
    gen_config = load_generator_config()
    app_config = load_app_config()

    output_dir = app_config.runs_dir / "drift"
    ensure_dir(output_dir)

    # Run drift detection.
    drift_results = run_drift_detection(train_config, gen_config, output_dir)

    # Load baseline and current data for distribution plots.
    data_path = train_config.processed_data_path
    if data_path.exists():
        df = load_processed(data_path)
        split = time_aware_split(df, train_config.split)
        train_df, _, _ = get_split_dataframes(df, split)

        drifted_path = gen_config.output_dir / "program_data_drifted.parquet"
        if drifted_path.exists():
            import pandas as pd
            current_df = pd.read_parquet(drifted_path)
        else:
            current_df = train_df  # Fallback: compare train to itself

        report_path = run_drift_report(drift_results, train_df, current_df, output_dir)
        print(f"\nDrift report generated: {report_path}")
    else:
        logger.warning("Dataset not found; skipping distribution plots.")

    summary = drift_results.get("summary", {})
    print(f"\nDrift Detection Summary:")
    print(f"  Features checked: {summary.get('n_features_checked', 0)}")
    print(f"  Major drift:      {summary.get('n_major_drift', 0)}")
    print(f"  Minor drift:      {summary.get('n_minor_drift', 0)}")
    print(f"  No drift:         {summary.get('n_no_drift', 0)}")
    print(f"  Output dir:       {output_dir}")
    return 0


def cmd_serve_api(args: argparse.Namespace) -> int:
    """Start the FastAPI prediction API server."""
    setup_logging(level="DEBUG" if args.verbose else "INFO")

    try:
        import uvicorn
    except ImportError:
        logger.error("uvicorn is required. Install with: pip install uvicorn")
        return 1

    host = args.host or "127.0.0.1"
    port = args.port or 8000
    reload = args.reload

    print(f"\nStarting API server at http://{host}:{port}")
    print(f"  API docs: http://{host}:{port}/docs")
    print(f"  Health:   http://{host}:{port}/health")
    print(f"  Press Ctrl+C to stop.\n")

    uvicorn.run(
        "program_risk_ai.api.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )
    return 0


def cmd_serve_web(args: argparse.Namespace) -> int:
    """Start the web UI server."""
    setup_logging(level="DEBUG" if args.verbose else "INFO")

    try:
        import uvicorn
    except ImportError:
        logger.error("uvicorn is required. Install with: pip install uvicorn")
        return 1

    host = args.host or "127.0.0.1"
    port = args.port or 8080
    reload = args.reload

    print(f"\nStarting Web UI at http://{host}:{port}")
    print(f"  API server should be running at http://localhost:8000")
    print(f"  Press Ctrl+C to stop.\n")

    uvicorn.run(
        "program_risk_ai.web.server:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )
    return 0


# ── Argument parser ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="program-risk-ai",
        description="Program Risk AI - AI-enabled program risk intelligence platform.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  generate-data   Generate synthetic program data
  train           Train classification and regression models
  evaluate        Evaluate models and generate reports
  drift-report    Run drift detection and generate drift report
  serve-api       Start the FastAPI prediction API (port 8000)
  serve-web       Start the web UI server (port 8080)

Example workflow:
  program-risk-ai generate-data
  program-risk-ai train
  program-risk-ai evaluate
  program-risk-ai drift-report
  program-risk-ai serve-api &
  program-risk-ai serve-web
        """,
    )

    # Global flags.
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    subparsers.required = True

    # generate-data
    p_gen = subparsers.add_parser("generate-data", help="Generate synthetic program data.")
    p_gen.add_argument("--config", help="Path to generator.yaml config file.")
    p_gen.add_argument("--seed", type=int, help="Random seed override.")
    p_gen.set_defaults(func=cmd_generate_data)

    # train
    p_train = subparsers.add_parser("train", help="Train models.")
    p_train.add_argument("--config", help="Path to train.yaml config file.")
    p_train.add_argument("--data", help="Path to features.parquet (overrides config).")
    p_train.set_defaults(func=cmd_train)

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate trained models.")
    p_eval.add_argument("--config", help="Path to train.yaml config file.")
    p_eval.add_argument("--data", help="Path to features.parquet (overrides config).")
    p_eval.set_defaults(func=cmd_evaluate)

    # drift-report
    p_drift = subparsers.add_parser("drift-report", help="Run drift detection.")
    p_drift.add_argument("--config", help="Path to train.yaml config file.")
    p_drift.set_defaults(func=cmd_drift_report)

    # serve-api
    p_api = subparsers.add_parser("serve-api", help="Start the prediction API server.")
    p_api.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_api.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_api.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode).")
    p_api.set_defaults(func=cmd_serve_api)

    # serve-web
    p_web = subparsers.add_parser("serve-web", help="Start the web UI server.")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_web.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    p_web.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode).")
    p_web.set_defaults(func=cmd_serve_web)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
