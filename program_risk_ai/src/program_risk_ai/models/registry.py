"""
registry.py - Lightweight local experiment tracker and model registry.

Why this module exists:
    Without experiment tracking, it is impossible to reproduce results or
    compare model versions. This module implements a minimal but complete
    local tracker that records every run's metadata, config snapshot, data
    hash, and metrics in a structured directory under runs/.

    We deliberately avoid MLflow or similar tools to keep the system
    self-contained and runnable without any server infrastructure.

Design decisions:
    - Each run gets a unique run_id (8-char hex) and a timestamped directory.
    - The run directory contains: run_metadata.json, config_snapshot.yaml,
      and a symlink (or copy) of the metrics.json from the artifacts dir.
    - A runs/index.json file maintains a sorted list of all runs for the
      web UI's run history page.
    - The "latest" run is tracked in runs/latest.json for quick access
      by the API and web UI.
    - Git hash is included when available for full reproducibility.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..utils import (
    ensure_dir,
    generate_run_id,
    get_git_hash,
    hash_file,
    load_json,
    save_json,
    utc_now_iso,
)

logger = logging.getLogger(__name__)


class RunRecord:
    """
    Represents a single experiment run.

    Attributes:
        run_id: Unique 8-character identifier.
        run_type: Type of run (e.g., "training", "evaluation", "drift_report").
        started_at: ISO 8601 UTC timestamp when the run started.
        completed_at: ISO 8601 UTC timestamp when the run completed.
        git_hash: Short git commit hash, or None if unavailable.
        config_snapshot: Copy of the configuration used for this run.
        data_hash: Hash of the input data file.
        metrics: Dictionary of computed metrics.
        artifacts_dir: Path to the artifacts produced by this run.
        notes: Optional free-text notes about the run.
    """

    def __init__(
        self,
        run_id: str,
        run_type: str,
        config_snapshot: dict[str, Any],
        data_hash: str | None = None,
        notes: str = "",
    ) -> None:
        self.run_id = run_id
        self.run_type = run_type
        self.started_at = utc_now_iso()
        self.completed_at: str | None = None
        self.git_hash = get_git_hash()
        self.config_snapshot = config_snapshot
        self.data_hash = data_hash
        self.metrics: dict[str, Any] = {}
        self.notes = notes
        self.status = "running"

    def complete(self, metrics: dict[str, Any] | None = None) -> None:
        """Mark the run as completed and record final metrics."""
        self.completed_at = utc_now_iso()
        self.status = "completed"
        if metrics:
            self.metrics = metrics

    def fail(self, error: str) -> None:
        """Mark the run as failed with an error message."""
        self.completed_at = utc_now_iso()
        self.status = "failed"
        self.metrics["error"] = error

    def to_dict(self) -> dict[str, Any]:
        """Serialize the run record to a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "run_type": self.run_type,
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "git_hash": self.git_hash,
            "data_hash": self.data_hash,
            "metrics": self.metrics,
            "notes": self.notes,
            # Config snapshot is stored separately to keep this dict compact.
        }


class ExperimentRegistry:
    """
    Manages the local experiment run registry.

    Directory structure under runs_dir:
        runs/
            index.json          - List of all run summaries
            latest.json         - Most recent run metadata
            {run_id}/
                run_metadata.json   - Full run record
                config_snapshot.json - Config used for this run
                metrics.json        - Metrics (copied from artifacts)
    """

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir
        ensure_dir(runs_dir)
        self._index_path = runs_dir / "index.json"
        self._latest_path = runs_dir / "latest.json"

    def start_run(
        self,
        run_type: str,
        config: Any,
        data_path: Path | None = None,
        notes: str = "",
    ) -> RunRecord:
        """
        Start a new experiment run and create its directory.

        Args:
            run_type: Type of run ("training", "evaluation", "drift_report").
            config: Configuration object (will be serialized to JSON).
            data_path: Optional path to input data file for hashing.
            notes: Optional notes about this run.

        Returns:
            RunRecord instance. Call record.complete() when the run finishes.
        """
        run_id = generate_run_id()

        # Serialize config to a JSON-compatible dict.
        config_snapshot = _serialize_config(config)

        # Hash the data file if provided.
        data_hash = None
        if data_path and data_path.exists():
            try:
                data_hash = hash_file(data_path)[:16]
            except Exception as e:
                logger.warning("Could not hash data file: %s", e)

        record = RunRecord(
            run_id=run_id,
            run_type=run_type,
            config_snapshot=config_snapshot,
            data_hash=data_hash,
            notes=notes,
        )

        # Create run directory.
        run_dir = self.runs_dir / run_id
        ensure_dir(run_dir)

        # Save initial metadata.
        save_json(record.to_dict(), run_dir / "run_metadata.json")
        save_json(config_snapshot, run_dir / "config_snapshot.json")

        logger.info("Started run %s (type=%s)", run_id, run_type)
        return record

    def complete_run(
        self,
        record: RunRecord,
        metrics: dict[str, Any] | None = None,
        artifacts_dir: Path | None = None,
    ) -> None:
        """
        Complete a run, save final metadata, and update the index.

        Args:
            record: RunRecord to complete.
            metrics: Final metrics to record.
            artifacts_dir: Optional directory to copy metrics.json from.
        """
        record.complete(metrics)

        run_dir = self.runs_dir / record.run_id

        # Copy metrics.json from artifacts if available.
        if artifacts_dir and (artifacts_dir / "metrics.json").exists():
            shutil.copy2(artifacts_dir / "metrics.json", run_dir / "metrics.json")

        # Save final metadata.
        save_json(record.to_dict(), run_dir / "run_metadata.json")

        # Update the index.
        self._update_index(record)

        # Update latest.json.
        save_json(record.to_dict(), self._latest_path)

        logger.info(
            "Completed run %s (status=%s, duration=%s)",
            record.run_id,
            record.status,
            _compute_duration(record.started_at, record.completed_at),
        )

    def fail_run(self, record: RunRecord, error: str) -> None:
        """
        Mark a run as failed and update the registry.

        Args:
            record: RunRecord to fail.
            error: Error message.
        """
        record.fail(error)
        run_dir = self.runs_dir / record.run_id
        save_json(record.to_dict(), run_dir / "run_metadata.json")
        self._update_index(record)
        logger.error("Run %s failed: %s", record.run_id, error)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """
        Load a run record by ID.

        Args:
            run_id: Run identifier.

        Returns:
            Run metadata dict, or None if not found.
        """
        run_dir = self.runs_dir / run_id
        metadata_path = run_dir / "run_metadata.json"
        if not metadata_path.exists():
            return None
        return load_json(metadata_path)

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """
        List recent runs from the index.

        Args:
            limit: Maximum number of runs to return.

        Returns:
            List of run summary dicts, most recent first.
        """
        if not self._index_path.exists():
            return []
        index = load_json(self._index_path)
        runs = index.get("runs", [])
        # Sort by started_at descending.
        runs.sort(key=lambda r: r.get("started_at", ""), reverse=True)
        return runs[:limit]

    def get_latest_run(self) -> dict[str, Any] | None:
        """
        Get the most recent run record.

        Returns:
            Latest run metadata dict, or None if no runs exist.
        """
        if not self._latest_path.exists():
            return None
        return load_json(self._latest_path)

    def log_run(
        self,
        run_type: str,
        config: Any,
        metrics: dict[str, Any] | None = None,
        artifacts_dir: Path | None = None,
        notes: str = "",
    ) -> str:
        """
        Convenience method: start a run, immediately complete it, and return the run_id.

        Useful for post-hoc registration where the run has already finished.

        Args:
            run_type: Type of run ("train", "evaluate", "drift_report").
            config: Configuration object.
            metrics: Final metrics dict.
            artifacts_dir: Optional artifacts directory.
            notes: Optional notes.

        Returns:
            The run_id string.
        """
        record = self.start_run(run_type=run_type, config=config, notes=notes)
        self.complete_run(record, metrics=metrics, artifacts_dir=artifacts_dir)
        return record.run_id

    def generate_model_card(
        self,
        run_id: str,
        output_dir: Path | None = None,
    ) -> Path:
        """
        Generate a model card markdown file for a given run.

        Args:
            run_id: The run ID to generate a card for.
            output_dir: Directory to write the card. Defaults to the run directory.

        Returns:
            Path to the generated model card file.
        """
        run_data = self.get_run(run_id)
        if run_data is None:
            raise FileNotFoundError(f"Run not found: {run_id}")

        output_dir = output_dir or (self.runs_dir / run_id)
        ensure_dir(output_dir)
        output_path = output_dir / f"model_card_{run_id}.md"

        metrics = run_data.get("metrics", {})
        clf_metrics = metrics.get("classification", {})
        reg_metrics = metrics.get("regression", {})
        config_snapshot = run_data.get("config_snapshot", {})

        generate_model_card(
            training_metadata=run_data,
            clf_metrics=clf_metrics,
            reg_metrics=reg_metrics,
            output_path=output_path,
            config_snapshot=config_snapshot,
        )
        return output_path

    def _update_index(self, record: RunRecord) -> None:
        """Update the runs/index.json with the new run summary."""
        if self._index_path.exists():
            index = load_json(self._index_path)
        else:
            index = {"runs": []}

        # Remove any existing entry for this run_id (in case of re-runs).
        index["runs"] = [r for r in index["runs"] if r.get("run_id") != record.run_id]

        # Add the new summary.
        index["runs"].append(record.to_dict())

        save_json(index, self._index_path)


def _serialize_config(config: Any) -> dict[str, Any]:
    """
    Serialize a Pydantic config object to a JSON-compatible dict.

    Handles Path objects and nested Pydantic models.
    """
    try:
        # Pydantic v2 models have model_dump().
        if hasattr(config, "model_dump"):
            raw = config.model_dump()
        elif hasattr(config, "dict"):
            raw = config.dict()
        else:
            raw = vars(config)
    except Exception:
        raw = {}

    # Convert Path objects to strings for JSON serialization.
    return json.loads(json.dumps(raw, default=str))


def _compute_duration(started_at: str, completed_at: str | None) -> str:
    """Compute human-readable duration between two ISO timestamps."""
    if not completed_at:
        return "unknown"
    try:
        start = datetime.fromisoformat(started_at)
        end = datetime.fromisoformat(completed_at)
        delta = end - start
        total_seconds = int(delta.total_seconds())
        if total_seconds < 60:
            return f"{total_seconds}s"
        minutes = total_seconds // 60
        seconds = total_seconds % 60
        return f"{minutes}m {seconds}s"
    except Exception:
        return "unknown"


def generate_model_card(
    training_metadata: dict[str, Any],
    clf_metrics: dict[str, Any],
    reg_metrics: dict[str, Any],
    output_path: Path,
    config_snapshot: dict[str, Any] | None = None,
) -> None:
    """
    Generate a MODEL_CARD.md from training and evaluation metadata.

    Model cards are a governance artifact that document:
    - What the model does and what it is intended for
    - Training data characteristics
    - Performance metrics
    - Known limitations and biases
    - Usage guidelines

    Args:
        training_metadata: Dict from the training pipeline.
        clf_metrics: Classification evaluation metrics.
        reg_metrics: Regression evaluation metrics.
        output_path: Path to write the Markdown model card.
        config_snapshot: Optional config dict to include.
    """
    ensure_dir(output_path.parent)

    now = utc_now_iso()
    clf_model_name = training_metadata.get("best_clf_model", "unknown")
    reg_model_name = training_metadata.get("best_reg_model", "unknown")
    n_train = training_metadata.get("n_train", "unknown")
    n_test = training_metadata.get("n_test", "unknown")
    n_features = training_metadata.get("n_features", "unknown")

    lines = [
        "# Model Card: Program Risk AI",
        "",
        f"**Generated**: {now}",
        f"**Model Version**: 1.0.0",
        f"**Training Completed**: {training_metadata.get('training_completed_at', 'unknown')}",
        "",
        "---",
        "",
        "## Model Overview",
        "",
        "This model card documents two machine learning models trained to predict",
        "program risk on DoD-style acquisition programs:",
        "",
        "1. **Cost Overrun Classifier**: Predicts the probability that a program will",
        "   exceed its Budget at Completion (BAC). Binary classification.",
        "",
        "2. **Schedule Slip Regressor**: Predicts the number of days a program is",
        "   projected to slip past its planned completion date. Regression.",
        "",
        "## Intended Use",
        "",
        "- **Primary use**: Program risk monitoring dashboards for program managers",
        "  and acquisition officials.",
        "- **Secondary use**: Early warning system for programs at risk of Nunn-McCurdy",
        "  breaches or schedule delays.",
        "- **Out-of-scope**: This model is not intended for automated decision-making",
        "  without human review. All predictions should be reviewed by qualified",
        "  program management professionals.",
        "",
        "## Training Data",
        "",
        f"- **Data type**: Synthetic program control data (EVM metrics, risk register,",
        f"  change control, staffing indicators)",
        f"- **Training samples**: {n_train:,}" if isinstance(n_train, int) else f"- **Training samples**: {n_train}",
        f"- **Test samples**: {n_test:,}" if isinstance(n_test, int) else f"- **Test samples**: {n_test}",
        f"- **Feature count**: {n_features}",
        f"- **Split strategy**: Time-aware per-project split (train/val/test = 60/20/20)",
        "",
        "## Model Architecture",
        "",
        f"- **Classification model**: {clf_model_name}",
        f"- **Regression model**: {reg_model_name}",
        "- **Preprocessing**: Median imputation + StandardScaler (numeric),",
        "  mode imputation + OneHotEncoder (categorical)",
        "- **Hyperparameter tuning**: RandomizedSearchCV with 3-fold CV",
        "",
        "## Performance Metrics",
        "",
        "### Cost Overrun Classification",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    for k, v in clf_metrics.items():
        lines.append(f"| {k} | {v} |")

    lines += [
        "",
        "### Schedule Slip Regression",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    for k, v in reg_metrics.items():
        lines.append(f"| {k} | {v} |")

    lines += [
        "",
        "## Explainability",
        "",
        "SHAP (SHapley Additive exPlanations) values are computed for all predictions.",
        "Key features driving cost overrun predictions include:",
        "- CPI (Cost Performance Index): Primary driver",
        "- SPI (Schedule Performance Index): Secondary driver",
        "- avg_risk_score: Risk register health signal",
        "- scope_change_index: Change control pressure",
        "- skill_gap_index: Staffing health signal",
        "",
        "## Known Limitations",
        "",
        "1. **Synthetic data**: The model is trained on synthetic data that approximates",
        "   but does not perfectly replicate real DoD program dynamics.",
        "2. **Temporal scope**: The model is trained on weekly reporting periods.",
        "   Performance may degrade for programs with different reporting cadences.",
        "3. **Program type coverage**: Performance varies by program type.",
        "   See slice evaluation in the error analysis report.",
        "4. **Label noise**: Ground truth labels include intentional noise to simulate",
        "   real-world uncertainty. Perfect accuracy is not achievable by design.",
        "",
        "## Ethical Considerations",
        "",
        "- This model should not be used to make personnel decisions.",
        "- Predictions should always be accompanied by SHAP explanations.",
        "- Model performance should be monitored for drift over time.",
        "- Slice evaluation should be reviewed to ensure equitable performance",
        "  across contractor sizes and program types.",
        "",
        "## Governance",
        "",
        "- **Data schema**: See DATA_SCHEMA.json in the data/raw/ directory.",
        "- **Run logs**: See runs/ directory for full experiment history.",
        "- **Drift monitoring**: Run `python -m program_risk_ai.cli drift-report`",
        "  to generate a current drift assessment.",
        "",
        "---",
        "",
        "*This model card was automatically generated by the Program Risk AI training pipeline.*",
        "",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info("Saved model card: %s", output_path)
