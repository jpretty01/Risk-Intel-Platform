"""
evaluate.py - Model evaluation, slice analysis, and error analysis.

Why this module exists:
    A single aggregate metric like ROC-AUC can hide serious failures on
    specific subgroups. This module computes comprehensive metrics including
    slice-based evaluation (by program type, contractor size, risk category)
    and identifies specific failure modes (high-confidence false positives
    and false negatives) to support responsible AI deployment.

Design decisions:
    - All plots are saved to disk as PNG files rather than displayed interactively.
      This makes evaluation reproducible and embeddable in reports.
    - Matplotlib is used with the 'Agg' backend so plots can be generated in
      headless environments (CI, servers) without a display.
    - The error analysis report is written as Markdown for easy review in
      any text editor or rendered in the web UI.
    - Slice evaluation uses the same test set as aggregate evaluation to
      ensure comparability. We do not re-split for slices.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Must be set before importing pyplot for headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from ..utils import ensure_dir, format_metric, save_json

logger = logging.getLogger(__name__)

# Use a consistent style for all plots.
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


# ── Classification evaluation ─────────────────────────────────────────────────

def evaluate_classification(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    artifacts_dir: Path,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Compute comprehensive classification evaluation metrics and save plots.

    Metrics computed:
        - ROC-AUC: Area under the ROC curve. Primary ranking metric.
        - PR-AUC: Area under the Precision-Recall curve. Better for imbalanced data.
        - Precision, Recall, F1: At the specified threshold.
        - Brier Score: Measures probability calibration quality.
        - Calibration curve: Visual check of probability reliability.

    Plots saved:
        - roc_curve.png
        - confusion_matrix.png
        - calibration_curve.png

    Args:
        y_true: Ground truth binary labels.
        y_pred_proba: Predicted probabilities for the positive class.
        artifacts_dir: Directory to save plots and metrics.
        threshold: Decision threshold for binary predictions.

    Returns:
        Dictionary of all computed metrics.
    """
    ensure_dir(artifacts_dir)

    y_pred = (y_pred_proba >= threshold).astype(int)

    # ── Scalar metrics ────────────────────────────────────────────────────────
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    pr_auc = average_precision_score(y_true, y_pred_proba)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    brier = brier_score_loss(y_true, y_pred_proba)

    metrics = {
        "roc_auc": format_metric(roc_auc),
        "pr_auc": format_metric(pr_auc),
        "precision": format_metric(precision),
        "recall": format_metric(recall),
        "f1": format_metric(f1),
        "brier_score": format_metric(brier),
        "threshold": threshold,
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "n_negative": int((1 - y_true).sum()),
        "prevalence": format_metric(float(y_true.mean())),
    }

    logger.info(
        "Classification metrics: ROC-AUC=%.4f, PR-AUC=%.4f, F1=%.4f, Brier=%.4f",
        roc_auc, pr_auc, f1, brier,
    )

    # ── ROC curve plot ────────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve - Cost Overrun Classification")
    ax.legend(loc="lower right")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    fig.tight_layout()
    fig.savefig(artifacts_dir / "roc_curve.png", dpi=120)
    plt.close(fig)
    logger.info("Saved roc_curve.png")

    # ── Confusion matrix plot ─────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Overrun", "Overrun"],
    )
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix - Cost Overrun Classification")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)
    logger.info("Saved confusion_matrix.png")

    # ── Calibration curve plot ────────────────────────────────────────────────
    # A well-calibrated model's calibration curve should lie close to the
    # diagonal. Deviations indicate over- or under-confidence.
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_pred_proba, n_bins=10, strategy="uniform"
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        mean_predicted_value, fraction_of_positives,
        "s-", label="Model Calibration", lw=2,
    )
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curve - Cost Overrun Probability")
    ax.legend()
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    fig.tight_layout()
    fig.savefig(artifacts_dir / "calibration_curve.png", dpi=120)
    plt.close(fig)
    logger.info("Saved calibration_curve.png")

    return metrics


# ── Regression evaluation ─────────────────────────────────────────────────────

def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """
    Compute comprehensive regression evaluation metrics and save plots.

    Metrics computed:
        - MAE: Mean Absolute Error. Interpretable in days.
        - RMSE: Root Mean Squared Error. Penalizes large errors more.
        - R2: Coefficient of determination. Fraction of variance explained.
        - Quantile errors: 50th, 75th, 90th percentile of absolute errors.

    Plots saved:
        - residual_plot.png
        - prediction_vs_actual.png
        - residual_distribution.png

    Args:
        y_true: Ground truth schedule slip days.
        y_pred: Predicted schedule slip days.
        artifacts_dir: Directory to save plots and metrics.

    Returns:
        Dictionary of all computed metrics.
    """
    ensure_dir(artifacts_dir)

    residuals = y_true - y_pred
    abs_errors = np.abs(residuals)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)

    metrics = {
        "mae": format_metric(mae),
        "rmse": format_metric(rmse),
        "r2": format_metric(r2),
        "median_absolute_error": format_metric(float(np.median(abs_errors))),
        "p75_absolute_error": format_metric(float(np.percentile(abs_errors, 75))),
        "p90_absolute_error": format_metric(float(np.percentile(abs_errors, 90))),
        "mean_residual": format_metric(float(residuals.mean())),
        "std_residual": format_metric(float(residuals.std())),
        "n_samples": int(len(y_true)),
    }

    logger.info(
        "Regression metrics: MAE=%.4f days, RMSE=%.4f days, R2=%.4f",
        mae, rmse, r2,
    )

    # ── Residual plot ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred, residuals, alpha=0.3, s=10, color="steelblue")
    ax.axhline(0, color="red", linestyle="--", lw=1.5)
    ax.set_xlabel("Predicted Schedule Slip (days)")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title("Residual Plot - Schedule Slip Regression")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "residual_plot.png", dpi=120)
    plt.close(fig)
    logger.info("Saved residual_plot.png")

    # ── Prediction vs Actual plot ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="steelblue")
    lim = max(y_true.max(), y_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect Prediction")
    ax.set_xlabel("Actual Schedule Slip (days)")
    ax.set_ylabel("Predicted Schedule Slip (days)")
    ax.set_title("Predicted vs Actual - Schedule Slip")
    ax.legend()
    fig.tight_layout()
    fig.savefig(artifacts_dir / "prediction_vs_actual.png", dpi=120)
    plt.close(fig)
    logger.info("Saved prediction_vs_actual.png")

    # ── Residual distribution ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", lw=1.5)
    ax.set_xlabel("Residual (days)")
    ax.set_ylabel("Count")
    ax.set_title("Residual Distribution - Schedule Slip Regression")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "residual_distribution.png", dpi=120)
    plt.close(fig)
    logger.info("Saved residual_distribution.png")

    return metrics


# ── Slice-based evaluation ────────────────────────────────────────────────────

def evaluate_slices(
    df_test: pd.DataFrame,
    y_pred_proba: np.ndarray,
    y_pred_reg: np.ndarray,
    clf_target: str,
    reg_target: str,
    slice_columns: list[str],
) -> dict[str, Any]:
    """
    Compute evaluation metrics broken down by categorical slice columns.

    This identifies whether the model performs consistently across different
    program types, contractor sizes, and risk categories. Disparate performance
    across slices can indicate bias or data quality issues.

    Args:
        df_test: Test DataFrame with metadata columns.
        y_pred_proba: Classification probabilities.
        y_pred_reg: Regression predictions.
        clf_target: Classification target column name.
        reg_target: Regression target column name.
        slice_columns: List of categorical columns to slice by.

    Returns:
        Dictionary mapping slice column -> slice value -> metrics.
    """
    results: dict[str, Any] = {}

    for col in slice_columns:
        if col not in df_test.columns:
            logger.warning("Slice column '%s' not found in test data. Skipping.", col)
            continue

        col_results: dict[str, Any] = {}
        for value in sorted(df_test[col].unique()):
            mask = df_test[col] == value
            n = mask.sum()
            if n < 10:
                # Too few samples for reliable metrics.
                col_results[str(value)] = {"n_samples": int(n), "note": "insufficient_samples"}
                continue

            y_true_clf = df_test.loc[mask, clf_target].values
            y_true_reg = df_test.loc[mask, reg_target].values
            y_proba_slice = y_pred_proba[mask.values]
            y_reg_slice = y_pred_reg[mask.values]

            slice_metrics: dict[str, Any] = {"n_samples": int(n)}

            # Classification metrics for this slice.
            if y_true_clf.sum() > 0 and (1 - y_true_clf).sum() > 0:
                slice_metrics["roc_auc"] = format_metric(
                    roc_auc_score(y_true_clf, y_proba_slice)
                )
                slice_metrics["pr_auc"] = format_metric(
                    average_precision_score(y_true_clf, y_proba_slice)
                )
                y_pred_binary = (y_proba_slice >= 0.5).astype(int)
                slice_metrics["f1"] = format_metric(
                    f1_score(y_true_clf, y_pred_binary, zero_division=0)
                )
                slice_metrics["prevalence"] = format_metric(float(y_true_clf.mean()))

            # Regression metrics for this slice.
            slice_metrics["mae"] = format_metric(mean_absolute_error(y_true_reg, y_reg_slice))
            slice_metrics["r2"] = format_metric(r2_score(y_true_reg, y_reg_slice))

            col_results[str(value)] = slice_metrics

        results[col] = col_results
        logger.info("Slice evaluation complete for column: %s", col)

    return results


# ── Error analysis ────────────────────────────────────────────────────────────

def identify_failure_modes(
    df_test: pd.DataFrame,
    y_pred_proba: np.ndarray,
    clf_target: str,
    top_n: int = 20,
) -> dict[str, Any]:
    """
    Identify the highest-confidence false positives and false negatives.

    High-confidence errors are the most actionable failure modes because
    they represent cases where the model was most "wrong" and most confident.
    Understanding these cases helps identify systematic data quality issues
    or gaps in the feature set.

    Args:
        df_test: Test DataFrame.
        y_pred_proba: Predicted probabilities.
        clf_target: Classification target column name.
        top_n: Number of top failure cases to return.

    Returns:
        Dictionary with 'false_positives' and 'false_negatives' DataFrames
        serialized as records.
    """
    df_analysis = df_test.copy()
    df_analysis["pred_proba"] = y_pred_proba
    df_analysis["pred_label"] = (y_pred_proba >= 0.5).astype(int)
    df_analysis["true_label"] = df_test[clf_target].values

    # False positives: predicted overrun (1) but actually no overrun (0).
    # Sort by predicted probability descending to find highest-confidence FPs.
    fp_mask = (df_analysis["pred_label"] == 1) & (df_analysis["true_label"] == 0)
    fp_df = (
        df_analysis[fp_mask]
        .sort_values("pred_proba", ascending=False)
        .head(top_n)
    )

    # False negatives: predicted no overrun (0) but actually overrun (1).
    # Sort by predicted probability ascending to find highest-confidence FNs.
    fn_mask = (df_analysis["pred_label"] == 0) & (df_analysis["true_label"] == 1)
    fn_df = (
        df_analysis[fn_mask]
        .sort_values("pred_proba", ascending=True)
        .head(top_n)
    )

    # Select columns for the report.
    report_cols = [
        "project_id", "week_number", "program_type", "contractor_size",
        "cpi", "spi", "avg_risk_score", "pred_proba", "true_label",
    ]
    report_cols = [c for c in report_cols if c in df_analysis.columns]

    return {
        "false_positives": fp_df[report_cols].to_dict(orient="records"),
        "false_negatives": fn_df[report_cols].to_dict(orient="records"),
        "n_false_positives": int(fp_mask.sum()),
        "n_false_negatives": int(fn_mask.sum()),
        "n_true_positives": int(
            ((df_analysis["pred_label"] == 1) & (df_analysis["true_label"] == 1)).sum()
        ),
        "n_true_negatives": int(
            ((df_analysis["pred_label"] == 0) & (df_analysis["true_label"] == 0)).sum()
        ),
    }


def write_error_analysis_report(
    clf_metrics: dict[str, Any],
    reg_metrics: dict[str, Any],
    slice_results: dict[str, Any],
    failure_modes: dict[str, Any],
    output_path: Path,
) -> None:
    """
    Write a Markdown error analysis report.

    Args:
        clf_metrics: Classification evaluation metrics.
        reg_metrics: Regression evaluation metrics.
        slice_results: Slice-based evaluation results.
        failure_modes: Identified failure modes.
        output_path: Path to write the Markdown report.
    """
    ensure_dir(output_path.parent)

    lines = [
        "# Error Analysis Report",
        "",
        f"Generated: {__import__('datetime').datetime.utcnow().isoformat()}Z",
        "",
        "---",
        "",
        "## 1. Classification Performance (Cost Overrun)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    for k, v in clf_metrics.items():
        lines.append(f"| {k} | {v} |")

    lines += [
        "",
        "## 2. Regression Performance (Schedule Slip Days)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    for k, v in reg_metrics.items():
        lines.append(f"| {k} | {v} |")

    lines += [
        "",
        "## 3. Slice-Based Evaluation",
        "",
        "Performance metrics broken down by program type, contractor size, and risk category.",
        "",
    ]

    for col, col_results in slice_results.items():
        lines.append(f"### {col}")
        lines.append("")
        lines.append("| Slice | N | ROC-AUC | F1 | MAE (days) |")
        lines.append("|-------|---|---------|-----|------------|")
        for value, metrics in col_results.items():
            if "note" in metrics:
                lines.append(f"| {value} | {metrics['n_samples']} | - | - | - |")
            else:
                roc = metrics.get("roc_auc", "N/A")
                f1 = metrics.get("f1", "N/A")
                mae = metrics.get("mae", "N/A")
                lines.append(
                    f"| {value} | {metrics['n_samples']} | {roc} | {f1} | {mae} |"
                )
        lines.append("")

    lines += [
        "## 4. Failure Mode Analysis",
        "",
        f"- **Total False Positives**: {failure_modes.get('n_false_positives', 'N/A')}",
        f"- **Total False Negatives**: {failure_modes.get('n_false_negatives', 'N/A')}",
        f"- **Total True Positives**: {failure_modes.get('n_true_positives', 'N/A')}",
        f"- **Total True Negatives**: {failure_modes.get('n_true_negatives', 'N/A')}",
        "",
        "### Top False Positives (Highest Confidence)",
        "",
        "These are cases where the model predicted cost overrun with high confidence",
        "but the program was actually on budget.",
        "",
        "| Project | Week | Program Type | CPI | SPI | Pred Prob |",
        "|---------|------|--------------|-----|-----|-----------|",
    ]

    for row in failure_modes.get("false_positives", [])[:10]:
        lines.append(
            f"| {row.get('project_id', '')} | {row.get('week_number', '')} | "
            f"{row.get('program_type', '')} | {row.get('cpi', ''):.3f} | "
            f"{row.get('spi', ''):.3f} | {row.get('pred_proba', ''):.3f} |"
        )

    lines += [
        "",
        "### Top False Negatives (Highest Confidence)",
        "",
        "These are cases where the model predicted no overrun with high confidence",
        "but the program actually overran its budget.",
        "",
        "| Project | Week | Program Type | CPI | SPI | Pred Prob |",
        "|---------|------|--------------|-----|-----|-----------|",
    ]

    for row in failure_modes.get("false_negatives", [])[:10]:
        lines.append(
            f"| {row.get('project_id', '')} | {row.get('week_number', '')} | "
            f"{row.get('program_type', '')} | {row.get('cpi', ''):.3f} | "
            f"{row.get('spi', ''):.3f} | {row.get('pred_proba', ''):.3f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 5. Recommendations",
        "",
        "Based on the error analysis above:",
        "",
        "1. Review false positive cases for patterns in program type or contractor size.",
        "2. Investigate false negative cases for missing feature signals.",
        "3. Monitor calibration curve for probability reliability.",
        "4. Consider threshold adjustment if recall is more important than precision.",
        "",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info("Saved error analysis report: %s", output_path)


# ── Main evaluation entry point ───────────────────────────────────────────────

def run_evaluation(
    config: Any,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Execute the full evaluation pipeline on the test set.

    Args:
        config: TrainConfig instance.
        artifacts_dir: Override artifacts directory (uses config default if None).

    Returns:
        Dictionary of all evaluation results.
    """
    from ..data.features import load_processed
    from ..data.split import get_split_dataframes, time_aware_split
    from .train import load_artifacts

    artifacts_dir = artifacts_dir or config.artifacts_dir
    ensure_dir(artifacts_dir)

    logger.info("Starting evaluation pipeline...")

    # Load data and recreate the same split used during training.
    df = load_processed(config.processed_data_path)
    split = time_aware_split(df, config.split)
    _, _, test_df = get_split_dataframes(df, split)

    logger.info("Test set size: %d rows", len(test_df))

    # Load trained artifacts.
    artifacts = load_artifacts(artifacts_dir)
    preprocessor = artifacts["preprocessor"]
    clf_model = artifacts["clf_model"]
    reg_model = artifacts["reg_model"]

    # Determine feature columns (same logic as training).
    all_available = set(df.columns)
    numeric_features = [f for f in config.numeric_features if f in all_available]
    categorical_features = [f for f in config.categorical_features if f in all_available]
    engineered_numeric = [
        c for c in df.columns
        if any(c.startswith(p) for p in [
            "cpi_lag", "spi_lag", "avg_risk_score_lag",
            "cpi_roll", "spi_roll", "cpi_trend", "spi_trend",
            "cpi_spi_composite", "risk_net_change", "risk_cumulative_pressure",
        ])
    ]
    numeric_features = list(dict.fromkeys(numeric_features + engineered_numeric))

    X_test_raw = test_df[numeric_features + categorical_features]
    X_test = preprocessor.transform(X_test_raw)

    clf_target = config.classification.target
    reg_target = config.regression.target

    y_true_clf = test_df[clf_target].values
    y_true_reg = test_df[reg_target].values

    # Generate predictions.
    y_pred_proba = clf_model.predict_proba(X_test)[:, 1]
    y_pred_reg = reg_model.predict(X_test)

    # Evaluate.
    clf_metrics = evaluate_classification(y_true_clf, y_pred_proba, artifacts_dir)
    reg_metrics = evaluate_regression(y_true_reg, y_pred_reg, artifacts_dir)

    # Slice evaluation.
    slice_columns = ["program_type", "contractor_size", "top_risk_category"]
    slice_results = evaluate_slices(
        test_df, y_pred_proba, y_pred_reg,
        clf_target, reg_target, slice_columns,
    )

    # Error analysis.
    failure_modes = identify_failure_modes(test_df, y_pred_proba, clf_target)

    # Write error analysis report.
    report_path = artifacts_dir / "error_analysis_report.md"
    write_error_analysis_report(
        clf_metrics, reg_metrics, slice_results, failure_modes, report_path
    )

    # Combine all metrics.
    all_metrics = {
        "classification": clf_metrics,
        "regression": reg_metrics,
        "slices": slice_results,
        "failure_modes": {
            "n_false_positives": failure_modes["n_false_positives"],
            "n_false_negatives": failure_modes["n_false_negatives"],
            "n_true_positives": failure_modes["n_true_positives"],
            "n_true_negatives": failure_modes["n_true_negatives"],
        },
    }

    # Save combined metrics JSON.
    save_json(all_metrics, artifacts_dir / "metrics.json")
    logger.info("Saved metrics.json")

    logger.info("Evaluation pipeline complete.")
    return all_metrics
