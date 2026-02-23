"""
report.py - Drift report generation: Markdown + plots.

Why this module exists:
    Raw drift metrics (PSI values, KL divergences) are not immediately
    actionable for program managers. This module transforms those metrics
    into a readable Markdown report with visualizations that clearly
    communicate which features have drifted and by how much.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..utils import ensure_dir, utc_now_iso

logger = logging.getLogger(__name__)

plt.style.use("seaborn-v0_8-whitegrid")

# PSI color thresholds for plots.
PSI_COLORS = {
    "no_drift": "#2ecc71",      # Green
    "minor_drift": "#f39c12",   # Orange
    "major_drift": "#e74c3c",   # Red
    "insufficient_data": "#95a5a6",  # Gray
    "insufficient_variance": "#95a5a6",
}


def save_psi_bar_chart(
    drift_results: dict[str, Any],
    output_path: Path,
    top_n: int = 20,
) -> None:
    """
    Save a horizontal bar chart of PSI values for numeric features.

    Bars are color-coded by drift severity:
        Green  = no drift (PSI < 0.10)
        Orange = minor drift (0.10 <= PSI < 0.20)
        Red    = major drift (PSI >= 0.20)

    Args:
        drift_results: Output from compute_feature_drift_summary.
        output_path: Path to save the PNG.
        top_n: Maximum number of features to show (sorted by PSI descending).
    """
    ensure_dir(output_path.parent)

    numeric_results = drift_results.get("numeric", {})
    if not numeric_results:
        logger.warning("No numeric drift results to plot.")
        return

    # Extract feature names and PSI values.
    features = []
    psi_values = []
    interpretations = []

    for feat, result in numeric_results.items():
        psi_info = result.get("psi", {})
        psi_val = psi_info.get("psi", 0.0)
        interp = psi_info.get("interpretation", "no_drift")
        features.append(feat)
        psi_values.append(psi_val)
        interpretations.append(interp)

    # Sort by PSI descending and take top N.
    sorted_pairs = sorted(
        zip(features, psi_values, interpretations),
        key=lambda x: x[1],
        reverse=True,
    )[:top_n]

    if not sorted_pairs:
        return

    feat_names, psi_vals, interps = zip(*sorted_pairs)
    colors = [PSI_COLORS.get(i, "#95a5a6") for i in interps]

    # Clean feature names for display.
    display_names = [_clean_name(n) for n in feat_names]

    fig, ax = plt.subplots(figsize=(10, max(5, len(feat_names) * 0.4)))
    bars = ax.barh(range(len(display_names)), psi_vals[::-1], color=colors[::-1], alpha=0.85)
    ax.set_yticks(range(len(display_names)))
    ax.set_yticklabels(display_names[::-1], fontsize=8)
    ax.set_xlabel("PSI Value")
    ax.set_title("Feature Drift (PSI) - Numeric Features")

    # Add threshold lines.
    ax.axvline(0.10, color="orange", linestyle="--", lw=1.5, label="Minor drift threshold (0.10)")
    ax.axvline(0.20, color="red", linestyle="--", lw=1.5, label="Major drift threshold (0.20)")
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved PSI bar chart: %s", output_path)


def save_distribution_comparison_plots(
    baseline_df: Any,
    current_df: Any,
    features_to_plot: list[str],
    output_dir: Path,
) -> list[Path]:
    """
    Save side-by-side distribution comparison histograms for key features.

    Args:
        baseline_df: Baseline DataFrame.
        current_df: Current DataFrame.
        features_to_plot: List of feature column names to plot.
        output_dir: Directory to save plots.

    Returns:
        List of paths to saved plot files.
    """
    ensure_dir(output_dir)
    saved_paths = []

    for feat in features_to_plot:
        if feat not in baseline_df.columns or feat not in current_df.columns:
            continue

        baseline_vals = baseline_df[feat].dropna().values
        current_vals = current_df[feat].dropna().values

        if len(baseline_vals) == 0 or len(current_vals) == 0:
            continue

        fig, ax = plt.subplots(figsize=(8, 4))

        # Use the same bin range for both distributions.
        combined_min = min(baseline_vals.min(), current_vals.min())
        combined_max = max(baseline_vals.max(), current_vals.max())
        bins = np.linspace(combined_min, combined_max, 30)

        ax.hist(
            baseline_vals, bins=bins, alpha=0.6, color="steelblue",
            label="Baseline (Training)", density=True,
        )
        ax.hist(
            current_vals, bins=bins, alpha=0.6, color="tomato",
            label="Current (Drifted)", density=True,
        )
        ax.set_xlabel(_clean_name(feat))
        ax.set_ylabel("Density")
        ax.set_title(f"Distribution Comparison: {_clean_name(feat)}")
        ax.legend()
        fig.tight_layout()

        plot_path = output_dir / f"dist_{feat}.png"
        fig.savefig(plot_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(plot_path)

    logger.info("Saved %d distribution comparison plots.", len(saved_paths))
    return saved_paths


def write_drift_report(
    drift_results: dict[str, Any],
    output_path: Path,
    psi_chart_path: Path | None = None,
) -> None:
    """
    Write a comprehensive Markdown drift report.

    Args:
        drift_results: Output from run_drift_detection.
        output_path: Path to write the Markdown report.
        psi_chart_path: Optional path to the PSI bar chart image.
    """
    ensure_dir(output_path.parent)

    metadata = drift_results.get("metadata", {})
    summary = drift_results.get("summary", {})
    numeric = drift_results.get("numeric", {})
    categorical = drift_results.get("categorical", {})

    lines = [
        "# Drift Monitoring Report",
        "",
        f"**Generated**: {utc_now_iso()}",
        f"**Baseline rows**: {metadata.get('baseline_n_rows', 'N/A'):,}" if isinstance(
            metadata.get('baseline_n_rows'), int) else f"**Baseline rows**: {metadata.get('baseline_n_rows', 'N/A')}",
        f"**Current rows**: {metadata.get('current_n_rows', 'N/A'):,}" if isinstance(
            metadata.get('current_n_rows'), int) else f"**Current rows**: {metadata.get('current_n_rows', 'N/A')}",
        "",
        "---",
        "",
        "## Summary",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Features checked | {summary.get('n_features_checked', 0)} |",
        f"| Major drift (PSI >= 0.20) | {summary.get('n_major_drift', 0)} |",
        f"| Minor drift (0.10 <= PSI < 0.20) | {summary.get('n_minor_drift', 0)} |",
        f"| No drift (PSI < 0.10) | {summary.get('n_no_drift', 0)} |",
        "",
    ]

    # Overall drift status.
    n_major = summary.get("n_major_drift", 0)
    if n_major == 0:
        status = "No significant drift detected. Model is operating within expected parameters."
    elif n_major <= 3:
        status = (
            f"{n_major} feature(s) show major drift. Monitor closely and consider retraining."
        )
    else:
        status = (
            f"{n_major} features show major drift. Retraining is strongly recommended."
        )

    lines += [
        f"**Overall Status**: {status}",
        "",
    ]

    if psi_chart_path and psi_chart_path.exists():
        lines += [
            "## PSI Chart",
            "",
            f"![PSI Bar Chart]({psi_chart_path.name})",
            "",
        ]

    # Numeric feature details.
    lines += [
        "## Numeric Feature Drift (PSI)",
        "",
        "| Feature | PSI | Interpretation | Baseline Mean | Current Mean | KS p-value |",
        "|---------|-----|----------------|---------------|--------------|------------|",
    ]

    # Sort by PSI descending.
    sorted_numeric = sorted(
        numeric.items(),
        key=lambda x: x[1].get("psi", {}).get("psi", 0.0),
        reverse=True,
    )

    for feat, result in sorted_numeric:
        psi_info = result.get("psi", {})
        ks_info = result.get("ks_test", {})
        psi_val = psi_info.get("psi", 0.0)
        interp = psi_info.get("interpretation", "unknown")
        b_mean = result.get("baseline_mean", "N/A")
        c_mean = result.get("current_mean", "N/A")
        ks_p = ks_info.get("p_value", "N/A")

        # Add emoji-free status indicator.
        status_marker = "[MAJOR]" if interp == "major_drift" else (
            "[MINOR]" if interp == "minor_drift" else "[OK]"
        )
        lines.append(
            f"| {_clean_name(feat)} | {psi_val:.4f} | {status_marker} {interp} | "
            f"{b_mean} | {c_mean} | {ks_p} |"
        )

    # Categorical feature details.
    if categorical:
        lines += [
            "",
            "## Categorical Feature Drift (KL Divergence)",
            "",
            "| Feature | JS Divergence | Interpretation | Chi2 p-value |",
            "|---------|---------------|----------------|--------------|",
        ]

        for feat, result in categorical.items():
            kl_info = result.get("kl_divergence", {})
            chi2_info = result.get("chi_squared", {})
            js_div = kl_info.get("js_divergence", 0.0)
            interp = kl_info.get("interpretation", "unknown")
            chi2_p = chi2_info.get("p_value", "N/A")

            status_marker = "[MAJOR]" if interp == "major_drift" else (
                "[MINOR]" if interp == "minor_drift" else "[OK]"
            )
            lines.append(
                f"| {feat} | {js_div:.4f} | {status_marker} {interp} | {chi2_p} |"
            )

    lines += [
        "",
        "---",
        "",
        "## Recommendations",
        "",
        "1. Features with major drift (PSI >= 0.20) should be investigated for data quality issues.",
        "2. If drift is confirmed as real distribution shift, retrain the model on recent data.",
        "3. Monitor prediction confidence scores for degradation alongside feature drift.",
        "4. Review the distribution comparison plots for visual confirmation of drift.",
        "",
        "*Report generated by Program Risk AI drift monitoring module.*",
        "",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info("Saved drift report: %s", output_path)


def run_drift_report(
    drift_results: dict[str, Any],
    baseline_df: Any,
    current_df: Any,
    output_dir: Path,
) -> Path:
    """
    Generate the full drift report including plots and Markdown.

    Args:
        drift_results: Output from run_drift_detection.
        baseline_df: Baseline DataFrame (for distribution plots).
        current_df: Current DataFrame (for distribution plots).
        output_dir: Directory to save all report artifacts.

    Returns:
        Path to the generated Markdown report.
    """
    ensure_dir(output_dir)

    # Save PSI bar chart.
    psi_chart_path = output_dir / "drift_psi_chart.png"
    save_psi_bar_chart(drift_results, psi_chart_path)

    # Save distribution comparison plots for top drifted features.
    numeric = drift_results.get("numeric", {})
    top_drifted = sorted(
        numeric.items(),
        key=lambda x: x[1].get("psi", {}).get("psi", 0.0),
        reverse=True,
    )[:6]
    top_features = [f for f, _ in top_drifted]

    save_distribution_comparison_plots(
        baseline_df, current_df, top_features, output_dir
    )

    # Write Markdown report.
    report_path = output_dir / "drift_report.md"
    write_drift_report(drift_results, report_path, psi_chart_path)

    return report_path


def _clean_name(name: str) -> str:
    """Strip sklearn pipeline prefixes from feature names."""
    for prefix in ("num__", "cat__", "remainder__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name
