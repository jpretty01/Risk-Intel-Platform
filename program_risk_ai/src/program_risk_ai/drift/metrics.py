"""
metrics.py - Drift detection statistics: PSI, KL divergence, and distribution comparisons.

Why this module exists:
    Model performance degrades silently when the distribution of incoming data
    shifts away from the training distribution. This module implements the
    statistical tests needed to detect such shifts before they cause prediction
    failures in production.

Design decisions:
    - PSI (Population Stability Index) is the industry standard for numeric
      feature drift in financial and risk modeling. We use it here because it
      is interpretable: PSI < 0.1 = no drift, 0.1-0.2 = minor drift, > 0.2 = major drift.
    - KL divergence is used for categorical features because it measures the
      information-theoretic distance between two distributions.
    - We use scipy.stats for statistical tests (KS test, chi-squared) to provide
      p-values alongside the drift statistics.
    - All functions are pure (no side effects) so they can be tested in isolation.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

# PSI interpretation thresholds (industry standard).
PSI_NO_DRIFT = 0.10
PSI_MINOR_DRIFT = 0.20
# PSI > 0.20 is considered major drift.


def compute_psi(
    baseline: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """
    Compute the Population Stability Index (PSI) for a numeric feature.

    PSI measures how much the distribution of a feature has shifted between
    a baseline (training) dataset and a current (production) dataset.

    Formula:
        PSI = sum((current_pct - baseline_pct) * ln(current_pct / baseline_pct))

    Interpretation:
        PSI < 0.10: No significant drift
        0.10 <= PSI < 0.20: Minor drift, monitor closely
        PSI >= 0.20: Major drift, investigate and potentially retrain

    Args:
        baseline: Array of feature values from the baseline (training) distribution.
        current: Array of feature values from the current distribution.
        n_bins: Number of bins to use for discretization.
        epsilon: Small constant added to prevent log(0) errors.

    Returns:
        Dictionary with keys: psi, interpretation, bin_details.
    """
    # Remove NaN values.
    baseline_clean = baseline[~np.isnan(baseline)]
    current_clean = current[~np.isnan(current)]

    if len(baseline_clean) == 0 or len(current_clean) == 0:
        return {"psi": 0.0, "interpretation": "insufficient_data", "bin_details": []}

    # Define bin edges based on the baseline distribution.
    # Using baseline quantiles ensures bins are evenly populated in the baseline.
    bin_edges = np.percentile(baseline_clean, np.linspace(0, 100, n_bins + 1))
    # Ensure unique bin edges (can happen with many identical values).
    bin_edges = np.unique(bin_edges)

    if len(bin_edges) < 2:
        return {"psi": 0.0, "interpretation": "insufficient_variance", "bin_details": []}

    # Compute bin counts.
    baseline_counts, _ = np.histogram(baseline_clean, bins=bin_edges)
    current_counts, _ = np.histogram(current_clean, bins=bin_edges)

    # Convert to proportions.
    baseline_pct = baseline_counts / len(baseline_clean)
    current_pct = current_counts / len(current_clean)

    # Add epsilon to prevent log(0).
    baseline_pct = np.where(baseline_pct == 0, epsilon, baseline_pct)
    current_pct = np.where(current_pct == 0, epsilon, current_pct)

    # Compute PSI.
    psi_components = (current_pct - baseline_pct) * np.log(current_pct / baseline_pct)
    psi = float(np.sum(psi_components))

    # Interpret PSI value.
    if psi < PSI_NO_DRIFT:
        interpretation = "no_drift"
    elif psi < PSI_MINOR_DRIFT:
        interpretation = "minor_drift"
    else:
        interpretation = "major_drift"

    # Build bin details for the report.
    bin_details = []
    for i in range(len(bin_edges) - 1):
        bin_details.append({
            "bin_low": round(float(bin_edges[i]), 4),
            "bin_high": round(float(bin_edges[i + 1]), 4),
            "baseline_pct": round(float(baseline_pct[i]), 4),
            "current_pct": round(float(current_pct[i]), 4),
            "psi_component": round(float(psi_components[i]), 4),
        })

    return {
        "psi": round(psi, 4),
        "interpretation": interpretation,
        "bin_details": bin_details,
    }


def compute_ks_test(
    baseline: np.ndarray,
    current: np.ndarray,
) -> dict[str, Any]:
    """
    Compute the Kolmogorov-Smirnov two-sample test for numeric features.

    The KS test measures the maximum difference between the empirical CDFs
    of two distributions. A small p-value indicates significant drift.

    Args:
        baseline: Baseline feature values.
        current: Current feature values.

    Returns:
        Dictionary with keys: statistic, p_value, drift_detected.
    """
    baseline_clean = baseline[~np.isnan(baseline)]
    current_clean = current[~np.isnan(current)]

    if len(baseline_clean) < 5 or len(current_clean) < 5:
        return {"statistic": 0.0, "p_value": 1.0, "drift_detected": False}

    ks_stat, p_value = stats.ks_2samp(baseline_clean, current_clean)

    return {
        "statistic": round(float(ks_stat), 4),
        "p_value": round(float(p_value), 4),
        # Use alpha=0.05 as the significance threshold.
        "drift_detected": bool(p_value < 0.05),
    }


def compute_kl_divergence(
    baseline_counts: dict[str, int],
    current_counts: dict[str, int],
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """
    Compute KL divergence for a categorical feature.

    KL divergence measures how much the current distribution differs from
    the baseline. Unlike PSI, it is asymmetric: KL(P||Q) != KL(Q||P).
    We compute both directions and report the symmetric Jensen-Shannon divergence.

    Args:
        baseline_counts: Dict mapping category -> count in baseline.
        current_counts: Dict mapping category -> count in current.
        epsilon: Small constant to handle zero counts.

    Returns:
        Dictionary with keys: kl_divergence, js_divergence, interpretation.
    """
    # Get all categories from both distributions.
    all_categories = sorted(set(baseline_counts) | set(current_counts))

    if not all_categories:
        return {"kl_divergence": 0.0, "js_divergence": 0.0, "interpretation": "no_data"}

    # Build probability vectors.
    baseline_total = sum(baseline_counts.values()) or 1
    current_total = sum(current_counts.values()) or 1

    p = np.array([baseline_counts.get(cat, 0) / baseline_total for cat in all_categories])
    q = np.array([current_counts.get(cat, 0) / current_total for cat in all_categories])

    # Add epsilon to prevent log(0).
    p = np.where(p == 0, epsilon, p)
    q = np.where(q == 0, epsilon, q)

    # Normalize to ensure they sum to 1 after epsilon addition.
    p = p / p.sum()
    q = q / q.sum()

    # KL divergence: KL(P||Q) = sum(P * log(P/Q))
    kl_pq = float(np.sum(p * np.log(p / q)))

    # Jensen-Shannon divergence (symmetric, bounded [0, log(2)]).
    m = (p + q) / 2
    js_div = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))

    # Interpret JS divergence (normalized to [0, 1] by dividing by log(2)).
    js_normalized = js_div / np.log(2)
    if js_normalized < 0.05:
        interpretation = "no_drift"
    elif js_normalized < 0.15:
        interpretation = "minor_drift"
    else:
        interpretation = "major_drift"

    return {
        "kl_divergence": round(kl_pq, 4),
        "js_divergence": round(js_div, 4),
        "js_normalized": round(float(js_normalized), 4),
        "interpretation": interpretation,
        "category_details": {
            cat: {
                "baseline_pct": round(float(p[i]), 4),
                "current_pct": round(float(q[i]), 4),
            }
            for i, cat in enumerate(all_categories)
        },
    }


def compute_chi_squared_test(
    baseline_counts: dict[str, int],
    current_counts: dict[str, int],
) -> dict[str, Any]:
    """
    Compute chi-squared test for categorical feature drift.

    Args:
        baseline_counts: Dict mapping category -> count in baseline.
        current_counts: Dict mapping category -> count in current.

    Returns:
        Dictionary with keys: statistic, p_value, drift_detected.
    """
    all_categories = sorted(set(baseline_counts) | set(current_counts))

    if len(all_categories) < 2:
        return {"statistic": 0.0, "p_value": 1.0, "drift_detected": False}

    baseline_arr = np.array([baseline_counts.get(cat, 0) for cat in all_categories])
    current_arr = np.array([current_counts.get(cat, 0) for cat in all_categories])

    # Chi-squared test requires expected frequencies >= 5.
    if baseline_arr.sum() < 5 or current_arr.sum() < 5:
        return {"statistic": 0.0, "p_value": 1.0, "drift_detected": False}

    # Scale current to match baseline total for the test.
    scale = baseline_arr.sum() / current_arr.sum() if current_arr.sum() > 0 else 1.0
    current_scaled = current_arr * scale

    try:
        chi2_stat, p_value = stats.chisquare(current_scaled, f_exp=baseline_arr)
    except Exception:
        return {"statistic": 0.0, "p_value": 1.0, "drift_detected": False}

    return {
        "statistic": round(float(chi2_stat), 4),
        "p_value": round(float(p_value), 4),
        "drift_detected": bool(p_value < 0.05),
    }


def compute_feature_drift_summary(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict[str, Any]:
    """
    Compute drift metrics for all features and return a summary.

    Args:
        baseline_df: Baseline (training) DataFrame.
        current_df: Current (production/test) DataFrame.
        numeric_features: List of numeric feature column names.
        categorical_features: List of categorical feature column names.

    Returns:
        Dictionary with drift results for each feature.
    """
    results: dict[str, Any] = {
        "numeric": {},
        "categorical": {},
        "summary": {
            "n_features_checked": 0,
            "n_major_drift": 0,
            "n_minor_drift": 0,
            "n_no_drift": 0,
        },
    }

    # Numeric features: PSI + KS test.
    for col in numeric_features:
        if col not in baseline_df.columns or col not in current_df.columns:
            continue

        baseline_vals = baseline_df[col].values.astype(float)
        current_vals = current_df[col].values.astype(float)

        psi_result = compute_psi(baseline_vals, current_vals)
        ks_result = compute_ks_test(baseline_vals, current_vals)

        results["numeric"][col] = {
            "psi": psi_result,
            "ks_test": ks_result,
            "baseline_mean": round(float(np.nanmean(baseline_vals)), 4),
            "current_mean": round(float(np.nanmean(current_vals)), 4),
            "baseline_std": round(float(np.nanstd(baseline_vals)), 4),
            "current_std": round(float(np.nanstd(current_vals)), 4),
        }

        interp = psi_result["interpretation"]
        results["summary"]["n_features_checked"] += 1
        if interp == "major_drift":
            results["summary"]["n_major_drift"] += 1
        elif interp == "minor_drift":
            results["summary"]["n_minor_drift"] += 1
        else:
            results["summary"]["n_no_drift"] += 1

    # Categorical features: KL divergence + chi-squared test.
    for col in categorical_features:
        if col not in baseline_df.columns or col not in current_df.columns:
            continue

        baseline_counts = baseline_df[col].value_counts().to_dict()
        current_counts = current_df[col].value_counts().to_dict()

        kl_result = compute_kl_divergence(baseline_counts, current_counts)
        chi2_result = compute_chi_squared_test(baseline_counts, current_counts)

        results["categorical"][col] = {
            "kl_divergence": kl_result,
            "chi_squared": chi2_result,
        }

        interp = kl_result["interpretation"]
        results["summary"]["n_features_checked"] += 1
        if interp == "major_drift":
            results["summary"]["n_major_drift"] += 1
        elif interp == "minor_drift":
            results["summary"]["n_minor_drift"] += 1
        else:
            results["summary"]["n_no_drift"] += 1

    return results
