"""
generator.py - Synthetic program control data generator.

Why this module exists:
    The system needs realistic training data without requiring access to
    classified or proprietary DoD program data. This generator produces
    synthetic data that mimics the statistical properties of real EVM
    reporting while being entirely fictional.

Design decisions:
    - All randomness flows through a single seeded NumPy Generator instance
      so that every run with the same seed produces identical output.
    - Each project gets its own derived seed (base_seed + project_index) so
      that adding more projects does not change the data for existing ones.
    - EVM metrics are generated via a random walk on CPI and SPI, which
      produces realistic week-over-week correlation rather than i.i.d. noise.
    - Labels are generated from hidden rules plus Gaussian noise to simulate
      the irreducible uncertainty in real program outcomes. The noise prevents
      the model from achieving perfect accuracy, which would be unrealistic.
    - The generator is designed to be called with a drifted config to produce
      out-of-distribution data for drift monitoring tests.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import GeneratorConfig, PROJECT_ROOT
from ..utils import ensure_dir
from .schema import SCHEMA, build_schema
from .sentiment import generate_and_score_narrative

logger = logging.getLogger(__name__)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _make_project_rng(base_seed: int, project_idx: int) -> np.random.Generator:
    """
    Create a deterministic RNG for a specific project.

    Using a per-project RNG means that generating project 5 always produces
    the same data regardless of how many other projects are generated, which
    makes it easy to add more projects without invalidating existing ones.
    """
    return np.random.default_rng(base_seed + project_idx * 1000)


def _sample_weighted(
    options: list[str],
    weights: list[float],
    rng: np.random.Generator,
) -> str:
    """Sample a single item from options according to weights."""
    weights_arr = np.array(weights, dtype=float)
    weights_arr /= weights_arr.sum()
    idx = rng.choice(len(options), p=weights_arr)
    return options[idx]


def _generate_project_metadata(
    project_idx: int,
    config: GeneratorConfig,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """
    Generate static metadata for a single project.

    Returns a dict with fields that are constant across all weeks for this project.
    """
    program_names = [pt.name for pt in config.program_types]
    program_weights = [pt.weight for pt in config.program_types]
    contractor_names = [cs.name for cs in config.contractor_sizes]
    contractor_weights = [cs.weight for cs in config.contractor_sizes]

    program_type = _sample_weighted(program_names, program_weights, rng)
    contractor_size = _sample_weighted(contractor_names, contractor_weights, rng)

    # BAC is fixed at program start and does not change week-to-week.
    bac = rng.uniform(config.bac_range.min, config.bac_range.max)

    # Initial performance indices are drawn from the configured ranges.
    initial_cpi = rng.uniform(config.initial_cpi_range.min, config.initial_cpi_range.max)
    initial_spi = rng.uniform(config.initial_spi_range.min, config.initial_spi_range.max)

    # Planned FTE is also fixed at program start.
    planned_fte = rng.uniform(config.planned_fte_range.min, config.planned_fte_range.max)

    # Program start date: spread programs over the past 3 years for realism.
    days_offset = int(rng.integers(0, 3 * 365))
    start_date = date(2022, 1, 3) + timedelta(days=days_offset)

    return {
        "project_id": f"PRJ-{project_idx + 1:04d}",
        "program_type": program_type,
        "contractor_size": contractor_size,
        "bac_millions": round(bac, 2),
        "initial_cpi": initial_cpi,
        "initial_spi": initial_spi,
        "planned_fte": round(planned_fte, 1),
        "start_date": start_date,
    }


def _generate_weekly_rows(
    meta: dict[str, Any],
    config: GeneratorConfig,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """
    Generate all weekly reporting rows for a single project.

    The EVM metrics are generated via a correlated random walk:
        - CPI and SPI start at their initial values and drift each week.
        - PV grows linearly (planned progress).
        - EV = PV * SPI (earned value tracks schedule performance).
        - AC = EV / CPI (actual cost tracks cost performance).
        - All other EVM metrics are derived from PV, EV, AC, BAC.

    Risk register, change control, and staffing fields are generated
    independently with their own random processes.
    """
    rows = []
    n_weeks = config.n_weeks
    bac = meta["bac_millions"]
    cpi = meta["initial_cpi"]
    spi = meta["initial_spi"]
    planned_fte = meta["planned_fte"]
    start_date = meta["start_date"]

    # Cumulative scope change index (increases over time as changes accumulate).
    scope_change_index = rng.uniform(0.0, 0.2)

    # Initial open risks count.
    open_risks = int(rng.integers(2, min(15, config.max_open_risks)))

    # Initial change requests open.
    cr_open = int(rng.integers(0, min(8, config.max_change_requests_open)))

    for week in range(1, n_weeks + 1):
        # ── EVM random walk ───────────────────────────────────────────────────
        # CPI and SPI drift each week. We use a mean-reverting random walk
        # (Ornstein-Uhlenbeck style) to prevent CPI from drifting to extreme
        # values over long programs. The mean reversion target is 1.0.
        mean_reversion_strength = 0.05
        cpi_noise = rng.normal(0, config.cpi_drift_std)
        spi_noise = rng.normal(0, config.spi_drift_std)
        cpi = cpi + mean_reversion_strength * (1.0 - cpi) + cpi_noise
        spi = spi + mean_reversion_strength * (1.0 - spi) + spi_noise

        # Clip to realistic bounds: CPI/SPI rarely go below 0.5 or above 1.5.
        cpi = float(np.clip(cpi, 0.50, 1.50))
        spi = float(np.clip(spi, 0.50, 1.50))

        # PV grows linearly from 0 to BAC over the program duration.
        # This represents the planned S-curve (simplified to linear).
        pv_fraction = week / n_weeks
        pv = bac * pv_fraction

        # EV = PV * SPI: earned value is planned value scaled by schedule performance.
        ev = pv * spi

        # AC = EV / CPI: actual cost is earned value scaled by cost performance.
        # Guard against division by zero (CPI is clipped above 0.5 so this is safe).
        ac = ev / cpi if cpi > 0 else ev

        # Derived EVM metrics.
        cv = ev - ac          # Cost Variance
        sv = ev - pv          # Schedule Variance
        eac = bac / cpi if cpi > 0 else bac * 2  # Estimate at Completion
        etc = eac - ac        # Estimate to Complete
        vac = bac - eac       # Variance at Completion
        vac_pct = vac / bac if bac > 0 else 0.0
        eac_growth_pct = (eac - bac) / bac if bac > 0 else 0.0

        # TCPI: To-Complete Performance Index.
        # Numerator: remaining work (BAC - EV).
        # Denominator: remaining budget (BAC - AC).
        remaining_work = bac - ev
        remaining_budget = bac - ac
        if remaining_budget > 0.001:
            tcpi = remaining_work / remaining_budget
        else:
            # If we've spent the budget, TCPI is very high (bad).
            tcpi = 5.0

        # ── Risk register random walk ─────────────────────────────────────────
        # Open risks fluctuate: new risks are added, some are closed.
        newly_added = int(rng.poisson(1.5))
        closed = int(rng.poisson(1.0))
        open_risks = max(0, open_risks + newly_added - closed)
        open_risks = min(open_risks, config.max_open_risks)

        avg_risk_score = rng.uniform(
            config.avg_risk_score_range.min,
            config.avg_risk_score_range.max,
        )
        # Risk scores are higher when CPI/SPI are low.
        health_penalty = max(0, (1.0 - (cpi + spi) / 2.0) * 3.0)
        avg_risk_score = float(np.clip(avg_risk_score + health_penalty, 1.0, 9.0))

        top_risk_category = _sample_weighted(
            config.risk_categories,
            # Weight toward Technical/Schedule when performance is poor.
            _risk_category_weights(cpi, spi, config.risk_categories),
            rng,
        )

        # ── Change control ────────────────────────────────────────────────────
        cr_approved = int(rng.poisson(0.8))
        cr_rejected = int(rng.poisson(0.3))
        cr_new = int(rng.poisson(1.0))
        cr_open = max(0, cr_open + cr_new - cr_approved - cr_rejected)
        cr_open = min(cr_open, config.max_change_requests_open)

        # Scope change index increases when change requests are approved.
        scope_change_index = float(np.clip(
            scope_change_index + cr_approved * 0.02 + rng.normal(0, 0.01),
            config.scope_change_index_range.min,
            config.scope_change_index_range.max,
        ))

        # ── Staffing ──────────────────────────────────────────────────────────
        fte_ratio = rng.normal(config.fte_ratio_mean, config.fte_ratio_std)
        fte_ratio = float(np.clip(fte_ratio, 0.3, 1.3))
        actual_fte = round(planned_fte * fte_ratio, 1)
        fte_utilization_ratio = actual_fte / planned_fte if planned_fte > 0 else 1.0

        # Attrition events are more likely when the program is struggling.
        attrition_lambda = 0.5 + max(0, (1.0 - fte_ratio) * 2.0)
        attrition_events = int(rng.poisson(attrition_lambda))

        skill_gap_index = float(np.clip(
            rng.beta(2, 5) + max(0, (1.0 - fte_utilization_ratio) * 0.3),
            0.0, 1.0,
        ))

        # ── Qualitative narrative and sentiment ───────────────────────────────
        narrative, sentiment_score = generate_and_score_narrative(cpi, spi, rng)

        # ── Report date ───────────────────────────────────────────────────────
        report_date = start_date + timedelta(weeks=week - 1)

        # ── Labels ───────────────────────────────────────────────────────────
        cost_overrun_label, schedule_slip_days = _generate_labels(
            cpi=cpi,
            spi=spi,
            avg_risk_score=avg_risk_score,
            scope_change_index=scope_change_index,
            skill_gap_index=skill_gap_index,
            config=config,
            rng=rng,
        )

        rows.append({
            "project_id": meta["project_id"],
            "week_number": week,
            "report_date": report_date.isoformat(),
            "program_type": meta["program_type"],
            "contractor_size": meta["contractor_size"],
            "bac_millions": meta["bac_millions"],
            "pv": round(pv, 4),
            "ev": round(ev, 4),
            "ac": round(ac, 4),
            "cpi": round(cpi, 4),
            "spi": round(spi, 4),
            "cv": round(cv, 4),
            "sv": round(sv, 4),
            "eac": round(eac, 4),
            "etc": round(etc, 4),
            "vac": round(vac, 4),
            "vac_pct": round(vac_pct, 4),
            "tcpi": round(tcpi, 4),
            "eac_growth_pct": round(eac_growth_pct, 4),
            "open_risks_count": open_risks,
            "avg_risk_score": round(avg_risk_score, 2),
            "newly_added_risks": newly_added,
            "closed_risks": closed,
            "top_risk_category": top_risk_category,
            "change_requests_open": cr_open,
            "change_requests_approved": cr_approved,
            "change_requests_rejected": cr_rejected,
            "scope_change_index": round(scope_change_index, 4),
            "planned_fte": meta["planned_fte"],
            "actual_fte": actual_fte,
            "fte_utilization_ratio": round(fte_utilization_ratio, 4),
            "attrition_events": attrition_events,
            "skill_gap_index": round(skill_gap_index, 4),
            "status_narrative": narrative,
            "sentiment_score": round(sentiment_score, 4),
            "cost_overrun_label": cost_overrun_label,
            "schedule_slip_days": round(schedule_slip_days, 2),
        })

    return rows


def _risk_category_weights(
    cpi: float,
    spi: float,
    categories: list[str],
) -> list[float]:
    """
    Compute sampling weights for risk categories based on program health.

    When CPI is low, cost risks are more prominent.
    When SPI is low, schedule risks are more prominent.
    Technical risks are always present.
    """
    weights = {cat: 1.0 for cat in categories}

    if "Technical" in weights:
        weights["Technical"] = 1.5  # Always elevated

    if "Cost" in weights:
        weights["Cost"] = 1.0 + max(0, (1.0 - cpi) * 3.0)

    if "Schedule" in weights:
        weights["Schedule"] = 1.0 + max(0, (1.0 - spi) * 3.0)

    return [weights.get(cat, 1.0) for cat in categories]


def _generate_labels(
    cpi: float,
    spi: float,
    avg_risk_score: float,
    scope_change_index: float,
    skill_gap_index: float,
    config: GeneratorConfig,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """
    Generate ground truth labels using hidden rules plus noise.

    Cost overrun label:
        The probability of overrun is a logistic function of several signals.
        CPI is the primary driver, but risk score, scope change, and skill gap
        also contribute. Gaussian noise is added to simulate real-world
        uncertainty and prevent the model from achieving perfect accuracy.

    Schedule slip days:
        The number of slip days is a linear function of SPI deviation from 1.0,
        scaled by risk and scope factors, plus Gaussian noise.

    Args:
        cpi, spi: Current period performance indices.
        avg_risk_score: Average risk score (1-9).
        scope_change_index: Scope change pressure (0-1).
        skill_gap_index: Skill gap severity (0-1).
        config: Generator configuration.
        rng: Random number generator.

    Returns:
        Tuple of (cost_overrun_label: int, schedule_slip_days: float).
    """
    # ── Cost overrun label ────────────────────────────────────────────────────
    # Linear combination of risk signals, then passed through sigmoid.
    # The intercept is set so that ~40% of rows are labeled as overrun,
    # which is realistic for DoD programs.
    overrun_signal = (
        -5.0 * (cpi - config.cost_overrun_cpi_threshold)  # Primary: CPI
        + 0.15 * (avg_risk_score - 5.0)                   # Secondary: risk score
        + 1.5 * scope_change_index                         # Tertiary: scope change
        + 1.0 * skill_gap_index                            # Quaternary: staffing
        + rng.normal(0, config.cost_overrun_noise_std * 5) # Noise
    )
    # Sigmoid to get probability.
    overrun_prob = 1.0 / (1.0 + np.exp(-overrun_signal))
    cost_overrun_label = int(rng.random() < overrun_prob)

    # ── Schedule slip days ────────────────────────────────────────────────────
    # Base slip is proportional to how far SPI is below the threshold.
    spi_deficit = max(0, config.schedule_slip_spi_threshold - spi)
    base_slip = config.schedule_slip_base_days * (spi_deficit / 0.1)

    # Risk and scope amplify the slip.
    risk_amplifier = 1.0 + 0.1 * (avg_risk_score - 5.0)
    scope_amplifier = 1.0 + 0.5 * scope_change_index

    slip_days = base_slip * risk_amplifier * scope_amplifier
    slip_days += rng.normal(0, config.schedule_slip_noise_std)
    slip_days = max(0.0, slip_days)  # Slip cannot be negative

    return cost_overrun_label, float(slip_days)


# ── Public API ────────────────────────────────────────────────────────────────

def generate_dataset(
    config: GeneratorConfig,
    drifted: bool = False,
    output_suffix: str = "",
) -> pd.DataFrame:
    """
    Generate the complete synthetic program control dataset.

    Args:
        config: Generator configuration. If drifted=True, the config's
                drift parameters are applied to simulate distribution shift.
        drifted: If True, apply drift multipliers from config.drift to
                 simulate a degraded data distribution.
        output_suffix: Optional suffix appended to output filenames
                       (e.g., "_drifted" for drift comparison data).

    Returns:
        DataFrame containing all generated rows.
    """
    # Apply drift modifications if requested.
    if drifted:
        config = _apply_drift(config)
        logger.info("Generating drifted dataset with modified parameters.")

    logger.info(
        "Generating dataset: %d projects x %d weeks = %d rows",
        config.n_projects,
        config.n_weeks,
        config.n_projects * config.n_weeks,
    )

    # Master RNG seeded from config. All project RNGs are derived from this.
    master_rng = np.random.default_rng(config.seed)

    all_rows: list[dict[str, Any]] = []

    for project_idx in range(config.n_projects):
        # Each project gets its own deterministic RNG.
        project_rng = _make_project_rng(config.seed, project_idx)

        meta = _generate_project_metadata(project_idx, config, project_rng)
        rows = _generate_weekly_rows(meta, config, project_rng)
        all_rows.extend(rows)

        if (project_idx + 1) % 50 == 0:
            logger.info("  Generated %d / %d projects", project_idx + 1, config.n_projects)

    df = pd.DataFrame(all_rows)

    # Enforce correct dtypes to match the schema.
    int_cols = [
        "week_number", "open_risks_count", "newly_added_risks", "closed_risks",
        "change_requests_open", "change_requests_approved", "change_requests_rejected",
        "attrition_events", "cost_overrun_label",
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype("int64")

    logger.info("Dataset generation complete: %d rows, %d columns", len(df), len(df.columns))

    # Save outputs.
    _save_outputs(df, config, output_suffix)

    return df


def _apply_drift(config: GeneratorConfig) -> GeneratorConfig:
    """
    Return a modified config with drift parameters applied.

    We create a copy by re-instantiating with modified values rather than
    mutating the original, which prevents side effects.
    """
    drift = config.drift
    # Use model_copy to get a shallow copy, then override specific fields.
    drifted_config = config.model_copy(deep=True)
    drifted_config.cpi_drift_std *= drift.cpi_drift_std_multiplier
    drifted_config.avg_risk_score_range.min *= drift.avg_risk_score_multiplier
    drifted_config.avg_risk_score_range.max = min(
        9.0, drifted_config.avg_risk_score_range.max * drift.avg_risk_score_multiplier
    )
    drifted_config.fte_ratio_mean += drift.fte_ratio_mean_shift
    # Use a different seed for drifted data to get different project IDs.
    drifted_config.seed = config.seed + 99999
    return drifted_config


def _save_outputs(
    df: pd.DataFrame,
    config: GeneratorConfig,
    suffix: str,
) -> None:
    """
    Save the generated dataset as Parquet, CSV, and JSON schema.

    We save both formats because:
    - Parquet is efficient for large datasets and preserves dtypes.
    - CSV is human-readable and importable into Excel for stakeholder review.
    - The schema JSON documents the data contract.
    """
    output_dir = config.output_dir
    ensure_dir(output_dir)

    parquet_path = output_dir / f"program_data{suffix}.parquet"
    csv_path = output_dir / f"program_data{suffix}.csv"
    schema_path = output_dir / "DATA_SCHEMA.json"

    df.to_parquet(parquet_path, index=False)
    logger.info("Saved Parquet: %s", parquet_path)

    df.to_csv(csv_path, index=False)
    logger.info("Saved CSV: %s", csv_path)

    # Save the schema alongside the data.
    schema = build_schema()
    schema.save(schema_path)
    logger.info("Saved schema: %s", schema_path)
