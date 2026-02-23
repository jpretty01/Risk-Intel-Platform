"""
sentiment.py - Local lexicon-based sentiment scoring for program status narratives.

Why this module exists:
    Program managers write weekly status narratives that contain qualitative
    signals about program health. Rather than calling an external NLP API
    (which would introduce a network dependency and cost), we implement a
    simple but effective lexicon-based approach that runs entirely locally.

Design decisions:
    - We use a hand-crafted lexicon of defense/acquisition-domain terms rather
      than a generic sentiment lexicon. Words like "on-track" are positive in
      this context; "slip" and "overrun" are negative.
    - The scoring function is a normalized sum of matched term weights, clipped
      to [-1.0, 1.0]. This is interpretable and auditable.
    - Negation handling: if a negation word immediately precedes a sentiment
      word (within a 3-token window), the sentiment is flipped. This handles
      phrases like "not on track" without requiring a full NLP parser.
    - The narrative templates are designed to produce realistic-looking text
      that correlates with the underlying EVM metrics, so the sentiment feature
      carries genuine signal.
"""

from __future__ import annotations

import re
from typing import Final

import numpy as np


# ── Sentiment lexicon ─────────────────────────────────────────────────────────
# Each entry maps a term (or phrase) to a sentiment weight in [-1.0, 1.0].
# Positive weights indicate favorable program health signals.
# Negative weights indicate risk or concern signals.
# Weights are calibrated so that a typical positive narrative scores ~0.4-0.7
# and a typical negative narrative scores ~-0.4 to -0.7.

POSITIVE_TERMS: Final[dict[str, float]] = {
    "on track": 0.6,
    "on schedule": 0.6,
    "ahead of schedule": 0.8,
    "under budget": 0.7,
    "cost savings": 0.6,
    "milestone achieved": 0.7,
    "milestone met": 0.7,
    "delivered": 0.5,
    "completed": 0.4,
    "successful": 0.6,
    "no issues": 0.5,
    "no concerns": 0.5,
    "resolved": 0.4,
    "mitigated": 0.4,
    "stable": 0.3,
    "improving": 0.5,
    "recovery": 0.4,
    "recovered": 0.5,
    "positive": 0.4,
    "favorable": 0.5,
    "efficient": 0.4,
    "strong performance": 0.6,
    "ahead of plan": 0.7,
    "within budget": 0.6,
    "fully staffed": 0.5,
    "risk closed": 0.4,
    "risks mitigated": 0.5,
    "test passed": 0.5,
    "acceptance": 0.4,
    "approved": 0.3,
    "green": 0.4,
}

NEGATIVE_TERMS: Final[dict[str, float]] = {
    "behind schedule": -0.7,
    "schedule slip": -0.7,
    "slipping": -0.6,
    "cost overrun": -0.8,
    "over budget": -0.7,
    "exceeding budget": -0.7,
    "budget concern": -0.5,
    "risk identified": -0.4,
    "new risk": -0.4,
    "high risk": -0.6,
    "critical risk": -0.8,
    "issue": -0.3,
    "concern": -0.3,
    "delay": -0.5,
    "delayed": -0.5,
    "missed milestone": -0.7,
    "missed": -0.4,
    "shortfall": -0.5,
    "understaffed": -0.6,
    "attrition": -0.5,
    "turnover": -0.4,
    "skill gap": -0.5,
    "technical difficulty": -0.5,
    "technical issue": -0.5,
    "change request": -0.2,
    "scope change": -0.4,
    "scope creep": -0.6,
    "red": -0.6,
    "yellow": -0.3,
    "amber": -0.3,
    "degraded": -0.5,
    "failure": -0.7,
    "failed": -0.6,
    "rejected": -0.4,
    "unresolved": -0.4,
    "pending": -0.2,
    "escalated": -0.5,
    "escalation": -0.5,
    "corrective action": -0.3,
    "recovery plan": -0.2,
    "watch item": -0.3,
}

# Negation words that flip the sentiment of the following term.
NEGATION_WORDS: Final[set[str]] = {
    "not", "no", "never", "without", "cannot", "can't", "won't",
    "doesn't", "isn't", "wasn't", "aren't", "weren't", "hasn't",
    "haven't", "hadn't", "neither", "nor",
}

# ── Status narrative templates ────────────────────────────────────────────────
# Templates are parameterized by program health signals. The generator
# selects templates based on CPI/SPI values to ensure sentiment correlates
# with the underlying EVM data.

POSITIVE_TEMPLATES: Final[list[str]] = [
    "Program is on track with all major milestones met this period. "
    "CPI remains favorable and no new risks identified.",
    "Excellent performance this reporting period. Team is ahead of schedule "
    "and within budget. Risk register shows stable posture.",
    "All deliverables completed on schedule. Cost performance is strong "
    "with no budget concerns. Staffing is fully resourced.",
    "Milestone achieved ahead of plan. Technical performance is stable "
    "and the team has resolved all open action items.",
    "Program continues to demonstrate strong performance. No issues or "
    "concerns to report. Risk posture remains green.",
    "Successful test event completed this period. Schedule and cost "
    "remain within approved baselines. Team morale is high.",
    "Recovery plan is showing positive results. CPI improving and "
    "schedule variance is narrowing. Risks mitigated.",
]

NEUTRAL_TEMPLATES: Final[list[str]] = [
    "Program is progressing with minor concerns being monitored. "
    "One new risk identified and added to the register.",
    "Reporting period was stable overall. Some pending action items "
    "remain open but are being tracked. No escalations required.",
    "Program is generally on track with a few watch items. "
    "Change request under review. Staffing is adequate.",
    "Performance is acceptable this period. One corrective action "
    "initiated for a minor schedule variance. No critical risks.",
    "Team is working through some technical issues that are being "
    "actively managed. Cost performance is within acceptable range.",
    "Moderate scope change activity this period. Change requests "
    "are being processed through normal channels.",
]

NEGATIVE_TEMPLATES: Final[list[str]] = [
    "Program is experiencing schedule slip due to technical difficulty. "
    "Cost overrun risk is elevated. Corrective action plan in development.",
    "Significant concern this period: missed milestone and budget "
    "concern identified. Escalation to program office initiated.",
    "High risk identified in technical area. Program is behind schedule "
    "and over budget. Recovery plan being developed.",
    "Critical risk escalated this period. Understaffed in key skill areas "
    "and attrition has impacted schedule. Corrective action required.",
    "Cost performance has degraded. CPI below threshold and EAC growth "
    "is concerning. New risk added to register.",
    "Schedule slip confirmed for upcoming milestone. Scope creep from "
    "approved change requests is contributing to cost overrun.",
    "Program is in a red status for cost and schedule. Failure to meet "
    "contractual requirements is a watch item for senior leadership.",
    "Unresolved technical issues are delaying integration testing. "
    "Skill gap in software engineering is a critical risk.",
]


def score_narrative(text: str) -> float:
    """
    Compute a sentiment score for a program status narrative.

    Algorithm:
        1. Normalize text to lowercase.
        2. Scan for all positive and negative lexicon terms.
        3. For each matched term, check if a negation word appears
           within the 3 tokens immediately preceding the match.
        4. Sum weighted scores, applying sign flip for negated terms.
        5. Normalize by the number of matched terms (to prevent long
           narratives from dominating) and clip to [-1.0, 1.0].

    Args:
        text: Raw status narrative string.

    Returns:
        Sentiment score in [-1.0, 1.0]. Positive = favorable, negative = concerning.
    """
    if not text or not text.strip():
        return 0.0

    normalized = text.lower()

    # Tokenize for negation detection (simple whitespace + punctuation split).
    tokens = re.findall(r"[a-z']+", normalized)

    total_score = 0.0
    match_count = 0

    # Check all terms (both positive and negative) against the text.
    all_terms = {**POSITIVE_TERMS, **NEGATIVE_TERMS}

    for term, weight in all_terms.items():
        # Find all occurrences of the term in the normalized text.
        start = 0
        while True:
            idx = normalized.find(term, start)
            if idx == -1:
                break

            # Find the token position of the match start for negation check.
            # Count tokens up to the match position.
            prefix = normalized[:idx]
            prefix_tokens = re.findall(r"[a-z']+", prefix)
            token_pos = len(prefix_tokens)

            # Check for negation in the 3 tokens preceding this match.
            negated = False
            window_start = max(0, token_pos - 3)
            for neg_token in tokens[window_start:token_pos]:
                if neg_token in NEGATION_WORDS:
                    negated = True
                    break

            effective_weight = -weight if negated else weight
            total_score += effective_weight
            match_count += 1

            start = idx + len(term)

    if match_count == 0:
        return 0.0

    # Normalize by match count to get average sentiment per matched term.
    normalized_score = total_score / match_count

    # Clip to valid range.
    return float(np.clip(normalized_score, -1.0, 1.0))


def select_narrative_template(
    cpi: float,
    spi: float,
    rng: np.random.Generator,
) -> str:
    """
    Select a narrative template based on program health indicators.

    The selection is probabilistic so that the same CPI/SPI values don't
    always produce identical narratives, but the distribution is biased
    toward templates that match the underlying health signal.

    Args:
        cpi: Cost Performance Index (< 1.0 = overrun).
        spi: Schedule Performance Index (< 1.0 = behind schedule).
        rng: NumPy random generator for reproducible selection.

    Returns:
        A narrative string from the appropriate template pool.
    """
    # Compute a composite health score: average of CPI and SPI.
    health = (cpi + spi) / 2.0

    if health >= 1.05:
        # Clearly healthy: mostly positive templates, small chance of neutral.
        templates = POSITIVE_TEMPLATES
        weights = [0.85] * len(POSITIVE_TEMPLATES)
        neutral_idx = rng.integers(0, len(NEUTRAL_TEMPLATES))
        templates = POSITIVE_TEMPLATES + [NEUTRAL_TEMPLATES[neutral_idx]]
        weights = [0.85 / len(POSITIVE_TEMPLATES)] * len(POSITIVE_TEMPLATES) + [0.15]
    elif health >= 0.98:
        # Slightly healthy: mix of positive and neutral.
        templates = POSITIVE_TEMPLATES + NEUTRAL_TEMPLATES
        weights = (
            [0.5 / len(POSITIVE_TEMPLATES)] * len(POSITIVE_TEMPLATES)
            + [0.5 / len(NEUTRAL_TEMPLATES)] * len(NEUTRAL_TEMPLATES)
        )
    elif health >= 0.93:
        # Borderline: mostly neutral with some negative.
        templates = NEUTRAL_TEMPLATES + NEGATIVE_TEMPLATES
        weights = (
            [0.6 / len(NEUTRAL_TEMPLATES)] * len(NEUTRAL_TEMPLATES)
            + [0.4 / len(NEGATIVE_TEMPLATES)] * len(NEGATIVE_TEMPLATES)
        )
    else:
        # Clearly struggling: mostly negative templates.
        templates = NEGATIVE_TEMPLATES + NEUTRAL_TEMPLATES
        weights = (
            [0.8 / len(NEGATIVE_TEMPLATES)] * len(NEGATIVE_TEMPLATES)
            + [0.2 / len(NEUTRAL_TEMPLATES)] * len(NEUTRAL_TEMPLATES)
        )

    # Normalize weights to sum to 1.0.
    weights_arr = np.array(weights, dtype=float)
    weights_arr /= weights_arr.sum()

    chosen_idx = rng.choice(len(templates), p=weights_arr)
    return templates[chosen_idx]


def generate_and_score_narrative(
    cpi: float,
    spi: float,
    rng: np.random.Generator,
) -> tuple[str, float]:
    """
    Generate a status narrative and compute its sentiment score.

    This is the primary function called by the data generator.

    Args:
        cpi: Cost Performance Index for this reporting period.
        spi: Schedule Performance Index for this reporting period.
        rng: NumPy random generator for reproducible selection.

    Returns:
        Tuple of (narrative_text, sentiment_score).
    """
    narrative = select_narrative_template(cpi, spi, rng)
    score = score_narrative(narrative)
    return narrative, score
