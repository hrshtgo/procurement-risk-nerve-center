"""
Composite risk scoring using a weighted geometric mean and a 5×5
likelihood-impact severity matrix.
"""

import math
from typing import Dict, List

from ..config import RiskWeights, SeverityThresholds
from ..state import RiskCategory, SeverityLabel


# ---------------------------------------------------------------------------
# 5×5 Severity Matrix
# ---------------------------------------------------------------------------
# Rows = likelihood (0-1 mapped to 1..5), Cols = impact (0-1 mapped to 1..5)
_MATRIX_LABELS = [
    # Impact →  Negligible  Minor    Moderate   Major    Catastrophic
    ["Low",     "Low",      "Low",    "Medium",  "Medium"],   # Rare
    ["Low",     "Low",      "Medium", "Medium",  "High"],     # Unlikely
    ["Low",     "Medium",   "Medium", "High",    "High"],     # Possible
    ["Medium",  "Medium",   "High",   "High",    "Critical"], # Likely
    ["Medium",  "High",     "High",   "Critical","Critical"], # Almost Certain
]


def _bucket(value: float, buckets: int = 5) -> int:
    """Map a [0, 1] float into an integer index from 0 to buckets-1."""
    idx = int(value * buckets)
    return min(idx, buckets - 1)


def severity_matrix_lookup(likelihood: float, impact: float) -> SeverityLabel:
    """Return a severity label from the 5×5 likelihood-impact grid."""
    row = _bucket(likelihood)
    col = _bucket(impact)
    return SeverityLabel(_MATRIX_LABELS[row][col])


# ---------------------------------------------------------------------------
# Composite Risk Score
# ---------------------------------------------------------------------------

def compute_composite_risk(
    signals: List[Dict],
    weights: RiskWeights = RiskWeights(),
) -> float:
    """
    Compute a composite risk score in [0, 1] using a *weighted geometric mean*
    of category-level risk averages.

    Steps
    -----
    1. Group signals by category and compute the mean weighted_score per group.
    2. Apply the configured dimension weights via geometric mean:
       score = Π (category_avg ^ weight_i)
    3. Clamp result to [0, 1].
    """
    category_scores: Dict[RiskCategory, List[float]] = {
        RiskCategory.GEOPOLITICAL: [],
        RiskCategory.LOGISTICS: [],
        RiskCategory.INVENTORY: [],
    }

    for sig in signals:
        cat = RiskCategory(sig["category"])
        ws = sig["severity"] * sig["confidence"]
        category_scores[cat].append(ws)

    # Default to 0.5 (neutral uncertainty) for categories with no signals
    averages: Dict[RiskCategory, float] = {}
    for cat, scores in category_scores.items():
        averages[cat] = sum(scores) / len(scores) if scores else 0.5

    weight_map = {
        RiskCategory.GEOPOLITICAL: weights.geopolitical,
        RiskCategory.LOGISTICS: weights.logistics,
        RiskCategory.INVENTORY: weights.inventory,
    }

    log_score = sum(
        weight_map[cat] * math.log(max(avg, 1e-9))
        for cat, avg in averages.items()
    )
    composite = math.exp(log_score)
    return max(0.0, min(1.0, composite))


def classify_severity(
    composite: float,
    thresholds: SeverityThresholds = SeverityThresholds(),
) -> SeverityLabel:
    """Map a composite score to a severity label."""
    if composite >= thresholds.critical:
        return SeverityLabel.CRITICAL
    if composite >= thresholds.high:
        return SeverityLabel.HIGH
    if composite >= thresholds.medium:
        return SeverityLabel.MEDIUM
    return SeverityLabel.LOW
