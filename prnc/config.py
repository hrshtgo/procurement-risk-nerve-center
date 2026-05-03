"""
Configuration module for the Procurement Risk Nerve Center.

Defines tunable parameters, risk weight allocations, and severity
thresholds used across all pipeline stages.
"""

from dataclasses import dataclass, field
from typing import Dict
import os


@dataclass(frozen=True)
class RiskWeights:
    """Relative importance of each risk dimension (must sum to 1.0)."""
    geopolitical: float = 0.35
    logistics: float = 0.30
    inventory: float = 0.35

    def __post_init__(self):
        """Validate that the three risk weights sum to 1.0."""
        total = self.geopolitical + self.logistics + self.inventory
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Risk weights must sum to 1.0, got {total:.4f}")

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "RiskWeights":
        """Construct RiskWeights from a dictionary with optional keys."""
        return cls(
            geopolitical=data.get("geopolitical", 0.35),
            logistics=data.get("logistics", 0.30),
            inventory=data.get("inventory", 0.35),
        )


@dataclass(frozen=True)
class SeverityThresholds:
    """Composite score boundaries that map to severity labels."""
    critical: float = 0.80
    high: float = 0.60
    medium: float = 0.35
    # Anything below medium is classified as "Low"

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "SeverityThresholds":
        """Construct SeverityThresholds from a dictionary with optional keys."""
        return cls(
            critical=data.get("critical", 0.80),
            high=data.get("high", 0.60),
            medium=data.get("medium", 0.35),
        )


@dataclass
class AnalysisConfig:
    """Top-level configuration for a single pipeline run."""
    risk_weights: RiskWeights = field(default_factory=RiskWeights)
    severity_thresholds: SeverityThresholds = field(default_factory=SeverityThresholds)
    reorder_point_buffer_days: int = 3
    demand_std_deviation: float = 12.0
    enable_conditional_skip: bool = True

    @classmethod
    def from_env(cls) -> "AnalysisConfig":
        """Build configuration from environment variables with sensible defaults."""
        geo_w = float(os.getenv("PRNC_WEIGHT_GEO", "0.35"))
        log_w = float(os.getenv("PRNC_WEIGHT_LOG", "0.30"))
        inv_w = float(os.getenv("PRNC_WEIGHT_INV", "0.35"))
        return cls(
            risk_weights=RiskWeights(geo_w, log_w, inv_w),
            severity_thresholds=SeverityThresholds(
                critical=float(os.getenv("PRNC_THRESHOLD_CRITICAL", "0.80")),
                high=float(os.getenv("PRNC_THRESHOLD_HIGH", "0.60")),
                medium=float(os.getenv("PRNC_THRESHOLD_MEDIUM", "0.35")),
            ),
            reorder_point_buffer_days=int(os.getenv("PRNC_REORDER_BUFFER", "3")),
            demand_std_deviation=float(os.getenv("PRNC_DEMAND_STD", "12.0")),
            enable_conditional_skip=os.getenv("PRNC_CONDITIONAL_SKIP", "1") == "1",
        )
