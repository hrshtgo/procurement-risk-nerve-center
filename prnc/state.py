"""
Pipeline state definitions for the Procurement Risk Nerve Center.

Uses Python dataclasses for structured signal objects and a LangGraph-
compatible TypedDict for the shared pipeline state.
"""

import operator
from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, Dict, List, Optional, TypedDict


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class RiskCategory(str, Enum):
    """Enumeration of risk dimensions assessed by the pipeline."""
    GEOPOLITICAL = "geopolitical"
    LOGISTICS = "logistics"
    INVENTORY = "inventory"


class SeverityLabel(str, Enum):
    """Human-readable severity classification for risk scores."""
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


# ---------------------------------------------------------------------------
# Structured data objects
# ---------------------------------------------------------------------------

@dataclass
class RiskSignal:
    """A single risk observation produced by an assessment agent."""
    source: str
    category: RiskCategory
    severity: float          # 0.0 – 1.0
    confidence: float        # 0.0 – 1.0
    description: str = ""

    def weighted_score(self) -> float:
        """Return the severity–confidence product used for composite scoring."""
        return self.severity * self.confidence


@dataclass
class RouteAssessment:
    """Logistics route evaluation result."""
    origin: str
    destination: str
    nominal_days: int
    projected_days: int
    reroute_via: Optional[str] = None

    @property
    def delay_factor(self) -> float:
        """Ratio of projected to nominal transit time."""
        if self.nominal_days <= 0:
            return 1.0
        return round(self.projected_days / self.nominal_days, 2)


@dataclass
class InventoryExposure:
    """Inventory risk exposure for a set of SKUs."""
    days_of_cover: float
    stockout_probability: float
    affected_skus: List[str] = field(default_factory=list)
    gap_days: float = 0.0


# ---------------------------------------------------------------------------
# LangGraph pipeline state
# ---------------------------------------------------------------------------

class PipelineState(TypedDict):
    """Shared state dictionary passed between all graph nodes."""
    region: str
    risk_signals: Annotated[List[Dict[str, Any]], operator.add]
    route_assessments: List[Dict[str, Any]]
    inventory_exposure: Dict[str, Any]
    composite_risk_score: float
    severity_label: str
    mitigation_plan: str
    audit_trail: Annotated[List[str], operator.add]
    config: Dict[str, Any]
