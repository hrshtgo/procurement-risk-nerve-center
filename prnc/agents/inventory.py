"""
Inventory Exposure Analysis Agent
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Calculates stockout probabilities for critical SKUs using projected
lead-times from the logistics evaluation and a normal-distribution
demand model.

Supports two modes:
- **LLM mode**: calls a configured AI model to generate inventory data
- **Static mode**: uses a hardcoded inventory database (fallback)
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from ..llm.base import LLMClient
from ..llm.parser import extract_json, parse_inventory_data
from ..prompts import inventory_prompt
from ..scoring import stockout_probability, severity_matrix_lookup
from ..state import (
    InventoryExposure,
    PipelineState,
    RiskCategory,
    RiskSignal,
)
from ..utils import lookup_by_region


# ---------------------------------------------------------------------------
# Simulated inventory positions (static fallback)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _InventoryPosition:
    """Typed inventory position for a regional SKU group."""
    skus: List[str]
    days_of_cover: float
    mean_daily_demand: float


_SKU_INVENTORY: Dict[str, _InventoryPosition] = {
    "south china sea": _InventoryPosition(
        skus=["MCU-7200", "DISP-4410", "BATT-LI-09"],
        days_of_cover=11.0,
        mean_daily_demand=58.0,
    ),
    "middle east corridor": _InventoryPosition(
        skus=["VALVE-HX-33", "PUMP-C12", "SEAL-KIT-08"],
        days_of_cover=32.0,
        mean_daily_demand=30.0,
    ),
    "default": _InventoryPosition(
        skus=["GEN-SKU-001"],
        days_of_cover=15.0,
        mean_daily_demand=50.0,
    ),
}

# Numeric severity score for each SeverityLabel (used by the composite scorer)
_RATING_TO_SCORE = {"Critical": 0.95, "High": 0.75, "Medium": 0.50, "Low": 0.25}


# ---------------------------------------------------------------------------
# LLM-powered inventory data
# ---------------------------------------------------------------------------

def _get_inventory_with_llm(
    region: str, routes: List[Dict[str, Any]], risk_signals: List[Dict[str, Any]],
    client: LLMClient,
) -> _InventoryPosition:
    """Call the LLM to generate inventory position data."""
    system_prompt, user_prompt = inventory_prompt(region, routes, risk_signals)
    response = client.generate(user_prompt, system_prompt)
    raw = extract_json(response)
    data = parse_inventory_data(raw)
    return _InventoryPosition(
        skus=data["skus"],
        days_of_cover=data["days_of_cover"],
        mean_daily_demand=data["mean_daily_demand"],
    )


# ---------------------------------------------------------------------------
# Graph node
# ---------------------------------------------------------------------------

def analyze_inventory_exposure(state: PipelineState) -> Dict[str, Any]:
    """
    Pipeline node: given route disruption projections, estimate stockout
    probability for critical SKUs using a statistical demand model.
    """
    region = state["region"]
    config_dict = state.get("config", {})
    demand_std = config_dict.get("demand_std_deviation", 12.0)
    buffer_days = config_dict.get("reorder_point_buffer_days", 3)

    # Check for LLM client
    llm_clients = config_dict.get("llm_clients", {})
    client: Optional[LLMClient] = llm_clients.get("inventory")

    routes = state.get("route_assessments", [])
    risk_signals = state.get("risk_signals", [])

    if client is not None:
        try:
            inv_data = _get_inventory_with_llm(region, routes, risk_signals, client)
            mode_label = f"LLM ({client.provider_name})"
        except Exception as exc:
            print(f"  ⚠  Inventory LLM call failed: {exc}")
            print("  ↳  Falling back to static data.")
            inv_data = lookup_by_region(region, _SKU_INVENTORY)
            mode_label = "Static (fallback)"
    else:
        inv_data = lookup_by_region(region, _SKU_INVENTORY)
        mode_label = "Static"

    # Use the worst-case projected lead-time
    if routes:
        lead_time = max(r["projected_days"] for r in routes)
    else:
        lead_time = 28  # fallback

    days_of_cover = inv_data.days_of_cover
    mean_demand = inv_data.mean_daily_demand

    prob = stockout_probability(
        days_of_cover=days_of_cover,
        lead_time_days=lead_time,
        demand_std=demand_std,
        mean_daily_demand=mean_demand,
    )

    gap_days = max(0.0, lead_time - days_of_cover - buffer_days)

    exposure = InventoryExposure(
        days_of_cover=days_of_cover,
        stockout_probability=round(prob, 4),
        affected_skus=list(inv_data.skus),
        gap_days=round(gap_days, 1),
    )

    # Derive severity from the 5×5 matrix
    gap_ratio = min(1.0, gap_days / max(lead_time, 1))
    signal_rating = severity_matrix_lookup(likelihood=gap_ratio, impact=prob)
    severity_score = _RATING_TO_SCORE.get(signal_rating.value, 0.5)

    inv_signal = RiskSignal(
        source="Inventory Exposure Model",
        category=RiskCategory.INVENTORY,
        severity=round(severity_score, 3),
        confidence=round(min(1.0, prob), 3),
        description=(
            f"Stockout probability {prob:.1%} over {lead_time}d lead-time; "
            f"coverage gap of {gap_days:.0f} days for {len(inv_data.skus)} SKU(s)"
        ),
    )

    return {
        "inventory_exposure": asdict(exposure),
        "risk_signals": [asdict(inv_signal)],
        "audit_trail": [
            f"[Inventory] ({mode_label}) P(stockout)={prob:.1%}, "
            f"gap={gap_days:.0f}d, affected SKUs: {', '.join(inv_data.skus)}"
        ],
    }
