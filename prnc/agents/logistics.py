"""
Logistics Route Evaluation Agent
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Translates upstream geopolitical signals into concrete route-level
impact projections: delay factors, rerouting options, and lead-time
increases.

Supports two modes:
- **LLM mode**: calls a configured AI model to generate real-time assessments
- **Static mode**: uses a hardcoded route database (fallback)
"""

from dataclasses import asdict, replace
from typing import Any, Dict, List, Optional, Tuple

from ..llm.base import LLMClient
from ..llm.parser import extract_json, parse_risk_signals, parse_route_assessments
from ..prompts import logistics_prompt
from ..state import (
    PipelineState,
    RiskCategory,
    RiskSignal,
    RouteAssessment,
)
from ..utils import lookup_by_region

# ---------------------------------------------------------------------------
# Simulated route database (static fallback)
# ---------------------------------------------------------------------------
_ROUTE_TEMPLATES: Dict[str, List[RouteAssessment]] = {
    "south china sea": [
        RouteAssessment(
            origin="Shenzhen",
            destination="Los Angeles",
            nominal_days=18,
            projected_days=32,
            reroute_via="Lombok Strait bypass",
        ),
        RouteAssessment(
            origin="Kaohsiung",
            destination="Rotterdam",
            nominal_days=28,
            projected_days=41,
            reroute_via="Pacific–Panama corridor",
        ),
    ],
    "middle east corridor": [
        RouteAssessment(
            origin="Jebel Ali",
            destination="Hamburg",
            nominal_days=22,
            projected_days=30,
            reroute_via="Cape of Good Hope",
        ),
        RouteAssessment(
            origin="Dubai",
            destination="London",
            nominal_days=20,
            projected_days=27,
            reroute_via="Suez Canal alternative",
        ),
    ],
    "default": [
        RouteAssessment(
            origin="Generic Origin",
            destination="Generic Dest",
            nominal_days=21,
            projected_days=28,
        ),
    ],
}


def _serialize_route(route: RouteAssessment) -> Dict[str, Any]:
    """Serialize a RouteAssessment including the computed delay_factor property."""
    data = asdict(route)
    data["delay_factor"] = route.delay_factor
    return data


# ---------------------------------------------------------------------------
# LLM-powered assessment
# ---------------------------------------------------------------------------

def _evaluate_with_llm(
    region: str, geo_signals: List[Dict[str, Any]], client: LLMClient
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Call the LLM to generate logistics route assessments and signals."""
    system_prompt, user_prompt = logistics_prompt(region, geo_signals)
    response = client.generate(user_prompt, system_prompt)
    raw = extract_json(response)

    # Parse routes
    routes_raw = raw.get("routes", raw) if isinstance(raw, dict) else raw
    routes = parse_route_assessments(routes_raw)

    # Parse logistics signals
    if isinstance(raw, dict) and "signals" in raw:
        signals = parse_risk_signals(raw["signals"])
    else:
        # Generate signals from routes
        signals = []
        for rt in routes:
            delay_factor = rt.get("delay_factor", 1.0)
            severity = min(1.0, (delay_factor - 1.0) / 1.5)
            signals.append({
                "source": f"Route {rt['origin']}→{rt['destination']}",
                "category": RiskCategory.LOGISTICS.value,
                "severity": round(severity, 3),
                "confidence": 0.90,
                "description": (
                    f"Projected {rt['projected_days']}d vs nominal {rt['nominal_days']}d "
                    f"(×{delay_factor})"
                    + (f", rerouted via {rt['reroute_via']}" if rt.get("reroute_via") else "")
                ),
            })

    # Ensure category is correct
    for s in signals:
        s["category"] = RiskCategory.LOGISTICS.value

    return routes, signals


# ---------------------------------------------------------------------------
# Graph node
# ---------------------------------------------------------------------------

def evaluate_logistics_routes(state: PipelineState) -> Dict[str, Any]:
    """
    Pipeline node: assess how geopolitical disruptions translate into
    route-level delays and rerouting requirements.
    """
    region = state["region"]
    geo_signals = state.get("risk_signals", [])

    # Check for LLM client in config
    llm_clients = state.get("config", {}).get("llm_clients", {})
    client: Optional[LLMClient] = llm_clients.get("logistics")

    if client is not None:
        try:
            route_dicts, logistics_signals = _evaluate_with_llm(region, geo_signals, client)
            mode_label = f"LLM ({client.provider_name})"

            max_delay = max(
                (r["projected_days"] - r["nominal_days"] for r in route_dicts), default=0
            )

            return {
                "route_assessments": route_dicts,
                "risk_signals": logistics_signals,
                "audit_trail": [
                    f"[Logistics] ({mode_label}) Evaluated {len(route_dicts)} route(s) — "
                    f"worst-case additional delay: {max_delay} days"
                ],
            }
        except Exception as exc:
            print(f"  ⚠  Logistics LLM call failed: {exc}")
            print("  ↳  Falling back to static data.")

    # Static fallback
    routes = lookup_by_region(region, _ROUTE_TEMPLATES)

    # Amplify delay factor proportionally to geopolitical severity
    if geo_signals:
        avg_geo_severity = sum(
            s["severity"] * s["confidence"] for s in geo_signals
        ) / len(geo_signals)
        amplifier = 1.0 + (avg_geo_severity - 0.5) * 0.4
    else:
        amplifier = 1.0

    adjusted_routes = [
        replace(r, projected_days=round(r.projected_days * amplifier))
        for r in routes
    ]

    # Generate logistics-category risk signals from route data
    logistics_signals = []
    for rt in adjusted_routes:
        severity = min(1.0, (rt.delay_factor - 1.0) / 1.5)
        logistics_signals.append(
            asdict(RiskSignal(
                source=f"Route {rt.origin}→{rt.destination}",
                category=RiskCategory.LOGISTICS,
                severity=round(severity, 3),
                confidence=0.90,
                description=f"Projected {rt.projected_days}d vs nominal {rt.nominal_days}d "
                            f"(×{rt.delay_factor})"
                            + (f", rerouted via {rt.reroute_via}" if rt.reroute_via else ""),
            ))
        )

    max_delay = max(r.projected_days - r.nominal_days for r in adjusted_routes)
    mode_label = "Static"

    return {
        "route_assessments": [_serialize_route(r) for r in adjusted_routes],
        "risk_signals": logistics_signals,
        "audit_trail": [
            f"[Logistics] ({mode_label}) Evaluated {len(adjusted_routes)} route(s) — "
            f"worst-case additional delay: {max_delay} days"
        ],
    }
