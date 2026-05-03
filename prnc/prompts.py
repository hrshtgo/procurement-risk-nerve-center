"""
Prompt templates for each pipeline agent.

Each function returns a (system_prompt, user_prompt) tuple ready to send
to an LLM.  All prompts instruct the model to reply with strict JSON so
the parser can extract structured data.
"""

import json
from typing import Any, Dict, List, Tuple


# ---------------------------------------------------------------------------
# System prompt shared across all agents
# ---------------------------------------------------------------------------

_SYSTEM_BASE = (
    "You are an expert procurement risk analyst. "
    "IMPORTANT RULES:\n"
    "1. Respond ONLY with valid JSON. No explanations, no markdown, no commentary.\n"
    "2. Do NOT repeat or summarize the prompt.\n"
    "3. Do NOT describe what you will do — just output the JSON directly.\n"
    "4. All severity and confidence values must be floats between 0.0 and 1.0.\n"
    "5. Start your response with [ or { immediately."
)


# ---------------------------------------------------------------------------
# Geopolitical Agent
# ---------------------------------------------------------------------------

def geopolitical_prompt(region: str) -> Tuple[str, str]:
    """Prompt to generate geopolitical risk signals for a region."""
    system = _SYSTEM_BASE
    user = f"""Region: "{region}"

Output a JSON array of 2-4 risk signal objects about geopolitical risks in this region.

Schema for each object:
{{"source": "string", "category": "geopolitical", "severity": 0.0-1.0, "confidence": 0.0-1.0, "description": "string"}}

Output ONLY the JSON array. Start with ["""
    return system, user


# ---------------------------------------------------------------------------
# Logistics Agent
# ---------------------------------------------------------------------------

def logistics_prompt(region: str, geo_signals: List[Dict[str, Any]]) -> Tuple[str, str]:
    """Prompt to generate logistics route assessments given geopolitical context."""
    system = _SYSTEM_BASE
    signals_context = json.dumps(geo_signals, indent=2)

    user = f"""Region: "{region}"

Geopolitical context:
{signals_context}

Output a JSON object with these two keys:
- "routes": array of 2-3 objects, each with: "origin" (string), "destination" (string), "nominal_days" (int), "projected_days" (int), "reroute_via" (string or null)
- "signals": array of 1-3 objects, each with: "source" (string), "category" ("logistics"), "severity" (0.0-1.0), "confidence" (0.0-1.0), "description" (string)

Output ONLY the JSON object. Start with {{"""
    return system, user


# ---------------------------------------------------------------------------
# Inventory Agent
# ---------------------------------------------------------------------------

def inventory_prompt(
    region: str,
    routes: List[Dict[str, Any]],
    risk_signals: List[Dict[str, Any]],
) -> Tuple[str, str]:
    """Prompt to generate inventory exposure data given logistics context."""
    system = _SYSTEM_BASE
    routes_context = json.dumps(routes, indent=2)
    signals_context = json.dumps(risk_signals, indent=2)

    user = f"""Region: "{region}"

Risk signals:
{signals_context}

Route disruptions:
{routes_context}

Output a JSON object with:
- "skus": array of 2-4 realistic SKU code strings for this region
- "days_of_cover": float (current inventory days of cover)
- "mean_daily_demand": float (average daily demand in units)

Output ONLY the JSON object. Start with {{"""
    return system, user


# ---------------------------------------------------------------------------
# Synthesis Agent
# ---------------------------------------------------------------------------

def synthesis_prompt(
    region: str,
    risk_signals: List[Dict[str, Any]],
    routes: List[Dict[str, Any]],
    inventory_exposure: Dict[str, Any],
    composite_score: float,
    severity_label: str,
) -> Tuple[str, str]:
    """Prompt to generate a detailed mitigation plan."""
    system = (
        "You are an expert procurement risk analyst. "
        "Provide a detailed, actionable mitigation plan. "
        "Use bullet points with ▸ markers. "
        "Do NOT output JSON. Output plain text only. "
        "Do NOT repeat or summarize the input data."
    )

    context = json.dumps({
        "region": region,
        "composite_risk_score": composite_score,
        "severity": severity_label,
        "risk_signals": risk_signals,
        "route_assessments": routes,
        "inventory_exposure": inventory_exposure,
    }, indent=2)

    user = f"""Risk assessment data:
{context}

Write a mitigation plan for "{severity_label}" severity with these tiers:
▸ IMMEDIATE (24-48h actions)
▸ SHORT-TERM (1-2 week actions)
▸ STRATEGIC (30-90 day actions)
▸ GOVERNANCE (escalation and reviews)

Reference specific routes, SKUs, and signals from the data. Plain text only, no JSON."""
    return system, user
