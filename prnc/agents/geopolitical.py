"""
Geopolitical Risk Assessment Agent
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Evaluates regional geopolitical tensions and economic volatility,
producing scored RiskSignal objects that feed downstream stages.

Supports two modes:
- **LLM mode**: calls a configured AI model to generate real-time signals
- **Static mode**: uses a hardcoded intelligence database (fallback)
"""

from dataclasses import asdict
from typing import Any, Dict, List, Optional

from ..llm.base import LLMClient
from ..llm.parser import extract_json, parse_risk_signals
from ..prompts import geopolitical_prompt
from ..state import PipelineState, RiskCategory, RiskSignal
from ..utils import lookup_by_region

# ---------------------------------------------------------------------------
# Simulated geopolitical intelligence database (static fallback)
# ---------------------------------------------------------------------------
_REGIONAL_INTEL = {
    "south china sea": [
        RiskSignal(
            source="Maritime Threat Monitor",
            category=RiskCategory.GEOPOLITICAL,
            severity=0.88,
            confidence=0.92,
            description="Escalating naval exercises and contested territorial claims "
                        "have triggered a 34% surge in maritime insurance premiums.",
        ),
        RiskSignal(
            source="Trade Policy Tracker",
            category=RiskCategory.GEOPOLITICAL,
            severity=0.72,
            confidence=0.85,
            description="New export-control regulations on semiconductor components "
                        "threaten throughput at Kaohsiung and Shenzhen ports.",
        ),
    ],
    "middle east corridor": [
        RiskSignal(
            source="Conflict Zone Index",
            category=RiskCategory.GEOPOLITICAL,
            severity=0.91,
            confidence=0.88,
            description="Houthi-related shipping disruptions in the Bab el-Mandeb "
                        "strait have diverted 62% of container traffic.",
        ),
        RiskSignal(
            source="Sanctions Watch",
            category=RiskCategory.GEOPOLITICAL,
            severity=0.65,
            confidence=0.78,
            description="Newly imposed financial sanctions on intermediary banks are "
                        "delaying letters of credit for regional suppliers.",
        ),
    ],
    "default": [
        RiskSignal(
            source="Global Volatility Index",
            category=RiskCategory.GEOPOLITICAL,
            severity=0.55,
            confidence=0.70,
            description="Moderate economic uncertainty driven by fluctuating commodity "
                        "prices and currency devaluations.",
        ),
    ],
}


# ---------------------------------------------------------------------------
# LLM-powered assessment
# ---------------------------------------------------------------------------

def _assess_with_llm(region: str, client: LLMClient) -> List[Dict[str, Any]]:
    """Call the LLM to generate geopolitical risk signals."""
    system_prompt, user_prompt = geopolitical_prompt(region)
    response = client.generate(user_prompt, system_prompt)
    raw = extract_json(response)
    signals = parse_risk_signals(raw)
    # Ensure category is set correctly
    for s in signals:
        s["category"] = RiskCategory.GEOPOLITICAL.value
    return signals


# ---------------------------------------------------------------------------
# Graph node
# ---------------------------------------------------------------------------

def assess_geopolitical_risk(state: PipelineState) -> Dict[str, Any]:
    """
    Pipeline node: scan the target region for geopolitical and macroeconomic
    risk signals, score each one, and append them to the shared state.
    """
    region = state["region"]

    # Check for LLM client in config
    llm_clients = state.get("config", {}).get("llm_clients", {})
    client: Optional[LLMClient] = llm_clients.get("geopolitical")

    if client is not None:
        try:
            serialized = _assess_with_llm(region, client)
            mode_label = f"LLM ({client.provider_name})"
        except Exception as exc:
            print(f"  ⚠  Geopolitical LLM call failed: {exc}")
            print("  ↳  Falling back to static data.")
            signals = lookup_by_region(region, _REGIONAL_INTEL)
            serialized = [asdict(s) for s in signals]
            mode_label = "Static (fallback)"
    else:
        signals = lookup_by_region(region, _REGIONAL_INTEL)
        serialized = [asdict(s) for s in signals]
        mode_label = "Static"

    avg_severity = (
        sum(s["severity"] * s["confidence"] for s in serialized) / len(serialized)
        if serialized else 0
    )

    return {
        "risk_signals": serialized,
        "audit_trail": [
            f"[Geopolitical] ({mode_label}) Identified {len(serialized)} signal(s) "
            f"for '{region}' — avg weighted severity {avg_severity:.2f}"
        ],
    }
