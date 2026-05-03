"""
JSON response parser for LLM outputs.

Extracts JSON from LLM responses (handles Markdown fences, preamble text),
validates fields, and constructs typed dataclass instances.
"""

import json
import re
from typing import Any, Dict, List


def extract_json(text: str) -> Any:
    """
    Extract a JSON object or array from an LLM response.

    Handles:
    - Raw JSON
    - JSON wrapped in ```json ... ``` fences
    - JSON embedded in surrounding prose
    """
    # Try Markdown code fence first
    fence_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Try the whole text
    text_stripped = text.strip()
    try:
        return json.loads(text_stripped)
    except json.JSONDecodeError:
        pass

    # Try to find JSON array or object in the text
    for pattern in [
        r"(\[[\s\S]*\])",   # array
        r"(\{[\s\S]*\})",   # object
    ]:
        match = re.search(pattern, text)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not extract valid JSON from LLM response:\n{text[:500]}")


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp a float to [lo, hi]."""
    return max(lo, min(hi, value))


def _ensure_list(raw: Any, wrapper_keys: tuple) -> List[Any]:
    """Unwrap a dict-wrapped list or coerce a single dict into a one-element list."""
    if isinstance(raw, dict):
        for key in wrapper_keys:
            if key in raw and isinstance(raw[key], list):
                return raw[key]
        return [raw]
    if isinstance(raw, list):
        return raw
    return [raw]


def parse_risk_signals(raw: Any) -> List[Dict[str, Any]]:
    """Parse and validate a list of risk signal dicts from LLM JSON output."""
    items = _ensure_list(raw, ("signals", "risk_signals", "data"))

    signals = []
    for item in items:
        if not isinstance(item, dict):
            continue
        signals.append({
            "source": str(item.get("source", "LLM Analysis")),
            "category": str(item.get("category", "geopolitical")).lower(),
            "severity": clamp(float(item.get("severity", 0.5))),
            "confidence": clamp(float(item.get("confidence", 0.7))),
            "description": str(item.get("description", "")),
        })
    return signals


def parse_route_assessments(raw: Any) -> List[Dict[str, Any]]:
    """Parse and validate a list of route assessment dicts from LLM JSON output."""
    items = _ensure_list(raw, ("routes", "route_assessments", "data"))

    routes = []
    for item in items:
        if not isinstance(item, dict):
            continue
        nominal = max(1, int(item.get("nominal_days", 21)))
        projected = max(1, int(item.get("projected_days", 28)))
        route = {
            "origin": str(item.get("origin", "Unknown")),
            "destination": str(item.get("destination", "Unknown")),
            "nominal_days": nominal,
            "projected_days": projected,
            "reroute_via": item.get("reroute_via"),
            "delay_factor": round(projected / nominal, 2),
        }
        routes.append(route)
    return routes


def parse_inventory_data(raw: Any) -> Dict[str, Any]:
    """Parse inventory position data from LLM JSON output."""
    if isinstance(raw, list):
        raw = raw[0] if raw else {}
    if not isinstance(raw, dict):
        raw = {}

    return {
        "skus": raw.get("skus", raw.get("affected_skus", ["GEN-SKU-001"])),
        "days_of_cover": float(raw.get("days_of_cover", 15.0)),
        "mean_daily_demand": float(raw.get("mean_daily_demand", 50.0)),
    }

