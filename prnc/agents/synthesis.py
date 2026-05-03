"""
Risk Synthesis Agent
~~~~~~~~~~~~~~~~~~~~~

Terminal node that aggregates all upstream signals, computes a composite
risk score, and formulates a tiered mitigation plan.

Supports two modes:
- **LLM mode**: calls a configured AI model for the mitigation plan
- **Static mode**: uses hardcoded mitigation tiers (fallback)
"""

from typing import Any, Dict, Optional

from ..config import RiskWeights, SeverityThresholds
from ..llm.base import LLMClient
from ..prompts import synthesis_prompt
from ..scoring import classify_severity, compute_composite_risk, severity_matrix_lookup
from ..state import PipelineState, SeverityLabel


# ---------------------------------------------------------------------------
# Mitigation tiers (static fallback)
# ---------------------------------------------------------------------------

_MITIGATION_TIERS = {
    SeverityLabel.CRITICAL: (
        "▸ IMMEDIATE: Activate emergency air-freight for all affected SKUs.\n"
        "▸ SHORT-TERM: Engage pre-qualified alternate suppliers in low-risk regions.\n"
        "▸ STRATEGIC: Initiate dual-sourcing contracts and forward-buy raw materials "
        "at current spot prices.\n"
        "▸ GOVERNANCE: Escalate to C-suite; convene cross-functional war-room within 24 h."
    ),
    SeverityLabel.HIGH: (
        "▸ IMMEDIATE: Pre-book partial air-freight capacity as insurance.\n"
        "▸ SHORT-TERM: Increase safety-stock targets by 40% for impacted SKUs.\n"
        "▸ STRATEGIC: Fast-track supplier qualification in alternate geographies.\n"
        "▸ GOVERNANCE: Brief VP-level stakeholders; schedule weekly risk reviews."
    ),
    SeverityLabel.MEDIUM: (
        "▸ MONITOR: Increase signal-scanning cadence to daily.\n"
        "▸ TACTICAL: Top-up buffer inventory where lead-time variance exceeds 20%.\n"
        "▸ PLANNING: Model scenario-based demand shifts for the next 90 days."
    ),
    SeverityLabel.LOW: (
        "▸ ROUTINE: Continue standard replenishment cycles.\n"
        "▸ PREPAREDNESS: Validate backup-supplier contact lists quarterly."
    ),
}


# ---------------------------------------------------------------------------
# LLM-powered mitigation plan
# ---------------------------------------------------------------------------

def _generate_mitigation_with_llm(
    state: PipelineState, composite: float, label: SeverityLabel, client: LLMClient
) -> str:
    """Call the LLM to generate a detailed mitigation plan."""
    system_prompt, user_prompt = synthesis_prompt(
        region=state["region"],
        risk_signals=state.get("risk_signals", []),
        routes=state.get("route_assessments", []),
        inventory_exposure=state.get("inventory_exposure", {}),
        composite_score=composite,
        severity_label=label.value,
    )
    return client.generate(user_prompt, system_prompt)


# ---------------------------------------------------------------------------
# Report formatter
# ---------------------------------------------------------------------------

def _format_report(
    state: PipelineState, composite: float, label: SeverityLabel,
    mitigation_text: str,
) -> str:
    """Build a structured executive risk report."""
    region = state["region"]
    signals = state.get("risk_signals", [])
    routes = state.get("route_assessments", [])
    exposure = state.get("inventory_exposure", {})
    trail = state.get("audit_trail", [])

    lines = [
        "╔══════════════════════════════════════════════════════════════╗",
        "║        PROCUREMENT RISK NERVE CENTER — EXECUTIVE BRIEF       ║",
        "╚══════════════════════════════════════════════════════════════╝",
        "",
        f"  Region Under Analysis : {region}",
        f"  Composite Risk Score  : {composite:.2f} / 1.00",
        f"  Severity Classification: {label.value}",
        "",
        "─── RISK SIGNALS ───────────────────────────────────────────────",
    ]

    for i, sig in enumerate(signals, 1):
        signal_label = severity_matrix_lookup(
            likelihood=sig["confidence"],
            impact=sig["severity"],
        )
        lines.append(
            f"  {i}. [{sig['category'].upper()}] {sig['description']}"
            f"  (sev={sig['severity']:.2f}, conf={sig['confidence']:.2f}"
            f", rating={signal_label.value})"
        )

    lines.append("")
    lines.append("─── ROUTE IMPACT ───────────────────────────────────────────────")
    for rt in routes:
        reroute = f" via {rt['reroute_via']}" if rt.get("reroute_via") else ""
        lines.append(
            f"  • {rt['origin']} → {rt['destination']}: "
            f"{rt['nominal_days']}d → {rt['projected_days']}d "
            f"(×{rt['delay_factor']}){reroute}"
        )

    lines.append("")
    lines.append("─── INVENTORY EXPOSURE ─────────────────────────────────────────")
    if exposure:
        lines.append(f"  Days of Cover      : {exposure.get('days_of_cover', 'N/A')}")
        lines.append(f"  Stockout Probability: {exposure.get('stockout_probability', 0):.1%}")
        lines.append(f"  Coverage Gap       : {exposure.get('gap_days', 0):.0f} days")
        lines.append(f"  Affected SKUs      : {', '.join(exposure.get('affected_skus', []))}")

    lines.append("")
    lines.append("─── RECOMMENDED ACTIONS ────────────────────────────────────────")
    lines.append(mitigation_text)

    lines.append("")
    lines.append("─── AUDIT TRAIL ────────────────────────────────────────────────")
    for entry in trail:
        lines.append(f"  ✓ {entry}")

    lines.append("")
    lines.append("════════════════════════════════════════════════════════════════")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Graph node
# ---------------------------------------------------------------------------

def synthesize_risk_assessment(state: PipelineState) -> Dict[str, Any]:
    """
    Terminal pipeline node: compute composite risk, classify severity,
    and generate the executive mitigation report.
    """
    config_dict = state.get("config", {})
    weights = RiskWeights.from_dict(config_dict.get("risk_weights", {}))
    thresholds = SeverityThresholds.from_dict(config_dict.get("severity_thresholds", {}))

    signals = state.get("risk_signals", [])
    composite = compute_composite_risk(signals, weights)
    label = classify_severity(composite, thresholds)

    # Check for LLM client
    llm_clients = config_dict.get("llm_clients", {})
    client: Optional[LLMClient] = llm_clients.get("synthesis")

    if client is not None:
        try:
            mitigation_text = _generate_mitigation_with_llm(state, composite, label, client)
            mode_label = f"LLM ({client.provider_name})"
        except Exception as exc:
            print(f"  ⚠  Synthesis LLM call failed: {exc}")
            print("  ↳  Falling back to static mitigation tiers.")
            mitigation_text = _MITIGATION_TIERS.get(label, "No specific actions required.")
            mode_label = "Static (fallback)"
    else:
        mitigation_text = _MITIGATION_TIERS.get(label, "No specific actions required.")
        mode_label = "Static"

    report = _format_report(state, composite, label, mitigation_text)

    return {
        "composite_risk_score": round(composite, 4),
        "severity_label": label.value,
        "mitigation_plan": report,
        "audit_trail": [
            f"[Synthesis] ({mode_label}) Composite={composite:.4f}, Severity={label.value}"
        ],
    }
