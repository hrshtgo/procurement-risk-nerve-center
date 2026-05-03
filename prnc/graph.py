"""
LangGraph pipeline orchestrator for the Procurement Risk Nerve Center.

Wires the four assessment agents into a directed state-graph with
optional conditional routing (skip inventory analysis when logistics
risk is low).
"""

from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph

from .agents.geopolitical import assess_geopolitical_risk
from .agents.logistics import evaluate_logistics_routes
from .agents.inventory import analyze_inventory_exposure
from .agents.synthesis import synthesize_risk_assessment
from .state import PipelineState, RiskCategory


def _should_skip_inventory(state: PipelineState) -> str:
    """
    Conditional edge: if every logistics signal's severity is below 0.25
    AND conditional skipping is enabled in config, jump straight to
    synthesis — saving compute when risk is clearly low.
    """
    config_dict = state.get("config", {})
    skip_enabled = config_dict.get("enable_conditional_skip", True)

    if skip_enabled:
        logistics_signals = [
            s for s in state.get("risk_signals", [])
            if s.get("category") == RiskCategory.LOGISTICS.value
        ]
        if logistics_signals and all(s["severity"] < 0.25 for s in logistics_signals):
            return "synthesize"

    return "inventory"


def build_pipeline() -> CompiledStateGraph:
    """
    Construct and compile the PRNC assessment pipeline.

    Nodes
    -----
    1. geopolitical  → Scan regional risk signals
    2. logistics     → Evaluate route disruptions
    3. inventory     → Model stockout exposure  (conditionally skippable)
    4. synthesize    → Score, classify, and recommend

    Returns a compiled LangGraph runnable.
    """

    graph = StateGraph(PipelineState)  # type: ignore[arg-type]

    # Register nodes
    graph.add_node("geopolitical", assess_geopolitical_risk)  # type: ignore[arg-type]
    graph.add_node("logistics", evaluate_logistics_routes)  # type: ignore[arg-type]
    graph.add_node("inventory", analyze_inventory_exposure)  # type: ignore[arg-type]
    graph.add_node("synthesize", synthesize_risk_assessment)  # type: ignore[arg-type]

    # Edges
    graph.set_entry_point("geopolitical")
    graph.add_edge("geopolitical", "logistics")

    # Conditional: skip inventory when logistics risk is negligible
    graph.add_conditional_edges(
        "logistics",
        _should_skip_inventory,
        {
            "inventory": "inventory",
            "synthesize": "synthesize",
        },
    )

    graph.add_edge("inventory", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
