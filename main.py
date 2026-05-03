#!/usr/bin/env python3
"""
Procurement Risk Nerve Center — CLI Entry Point
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run a full risk-assessment pipeline for a given procurement region.

Usage
-----
    python main.py              # interactive menu
    python main.py --no-skip    # disable conditional inventory skip
"""

import argparse
import sys
from dataclasses import asdict, replace
from typing import Dict, Optional

from langgraph.graph.state import CompiledStateGraph

from prnc.config import AnalysisConfig
from prnc.graph import build_pipeline
from prnc.llm.base import LLMClient
from prnc.menu import run_menu


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Procurement Risk Nerve Center — multi-agent risk assessment",
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Disable conditional skipping of the inventory stage",
    )
    return parser.parse_args()


def run(
    region: str,
    config: AnalysisConfig,
    llm_clients: Dict[str, Optional[LLMClient]],
) -> None:
    """Execute the full PRNC pipeline and print the executive brief."""
    print(f"\n⏳  Initialising Procurement Risk Nerve Center for: {region}\n")

    # Show which agents use LLM vs static
    for agent_name in ["geopolitical", "logistics", "inventory", "synthesis"]:
        client = llm_clients.get(agent_name)
        if client:
            print(f"  🤖 {agent_name:15s} → {client.provider_name} ({client.model})")
        else:
            print(f"  📊 {agent_name:15s} → Static data")
    print()

    pipeline: CompiledStateGraph = build_pipeline()

    # Build config dict — include llm_clients so agents can access them
    config_dict = asdict(config)
    config_dict["llm_clients"] = llm_clients

    initial_state = {
        "region": region,
        "risk_signals": [],
        "route_assessments": [],
        "inventory_exposure": {},
        "composite_risk_score": 0.0,
        "severity_label": "",
        "mitigation_plan": "",
        "audit_trail": [],
        "config": config_dict,
    }

    try:
        result = pipeline.invoke(initial_state)  # type: ignore[attr-defined]
        print(result["mitigation_plan"])

    except Exception as exc:
        print(f"\n❌  Pipeline execution failed: {exc}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    """CLI entry point: show interactive menu and run the pipeline."""
    args = _parse_args()
    config = AnalysisConfig.from_env()

    if args.no_skip:
        config = replace(config, enable_conditional_skip=False)

    # Interactive menu handles data source + region selection
    region, llm_clients = run_menu()

    run(region, config, llm_clients)


if __name__ == "__main__":
    main()
