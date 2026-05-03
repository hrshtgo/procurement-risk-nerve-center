"""
Mermaid diagram generator for the Procurement Risk Nerve Center.

Renders architecture, pipeline flow, and scoring-model diagrams via
the mermaid.ink public rendering API.
"""

import base64
from pathlib import Path

import requests

# Always resolve to <project_root>/images regardless of cwd
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "images"


def render_diagram(name: str, mermaid_source: str, output_dir: Path = _DEFAULT_OUTPUT_DIR) -> None:
    """Encode a Mermaid diagram and fetch the rendered PNG."""
    encoded = base64.urlsafe_b64encode(mermaid_source.encode()).decode()
    url = f"https://mermaid.ink/img/{encoded}?theme=dark&bgColor=0d1117"

    print(f"  → Rendering '{name}' ...")
    resp = requests.get(url, timeout=30)

    if resp.status_code == 200:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{name}_diagram.png"
        path.write_bytes(resp.content)
        print(f"    ✓ Saved {path}")
    else:
        print(f"    ✗ HTTP {resp.status_code} for '{name}'")


# ---------------------------------------------------------------------------
# Diagram definitions
# ---------------------------------------------------------------------------

DIAGRAMS = {
    "title": """
graph TD
    subgraph PRNC["Procurement Risk Nerve Center"]
        Engine{{"Composite Scoring Engine"}}
    end

    Geo[("Geopolitical Signals")] --> Engine
    Routes[("Logistics Route Data")] --> Engine
    Inventory[("Inventory Positions")] --> Engine

    Engine --> Mitigation["Tiered Mitigation Plan"]
    Engine --> Score["Composite Risk Score"]
    Engine --> Brief["Executive Risk Brief"]

    classDef default fill:#0d1117,stroke:#58a6ff,stroke-width:2px,color:#c9d1d9
    classDef highlight fill:#1f6feb,stroke:#c9d1d9,stroke-width:2px,color:#fff
    class Engine highlight
""",

    "architecture": """
graph LR
    CLI([CLI / main.py]) --> Pipeline["LangGraph Pipeline"]

    subgraph Agents["Assessment Agents"]
        Geo["Geopolitical Assessment"]
        Log["Logistics Route Evaluation"]
        Inv["Inventory Exposure Analysis"]
        Syn["Risk Synthesis & Mitigation"]
    end

    Pipeline --> Geo
    Geo --> Log
    Log -->|severity ≥ 0.25| Inv
    Log -->|severity < 0.25| Syn
    Inv --> Syn

    subgraph Scoring["Scoring Engines"]
        WGM["Weighted Geometric Mean"]
        CDF["Normal-CDF Stockout Model"]
        Matrix["5×5 Severity Matrix"]
    end

    Syn --> WGM
    Inv --> CDF
    Syn --> Matrix

    Syn --> Report["Executive Brief"]
""",

    "flow": """
sequenceDiagram
    participant CLI as main.py
    participant G as Geopolitical Agent
    participant L as Logistics Agent
    participant I as Inventory Agent
    participant S as Synthesis Agent

    CLI->>G: region = "South China Sea"
    G-->>L: 2 RiskSignals (avg sev 0.80)
    L-->>I: 2 RouteAssessments (worst +16d)
    Note over L,I: Conditional: skip if sev < 0.25
    I-->>S: InventoryExposure (P=97%)
    S-->>CLI: Executive Brief (Critical, score=0.81)
""",
}


if __name__ == "__main__":
    print("Procurement Risk Nerve Center — Diagram Generator\n")
    for diagram_name, source in DIAGRAMS.items():
        render_diagram(diagram_name, source)
    print("\nDone.")
