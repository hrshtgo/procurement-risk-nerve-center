# Quantitative Multi-Agent Risk Orchestration with LangGraph

**How a four-stage pipeline turns raw geopolitical signals into scored, actionable procurement mitigation plans — powered by Google Gemini AI.**

---

## The Problem

Procurement risk management at scale is fundamentally a *data-fusion* challenge. Signals arrive from disparate domains — maritime threat indices, trade-policy feeds, inventory management systems — and must be reconciled into a single, defensible recommendation before a stockout erodes margin.

Most organizations tackle this with spreadsheets or, at best, a monolithic dashboard that surfaces alerts without quantifying their compounding effect. The result: decision-makers drown in flags but lack a unified severity score they can act on.

**What's missing is a framework that:**

- Decomposes risk into independently assessable dimensions
- Scores each dimension on a common numeric scale
- Propagates upstream severity into downstream projections
- Produces a single composite metric that captures compounding effects
- Generates actionable, tiered mitigation — not just alerts

---

## Design Philosophy

### Why Multi-Agent over Monolithic?

A single LLM prompt like *"assess all procurement risks for the South China Sea"* produces compelling prose but fails operationally. The output is unstructured, non-reproducible, and impossible to route through conditional logic or feed into downstream calculations.

PRNC instead decomposes the assessment into **four specialized agents**, each with a narrow mandate and a strict output schema. This yields three advantages:

1. **Composability** — Each agent can be independently tested, swapped, or bypassed without touching the others.
2. **Auditability** — Every numeric score has a clear provenance: which agent produced it, from what data, with what confidence.
3. **Conditional control flow** — The pipeline can skip entire stages based on upstream scores, something impossible with a single monolithic prompt.

### Why LangGraph over a Simple Pipeline?

A plain `for` loop through four functions would work for the happy path. LangGraph adds value in three ways:

- **Conditional edges** — The inventory stage is skipped when logistics risk is negligible, avoiding unnecessary LLM calls (and their latency + cost).
- **State reducers** — `Annotated[List[str], operator.add]` on `audit_trail` and `risk_signals` lets every node *append* to shared lists without overwriting prior entries. No manual merge logic needed.
- **Graph introspection** — The compiled graph can be visualized, serialized, and extended at runtime — useful for debugging and for adding new dimensions without refactoring.

---

## Architecture Deep Dive

### Typed State over Message Passing

LangGraph supports both message-list and TypedDict state schemas. PRNC uses the latter (`PipelineState`) because procurement risk data is inherently *tabular* — delay factors, probability values, SKU lists — and forcing it into a chat-message format would lose precision.

```python
class PipelineState(TypedDict):
    region: str
    risk_signals: Annotated[List[Dict[str, Any]], operator.add]
    route_assessments: List[Dict[str, Any]]
    inventory_exposure: Dict[str, Any]
    composite_risk_score: float
    severity_label: str
    mitigation_plan: str
    audit_trail: Annotated[List[str], operator.add]
    config: Dict[str, Any]
```

Key design decisions:

- **`risk_signals` uses `operator.add`** — Every agent appends its signals to a growing list. The geopolitical agent emits 2 signals, logistics adds 2 more, inventory adds 1 — synthesis sees all 5 without any agent needing to know about the others.
- **`route_assessments` does NOT use a reducer** — Only the logistics agent writes routes; there's no append semantic, so a plain `List` avoids accidental duplication.
- **`config` is a flat dict, not a dataclass** — LangGraph state must be JSON-serializable. The `AnalysisConfig` dataclass is converted via `dataclasses.asdict()` before injection.

### Conditional Stage Skipping

The decision function examines every logistics-category signal in the state:

```python
def _should_skip_inventory(state: PipelineState) -> str:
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
```

The 0.25 threshold was chosen empirically: below it, logistics disruptions are minor enough that inventory exposure is unlikely to differ materially from baseline. The `--no-skip` CLI flag overrides this for full-pipeline runs.

### LLM Resilience Pattern

Every agent follows a **try-LLM / fallback-static** pattern:

```
1. Check if an LLM client is configured for this agent
2. If yes → call LLM with structured prompt
   2a. If LLM responds → parse JSON → validate fields → use result
   2b. If LLM fails (network, rate limit, malformed JSON) → log warning → fall back to static
3. If no client → use static data directly
4. Append mode label to audit trail ("LLM", "Static", or "Static (fallback)")
```

This ensures the pipeline **never crashes due to an LLM failure**. The audit trail makes it transparent which agents used live AI vs. pre-built data, so consumers of the report know exactly what they're looking at.

---

## The Scoring Model in Detail

### Signal-Level: Severity × Confidence

Each agent emits `RiskSignal` dataclass instances with two bounded floats:

```python
@dataclass
class RiskSignal:
    source: str
    category: RiskCategory
    severity: float          # 0.0 – 1.0 (how bad)
    confidence: float        # 0.0 – 1.0 (how sure)
    description: str = ""

    def weighted_score(self) -> float:
        return self.severity * self.confidence
```

The product `severity × confidence` serves as the effective signal weight. This prevents a high-severity, low-confidence rumor (e.g., sev=0.90, conf=0.30 → 0.27) from outranking a moderate but well-sourced signal (e.g., sev=0.60, conf=0.85 → 0.51).

### The 5×5 Severity Matrix

Individual signals are also classified through a traditional likelihood-impact grid:

```text
             Impact →  Negligible  Minor   Moderate  Major  Catastrophic
Rare                    Low        Low     Low       Med    Med
Unlikely                Low        Low     Med       Med    High
Possible                Low        Med     Med       High   High
Likely                  Med        Med     High      High   Critical
Almost Certain          Med        High    High      Crit   Critical
```

Both `severity` (impact) and `confidence` (likelihood) are bucketed into 5 bins via `int(value * 5)`. This dual classification — numeric score *and* matrix label — gives analysts both precision and an intuitive risk rating in the executive brief.

### Composite: Weighted Geometric Mean

Category-level averages are combined multiplicatively:

```text
score = ∏ (avg_category_i) ^ weight_i
```

**Why geometric over arithmetic?** Consider a scenario:

| Dimension | Score |
|-----------|-------|
| Geopolitical | 0.90 |
| Logistics | 0.85 |
| Inventory | 0.10 |

- Arithmetic mean (equal weights): `(0.90 + 0.85 + 0.10) / 3 = 0.617` — misleadingly "High"
- Geometric mean (equal weights): `(0.90 × 0.85 × 0.10)^(1/3) = 0.42` — correctly "Medium"

The geometric mean penalizes imbalanced risk profiles, which better reflects reality: a procurement chain is only as strong as its weakest dimension.

In implementation, log-space arithmetic avoids floating-point underflow:

```python
log_score = sum(
    weight_map[cat] * math.log(max(avg, 1e-9))
    for cat, avg in averages.items()
)
composite = math.exp(log_score)
```

Categories with no signals default to 0.5 (neutral uncertainty) rather than 0.0 (which would collapse the entire geometric product to zero).

### Stockout Probability: Normal-CDF Model

The inventory agent models cumulative demand during the replenishment window as a normal distribution:

```text
Total demand ~ N(μ·L, σ²·L)
Available stock = days_of_cover × μ

P(stockout) = P(demand > stock) = 1 − Φ((S − μL) / σ√L)
```

The CDF `Φ` is approximated with the Abramowitz & Stegun rational formula (error < 7.5 × 10⁻⁸), keeping the project free of NumPy/SciPy dependencies. Edge cases are handled explicitly: `lead_time ≤ 0` returns 0.0; `demand_std = 0` reduces to a deterministic comparison.

---

## Prompt Engineering Strategy

### Structured Output via Constraint Stacking

Getting an LLM to return parseable JSON reliably requires more than "return JSON." PRNC uses a five-rule system prompt shared across all agents:

```text
1. Respond ONLY with valid JSON. No explanations, no markdown, no commentary.
2. Do NOT repeat or summarize the prompt.
3. Do NOT describe what you will do — just output the JSON directly.
4. All severity and confidence values must be floats between 0.0 and 1.0.
5. Start your response with [ or { immediately.
```

Rules 2 and 3 prevent the common failure mode where the LLM outputs *"Sure! Here's the JSON:"* before the actual data. Rule 5 creates an anchoring constraint that biases the model toward immediate JSON output.

### Context Propagation Between Agents

The logistics agent doesn't operate in isolation — it receives the geopolitical signals as serialized JSON context:

```text
Region: "South China Sea"

Geopolitical context:
[{"source": "Maritime Threat Monitor", "severity": 0.88, ...}, ...]

Output a JSON object with:
- "routes": array of 2-3 objects with origin, destination, nominal_days, projected_days, reroute_via
- "signals": array of 1-3 risk signal objects
```

This chaining ensures each downstream agent builds on the actual signals discovered upstream, producing coherent and internally consistent reports.

### Defensive Parsing

LLM responses are rarely clean. The JSON parser (`prnc/llm/parser.py`) applies a cascade of extraction strategies:

1. Try Markdown `\`\`\`json ... \`\`\`` fence extraction
2. Try parsing the entire response as JSON
3. Regex-search for the first JSON array `[...]` or object `{...}`
4. Raise a descriptive error (triggering the static fallback)

After extraction, field-level validation clamps severity/confidence to [0, 1] and coerces types, so a stray `"severity": "high"` doesn't crash the scoring engine.

---

## Implementation Details

### 1. Geopolitical Assessment

In **Gemini AI mode**, the agent sends the target region to Google Gemini with a structured prompt that requests 2–4 risk signal objects covering tensions, sanctions, military activity, and trade restrictions. The response is parsed into `RiskSignal` objects tagged with `RiskCategory.GEOPOLITICAL`.

In **static mode**, the agent queries a pre-built regional intelligence database. The lookup uses fuzzy matching — `"south china sea"`, `"South China Sea"`, and `"SCS"` all resolve to the same entries, with a `"default"` key as the final fallback.

### 2. Logistics Route Evaluation

Reads upstream geopolitical signals and — in AI mode — sends them as context to Gemini, asking for route assessments with origin/destination ports, nominal vs. projected transit times, and rerouting options.

In static mode, delay factors are amplified proportionally to geopolitical severity:

```python
amplifier = 1.0 + (avg_geo_severity - 0.5) * 0.4
```

This keeps projections anchored to the baseline while allowing ±20% swing based on the threat level. Routes are modeled as `RouteAssessment` dataclasses with a computed `delay_factor` property (`projected_days / nominal_days`).

### 3. Inventory Exposure Analysis

Takes the worst-case projected lead-time from the route assessments and feeds it into the normal-CDF stockout model. In AI mode, Gemini generates region-appropriate SKU codes and inventory positions (days of cover, mean daily demand).

The result is converted into an inventory-category risk signal with `severity = P(stockout)` and `confidence = 1.0` (the statistical model is deterministic given its inputs).

### 4. Risk Synthesis

Aggregates every `RiskSignal` emitted across all prior stages, computes the composite score, and classifies severity via threshold mapping:

| Score Range | Classification |
|-------------|---------------|
| ≥ 0.80 | Critical |
| ≥ 0.60 | High |
| ≥ 0.35 | Medium |
| < 0.35 | Low |

In AI mode, Gemini generates a context-specific mitigation plan that references actual routes, SKUs, and signals from the pipeline. In static mode, pre-built mitigation tiers are selected. The final output is a structured executive brief with full audit trail.

---

## Production Considerations

While PRNC is designed as a framework and reference implementation, teams considering production deployment should evaluate these areas:

### Data Source Integration

The static agents serve as templates. In production, replace them with:

- **Geopolitical:** GDELT, ACLED, or commercial intelligence APIs (e.g., Dataminr, Recorded Future) for real-time event detection
- **Logistics:** AIS vessel tracking (MarineTraffic, Spire), port congestion feeds (Project44, FourKites), carrier API integrations
- **Inventory:** ERP system APIs (SAP S/4HANA, Oracle SCM, NetSuite) for live stock positions and demand forecasts

### LLM Cost and Latency

Each Gemini AI pipeline run makes 4 LLM calls (one per agent). At Gemini's free tier, the built-in call pacer adds ~5 seconds between calls, totaling ~25 seconds per run. For production with paid API access:

- Remove or reduce the call delay
- Consider caching LLM responses for repeated analyses of the same region within a time window
- Evaluate running agents in parallel where there are no data dependencies (geopolitical has no upstream dependency)

### Validation and Human-in-the-Loop

AI-generated risk signals should be treated as *draft assessments*. Before executive distribution:

- Cross-reference signals against authoritative sources (government advisories, carrier bulletins)
- Implement a review/approval workflow for "Critical" classifications
- Track prediction accuracy over time to calibrate confidence scores

### Observability

The `audit_trail` field provides basic provenance. Production systems should extend this with:

- Structured logging (timestamp, agent, latency, token count)
- LLM response caching and replay for debugging
- Alerting on fallback-to-static events (indicates LLM reliability issues)

---

## Takeaways

1. **Structured signals beat free text.** Typed dataclasses with numeric fields make every downstream calculation deterministic and auditable.

2. **Geometric means expose compounding risk.** Arithmetic averaging can hide a single catastrophic dimension; multiplicative aggregation cannot.

3. **Conditional routing saves compute and reduces noise.** Skipping irrelevant stages keeps the output focused on dimensions that actually matter for a given scenario.

4. **LLM + deterministic scoring = best of both worlds.** Gemini generates rich, region-specific intelligence while the scoring model applies rigorous quantitative analysis — combining AI creativity with mathematical precision.

5. **Resilient fallbacks are non-negotiable.** Every LLM call can fail. The try/fallback pattern ensures the pipeline always produces a result, with the audit trail making the data provenance transparent.

6. **State graphs are inherently extensible.** Adding a fifth agent (e.g., supplier financial health, regulatory compliance) requires only a new module, a new node registration, and one additional edge — zero changes to existing agents.

---

## Disclaimer

This project uses Google Gemini AI for real-time risk intelligence generation and a pre-built static dataset for demo purposes. Production deployments should validate AI-generated signals against authoritative sources and implement appropriate access controls.

The risk scores and mitigation recommendations are illustrative. They should not be used as the sole basis for procurement decisions without domain-expert review.

*Full source code and setup instructions: [GitHub Repository](https://github.com/hrshtgo/procurement-risk-nerve-center)*

*Tags: langgraph, multi-agent-systems, procurement, risk-scoring, gemini-ai, python*
