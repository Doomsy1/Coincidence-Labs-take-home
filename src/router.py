from __future__ import annotations

import re
from typing import Literal

from openai import OpenAI
from pydantic import Field

from config import AppConfig
from schema import SchemaModel


CONTEXT_ONLY_PROPERTIES = {
    "assay",
    "assay type",
    "assay_type",
    "cell line",
    "cell_line",
    "species",
    "cohort",
    "timepoint",
    "time point",
    "dose",
    "sample size",
    "sample_size",
    "units",
}

ALLOWED_SECTIONS = {"results", "discussion", "abstract", "introduction", "methods"}


class QueryPlan(SchemaModel):
    category: Literal["potency", "toxicity", "mechanism", "trials", "resistance"]
    must_have_properties: list[str]
    expected_units: list[str]
    preferred_sections: list[str]
    follow_up_terms: list[str]
    comparison_rules: list[str]
    focus_entities: list[str] = Field(default_factory=list)
    disallowed_targets: list[str] = Field(default_factory=list)
    adaptive_query_templates: list[str] = Field(default_factory=list)


class QueryRouter:
    def __init__(self, *, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    @classmethod
    def from_config(cls, config: AppConfig) -> "QueryRouter":
        return cls(client=OpenAI(api_key=config.openai_api_key), model=config.models.generation)

    def plan_query(self, query: str) -> QueryPlan:
        response = self.client.responses.parse(
            model=self.model,
            text_format=QueryPlan,
            input=query,
            instructions=build_router_instructions(),
        )
        return normalize_query_plan(query, response.output_parsed)


def build_router_instructions() -> str:
    return """
Classify the user query for a multi-document drug-development corpus and return a QueryPlan.

Allowed categories only: potency, toxicity, mechanism, trials, resistance.

Field rules:
- category: choose exactly one allowed category.
- must_have_properties: short canonical property names only. Use nouns or compact
  labels like IC50, Kd, selectivity, thrombocytopenia, ORR, BRD4 phosphorylation.
  Do not use prose, checklists, or assay context unless the query explicitly asks
  for them.
- expected_units: concrete units or reporting formats such as nM, uM, %, months.
  Leave empty for qualitative properties (mechanism, trial status, resistance type)
  where numeric units do not apply.
- preferred_sections: choose from Results, Discussion, Abstract, Introduction,
  Methods. List only the 2-3 sections most likely to contain answer-bearing evidence.
- follow_up_terms: short retrieval expansion terms or synonyms for second-pass
  queries. Not full sentences.
- focus_entities: compact entities that must stay central to retrieval and filtering.
  Include compound, target, domain, trial id, or disease entities when they are core
  to the question.
- disallowed_targets: compact entities that should be downranked when they look like
  off-target or off-question matches for this query.
- adaptive_query_templates: short retrieval templates to use only if conflict
  analysis indicates that more evidence is needed.
- comparison_rules: concise rules for comparing evidence across papers. Apply the
  full conflict taxonomy where relevant:
    - direct_conflict: same context, contradictory claim
    - methodological_variation: same property, different assay or measurement method
    - temporal_update: same trial or dataset, later data cut or larger sample size
    - different_population: different species, cohort, or study phase
    - incomparable_measurement: related but structurally different property types

Category defaults:
- potency: include IC50, Kd, and selectivity unless clearly irrelevant.
- toxicity: include the key adverse event, severity/grade, incidence rate, and dose
  context when applicable.
- mechanism: include mechanism of action, binding mode, target/domain, and structural
  evidence when applicable.
- trials: include trial ID, phase, indication, enrollment, and outcomes when
  applicable.
- resistance: include resistance mechanism, prevalence/rate if available, and
  supporting molecular context when applicable.

Example (potency query):
{
  "category": "potency",
  "must_have_properties": ["IC50", "Kd", "selectivity"],
  "expected_units": ["nM", "uM"],
  "preferred_sections": ["Results", "Discussion"],
  "follow_up_terms": ["binding affinity", "kinase assay", "selectivity panel",
                      "enzyme inhibition"],
  "comparison_rules": [
    "IC50 and Kd are incomparable_measurement — related but structurally different",
    "IC50 values from different assay types are methodological_variation not direct_conflict"
  ]
}
""".strip()


def normalize_query_plan(query: str, plan: QueryPlan) -> QueryPlan:
    must_have_properties = _filter_context_only_properties(plan.must_have_properties)
    preferred_sections = _normalize_preferred_sections(plan.preferred_sections)
    focus_entities = _default_focus_entities(query, plan.category, plan.focus_entities)
    disallowed_targets = _default_disallowed_targets(plan.category, plan.disallowed_targets)
    adaptive_query_templates = _default_adaptive_query_templates(
        plan.category,
        focus_entities=focus_entities,
        adaptive_query_templates=plan.adaptive_query_templates,
    )
    if plan.category == "potency":
        must_have_properties = _merge_unique(
            must_have_properties,
            ["IC50", "Kd", "selectivity"],
        )
        expected_units = _merge_unique(plan.expected_units, ["nM", "uM"])
        preferred_sections = _merge_unique(preferred_sections, ["Results", "Discussion"])
        return plan.model_copy(
            update={
                "must_have_properties": must_have_properties,
                "expected_units": expected_units,
                "preferred_sections": preferred_sections[:3],
                "focus_entities": focus_entities,
                "disallowed_targets": disallowed_targets,
                "adaptive_query_templates": adaptive_query_templates,
            }
        )
    return plan.model_copy(
        update={
            "must_have_properties": must_have_properties,
            "preferred_sections": preferred_sections[:3],
            "focus_entities": focus_entities,
            "disallowed_targets": disallowed_targets,
            "adaptive_query_templates": adaptive_query_templates,
        }
    )


def _merge_unique(existing: list[str], required: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*existing, *required]:
        normalized = item.strip().lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            merged.append(item)
    return merged


def _filter_context_only_properties(properties: list[str]) -> list[str]:
    filtered: list[str] = []
    for item in properties:
        normalized = item.strip().lower().replace("-", " ")
        if normalized in CONTEXT_ONLY_PROPERTIES:
            continue
        filtered.append(item)
    return filtered


def _normalize_preferred_sections(sections: list[str]) -> list[str]:
    normalized_sections: list[str] = []
    seen: set[str] = set()
    for section in sections:
        candidate = section.strip()
        normalized = candidate.lower()
        if normalized not in ALLOWED_SECTIONS:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        normalized_sections.append(candidate)
    return normalized_sections


def _default_focus_entities(query: str, category: str, focus_entities: list[str]) -> list[str]:
    default_entities: list[str] = []
    compound = _extract_primary_entity(query)
    if compound:
        default_entities.append(compound)
    if category == "potency":
        default_entities.extend(["BRD4", "BD1", "BD2"])
    if category == "mechanism":
        default_entities.extend(["BRD4", "BD1"])
    return _merge_unique(focus_entities, default_entities)


def _default_disallowed_targets(category: str, disallowed_targets: list[str]) -> list[str]:
    defaults = {
        "potency": ["CYP3A4"],
        "mechanism": ["CYP3A4"],
    }
    return _merge_unique(disallowed_targets, defaults.get(category, []))


def _default_adaptive_query_templates(
    category: str,
    *,
    focus_entities: list[str],
    adaptive_query_templates: list[str],
) -> list[str]:
    primary = focus_entities[0] if focus_entities else "compound"
    defaults = {
        "potency": [
            f"{primary} orthogonal assay",
            f"{primary} assay discrepancy",
            f"{primary} full-length BRD4",
        ],
        "mechanism": [
            f"{primary} binding mode",
            f"{primary} allosteric",
            f"{primary} co-crystal structure",
        ],
        "toxicity": [
            f"{primary} adverse event grade",
            f"{primary} dose limiting toxicity",
        ],
        "trials": [
            f"{primary} expanded cohort",
            f"{primary} updated trial results",
        ],
        "resistance": [
            f"{primary} resistance mechanism",
            f"{primary} pathway compensation",
        ],
    }
    return _merge_unique(adaptive_query_templates, defaults.get(category, []))


def _extract_primary_entity(query: str) -> str | None:
    nct_match = re.search(r"\bNCT\d{8}\b", query, re.IGNORECASE)
    if nct_match:
        return nct_match.group(0).upper()
    match = re.search(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b", query)
    if match:
        return match.group(0)
    match = re.search(r"\b[A-Z]{2,}\d{2,}[A-Z0-9]*\b", query)
    if match:
        return match.group(0)
    return None
