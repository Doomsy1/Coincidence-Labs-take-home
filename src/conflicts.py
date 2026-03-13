from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from pydantic import Field

from claim_semantics import canonicalize_claim
from config import AppConfig
from schema import (
    AtomicClaim,
    ClaimType,
    ConflictGroup,
    ConflictStatus,
    SchemaModel,
    SingletonObservation,
)


class ConflictClassificationOutput(SchemaModel):
    status: ConflictStatus
    reasoning: str
    resolution_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    needs_more_retrieval: bool = False
    recommended_followup_queries: list[str] = Field(default_factory=list)


def normalize_property_name(property_name: str) -> str:
    return property_name.strip().lower()


def group_claims_by_property(
    claims: Sequence[AtomicClaim],
) -> dict[str, list[AtomicClaim]]:
    groups: dict[str, list[AtomicClaim]] = OrderedDict()
    for claim in claims:
        canonical_claim = canonicalize_claim(claim)
        key = canonical_claim.grouping_key or normalize_property_name(canonical_claim.property_name)
        groups.setdefault(key, []).append(canonical_claim)
    return groups


def partition_claim_groups(
    claims: Sequence[AtomicClaim],
) -> tuple[list[tuple[str, list[AtomicClaim]]], list[tuple[str, list[AtomicClaim]]]]:
    comparative_groups: list[tuple[str, list[AtomicClaim]]] = []
    singleton_groups: list[tuple[str, list[AtomicClaim]]] = []
    for property_name, property_claims in group_claims_by_property(claims).items():
        comparative_claims = [claim for claim in property_claims if _is_comparative_claim(claim)]
        if len(comparative_claims) >= 2:
            comparative_groups.append((property_name, comparative_claims))
        else:
            for claim in comparative_claims:
                singleton_groups.append((claim.grouping_key or property_name, [claim]))
        for claim in property_claims:
            if claim in comparative_claims:
                continue
            singleton_groups.append((claim.grouping_key or property_name, [claim]))
    return comparative_groups, singleton_groups


def build_singleton_observations(claims: Sequence[AtomicClaim]) -> list[SingletonObservation]:
    _, singleton_groups = partition_claim_groups(claims)
    family_claim_ids = {
        claim.claim_id
        for _, family_claims, _ in build_comparison_family_groups(claims)
        for claim in family_claims
    }
    observations: list[SingletonObservation] = []
    for property_name, property_claims in singleton_groups:
        claim = property_claims[0]
        if claim.claim_id in family_claim_ids:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", property_name.lower()).strip("_")
        observations.append(
            SingletonObservation(
                singleton_id=f"singleton::{slug}::{claim.claim_id}",
                property_name=claim.grouping_label or property_name,
                paper_id=claim.paper_id,
                claim_id=claim.claim_id,
                claim_type=claim.claim_type,
                source_chunk_id=claim.source_chunk_id,
                value_text=claim.value_text,
            )
        )
    return observations


class ConflictClassifier:
    def __init__(self, *, client: OpenAI, model: str, max_parallel_requests: int = 8) -> None:
        self.client = client
        self.model = model
        self.max_parallel_requests = max_parallel_requests

    @classmethod
    def from_config(cls, config: AppConfig) -> "ConflictClassifier":
        return cls(
            client=OpenAI(api_key=config.openai_api_key),
            model=config.models.conflict_analysis,
            max_parallel_requests=config.openai.max_parallel_requests,
        )

    def classify_conflicts(self, claims: Sequence[AtomicClaim]) -> list[ConflictGroup]:
        canonical_claims = [canonicalize_claim(claim) for claim in claims]
        property_groups, _ = partition_claim_groups(canonical_claims)
        family_groups = build_comparison_family_groups(canonical_claims)
        all_groups: list[tuple[str, list[AtomicClaim], str | None, str]] = [
            (property_claims[0].grouping_label or property_name, property_claims, property_name, "property")
            for property_name, property_claims in property_groups
        ] + [
            (family_label, family_claims, family_key, "family")
            for family_label, family_claims, family_key in family_groups
        ]
        if not all_groups:
            return []
        if len(all_groups) == 1 or self.max_parallel_requests == 1:
            return [
                self.classify_group(
                    group_name,
                    group_claims,
                    comparison_scope=comparison_scope,
                    comparison_key=comparison_key,
                )
                for group_name, group_claims, comparison_key, comparison_scope in all_groups
            ]

        groups_by_index: dict[int, ConflictGroup] = {}
        max_workers = min(self.max_parallel_requests, len(all_groups))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self.classify_group,
                    group_name,
                    group_claims,
                    comparison_scope=comparison_scope,
                    comparison_key=comparison_key,
                ): index
                for index, (group_name, group_claims, comparison_key, comparison_scope) in enumerate(all_groups)
            }
            for future in as_completed(futures):
                groups_by_index[futures[future]] = future.result()

        return [groups_by_index[index] for index in range(len(all_groups))]

    def classify_group(
        self,
        property_name: str,
        claims: Sequence[AtomicClaim],
        *,
        comparison_scope: str = "property",
        comparison_key: str | None = None,
    ) -> ConflictGroup:
        response = self.client.responses.parse(
            model=self.model,
            text_format=ConflictClassificationOutput,
            input=self._group_input_text(
                property_name,
                claims,
                comparison_scope=comparison_scope,
                comparison_key=comparison_key,
            ),
            instructions=build_conflict_classification_instructions(),
            text={"verbosity": "low"},
        )
        parsed = ConflictClassificationOutput.model_validate(response.output_parsed)
        parsed = _apply_deterministic_overrides(
            parsed,
            claims,
            comparison_scope=comparison_scope,
            comparison_key=comparison_key,
        )
        return self._build_conflict_group(
            property_name,
            claims,
            parsed,
            comparison_scope=comparison_scope,
            comparison_key=comparison_key,
        )

    def _build_conflict_group(
        self,
        property_name: str,
        claims: Sequence[AtomicClaim],
        parsed: ConflictClassificationOutput,
        *,
        comparison_scope: str,
        comparison_key: str | None,
    ) -> ConflictGroup:
        slug = re.sub(r"[^a-z0-9]+", "_", property_name.lower()).strip("_")
        if comparison_scope == "family":
            conflict_id = f"conflict::family::{slug}::{parsed.status.value}"
        else:
            conflict_id = f"conflict::{slug}::{parsed.status.value}"
        return ConflictGroup(
            conflict_id=conflict_id,
            property_name=property_name,
            grouping_key=comparison_key if comparison_scope == "property" else comparison_key,
            comparison_scope=comparison_scope,
            comparison_key=comparison_key,
            status=parsed.status,
            participating_papers=sorted({claim.paper_id for claim in claims}),
            claim_ids=[claim.claim_id for claim in claims],
            reasoning=parsed.reasoning,
            resolution_confidence=parsed.resolution_confidence,
            needs_more_retrieval=parsed.needs_more_retrieval,
            recommended_followup_queries=parsed.recommended_followup_queries,
        )

    def _group_input_text(
        self,
        property_name: str,
        claims: Sequence[AtomicClaim],
        *,
        comparison_scope: str,
        comparison_key: str | None,
    ) -> str:
        lines = [
            f"property_name: {property_name}",
            f"grouping_key: {comparison_key}",
            f"comparison_scope: {comparison_scope}",
            f"comparison_key: {comparison_key}",
            f"claim_count: {len(claims)}",
        ]
        for index, claim in enumerate(claims, start=1):
            lines.extend(
                [
                    f"claim_{index}:",
                    f"  claim_id: {claim.claim_id}",
                    f"  paper_id: {claim.paper_id}",
                    f"  source_chunk_id: {claim.source_chunk_id}",
                    f"  claim_type: {claim.claim_type.value}",
                    f"  canonical_property: {claim.canonical_property}",
                    f"  grouping_key: {claim.grouping_key}",
                    f"  grouping_label: {claim.grouping_label}",
                    f"  property_name: {claim.property_name}",
                    f"  value_text: {claim.value_text}",
                    f"  units: {claim.units}",
                    f"  assay_type: {claim.assay_type}",
                    f"  measurement_method: {claim.measurement_method}",
                    f"  species: {claim.species}",
                    f"  trial_id: {claim.trial_id}",
                    f"  trial_phase: {claim.trial_phase}",
                    f"  cohort: {claim.cohort}",
                    f"  timepoint: {claim.timepoint}",
                    f"  dose: {claim.dose}",
                    f"  sample_size: {claim.sample_size}",
                    f"  context_notes: {claim.context_notes}",
                    f"  nct_ids: {', '.join(claim.nct_ids)}",
                ]
            )
        return "\n".join(lines)


def build_conflict_classification_instructions() -> str:
    return """
Classify the relationship among claims.

Allowed status values:
- agreement
- complementary_evidence
- methodological_variation
- temporal_update
- different_population
- incomparable_measurement
- direct_conflict
- insufficient_evidence

Rules:
- Use only the provided claims.
- Do not use dataset-specific assumptions or hardcoded paper identities.
- comparison_scope tells you whether the claims share an exact property label (`property`) or were grouped into a broader related-measurement family (`family`).
- For family comparisons, focus on how related measurements should be compared across the family key. Different measurement types for the same family often imply incomparable_measurement.
- Prefer agreement when the claims are materially consistent.
- When the same conceptual property has numerically different values across papers and the
  claim context differs by assay, construct, lab method, or related setup, prefer methodological_variation over agreement.
- Reserve agreement for materially matching values reported in effectively the same measurement context.
- Use complementary_evidence when claims add scope or mechanism without contradicting each other.
- Grouped prevalence or response-rate claims with materially different numeric values should not default to complementary_evidence unless the provided claim details clearly show different populations, phases, or temporal readouts.
- Use methodological_variation when the same kind of measurement differs across assay setup, construct, lab method, or other methodological context.
- Use temporal_update when the claims appear to reflect different readouts of the same underlying study or trial over time.
- Use different_population when differences are explained by species, cohort, disease, phase, or other population/context mismatch.
- Use incomparable_measurement when the claims use different measurement types that are related but not directly comparable.
- Use direct_conflict only when the claims are genuinely incompatible in comparable context.
- Use insufficient_evidence when there is too little information to classify confidently.
- reasoning must explain the status using only the provided claim details.
- Set needs_more_retrieval to true only if more evidence would plausibly resolve uncertainty or contradiction.
- recommended_followup_queries should be short search phrases and should usually be empty unless needs_more_retrieval is true.

Example:
Input claims:
- property_name: binding potency
- claim A: claim_type=ic50, value_text=12 nM, assay_type=TR-FRET
- claim B: claim_type=kd, value_text=2.3 nM, assay_type=ITC

Output:
{
  "status": "incomparable_measurement",
  "reasoning": "The claims describe different measurement types. IC50 is a functional potency readout, while Kd is a binding affinity constant, so direct numeric comparison is not valid.",
  "resolution_confidence": 0.95,
  "needs_more_retrieval": false,
  "recommended_followup_queries": []
}
""".strip()


def classify_conflicts(
    claims: Sequence[AtomicClaim],
    *,
    classifier: ConflictClassifier,
) -> list[ConflictGroup]:
    return classifier.classify_conflicts(claims)


def build_comparison_family_groups(
    claims: Sequence[AtomicClaim],
) -> list[tuple[str, list[AtomicClaim], str]]:
    families: dict[str, list[AtomicClaim]] = OrderedDict()
    property_names_by_family: dict[str, set[str]] = {}
    claim_types_by_family: dict[str, set[str]] = {}
    for claim in claims:
        if not _is_comparative_claim(claim):
            continue
        family_key = comparison_family_key_for_claim(claim)
        if family_key is None:
            continue
        families.setdefault(family_key, []).append(claim)
        property_names_by_family.setdefault(family_key, set()).add(
            claim.grouping_key or normalize_property_name(claim.property_name)
        )
        claim_types_by_family.setdefault(family_key, set()).add(claim.canonical_property or claim.claim_type.value)

    groups: list[tuple[str, list[AtomicClaim], str]] = []
    for family_key, family_claims in families.items():
        if len(property_names_by_family[family_key]) < 2:
            continue
        if len(claim_types_by_family[family_key]) < 2:
            continue
        groups.append((family_label_for_key(family_key), family_claims, family_key))
    return groups


def comparison_family_key_for_claim(claim: AtomicClaim) -> str | None:
    claim = canonicalize_claim(claim)
    if claim.canonical_property in {"ic50", "kd"}:
        subject = _comparison_subject(
            claim.grouping_key,
            prefixes=["ic50", "kd"],
        )
        if not subject:
            return None
        return f"potency::{subject}"
    return None


def family_label_for_key(family_key: str) -> str:
    family_type, subject = family_key.split("::", 1)
    if family_type == "potency":
        return f"potency family ({subject})"
    return f"{family_type} family ({subject})"


def _comparison_subject(property_name: str, *, prefixes: Sequence[str]) -> str | None:
    paren_match = re.search(r"\(([^)]+)\)", property_name)
    if paren_match:
        return paren_match.group(1).strip()
    cleaned = property_name
    for prefix in prefixes:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip(" :-_/")
            break
    return cleaned or None


def _apply_deterministic_overrides(
    parsed: ConflictClassificationOutput,
    claims: Sequence[AtomicClaim],
    *,
    comparison_scope: str,
    comparison_key: str | None,
) -> ConflictClassificationOutput:
    if comparison_scope == "family" and _is_mixed_potency_family(claims):
        return parsed.model_copy(
            update={
                "status": ConflictStatus.INCOMPARABLE_MEASUREMENT,
                "reasoning": "The family mixes IC50 and Kd measurements for the same subject, so the values are related but not directly comparable.",
                "resolution_confidence": max(parsed.resolution_confidence or 0.0, 0.95),
                "needs_more_retrieval": False,
                "recommended_followup_queries": [],
            }
        )

    if (
        parsed.status is ConflictStatus.COMPLEMENTARY_EVIDENCE
        and _is_prevalence_or_response_group(claims, comparison_key)
        and _has_material_numeric_difference(claims)
        and not _reasoning_mentions_population_or_temporal_basis(parsed.reasoning)
    ):
        if _is_resistance_temporal_progression_group(claims, comparison_key):
            return parsed.model_copy(
                update={
                    "status": ConflictStatus.TEMPORAL_UPDATE,
                    "reasoning": "The grouped prevalence claims reflect baseline versus progression readouts for the same phosphorylation marker, so they are better treated as a temporal update than complementary evidence.",
                }
            )
        if _has_material_population_difference(claims):
            return parsed.model_copy(
                update={
                    "status": ConflictStatus.DIFFERENT_POPULATION,
                    "reasoning": "The grouped prevalence claims differ across materially distinct populations or study contexts, so they are better treated as different_population than complementary_evidence.",
                }
            )
        return parsed.model_copy(
            update={
                "status": ConflictStatus.METHODOLOGICAL_VARIATION,
                "reasoning": "The grouped prevalence claims report materially different values for the same endpoint without a clear population or temporal basis, so methodological_variation is more appropriate than complementary_evidence.",
            }
        )

    return parsed


def _is_mixed_potency_family(claims: Sequence[AtomicClaim]) -> bool:
    properties = {canonicalize_claim(claim).canonical_property for claim in claims}
    return "ic50" in properties and "kd" in properties


def _is_prevalence_or_response_group(
    claims: Sequence[AtomicClaim],
    comparison_key: str | None,
) -> bool:
    if comparison_key and (
        comparison_key.startswith("overall_response_rate::")
        or comparison_key.startswith("toxicity_event_rate::")
        or comparison_key.startswith("resistance_phosphorylation_prevalence::")
    ):
        return True
    return any(
        canonicalize_claim(claim).canonical_property
        in {"overall_response_rate", "toxicity_event_rate", "resistance_phosphorylation_prevalence"}
        for claim in claims
    )


def _extract_numeric_value(claim: AtomicClaim) -> float | None:
    if claim.value_numeric is not None:
        return float(claim.value_numeric)
    if claim.numerator is not None and claim.denominator:
        return float(claim.numerator) / float(claim.denominator)
    match = re.search(r"(-?\d+(?:\.\d+)?)", claim.value_text)
    if match:
        return float(match.group(1))
    return None


def _is_comparative_claim(claim: AtomicClaim) -> bool:
    claim = canonicalize_claim(claim)
    if claim.canonical_property in {
        "ic50",
        "kd",
        "selectivity_ratio",
        "overall_response_rate",
        "toxicity_event_rate",
        "resistance_phosphorylation_prevalence",
    }:
        return _extract_numeric_value(claim) is not None or (
            claim.numerator is not None and claim.denominator is not None
        )
    return True


def _has_material_numeric_difference(claims: Sequence[AtomicClaim]) -> bool:
    values = [value for claim in claims if (value := _extract_numeric_value(claim)) is not None]
    if len(values) < 2:
        return False
    rounded = {round(value, 6) for value in values}
    return len(rounded) >= 2


def _reasoning_mentions_population_or_temporal_basis(reasoning: str) -> bool:
    lowered = reasoning.lower()
    return any(
        needle in lowered
        for needle in [
            "different population",
            "different cohort",
            "different phase",
            "different trial",
            "different disease",
            "baseline",
            "progression",
            "timepoint",
            "temporal",
        ]
    )


def _cohort_signature(claim: AtomicClaim) -> str:
    cohort = (claim.cohort or "").lower()
    cohort = re.sub(r"nvx[- ]?0228", " ", cohort)
    cohort = re.sub(r"\b(cohort|patients?|subjects?|population)\b", " ", cohort)
    cohort = re.sub(r"[^a-z0-9]+", " ", cohort)
    return re.sub(r"\s+", " ", cohort).strip()


def _has_material_population_difference(claims: Sequence[AtomicClaim]) -> bool:
    trial_ids = {claim.trial_id for claim in claims if claim.trial_id}
    if len(trial_ids) > 1:
        return True
    phases = {claim.trial_phase for claim in claims if claim.trial_phase}
    if len(phases) > 1:
        return True
    cohorts = {_cohort_signature(claim) for claim in claims if _cohort_signature(claim)}
    if len(cohorts) > 1:
        return True
    return False


def _is_resistance_temporal_progression_group(
    claims: Sequence[AtomicClaim],
    comparison_key: str | None,
) -> bool:
    if not comparison_key or not comparison_key.startswith("resistance_phosphorylation_prevalence::"):
        return False
    text = " ".join(
        part
        for claim in claims
        for part in [claim.timepoint or "", claim.context_notes or "", claim.property_name]
        if part
    ).lower()
    has_baseline = "baseline" in text
    has_progression = any(token in text for token in ["progression", "resistant", "acquired resistance"])
    return has_baseline and has_progression
