from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from conflicts import (
    ConflictClassifier,
    build_singleton_observations,
    group_claims_by_property,
    normalize_property_name,
)
from claim_semantics import canonicalize_claim
from schema import AtomicClaim, ClaimType, ConflictStatus, NormalizedValue


class FakeResponsesClient:
    def __init__(self, parsed_outputs):
        self.parsed_outputs = list(parsed_outputs)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_parsed=self.parsed_outputs.pop(0))


class FakeOpenAIClient:
    def __init__(self, parsed_outputs):
        self.responses = FakeResponsesClient(parsed_outputs)


class ConcurrentResponsesClient:
    def __init__(self, parsed_output_by_property_name):
        self.parsed_output_by_property_name = parsed_output_by_property_name
        self.calls = []
        self.active_calls = 0
        self.max_active_calls = 0
        self._lock = threading.Lock()

    def parse(self, **kwargs):
        property_name = next(
            line.split(": ", 1)[1]
            for line in kwargs["input"].splitlines()
            if line.startswith("property_name: ")
        )
        with self._lock:
            self.calls.append(kwargs)
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            time.sleep(0.05)
            return SimpleNamespace(output_parsed=self.parsed_output_by_property_name[property_name])
        finally:
            with self._lock:
                self.active_calls -= 1


class ConcurrentFakeOpenAIClient:
    def __init__(self, parsed_output_by_property_name):
        self.responses = ConcurrentResponsesClient(parsed_output_by_property_name)


def build_claim(
    *,
    claim_id: str,
    paper_id: str,
    property_name: str,
    claim_type: ClaimType,
    value_text: str,
    species: str | None = None,
    trial_id: str | None = None,
    trial_phase: str | None = None,
    cohort: str | None = None,
    timepoint: str | None = None,
    numerator: int | None = None,
    denominator: int | None = None,
    nct_ids: list[str] | None = None,
    target_name: str | None = None,
    target_domain: str | None = None,
    context_notes: str | None = None,
) -> AtomicClaim:
    claim = AtomicClaim(
        claim_id=claim_id,
        paper_id=paper_id,
        source_chunk_id=f"{paper_id}::chunk-1",
        claim_type=claim_type,
        property_name=property_name,
        value_text=value_text,
        species=species,
        trial_id=trial_id,
        trial_phase=trial_phase,
        cohort=cohort,
        timepoint=timepoint,
        numerator=numerator,
        denominator=denominator,
        nct_ids=nct_ids or [],
        target_name=target_name,
        target_domain=target_domain,
        context_notes=context_notes,
        normalized_value=NormalizedValue(raw_text=value_text),
    )
    return canonicalize_claim(claim)


def test_normalize_property_name_lowercases_and_strips():
    assert normalize_property_name("  IC50 (BRD4)  ") == "ic50 (brd4)"


def test_group_claims_by_property_uses_normalized_property_name():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name=" IC50 ",
                claim_type=ClaimType.IC50,
                value_text="12 nM",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="ic50",
                claim_type=ClaimType.IC50,
                value_text="15.3 nM",
            ),
        ]
    )

    assert list(groups.keys()) == ["ic50::ic50"]
    assert [claim.claim_id for claim in groups["ic50::ic50"]] == ["claim-1", "claim-2"]


def test_conflict_classifier_uses_llm_output_for_status_and_reasoning():
    classifier = ConflictClassifier(
        client=FakeOpenAIClient(
            [
                {
                    "status": "incomparable_measurement",
                    "reasoning": "IC50 and Kd are different measurement types.",
                    "resolution_confidence": 0.93,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                }
            ]
        ),
        model="gpt-5-mini-2025-08-07",
    )

    groups = classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="binding potency",
                claim_type=ClaimType.IC50,
                value_text="12 nM",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper4",
                property_name="binding potency",
                claim_type=ClaimType.KD,
                value_text="5.6 nM",
            ),
        ]
    )

    assert groups[0].status is ConflictStatus.INCOMPARABLE_MEASUREMENT
    assert "not directly comparable" in groups[0].reasoning
    assert groups[0].resolution_confidence == 0.95
    assert groups[0].participating_papers == ["paper1", "paper4"]


def test_conflict_classifier_includes_group_claim_context_in_prompt():
    client = FakeOpenAIClient(
        [
            {
                "status": "direct_conflict",
                "reasoning": "Competitive and allosteric claims conflict.",
                "resolution_confidence": 0.88,
                "needs_more_retrieval": True,
                "recommended_followup_queries": ["binding pocket"],
            }
        ]
    )
    classifier = ConflictClassifier(client=client, model="gpt-5-mini-2025-08-07")

    classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="mechanism of action",
                claim_type=ClaimType.MECHANISM,
                value_text="competitive inhibition of the acetyl-lysine pocket",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper4",
                property_name="mechanism of action",
                claim_type=ClaimType.MECHANISM,
                value_text="allosteric modulation via a distal site",
            ),
        ]
    )

    request = client.responses.calls[0]
    assert request["model"] == "gpt-5-mini-2025-08-07"
    assert "property_name: mechanism of action" in request["input"]
    assert "claim_id: claim-1" in request["input"]
    assert "paper_id: paper4" in request["input"]
    assert "nct_ids:" in request["input"]
    assert "Classify the relationship among claims" in request["instructions"]
    assert "prefer methodological_variation over agreement" in request["instructions"]


def test_conflict_classifier_parallelizes_across_property_groups_and_preserves_order():
    client = ConcurrentFakeOpenAIClient(
        {
            "IC50": {
                "status": "methodological_variation",
                "reasoning": "Assay context differs across papers.",
                "resolution_confidence": 0.81,
                "needs_more_retrieval": False,
                "recommended_followup_queries": [],
            },
            "Binding mode": {
                "status": "direct_conflict",
                "reasoning": "Competitive and allosteric claims conflict.",
                "resolution_confidence": 0.9,
                "needs_more_retrieval": True,
                "recommended_followup_queries": ["co-crystal structure"],
            },
        }
    )
    classifier = ConflictClassifier(
        client=client,
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=2,
    )

    groups = classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="IC50",
                claim_type=ClaimType.IC50,
                value_text="12 nM",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="IC50",
                claim_type=ClaimType.IC50,
                value_text="8.5 nM",
            ),
            build_claim(
                claim_id="claim-3",
                paper_id="paper1",
                property_name="Mechanism of Action",
                claim_type=ClaimType.MECHANISM,
                value_text="competitive inhibition",
            ),
            build_claim(
                claim_id="claim-4",
                paper_id="paper4",
                property_name=" mechanism of action ",
                claim_type=ClaimType.MECHANISM,
                value_text="allosteric modulation",
            ),
        ]
    )

    assert client.responses.max_active_calls > 1
    assert [group.property_name for group in groups] == ["IC50", "Binding mode"]
    assert [group.status for group in groups] == [
        ConflictStatus.METHODOLOGICAL_VARIATION,
        ConflictStatus.DIRECT_CONFLICT,
    ]


def test_conflict_classifier_skips_singleton_groups_and_singletons_are_split_out():
    client = FakeOpenAIClient(
        [
            {
                "status": "methodological_variation",
                "reasoning": "Assay context differs across papers.",
                "resolution_confidence": 0.81,
                "needs_more_retrieval": False,
                "recommended_followup_queries": [],
            }
        ]
    )
    classifier = ConflictClassifier(client=client, model="gpt-5-mini-2025-08-07")
    claims = [
        build_claim(
            claim_id="claim-1",
            paper_id="paper1",
            property_name="IC50",
            claim_type=ClaimType.IC50,
            value_text="12 nM",
        ),
        build_claim(
            claim_id="claim-2",
            paper_id="paper2",
            property_name="IC50",
            claim_type=ClaimType.IC50,
            value_text="8.5 nM",
        ),
        build_claim(
            claim_id="claim-3",
            paper_id="paper4",
            property_name="Kd (BRD4-BD1)",
            claim_type=ClaimType.KD,
            value_text="2.3 nM",
        ),
    ]

    groups = classifier.classify_conflicts(claims)
    singletons = build_singleton_observations(claims)

    assert len(client.responses.calls) == 1
    assert [group.property_name for group in groups] == ["IC50"]
    assert len(singletons) == 1
    assert singletons[0].property_name == "Kd (BRD4-BD1)"
    assert singletons[0].claim_id == "claim-3"


def test_conflict_classifier_adds_family_level_comparison_for_ic50_and_kd_same_target():
    classifier = ConflictClassifier(
        client=FakeOpenAIClient(
            [
                {
                    "status": "methodological_variation",
                    "reasoning": "IC50 values differ across assay context.",
                    "resolution_confidence": 0.88,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                },
                {
                    "status": "incomparable_measurement",
                    "reasoning": "IC50 and Kd are related but not directly comparable.",
                    "resolution_confidence": 0.95,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                },
            ]
        ),
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=1,
    )

    groups = classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="IC50 (BRD4-BD1)",
                claim_type=ClaimType.IC50,
                value_text="12 nM",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="IC50 (BRD4-BD1)",
                claim_type=ClaimType.IC50,
                value_text="8.5 nM",
            ),
            build_claim(
                claim_id="claim-3",
                paper_id="paper4",
                property_name="Kd (BRD4-BD1)",
                claim_type=ClaimType.KD,
                value_text="2.3 nM",
            ),
        ]
    )

    assert [group.comparison_scope for group in groups] == ["property", "family"]
    assert groups[0].property_name == "IC50 (BRD4-BD1)"
    assert groups[0].status is ConflictStatus.METHODOLOGICAL_VARIATION
    assert groups[1].property_name == "potency family (brd4-bd1)"
    assert groups[1].status is ConflictStatus.INCOMPARABLE_MEASUREMENT
    assert groups[1].comparison_key == "potency::brd4-bd1"


def test_singleton_observations_exclude_claims_promoted_into_family_level_comparisons():
    claims = [
        build_claim(
            claim_id="claim-1",
            paper_id="paper1",
            property_name="IC50 (BRD4-BD1)",
            claim_type=ClaimType.IC50,
            value_text="12 nM",
        ),
        build_claim(
            claim_id="claim-2",
            paper_id="paper2",
            property_name="IC50 (BRD4-BD1)",
            claim_type=ClaimType.IC50,
            value_text="8.5 nM",
        ),
        build_claim(
            claim_id="claim-3",
            paper_id="paper4",
            property_name="Kd (BRD4-BD1)",
            claim_type=ClaimType.KD,
            value_text="2.3 nM",
        ),
        build_claim(
            claim_id="claim-4",
            paper_id="paper5",
            property_name="Kd (BRD4-BD2)",
            claim_type=ClaimType.KD,
            value_text="115 nM",
        ),
    ]

    singletons = build_singleton_observations(claims)

    assert [item.claim_id for item in singletons] == ["claim-4"]


def test_conflict_classifier_groups_mechanism_claims_by_semantic_key_not_raw_property_name():
    classifier = ConflictClassifier(
        client=FakeOpenAIClient(
            [
                {
                    "status": "direct_conflict",
                    "reasoning": "Competitive and allosteric binding-mode claims conflict.",
                    "resolution_confidence": 0.82,
                    "needs_more_retrieval": True,
                    "recommended_followup_queries": ["orthogonal BRD4 BD1 binding mode assay"],
                }
            ]
        ),
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=1,
    )

    groups = classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="Mechanism of action (BRD4 BD1)",
                claim_type=ClaimType.MECHANISM,
                value_text="competitive inhibition",
                target_name="BRD4",
                target_domain="BD1",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="Binding mode (NVX-0228)",
                claim_type=ClaimType.MECHANISM,
                value_text="allosteric modulation",
                target_name="BRD4",
                target_domain="BD1",
            ),
        ]
    )

    assert len(groups) == 1
    assert groups[0].property_name == "Binding mode (BRD4-BD1)"
    assert groups[0].grouping_key == "binding_mode::brd4-bd1"
    assert groups[0].status is ConflictStatus.DIRECT_CONFLICT


def test_conflict_classifier_groups_thrombocytopenia_rates_despite_phase_specific_labels():
    classifier = ConflictClassifier(
        client=FakeOpenAIClient(
            [
                {
                    "status": "temporal_update",
                    "reasoning": "The thrombocytopenia rates reflect different study settings over time.",
                    "resolution_confidence": 0.78,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                }
            ]
        ),
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=1,
    )

    groups = classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="Thrombocytopenia incidence (Phase I dose escalation)",
                claim_type=ClaimType.AE_RATE,
                value_text="15%",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="Thrombocytopenia incidence",
                claim_type=ClaimType.AE_RATE,
                value_text="22%",
            ),
        ]
    )

    assert len(groups) == 1
    assert groups[0].grouping_key == "toxicity_event_rate::thrombocytopenia::all_grades"
    assert groups[0].property_name == "Thrombocytopenia incidence"


def test_conflict_classifier_groups_resistance_phosphorylation_prevalence_claims():
    classifier = ConflictClassifier(
        client=FakeOpenAIClient(
            [
                {
                    "status": "methodological_variation",
                    "reasoning": "The phosphorylation prevalence differs across cohorts and assay context.",
                    "resolution_confidence": 0.84,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                }
            ]
        ),
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=1,
    )

    groups = classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper3",
                property_name="Acquired resistance: BRD4 phosphorylation at S492/S498",
                claim_type=ClaimType.RESISTANCE_MECHANISM,
                value_text="64%",
                target_name="BRD4",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper5",
                property_name="CK2-mediated BRD4 phosphorylation (S492/S498)",
                claim_type=ClaimType.RESISTANCE_MECHANISM,
                value_text="37.5%",
                target_name="BRD4",
            ),
        ]
    )

    assert len(groups) == 1
    assert groups[0].grouping_key == "resistance_phosphorylation_prevalence::brd4-s492-s498"
    assert groups[0].property_name == "BRD4 phosphorylation prevalence (S492/S498)"


def test_group_claims_by_property_collapses_aml_orr_variants_to_one_group():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="ORR (AML)",
                claim_type=ClaimType.ORR,
                value_text="33%",
                cohort="AML",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="ORR (AML patients)",
                claim_type=ClaimType.ORR,
                value_text="41%",
                cohort="AML patients",
            ),
            build_claim(
                claim_id="claim-3",
                paper_id="paper3",
                property_name="ORR (AML, NVX-0228 cohort)",
                claim_type=ClaimType.ORR,
                value_text="29%",
                cohort="AML, NVX-0228 cohort",
            ),
        ]
    )

    assert list(groups.keys()) == ["overall_response_rate::aml"]


def test_group_claims_by_property_preserves_material_dlbcl_subgroups_for_orr():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="ORR (DLBCL, NVX-0228 cohort)",
                claim_type=ClaimType.ORR,
                value_text="27%",
                cohort="DLBCL, NVX-0228 cohort",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="ORR (MYC-amplified DLBCL, NVX-0228 cohort)",
                claim_type=ClaimType.ORR,
                value_text="54%",
                cohort="MYC-amplified DLBCL, NVX-0228 cohort",
            ),
            build_claim(
                claim_id="claim-3",
                paper_id="paper3",
                property_name="ORR (non-MYC-amplified DLBCL, NVX-0228 cohort)",
                claim_type=ClaimType.ORR,
                value_text="18%",
                cohort="non-MYC-amplified DLBCL, NVX-0228 cohort",
            ),
        ]
    )

    assert list(groups.keys()) == [
        "overall_response_rate::dlbcl",
        "overall_response_rate::dlbcl::myc-amplified",
        "overall_response_rate::dlbcl::non-myc-amplified",
    ]


def test_group_claims_by_property_collapses_non_dose_limiting_thrombocytopenia_variants():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="Mild thrombocytopenia incidence",
                claim_type=ClaimType.AE_RATE,
                value_text="18%",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="Treatment-related thrombocytopenia rate",
                claim_type=ClaimType.AE_RATE,
                value_text="22%",
            ),
            build_claim(
                claim_id="claim-3",
                paper_id="paper3",
                property_name="Grade 1-2 thrombocytopenia incidence",
                claim_type=ClaimType.AE_RATE,
                value_text="14%",
            ),
        ]
    )

    assert list(groups.keys()) == [
        "toxicity_event_rate::thrombocytopenia::all_grades",
        "toxicity_event_rate::thrombocytopenia::grade-1-2",
    ]
    assert [claim.claim_id for claim in groups["toxicity_event_rate::thrombocytopenia::all_grades"]] == [
        "claim-1",
        "claim-2",
    ]


def test_group_claims_by_property_keeps_distinct_thrombocytopenia_measurement_concepts_separate():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="Dose-limiting thrombocytopenia incidence",
                claim_type=ClaimType.AE_RATE,
                value_text="7%",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="Thrombocytopenia risk",
                claim_type=ClaimType.AE_RATE,
                value_text="elevated risk",
            ),
            build_claim(
                claim_id="claim-3",
                paper_id="paper3",
                property_name="Thrombocytopenia incidence",
                claim_type=ClaimType.AE_RATE,
                value_text="21%",
            ),
        ]
    )

    assert list(groups.keys()) == [
        "toxicity_event_rate::dose-limiting-thrombocytopenia::all_grades",
        "toxicity_event_rate::thrombocytopenia-risk::all_grades",
        "toxicity_event_rate::thrombocytopenia::all_grades",
    ]


def test_group_claims_by_property_avoids_binding_mode_bucket_for_generic_inhibitor_identity_claims():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="Mechanism of action (BRD4 BD1)",
                claim_type=ClaimType.MECHANISM,
                value_text="NVX-0228 is a selective BRD4-BD1 inhibitor",
                target_name="BRD4",
                target_domain="BD1",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="Binding mode (BRD4 BD1)",
                claim_type=ClaimType.MECHANISM,
                value_text="competitive inhibition at the acetyl-lysine pocket",
                target_name="BRD4",
                target_domain="BD1",
            ),
        ]
    )

    assert list(groups.keys()) == [
        "mechanism_of_action::brd4-bd1",
        "binding_mode::brd4-bd1",
    ]


def test_group_claims_by_property_splits_resistance_prevalence_from_effect_claims():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="BRD4 phosphorylation prevalence (S492/S498)",
                claim_type=ClaimType.RESISTANCE_MECHANISM,
                value_text="64%",
                target_name="BRD4",
                context_notes="Phosphorylation at progression was observed in 64% of resistant samples.",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="BRD4 phosphorylation reduces NVX-0228 affinity",
                claim_type=ClaimType.RESISTANCE_MECHANISM,
                value_text="4.7-fold weaker binding",
                target_name="BRD4",
                context_notes="S492/S498 phosphorylation caused a 4.7-fold reduction in affinity.",
            ),
        ]
    )

    assert list(groups.keys()) == [
        "resistance_phosphorylation_prevalence::brd4-s492-s498",
        "resistance_phosphorylation_effect::brd4-s492-s498",
    ]


def test_conflict_classifier_forces_potency_family_to_incomparable_measurement():
    classifier = ConflictClassifier(
        client=FakeOpenAIClient(
            [
                {
                    "status": "methodological_variation",
                    "reasoning": "IC50 values differ across assay context.",
                    "resolution_confidence": 0.88,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                },
                {
                    "status": "methodological_variation",
                    "reasoning": "Both claims describe potency for BRD4-BD1.",
                    "resolution_confidence": 0.72,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                },
            ]
        ),
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=1,
    )

    groups = classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="IC50 (BRD4-BD1)",
                claim_type=ClaimType.IC50,
                value_text="12 nM",
                target_name="BRD4",
                target_domain="BD1",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="IC50 (BRD4-BD1)",
                claim_type=ClaimType.IC50,
                value_text="8.5 nM",
                target_name="BRD4",
                target_domain="BD1",
            ),
            build_claim(
                claim_id="claim-3",
                paper_id="paper3",
                property_name="Kd (BRD4-BD1)",
                claim_type=ClaimType.KD,
                value_text="2.3 nM",
                target_name="BRD4",
                target_domain="BD1",
            ),
        ]
    )

    assert groups[1].comparison_scope == "family"
    assert groups[1].status is ConflictStatus.INCOMPARABLE_MEASUREMENT


def test_conflict_classifier_overrides_soft_orr_prevalence_labels_without_population_basis():
    classifier = ConflictClassifier(
        client=FakeOpenAIClient(
            [
                {
                    "status": "complementary_evidence",
                    "reasoning": "The studies both report ORR for AML.",
                    "resolution_confidence": 0.61,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                }
            ]
        ),
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=1,
    )

    groups = classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="ORR (AML)",
                claim_type=ClaimType.ORR,
                value_text="33%",
                cohort="AML",
                numerator=4,
                denominator=12,
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="ORR (AML patients)",
                claim_type=ClaimType.ORR,
                value_text="58%",
                cohort="AML patients",
                numerator=7,
                denominator=12,
            ),
        ]
    )

    assert groups[0].status is ConflictStatus.METHODOLOGICAL_VARIATION


def test_conflict_classifier_prefers_temporal_update_for_baseline_vs_progression_prevalence():
    classifier = ConflictClassifier(
        client=FakeOpenAIClient(
            [
                {
                    "status": "complementary_evidence",
                    "reasoning": "These studies both discuss BRD4 phosphorylation.",
                    "resolution_confidence": 0.66,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                }
            ]
        ),
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=1,
    )

    groups = classifier.classify_conflicts(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="Baseline BRD4 phosphorylation prevalence (S492/S498)",
                claim_type=ClaimType.RESISTANCE_MECHANISM,
                value_text="12%",
                target_name="BRD4",
                timepoint="baseline",
                context_notes="Baseline prevalence before treatment was 12% at S492/S498.",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="Progression BRD4 phosphorylation prevalence (S492/S498)",
                claim_type=ClaimType.RESISTANCE_MECHANISM,
                value_text="64%",
                target_name="BRD4",
                timepoint="progression",
                context_notes="At progression, phosphorylation prevalence increased to 64% at S492/S498.",
            ),
        ]
    )

    assert groups[0].status is ConflictStatus.TEMPORAL_UPDATE


def test_group_claims_by_property_infers_brd4_bd1_subject_for_generic_ic50_labels():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="IC50",
                claim_type=ClaimType.IC50,
                value_text="8.5 nM",
                target_name="BRD4",
                context_notes="Measured against BRD4-BD1 in a TR-FRET assay.",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="IC50",
                claim_type=ClaimType.IC50,
                value_text="12 nM",
                target_name="BRD4",
                context_notes="The BRD4-BD1 construct yielded an IC50 of 12 nM.",
            ),
        ]
    )

    assert list(groups.keys()) == ["ic50::brd4-bd1"]


def test_group_claims_by_property_unifies_brd4_selectivity_ratio_keys():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="BD1/BD2 selectivity ratio",
                claim_type=ClaimType.SELECTIVITY_RATIO,
                value_text="85-fold",
                target_name="BRD4",
                context_notes="BRD4 BD1 vs BRD4 BD2 selectivity was 85-fold.",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="BD1/BD2 selectivity ratio (BRD4)",
                claim_type=ClaimType.SELECTIVITY_RATIO,
                value_text="92-fold",
                target_name="BRD4",
                context_notes="The BRD4 BD1/BD2 selectivity ratio was 92-fold.",
            ),
        ]
    )

    assert list(groups.keys()) == ["selectivity_ratio::brd4-bd1-bd2"]


def test_non_numeric_placeholder_kd_claims_do_not_form_comparison_groups():
    classifier = ConflictClassifier(
        client=FakeOpenAIClient(
            [
                {
                    "status": "methodological_variation",
                    "reasoning": "IC50 values differ across assay context.",
                    "resolution_confidence": 0.88,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                }
            ]
        ),
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=1,
    )
    claims = [
        build_claim(
            claim_id="claim-1",
            paper_id="paper1",
            property_name="IC50 (BRD4-BD1)",
            claim_type=ClaimType.IC50,
            value_text="8.5 nM",
            target_name="BRD4",
            target_domain="BD1",
        ),
        build_claim(
            claim_id="claim-2",
            paper_id="paper2",
            property_name="IC50 (BRD4-BD1)",
            claim_type=ClaimType.IC50,
            value_text="12 nM",
            target_name="BRD4",
            target_domain="BD1",
        ),
        build_claim(
            claim_id="claim-3",
            paper_id="paper3",
            property_name="Kd (BRD4-BD1)",
            claim_type=ClaimType.KD,
            value_text="Measured by ITC; no numeric Kd reported in chunk",
            target_name="BRD4",
            target_domain="BD1",
            context_notes="Measured by ITC; no numeric Kd reported in chunk.",
        ),
    ]

    groups = classifier.classify_conflicts(claims)
    singletons = build_singleton_observations(claims)

    assert [group.property_name for group in groups] == ["IC50 (BRD4-BD1)"]
    assert [item.claim_id for item in singletons] == ["claim-3"]


def test_group_claims_by_property_infers_non_brd4_target_domain_from_context():
    groups = group_claims_by_property(
        [
            build_claim(
                claim_id="claim-1",
                paper_id="paper1",
                property_name="IC50",
                claim_type=ClaimType.IC50,
                value_text="0.8 μM",
                context_notes="Measured against BRD2-BD2 in an AlphaScreen assay.",
            ),
            build_claim(
                claim_id="claim-2",
                paper_id="paper2",
                property_name="IC50",
                claim_type=ClaimType.IC50,
                value_text="1.1 μM",
                context_notes="A separate TR-FRET study reported BRD2 BD2 IC50 of 1.1 μM.",
            ),
        ]
    )

    assert list(groups.keys()) == ["ic50::brd2-bd2"]
    assert groups["ic50::brd2-bd2"][0].grouping_label == "IC50 (BRD2-BD2)"
