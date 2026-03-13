import threading
import time
from types import SimpleNamespace

from extractor import ClaimExtractor, build_claim_extraction_instructions
from relevance import filter_claims_for_query
from router import QueryPlan
from schema import AtomicClaim, ClaimType, NormalizedChunk


class FakeResponsesClient:
    def __init__(self, parsed_output):
        self.parsed_output = parsed_output
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_parsed=self.parsed_output)


class FakeOpenAIClient:
    def __init__(self, parsed_output):
        self.responses = FakeResponsesClient(parsed_output)


class ConcurrentResponsesClient:
    def __init__(self, parsed_output_by_chunk_id):
        self.parsed_output_by_chunk_id = parsed_output_by_chunk_id
        self.calls = []
        self.active_calls = 0
        self.max_active_calls = 0
        self._lock = threading.Lock()

    def parse(self, **kwargs):
        chunk_id = next(
            line.split(": ", 1)[1]
            for line in kwargs["input"].splitlines()
            if line.startswith("chunk_id: ")
        )
        with self._lock:
            self.calls.append(kwargs)
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            time.sleep(0.05)
            return SimpleNamespace(output_parsed=self.parsed_output_by_chunk_id[chunk_id])
        finally:
            with self._lock:
                self.active_calls -= 1


class ConcurrentFakeOpenAIClient:
    def __init__(self, parsed_output_by_chunk_id):
        self.responses = ConcurrentResponsesClient(parsed_output_by_chunk_id)


def build_chunk(
    *,
    chunk_id: str = "paper-1::chunk-1",
    chunk_type: str = "text",
    content: str,
    retrieval_text: str | None = None,
) -> NormalizedChunk:
    return NormalizedChunk(
        paper_id="paper-1",
        paper_title="Paper 1",
        publication_date="2023-06-15",
        journal="Journal A",
        sample_size=48,
        chunk_id=chunk_id,
        chunk_type=chunk_type,
        section="Results",
        page=3,
        content=content,
        retrieval_text=retrieval_text or content,
        paper_chunk_index=0,
    )


def test_claim_extractor_extracts_ic50_with_normalized_value_and_nct_ids():
    parsed_output = {
        "claims": [
            {
                "claim_type": "ic50",
                "property_name": "IC50",
                "value_text": "12 nM",
                "normalized_value": {
                    "raw_text": "12 nM",
                    "value": 12,
                    "unit": "nM",
                    "comparator": "=",
                },
                "assay_type": "TR-FRET",
                "measurement_method": "full-length BRD4",
                "species": "human",
                "trial_phase": "Phase I",
                "timepoint": "day 1",
                "cohort": "dose-escalation",
                "dose": "200 mg BID",
                "sample_size": 48,
                "context_notes": "Reported in Phase I trial NCT05123456.",
            }
        ]
    }
    extractor = ClaimExtractor(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")
    chunk = build_chunk(content="NVX-0228 demonstrated an IC50 of 12 nM in Phase I trial NCT05123456.")

    batch = extractor.extract_chunk_claims(chunk)

    assert len(batch.claims) == 1
    claim = batch.claims[0]
    assert claim.claim_type is ClaimType.IC50
    assert claim.normalized_value.value == 12.0
    assert claim.units == "nM"
    assert claim.trial_id == "NCT05123456"
    assert claim.nct_ids == ["NCT05123456"]
    assert claim.assay_type == "TR-FRET"


def test_claim_extractor_keeps_kd_distinct_from_ic50():
    parsed_output = {
        "claims": [
            {
                "claim_type": "kd",
                "property_name": "Kd",
                "value_text": "2.3 nM",
                "normalized_value": {
                    "raw_text": "2.3 nM",
                    "value": 2.3,
                    "unit": "nM",
                    "comparator": "=",
                },
                "assay_type": "ITC",
                "measurement_method": "biophysical characterization",
                "species": None,
                "trial_phase": None,
                "timepoint": None,
                "cohort": None,
                "dose": None,
                "sample_size": None,
                "context_notes": None,
            }
        ]
    }
    extractor = ClaimExtractor(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")
    chunk = build_chunk(content="ITC measurements confirmed a Kd of 2.3 nM.")

    batch = extractor.extract_chunk_claims(chunk)

    assert batch.claims[0].claim_type is ClaimType.KD
    assert batch.claims[0].property_name == "Kd"


def test_claim_extractor_uses_retrieval_text_for_table_rows():
    parsed_output = {
        "claims": [
            {
                "claim_type": "orr",
                "property_name": "ORR",
                "value_text": "33%",
                "normalized_value": {
                    "raw_text": "33%",
                    "value": 33,
                    "unit": "%",
                    "comparator": "=",
                },
                "assay_type": None,
                "measurement_method": None,
                "species": "human",
                "trial_phase": "Phase I",
                "timepoint": None,
                "cohort": "AML",
                "dose": None,
                "sample_size": 12,
                "context_notes": "Derived from the AML response row.",
            }
        ]
    }
    client = FakeOpenAIClient(parsed_output)
    extractor = ClaimExtractor(client=client, model="gpt-5-mini-2025-08-07")
    chunk = build_chunk(
        chunk_type="table_row",
        content="AML | 12 | 4 | 5 | 3 | 33%",
        retrieval_text="Columns: Tumor Type | N | PR | SD | PD | ORR\nRow: AML | 12 | 4 | 5 | 3 | 33%",
    )

    batch = extractor.extract_chunk_claims(chunk)

    assert batch.claims[0].cohort == "AML"
    assert "Columns:" in client.responses.calls[0]["input"]


def test_claim_extractor_includes_query_context_for_relevance_filtering():
    parsed_output = {"claims": []}
    client = FakeOpenAIClient(parsed_output)
    extractor = ClaimExtractor(client=client, model="gpt-5-mini-2025-08-07")
    chunk = build_chunk(content="NVX-0228 demonstrated an IC50 of 12 nM in a TR-FRET assay.")
    query_plan = QueryPlan(
        category="potency",
        must_have_properties=["IC50", "Kd", "selectivity"],
        expected_units=["nM", "uM"],
        preferred_sections=["Results", "Discussion"],
        follow_up_terms=["binding affinity"],
        comparison_rules=["IC50 and Kd are incomparable_measurement"],
    )

    extractor.extract_chunk_claims(
        chunk,
        query="What is the IC50 of NVX-0228?",
        query_plan=query_plan,
    )

    request = client.responses.calls[0]
    assert "user_query: What is the IC50 of NVX-0228?" in request["input"]
    assert "query_category: potency" in request["input"]
    assert "query_must_have_properties: IC50, Kd, selectivity" in request["input"]
    assert "Extract only claims directly relevant to the user_query" in request["instructions"]
    assert "Use canonical, comparison-ready property_name values" in request["instructions"]
    assert "Exclude off-target measurements" in request["instructions"]
    assert "Keep assay and population details in the context fields" in request["instructions"]
    assert "Exclude precursor or hit-compound measurements" in request["instructions"]
    assert "omit distant panel members" in request["instructions"]


def test_claim_extractor_returns_empty_claims_for_background_chunk():
    parsed_output = {"claims": []}
    extractor = ClaimExtractor(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")
    chunk = build_chunk(content="General background about BET proteins.")

    batch = extractor.extract_chunk_claims(chunk)

    assert batch.claims == []


def test_claim_extractor_parallelizes_chunk_extraction_and_preserves_input_order():
    parsed_output_by_chunk_id = {
        "paper-1::chunk-1": {
            "claims": [
                {
                    "claim_type": "ic50",
                    "property_name": "IC50",
                    "value_text": "12 nM",
                    "normalized_value": {
                        "raw_text": "12 nM",
                        "value": 12,
                        "unit": "nM",
                        "comparator": "=",
                    },
                }
            ]
        },
        "paper-1::chunk-2": {
            "claims": [
                {
                    "claim_type": "kd",
                    "property_name": "Kd",
                    "value_text": "2.3 nM",
                    "normalized_value": {
                        "raw_text": "2.3 nM",
                        "value": 2.3,
                        "unit": "nM",
                        "comparator": "=",
                    },
                }
            ]
        },
        "paper-1::chunk-3": {"claims": []},
    }
    client = ConcurrentFakeOpenAIClient(parsed_output_by_chunk_id)
    extractor = ClaimExtractor(
        client=client,
        model="gpt-5-mini-2025-08-07",
        max_parallel_requests=3,
    )
    chunks = [
        build_chunk(chunk_id="paper-1::chunk-1", content="IC50 was 12 nM."),
        build_chunk(chunk_id="paper-1::chunk-2", content="Kd was 2.3 nM."),
        build_chunk(chunk_id="paper-1::chunk-3", content="General background."),
    ]

    batches = extractor.extract_chunks_claims(
        chunks,
        query="What is the IC50 of NVX-0228?",
        query_plan=QueryPlan(
            category="potency",
            must_have_properties=["IC50", "Kd", "selectivity"],
            expected_units=["nM", "uM"],
            preferred_sections=["Results", "Discussion"],
            follow_up_terms=["binding affinity"],
            comparison_rules=["IC50 and Kd are incomparable_measurement"],
        ),
    )

    assert client.responses.max_active_calls > 1
    assert [batch.chunk_id for batch in batches] == [chunk.chunk_id for chunk in chunks]
    assert [len(batch.claims) for batch in batches] == [1, 1, 0]


def test_claim_extractor_captures_target_fields_when_provided():
    parsed_output = {
        "claims": [
            {
                "claim_type": "ic50",
                "property_name": "IC50 (BRD4-BD1)",
                "value_text": "8.5 nM",
                "normalized_value": {
                    "raw_text": "8.5 nM",
                    "value": 8.5,
                    "unit": "nM",
                    "comparator": "=",
                },
                "target_name": "BRD4",
                "target_domain": "BD1",
                "relevance_rationale": "Direct on-target potency measurement.",
            }
        ]
    }
    extractor = ClaimExtractor(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")
    chunk = build_chunk(content="NVX-0228 demonstrated an IC50 of 8.5 nM against BRD4-BD1.")

    batch = extractor.extract_chunk_claims(chunk)

    assert batch.claims[0].target_name == "BRD4"
    assert batch.claims[0].target_domain == "BD1"
    assert batch.claims[0].relevance_rationale == "Direct on-target potency measurement."
    assert batch.claims[0].canonical_property == "ic50"
    assert batch.claims[0].grouping_key == "ic50::brd4-bd1"
    assert batch.claims[0].grouping_label == "IC50 (BRD4-BD1)"


def test_claim_extractor_populates_semantic_grouping_fields_for_mechanism_claims():
    parsed_output = {
        "claims": [
            {
                "claim_type": "mechanism",
                "property_name": "Mechanism of action (BRD4 BD1)",
                "value_text": "competitive inhibition",
                "target_name": "BRD4",
                "target_domain": "BD1",
                "context_notes": "Displaces acetyl-lysine substrate recognition.",
            }
        ]
    }
    extractor = ClaimExtractor(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")
    chunk = build_chunk(content="NVX-0228 competitively inhibits BRD4-BD1.")

    batch = extractor.extract_chunk_claims(chunk)

    claim = batch.claims[0]
    assert claim.canonical_property == "binding_mode"
    assert claim.grouping_key == "binding_mode::brd4-bd1"
    assert claim.grouping_label == "Binding mode (BRD4-BD1)"


def test_filter_claims_for_potency_drops_cyp3a4_and_keeps_brd4_claims():
    query_plan = QueryPlan(
        category="potency",
        must_have_properties=["IC50", "Kd", "selectivity"],
        expected_units=["nM", "uM"],
        preferred_sections=["Results", "Discussion"],
        follow_up_terms=["binding affinity"],
        comparison_rules=["IC50 and Kd are incomparable_measurement"],
        focus_entities=["NVX-0228", "BRD4", "BD1", "BD2"],
        disallowed_targets=["CYP3A4"],
        adaptive_query_templates=[],
    )
    claims = [
        AtomicClaim(
            claim_id="claim-1",
            paper_id="paper-1",
            source_chunk_id="chunk-1",
            claim_type=ClaimType.IC50,
            property_name="IC50 (CYP3A4 inhibition)",
            value_text="4.2 uM",
            target_name="CYP3A4",
        ),
        AtomicClaim(
            claim_id="claim-2",
            paper_id="paper-1",
            source_chunk_id="chunk-2",
            claim_type=ClaimType.IC50,
            property_name="IC50 (BRD4-BD1)",
            value_text="8.5 nM",
            target_name="BRD4",
            target_domain="BD1",
        ),
        AtomicClaim(
            claim_id="claim-3",
            paper_id="paper-1",
            source_chunk_id="chunk-3",
            claim_type=ClaimType.SELECTIVITY_RATIO,
            property_name="BD1/BD2 selectivity ratio",
            value_text="85-fold",
            target_name="BRD4",
        ),
    ]

    filtered, dropped = filter_claims_for_query(claims, query_plan=query_plan)

    assert [claim.claim_id for claim in filtered] == ["claim-2", "claim-3"]
    assert [claim.claim_id for claim in dropped] == ["claim-1"]


def test_filter_claims_for_mechanism_keeps_binding_mode_claims():
    query_plan = QueryPlan(
        category="mechanism",
        must_have_properties=["mechanism of action", "binding mode"],
        expected_units=[],
        preferred_sections=["Results", "Discussion"],
        follow_up_terms=["binding mode"],
        comparison_rules=["competitive and allosteric claims can be direct_conflict"],
        focus_entities=["NVX-0228", "BRD4", "BD1"],
        disallowed_targets=["CYP3A4"],
        adaptive_query_templates=[],
    )
    claims = [
        AtomicClaim(
            claim_id="claim-1",
            paper_id="paper-1",
            source_chunk_id="chunk-1",
            claim_type=ClaimType.MECHANISM,
            property_name="Mechanism of action (BRD4 BD1)",
            value_text="competitive inhibition",
            target_name="BRD4",
            target_domain="BD1",
        ),
        AtomicClaim(
            claim_id="claim-2",
            paper_id="paper-2",
            source_chunk_id="chunk-2",
            claim_type=ClaimType.MECHANISM,
            property_name="Mechanism of action (BRD4 BD1)",
            value_text="allosteric modulation",
            target_name="BRD4",
            target_domain="BD1",
        ),
        AtomicClaim(
            claim_id="claim-3",
            paper_id="paper-1",
            source_chunk_id="chunk-3",
            claim_type=ClaimType.IC50,
            property_name="IC50 (BRD4-BD1)",
            value_text="8.5 nM",
            target_name="BRD4",
            target_domain="BD1",
        ),
    ]

    filtered, dropped = filter_claims_for_query(claims, query_plan=query_plan)

    assert [claim.claim_id for claim in filtered] == ["claim-1", "claim-2"]
    assert [claim.claim_id for claim in dropped] == ["claim-3"]


def test_claim_extraction_instructions_require_concise_semantic_labels():
    query_plan = QueryPlan(
        category="mechanism",
        must_have_properties=["mechanism of action", "binding mode"],
        expected_units=[],
        preferred_sections=["Results", "Discussion"],
        follow_up_terms=["binding mode"],
        comparison_rules=["competitive and allosteric claims can be direct_conflict"],
    )
    instructions = build_claim_extraction_instructions(query_plan=query_plan)

    assert "property_name as a concise reader-facing label" in instructions
    assert "Binding mode (BRD4-BD1)" in instructions
    assert "Binding site (BRD4-BD1)" in instructions
    assert "keep study-specific qualifiers out of property_name" in instructions
