from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SchemaModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClaimType(str, Enum):
    IC50 = "ic50"
    KD = "kd"
    AE_RATE = "ae_rate"
    MECHANISM = "mechanism"
    ORR = "orr"
    HALF_LIFE = "half_life"
    RESISTANCE_MECHANISM = "resistance_mechanism"
    SELECTIVITY_RATIO = "selectivity_ratio"
    OTHER = "other"


class ConflictStatus(str, Enum):
    AGREEMENT = "agreement"
    COMPLEMENTARY_EVIDENCE = "complementary_evidence"
    METHODOLOGICAL_VARIATION = "methodological_variation"
    TEMPORAL_UPDATE = "temporal_update"
    DIFFERENT_POPULATION = "different_population"
    INCOMPARABLE_MEASUREMENT = "incomparable_measurement"
    DIRECT_CONFLICT = "direct_conflict"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class GroundingBox(SchemaModel):
    left: float = Field(ge=0.0, le=1.0)
    top: float = Field(ge=0.0, le=1.0)
    right: float = Field(ge=0.0, le=1.0)
    bottom: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_box_bounds(self) -> "GroundingBox":
        if self.left >= self.right:
            raise ValueError("left must be less than right")
        if self.top >= self.bottom:
            raise ValueError("top must be less than bottom")
        return self


class NormalizedChunk(SchemaModel):
    paper_id: str
    paper_title: str
    publication_date: date
    journal: str
    sample_size: int | None = Field(default=None, ge=0)
    chunk_id: str
    chunk_type: Literal["text", "table", "table_row"]
    section: str
    page: int = Field(ge=0)
    content: str
    retrieval_text: str | None = None
    grounding_box: GroundingBox | None = None
    paper_chunk_index: int = Field(ge=0)
    source_chunk_id: str | None = None
    table_row_index: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def fill_default_retrieval_text(self) -> "NormalizedChunk":
        if self.retrieval_text is None:
            self.retrieval_text = self.content
        return self


class RetrievedEvidence(SchemaModel):
    chunk_id: str
    paper_id: str
    dense_score: float | None = None
    lexical_score: float | None = None
    final_score: float
    selection_reason: str


class NormalizedValue(SchemaModel):
    raw_text: str
    value: float | None = None
    unit: str | None = None
    comparator: Literal["=", "<", ">", "<=", ">=", "approx", "range"] | None = None
    value_min: float | None = None
    value_max: float | None = None


class AtomicClaim(SchemaModel):
    claim_id: str
    paper_id: str
    source_chunk_id: str
    claim_type: ClaimType
    property_name: str
    canonical_property: str = ""
    grouping_key: str = ""
    grouping_label: str = ""
    value_text: str
    value_numeric: float | None = None
    value_min: float | None = None
    value_max: float | None = None
    comparator: Literal["=", "<", ">", "<=", ">=", "approx"] | None = None
    units: str | None = None
    assay_type: str | None = None
    measurement_method: str | None = None
    species: str | None = None
    target_name: str | None = None
    target_domain: str | None = None
    trial_id: str | None = None
    trial_phase: str | None = None
    cohort: str | None = None
    timepoint: str | None = None
    dose: str | None = None
    sample_size: int | None = Field(default=None, ge=0)
    numerator: int | None = Field(default=None, ge=0)
    denominator: int | None = Field(default=None, ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    context_notes: str | None = None
    relevance_rationale: str | None = None
    normalized_value: NormalizedValue | None = None
    nct_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_rate_components(self) -> "AtomicClaim":
        if self.normalized_value is not None:
            self.value_numeric = self.normalized_value.value
            self.value_min = self.normalized_value.value_min
            self.value_max = self.normalized_value.value_max
            self.units = self.normalized_value.unit
            self.comparator = self.normalized_value.comparator
        if self.denominator is not None and self.numerator is None:
            raise ValueError("numerator is required when denominator is provided")
        if (
            self.numerator is not None
            and self.denominator is not None
            and self.numerator > self.denominator
        ):
            raise ValueError("numerator cannot exceed denominator")
        return self


class ConflictGroup(SchemaModel):
    conflict_id: str
    property_name: str
    grouping_key: str | None = None
    comparison_scope: Literal["property", "family"] = "property"
    comparison_key: str | None = None
    status: ConflictStatus
    participating_papers: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    reasoning: str
    resolution_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    needs_more_retrieval: bool = False
    recommended_followup_queries: list[str] = Field(default_factory=list)


class Citation(SchemaModel):
    paper_id: str
    chunk_id: str
    page: int = Field(ge=0)
    quote_span: str | None = None


class TraceEvent(SchemaModel):
    event_type: str
    step: str
    timestamp: datetime
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = Field(ge=0)


class AnswerPackage(SchemaModel):
    query: str
    short_answer: str
    evidence: list[RetrievedEvidence] = Field(default_factory=list)
    conflicts: list[ConflictGroup] = Field(default_factory=list)
    synthesis: str
    citations: list[Citation] = Field(default_factory=list)
    trace_summary: dict[str, Any] = Field(default_factory=dict)
    trace: list[TraceEvent] = Field(default_factory=list)


class PaperSummary(SchemaModel):
    summary_id: str
    paper_id: str
    paper_title: str
    publication_date: date
    journal: str
    sample_size: int | None = Field(default=None, ge=0)
    summary_text: str
    source_chunk_ids: list[str] = Field(default_factory=list)


class ClaimExtractionBatch(SchemaModel):
    chunk_id: str
    paper_id: str
    paper_title: str
    section: str
    page: int = Field(ge=0)
    chunk_type: str
    claims: list[AtomicClaim] = Field(default_factory=list)


class QueryClaimsArtifact(SchemaModel):
    query: str
    extraction_model: str
    selected_chunk_ids: list[str] = Field(default_factory=list)
    batches: list[ClaimExtractionBatch] = Field(default_factory=list)
    claim_count: int = Field(ge=0)


class SingletonObservation(SchemaModel):
    singleton_id: str
    property_name: str
    paper_id: str
    claim_id: str
    claim_type: ClaimType
    source_chunk_id: str
    value_text: str


class QueryConflictsArtifact(SchemaModel):
    query: str
    classification_model: str
    conflicts: list[ConflictGroup] = Field(default_factory=list)
    conflict_count: int = Field(ge=0)


class QuerySingletonsArtifact(SchemaModel):
    query: str
    singletons: list[SingletonObservation] = Field(default_factory=list)
    singleton_count: int = Field(ge=0)


class QuerySynthesisArtifact(SchemaModel):
    query: str
    synthesis_model: str
    answer_markdown: str
    selected_chunk_ids: list[str] = Field(default_factory=list)
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    claim_count: int = Field(ge=0)
    conflict_count: int = Field(ge=0)
    citation_count: int = Field(ge=0)
    answer_package: AnswerPackage


class EmbeddedCorpus(SchemaModel):
    chunks: list[NormalizedChunk] = Field(default_factory=list)
    paper_summaries: list[PaperSummary] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    paper_summary_ids: list[str] = Field(default_factory=list)
    chunk_matrix: Any | None = None
    paper_summary_matrix: Any | None = None
    chunk_index: Any | None = None
    paper_summary_index: Any | None = None

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
