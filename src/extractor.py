from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Sequence

from openai import OpenAI
from pydantic import Field

from claim_semantics import canonicalize_claim
from config import AppConfig
from normalization import claim_id_for, normalize_nct_ids
from router import QueryPlan
from schema import (
    AtomicClaim,
    ClaimExtractionBatch,
    ClaimType,
    NormalizedChunk,
    NormalizedValue,
    SchemaModel,
)


class ClaimExtractionClaim(SchemaModel):
    claim_type: ClaimType
    property_name: str
    value_text: str
    normalized_value: NormalizedValue | None = None
    assay_type: str | None = None
    measurement_method: str | None = None
    species: str | None = None
    target_name: str | None = None
    target_domain: str | None = None
    trial_phase: str | None = None
    timepoint: str | None = None
    cohort: str | None = None
    dose: str | None = None
    sample_size: int | None = Field(default=None, ge=0)
    context_notes: str | None = None
    relevance_rationale: str | None = None
    nct_ids: list[str] = Field(default_factory=list)


class ClaimExtractionOutput(SchemaModel):
    claims: list[ClaimExtractionClaim] = Field(default_factory=list)


class ClaimExtractor:
    def __init__(self, *, client: OpenAI, model: str, max_parallel_requests: int = 8) -> None:
        self.client = client
        self.model = model
        self.max_parallel_requests = max_parallel_requests

    @classmethod
    def from_config(cls, config: AppConfig) -> "ClaimExtractor":
        return cls(
            client=OpenAI(api_key=config.openai_api_key),
            model=config.models.claim_extraction,
            max_parallel_requests=config.openai.max_parallel_requests,
        )

    def extract_chunk_claims(
        self,
        chunk: NormalizedChunk,
        *,
        query: str | None = None,
        query_plan: QueryPlan | None = None,
    ) -> ClaimExtractionBatch:
        response = self.client.responses.parse(
            model=self.model,
            text_format=ClaimExtractionOutput,
            input=self._chunk_input_text(chunk, query=query, query_plan=query_plan),
            instructions=build_claim_extraction_instructions(query_plan=query_plan),
            text={"verbosity": "low"},
        )
        parsed = ClaimExtractionOutput.model_validate(response.output_parsed)
        claims = [
            self._build_atomic_claim(chunk=chunk, extracted_claim=claim, ordinal=index)
            for index, claim in enumerate(parsed.claims)
        ]
        return ClaimExtractionBatch(
            chunk_id=chunk.chunk_id,
            paper_id=chunk.paper_id,
            paper_title=chunk.paper_title,
            section=chunk.section,
            page=chunk.page,
            chunk_type=chunk.chunk_type,
            claims=claims,
        )

    def extract_chunks_claims(
        self,
        chunks: Sequence[NormalizedChunk],
        *,
        query: str | None = None,
        query_plan: QueryPlan | None = None,
    ) -> list[ClaimExtractionBatch]:
        if not chunks:
            return []
        if len(chunks) == 1 or self.max_parallel_requests == 1:
            return [
                self.extract_chunk_claims(chunk, query=query, query_plan=query_plan)
                for chunk in chunks
            ]

        batches_by_index: dict[int, ClaimExtractionBatch] = {}
        max_workers = min(self.max_parallel_requests, len(chunks))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self.extract_chunk_claims,
                    chunk,
                    query=query,
                    query_plan=query_plan,
                ): index
                for index, chunk in enumerate(chunks)
            }
            for future in as_completed(futures):
                batches_by_index[futures[future]] = future.result()

        return [batches_by_index[index] for index in range(len(chunks))]

    def _build_atomic_claim(
        self,
        *,
        chunk: NormalizedChunk,
        extracted_claim: ClaimExtractionClaim,
        ordinal: int,
    ) -> AtomicClaim:
        nct_ids = sorted(
            set(
                normalize_nct_ids(
                    chunk.content,
                    chunk.retrieval_text,
                    extracted_claim.value_text,
                    extracted_claim.context_notes,
                )
                + extracted_claim.nct_ids
            )
        )
        trial_id = nct_ids[0] if len(nct_ids) == 1 else None

        claim = AtomicClaim(
            claim_id=claim_id_for(chunk.chunk_id, ordinal),
            paper_id=chunk.paper_id,
            source_chunk_id=chunk.chunk_id,
            claim_type=extracted_claim.claim_type,
            property_name=extracted_claim.property_name,
            value_text=extracted_claim.value_text,
            assay_type=extracted_claim.assay_type,
            measurement_method=extracted_claim.measurement_method,
            species=extracted_claim.species,
            target_name=extracted_claim.target_name,
            target_domain=extracted_claim.target_domain,
            trial_id=trial_id,
            trial_phase=extracted_claim.trial_phase,
            cohort=extracted_claim.cohort,
            timepoint=extracted_claim.timepoint,
            dose=extracted_claim.dose,
            sample_size=extracted_claim.sample_size,
            context_notes=extracted_claim.context_notes,
            relevance_rationale=extracted_claim.relevance_rationale,
            normalized_value=extracted_claim.normalized_value,
            nct_ids=nct_ids,
        )
        return canonicalize_claim(claim)

    def _chunk_input_text(
        self,
        chunk: NormalizedChunk,
        *,
        query: str | None = None,
        query_plan: QueryPlan | None = None,
    ) -> str:
        chunk_text = chunk.retrieval_text if chunk.chunk_type == "table_row" else chunk.content
        parts: list[str] = []
        if query:
            parts.append(f"user_query: {query}")
        if query_plan is not None:
            parts.append(f"query_category: {query_plan.category}")
            parts.append(
                "query_must_have_properties: "
                + ", ".join(query_plan.must_have_properties)
            )
            parts.append(
                "query_preferred_sections: " + ", ".join(query_plan.preferred_sections)
            )
        parts.append(
            f"chunk_id: {chunk.chunk_id}\n"
            f"paper_id: {chunk.paper_id}\n"
            f"paper_title: {chunk.paper_title}\n"
            f"section: {chunk.section}\n"
            f"page: {chunk.page}\n"
            f"chunk_type: {chunk.chunk_type}\n"
            f"chunk_text:\n{chunk_text}"
        )
        return "\n".join(parts)


def build_claim_extraction_instructions(*, query_plan: QueryPlan | None = None) -> str:
    instructions = """
Extract atomic claims from this single evidence chunk for a specific user query.

Rules:
- Return only claims explicitly supported by the chunk.
- Do not infer cross-document facts.
- Extract only claims directly relevant to the user_query and query_category.
- Prioritize claims that match query_must_have_properties.
- Ignore unrelated measurements, background facts, and side observations unless they
  are necessary context for a directly relevant claim.
- Use canonical, comparison-ready property_name values. Include the measured target,
  domain, site, or population in property_name when stated so comparable claims from
  different papers can group together. Avoid generic labels like "IC50" or "Selectivity"
  when the chunk states a more specific comparable name.
- Keep property_name as a concise reader-facing label, not a full descriptive sentence.
- Keep assay and population details in the context fields, not in property_name, unless they are part of the
  identity of what was measured.
- Do not merge distinct measurements.
- Do not collapse IC50 and Kd.
- Preserve assay format, species, trial phase, timepoint, patient cohort, and dose when stated.
- If the chunk identifies a measured target or domain, populate target_name and target_domain.
- Use relevance_rationale to briefly explain why the claim is directly relevant to the query when
  that is not obvious from the property name alone.
- If a claim is qualitative and has no numeric value, leave normalized_value empty.
- For table-row chunks, interpret using the row text plus the contextualized retrieval text.
- Do not create standalone claims for vague support statements such as "in agreement with prior
  measurements" unless the chunk also gives a concrete property statement or directly explains a
  discrepancy in the primary queried property.

Example:
{
  "claims": [
    {
      "claim_type": "ic50",
      "property_name": "IC50",
      "value_text": "12 nM",
      "normalized_value": {"raw_text": "12 nM", "value": 12, "unit": "nM", "comparator": "="},
      "assay_type": "TR-FRET",
      "measurement_method": "full-length BRD4",
      "species": "human",
      "target_name": "BRD4",
      "target_domain": "BD1",
      "trial_phase": "Phase I",
      "timepoint": "day 1",
      "cohort": "dose-escalation",
      "dose": "200 mg BID",
      "sample_size": 48,
      "context_notes": "Reported in NCT05123456.",
      "relevance_rationale": "Direct on-target potency measurement for the user query."
    },
    {
      "claim_type": "kd",
      "property_name": "Kd",
      "value_text": "2.3 nM",
      "normalized_value": {"raw_text": "2.3 nM", "value": 2.3, "unit": "nM", "comparator": "="},
      "assay_type": "ITC",
      "measurement_method": "biophysical characterization",
      "species": null,
      "target_name": "BRD4",
      "target_domain": "BD1",
      "trial_phase": null,
      "timepoint": null,
      "cohort": null,
      "dose": null,
      "sample_size": null,
      "context_notes": "Structural binding measurement.",
      "relevance_rationale": "Supporting on-target binding evidence."
    }
  ]
}
""".strip()
    if query_plan is None:
        return instructions

    return (
        f"{instructions}\n\n"
        f"Current query category: {query_plan.category}\n"
        f"Current must-have properties: {', '.join(query_plan.must_have_properties)}\n"
        f"Category focus: {category_focus_instructions(query_plan.category)}"
    )


def category_focus_instructions(category: str) -> str:
    focus = {
        "potency": (
            "Keep target potency and binding claims for the queried compound such as IC50, "
            "Kd, and selectivity, plus the assay context needed to interpret them. Use "
            "canonical property names like 'IC50 (BRD4-BD1)', 'IC50 (BRD4-BD2)', "
            "'Kd (BRD4-BD1)', and 'BD1/BD2 selectivity ratio' when that context is stated. "
            "Keep those property names stable across papers; do not append assay format, "
            "protein construct, or 'prior'/'full-length protein' qualifiers to property_name. "
            "Store those details in assay_type, measurement_method, species, cohort, or "
            "context_notes instead. "
            "Exclude precursor or hit-compound measurements when the value is for an earlier "
            "optimization intermediate rather than the queried final compound, unless the user "
            "explicitly asks about SAR or optimization history. "
            "Exclude off-target measurements such as CYP inhibition, metabolism, PK, broad "
            "safety findings, and generic mechanism prose unless the user explicitly asked "
            "for them. Prefer numeric potency/selectivity claims over qualitative statements, "
            "and prefer summarized selectivity ratios over low-value selectivity panel details "
            "unless the panel member itself is central to the query; when a chunk includes a "
            "broad off-target panel, keep the primary target measurements and summary selectivity "
            "claims, and omit distant panel members unless the user explicitly asks about them. "
            "Do not emit mechanism-only "
            "or structure-only claims for potency questions unless they explicitly explain assay-"
            "dependent potency discrepancies for the same primary property."
        ),
        "mechanism": (
            "Keep mechanism-of-action claims such as target, binding mode, binding site, "
            "competitive versus allosteric behavior, and structural evidence. Use concise "
            "property_name labels like 'Binding mode (BRD4-BD1)' or 'Binding site (BRD4-BD1)'. "
            "keep study-specific qualifiers out of property_name and move them into context fields. "
            "Ignore potency, safety, efficacy, and PK claims unless the chunk explicitly presents "
            "them as mechanistic evidence."
        ),
        "toxicity": (
            "Keep safety and toxicity claims such as adverse event identity, severity, "
            "incidence, grade, DLT, and dose context. Use concise property_name labels like "
            "'Thrombocytopenia incidence' or 'Grade 3/4 thrombocytopenia incidence' and never "
            "include phase or cohort in property_name. Ignore potency, efficacy, PK, and "
            "mechanism claims unless they are directly tied to a toxicity claim."
        ),
        "trials": (
            "Keep trial-result claims such as phase, indication, enrollment, cohort, efficacy "
            "outcomes, and safety outcomes directly tied to the study. Use concise property_name "
            "labels like 'ORR (AML)' or 'Enrollment'; keep trial IDs, phase, and timepoint in "
            "structured fields or context notes. Ignore unrelated preclinical or off-study results."
        ),
        "resistance": (
            "Keep resistance claims such as resistance mechanisms, prevalence, and directly "
            "linked molecular context. Use concise property_name labels like "
            "'BRD4 phosphorylation prevalence (S492/S498)' and keep study-specific qualifiers "
            "out of property_name. Ignore generic mechanism, potency, safety, and efficacy claims "
            "unless the chunk explicitly ties them to resistance."
        ),
    }
    return focus.get(category, "Keep only claims directly relevant to the user query.")
