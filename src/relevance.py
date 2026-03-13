from __future__ import annotations

from collections.abc import Sequence

from router import QueryPlan
from schema import AtomicClaim, ClaimType


POTENCY_CLAIM_TYPES = {
    ClaimType.IC50,
    ClaimType.KD,
    ClaimType.SELECTIVITY_RATIO,
}


def filter_claims_for_query(
    claims: Sequence[AtomicClaim],
    *,
    query_plan: QueryPlan,
) -> tuple[list[AtomicClaim], list[AtomicClaim]]:
    filtered: list[AtomicClaim] = []
    dropped: list[AtomicClaim] = []

    for claim in claims:
        if _keep_claim(claim, query_plan=query_plan):
            filtered.append(claim)
        else:
            dropped.append(claim)

    return filtered, dropped


def _keep_claim(claim: AtomicClaim, *, query_plan: QueryPlan) -> bool:
    if _matches_disallowed_target(claim, disallowed_targets=query_plan.disallowed_targets):
        return False

    category = query_plan.category.lower()
    if category == "potency":
        if claim.claim_type not in POTENCY_CLAIM_TYPES:
            return False
        return _matches_focus_entities(claim, focus_entities=query_plan.focus_entities)

    if category == "mechanism":
        if claim.claim_type is not ClaimType.MECHANISM:
            return False
        return _matches_focus_entities(claim, focus_entities=query_plan.focus_entities)

    return True


def _matches_disallowed_target(
    claim: AtomicClaim,
    *,
    disallowed_targets: Sequence[str],
) -> bool:
    if not disallowed_targets:
        return False
    haystack = _claim_text(claim)
    return any(token.lower() in haystack for token in disallowed_targets if token)


def _matches_focus_entities(
    claim: AtomicClaim,
    *,
    focus_entities: Sequence[str],
) -> bool:
    if not focus_entities:
        return True
    haystack = _claim_text(claim)
    return any(token.lower() in haystack for token in focus_entities if token)


def _claim_text(claim: AtomicClaim) -> str:
    fields = (
        claim.property_name,
        claim.value_text,
        claim.target_name,
        claim.target_domain,
        claim.assay_type,
        claim.measurement_method,
        claim.context_notes,
        claim.relevance_rationale,
    )
    return " ".join(value.lower() for value in fields if value)
