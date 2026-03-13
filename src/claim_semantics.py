from __future__ import annotations

import re

from schema import AtomicClaim, ClaimType


def canonicalize_claim(claim: AtomicClaim) -> AtomicClaim:
    canonical_property = claim.canonical_property or _canonical_property_for_claim(claim)
    grouping_key = claim.grouping_key or _grouping_key_for_claim(claim, canonical_property)
    grouping_label = claim.grouping_label or _grouping_label_for_claim(
        claim,
        canonical_property=canonical_property,
        grouping_key=grouping_key,
    )
    return claim.model_copy(
        update={
            "canonical_property": canonical_property,
            "grouping_key": grouping_key,
            "grouping_label": grouping_label,
        }
    )


def canonicalize_claims(claims: list[AtomicClaim]) -> list[AtomicClaim]:
    return [canonicalize_claim(claim) for claim in claims]


def _canonical_property_for_claim(claim: AtomicClaim) -> str:
    combined = _combined_text(claim)
    if claim.claim_type is ClaimType.IC50:
        return "ic50"
    if claim.claim_type is ClaimType.KD:
        return "kd"
    if claim.claim_type is ClaimType.SELECTIVITY_RATIO:
        return "selectivity_ratio"
    if claim.claim_type is ClaimType.MECHANISM:
        if _contains_any(
            combined,
            ["competitive", "allosteric", "non-competitive", "binding mode", "inhibition mode"],
        ) or (
            _contains_any(combined, ["inhibition"])
            and not _contains_any(combined, ["selective inhibitor", "oral inhibitor", "bd1 inhibitor", "bd2 inhibitor"])
        ):
            return "binding_mode"
        if _contains_any(
            combined,
            ["site", "pocket", "za loop", "binding pose", "acetyl-lysine", "structural contact"],
        ):
            return "binding_site"
        return "mechanism_of_action"
    if claim.claim_type is ClaimType.AE_RATE:
        return "toxicity_event_rate"
    if claim.claim_type is ClaimType.ORR:
        return "overall_response_rate"
    if claim.claim_type is ClaimType.RESISTANCE_MECHANISM:
        if _contains_any(combined, ["phosphorylation", "s492", "s498"]):
            if _looks_like_prevalence_claim(claim):
                return "resistance_phosphorylation_prevalence"
            return "resistance_phosphorylation_effect"
        return "resistance_mechanism"
    return claim.claim_type.value


def _grouping_key_for_claim(claim: AtomicClaim, canonical_property: str) -> str:
    if canonical_property == "selectivity_ratio":
        subject = _selectivity_subject(claim)
        if subject:
            return f"{canonical_property}::{subject}"
        fallback = _normalize_fragment(claim.property_name)
        return f"{canonical_property}::{fallback}" if fallback else canonical_property

    if canonical_property in {"ic50", "kd", "binding_mode", "binding_site", "mechanism_of_action"}:
        subject = _subject_for_targeted_claim(claim)
        if subject:
            return f"{canonical_property}::{subject}"
        fallback = _normalize_fragment(claim.property_name)
        return f"{canonical_property}::{fallback}" if fallback else canonical_property

    if canonical_property == "toxicity_event_rate":
        event_name = _toxicity_event_name(claim)
        grade_bucket = _toxicity_grade_bucket(claim)
        return f"{canonical_property}::{event_name}::{grade_bucket}"

    if canonical_property == "overall_response_rate":
        subject = _orr_subject(claim)
        return f"{canonical_property}::{subject}" if subject else canonical_property

    if canonical_property == "resistance_phosphorylation_prevalence":
        subject = _resistance_phosphorylation_subject(claim)
        return f"{canonical_property}::{subject}" if subject else canonical_property

    if canonical_property == "resistance_phosphorylation_effect":
        subject = _resistance_phosphorylation_subject(claim)
        return f"{canonical_property}::{subject}" if subject else canonical_property

    if canonical_property == "resistance_mechanism":
        fallback = _normalize_fragment(claim.property_name)
        return f"{canonical_property}::{fallback}" if fallback else canonical_property

    fallback = _normalize_fragment(claim.property_name)
    return f"{canonical_property}::{fallback}" if fallback else canonical_property


def _grouping_label_for_claim(
    claim: AtomicClaim,
    *,
    canonical_property: str,
    grouping_key: str,
) -> str:
    if canonical_property == "ic50":
        subject = _display_subject_for_targeted_claim(claim)
        return f"IC50 ({subject})" if subject else "IC50"
    if canonical_property == "kd":
        subject = _display_subject_for_targeted_claim(claim)
        return f"Kd ({subject})" if subject else "Kd"
    if canonical_property == "selectivity_ratio":
        return "BD1/BD2 selectivity ratio" if "bd1" in grouping_key and "bd2" in grouping_key else (
            claim.property_name if claim.property_name else "Selectivity ratio"
        )
    if canonical_property == "binding_mode":
        subject = _display_subject_for_targeted_claim(claim)
        return f"Binding mode ({subject})" if subject else "Binding mode"
    if canonical_property == "binding_site":
        subject = _display_subject_for_targeted_claim(claim)
        return f"Binding site ({subject})" if subject else "Binding site"
    if canonical_property == "mechanism_of_action":
        subject = _display_subject_for_targeted_claim(claim)
        return f"Mechanism of action ({subject})" if subject else "Mechanism of action"
    if canonical_property == "toxicity_event_rate":
        event_label = _titleize_from_slug(_toxicity_event_name(claim))
        if _toxicity_grade_bucket(claim) == "grade-1-2":
            return f"Grade 1/2 {event_label} incidence"
        if _toxicity_grade_bucket(claim) == "grade-3-4":
            return f"Grade 3/4 {event_label} incidence"
        return f"{event_label} incidence"
    if canonical_property == "overall_response_rate":
        subject = _orr_display_subject(_orr_subject(claim))
        return f"ORR ({subject})" if subject else "ORR"
    if canonical_property == "resistance_phosphorylation_prevalence":
        target = (claim.target_name or "").upper() or "Target"
        site = _site_label(claim)
        return f"{target} phosphorylation prevalence ({site})" if site else f"{target} phosphorylation prevalence"
    if canonical_property == "resistance_phosphorylation_effect":
        target = (claim.target_name or "").upper() or "Target"
        site = _site_label(claim)
        return f"{target} phosphorylation effect ({site})" if site else f"{target} phosphorylation effect"
    if canonical_property == "resistance_mechanism":
        return "Resistance mechanism"
    return claim.property_name


def _subject_for_targeted_claim(claim: AtomicClaim) -> str:
    combined = _combined_text(claim)
    inferred_subject = _infer_target_domain_subject(combined)
    if inferred_subject:
        return inferred_subject
    target = _normalize_fragment(claim.target_name)
    domain = _normalize_fragment(claim.target_domain)
    if target and domain:
        return f"{target}-{domain}"
    if target:
        return target
    paren = _parenthetical_text(claim.property_name)
    if paren:
        return _normalize_fragment(paren)
    return _normalize_fragment(claim.property_name)


def _display_subject_for_targeted_claim(claim: AtomicClaim) -> str | None:
    target = (claim.target_name or "").upper()
    domain = (claim.target_domain or "").upper()
    if target and domain:
        return f"{target}-{domain}"
    if target:
        return target
    inferred_subject = _infer_target_domain_subject(_combined_text(claim))
    if inferred_subject:
        return inferred_subject.upper()
    paren = _parenthetical_text(claim.property_name)
    if paren:
        return paren.replace(" ", "-").upper()
    return None


def _toxicity_event_name(claim: AtomicClaim) -> str:
    text = _parenthetical_stripped(claim.property_name).lower()
    if "thrombocytopenia" in text:
        if _contains_any(text, ["dose-limiting", "dose limiting", "dlt"]):
            return "dose-limiting-thrombocytopenia"
        if "risk" in text:
            return "thrombocytopenia-risk"
        return "thrombocytopenia"
    if "nausea" in text:
        return "nausea"
    if "fatigue" in text:
        return "fatigue"
    if "anemia" in text or "anaemia" in text:
        return "anemia"
    if "neutropenia" in text:
        return "neutropenia"
    if "diarrhea" in text or "diarrhoea" in text:
        return "diarrhea"
    if "alt" in text or "alanine aminotransferase" in text:
        return "elevated-alt"

    text = re.sub(r"\bgrade\s*[1-4]\s*(?:/|-|or)\s*[1-4]\b", " ", text)
    text = re.sub(r"\ball grades?\b", " ", text)
    text = re.sub(r"\b(?:mild|treatment-related|treatment related|incidence|rate|patients?|study|phase\s*[ivx]+|dose escalation|comparative study|nvx[- ]?0228)\b", " ", text)
    tokens = [token for token in re.findall(r"[a-z0-9]+", text) if token not in {"the", "of", "in"}]
    cleaned = "-".join(tokens)
    return cleaned or "unknown-event"


def _toxicity_grade_bucket(claim: AtomicClaim) -> str:
    combined = _combined_text(claim)
    if (
        "grade 1/2" in combined
        or "grade 1-2" in combined
        or "grade 1 or 2" in combined
        or "grade i/ii" in combined
    ):
        return "grade-1-2"
    if "grade 3/4" in combined or "grade 3-4" in combined or "grade 3 or 4" in combined:
        return "grade-3-4"
    return "all_grades"


def _orr_subject(claim: AtomicClaim) -> str:
    text = " ".join(
        part
        for part in [
            claim.cohort or "",
            _parenthetical_text(claim.property_name) or "",
            claim.property_name,
            claim.context_notes or "",
        ]
        if part
    ).lower()
    text = re.sub(r"nvx[- ]?0228", " ", text)
    text = re.sub(r"\b(cohort|patients?|subjects?|population|all indications?)\b", " ", text)
    text = re.sub(r"[(),]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if "all tumor types" in text:
        return "all-tumor-types"
    if "solid tumor" in text:
        return "solid-tumors"
    if "hematologic malignanc" in text and "aml" not in text and "dlbcl" not in text:
        return "all-tumor-types"

    disease = ""
    if "aml" in text:
        disease = "aml"
    elif "dlbcl" in text:
        disease = "dlbcl"

    if not disease:
        return ""

    if disease == "dlbcl":
        if "non-myc-amplified" in text or "non myc amplified" in text:
            return "dlbcl::non-myc-amplified"
        if "myc-amplified" in text or "myc amplified" in text:
            return "dlbcl::myc-amplified"

    return disease


def _resistance_phosphorylation_subject(claim: AtomicClaim) -> str:
    target = _normalize_fragment(claim.target_name) or "target"
    sites: list[str] = []
    combined = _combined_text(claim)
    for site in ("s492", "s498"):
        if site in combined:
            sites.append(site)
    site_fragment = "-".join(dict.fromkeys(sites))
    if site_fragment:
        return f"{target}-{site_fragment}"
    return target


def _site_label(claim: AtomicClaim) -> str:
    combined = _combined_text(claim)
    sites: list[str] = []
    for site in ("S492", "S498"):
        if site.lower() in combined:
            sites.append(site)
    return "/".join(dict.fromkeys(sites))


def _parenthetical_text(text: str) -> str | None:
    match = re.search(r"\(([^)]+)\)", text)
    if match:
        return match.group(1).strip()
    return None


def _parenthetical_stripped(text: str) -> str:
    return re.sub(r"\([^)]*\)", " ", text)


def _combined_text(claim: AtomicClaim) -> str:
    fields = [claim.property_name, claim.value_text, claim.context_notes or "", claim.target_name or "", claim.target_domain or ""]
    return " ".join(fields).lower()


def _normalize_fragment(text: str | None) -> str:
    if not text:
        return ""
    normalized = re.sub(r"[^a-z0-9]+", "-", text.lower())
    normalized = re.sub(r"-{2,}", "-", normalized).strip("-")
    return normalized


def _contains_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _titleize_from_slug(slug: str) -> str:
    return " ".join(part.capitalize() for part in slug.split("-") if part)


def _selectivity_subject(claim: AtomicClaim) -> str:
    combined = _combined_text(claim)
    if "brd4" in combined and "bd1" in combined and "bd2" in combined:
        return "brd4-bd1-bd2"
    return _subject_for_targeted_claim(claim)


def _orr_display_subject(subject: str) -> str:
    if not subject:
        return ""
    if subject == "aml":
        return "AML"
    if subject == "dlbcl":
        return "DLBCL"
    if subject == "all-tumor-types":
        return "all tumor types"
    if subject == "solid-tumors":
        return "solid tumors"
    if subject.startswith("dlbcl::"):
        subgroup = subject.split("::", 1)[1]
        if subgroup == "myc-amplified":
            return "MYC-amplified DLBCL"
        if subgroup == "non-myc-amplified":
            return "non-MYC-amplified DLBCL"
    return subject.replace("-", " ").upper()


def _looks_like_prevalence_claim(claim: AtomicClaim) -> bool:
    combined = _combined_text(claim)
    if claim.numerator is not None and claim.denominator is not None:
        return True
    if "%" in claim.value_text:
        return True
    if re.search(r"\b\d+\s*/\s*\d+\b", claim.value_text):
        return True
    if _contains_any(combined, ["prevalence", "frequency", "proportion", "baseline", "progression", "resistant samples"]):
        return True
    if _contains_any(combined, ["fold", "affinity", "binding", "ck2 inhibitor", "combination", "weaker", "reduction"]):
        return False
    return False


def _infer_target_domain_subject(text: str) -> str | None:
    match = re.search(r"\b([a-z0-9]+)\s*[- ]\s*(bd[12])\b", text)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    return None
