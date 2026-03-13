from normalization import claim_id_for, extract_nct_ids, normalize_nct_ids


def test_extract_nct_ids_parses_single_and_multiple_ids():
    text = "Phase I trial NCT05123456 later informed Phase II study NCT05345678."

    ids = extract_nct_ids(text)

    assert ids == ["NCT05123456", "NCT05345678"]


def test_normalize_nct_ids_merges_and_deduplicates():
    ids = normalize_nct_ids(
        "NCT05123456 appears here",
        "Repeat NCT05123456 and add NCT05345678",
        None,
    )

    assert ids == ["NCT05123456", "NCT05345678"]


def test_claim_id_for_is_deterministic():
    assert claim_id_for("paper2::chunk-3", 0) == "paper2::chunk-3::claim-1"
    assert claim_id_for("paper2::chunk-3", 1) == "paper2::chunk-3::claim-2"
