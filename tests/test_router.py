from types import SimpleNamespace

from router import QueryPlan, QueryRouter


class FakeResponsesClient:
    def __init__(self, plan: QueryPlan) -> None:
        self.plan = plan
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_parsed=self.plan)


class FakeOpenAIClient:
    def __init__(self, plan: QueryPlan) -> None:
        self.responses = FakeResponsesClient(plan)


def test_query_router_returns_typed_query_plan():
    plan = QueryPlan(
        category="potency",
        must_have_properties=["IC50", "Kd", "selectivity"],
        expected_units=["nM", "uM"],
        preferred_sections=["Results", "Discussion"],
        follow_up_terms=["binding affinity", "assay", "kinase", "selectivity panel"],
        comparison_rules=[
            "IC50 and Kd are related but not directly comparable — flag as incomparable_measurement",
            "IC50 values from different assay types are methodological_variation not direct_conflict",
        ],
    )
    client = FakeOpenAIClient(plan)
    router = QueryRouter(client=client, model="gpt-5-mini-2025-08-07")

    returned = router.plan_query("What is the IC50 of NVX-0228?")

    assert returned.category == plan.category
    assert returned.must_have_properties == plan.must_have_properties
    assert returned.expected_units == plan.expected_units
    assert returned.preferred_sections == plan.preferred_sections
    assert returned.follow_up_terms == plan.follow_up_terms
    assert returned.comparison_rules == plan.comparison_rules
    assert "NVX-0228" in returned.focus_entities
    assert "CYP3A4" in returned.disallowed_targets
    assert len(returned.adaptive_query_templates) > 0
    assert client.responses.calls[0]["model"] == "gpt-5-mini-2025-08-07"
    assert client.responses.calls[0]["text_format"] is QueryPlan
    instructions = client.responses.calls[0]["instructions"]
    assert "must_have_properties: short canonical property names only" in instructions
    assert "preferred_sections: choose from Results, Discussion, Abstract, Introduction," in instructions
    assert "Do not use prose, checklists, or assay context" in instructions
    assert "retrieval_queries" not in instructions
    assert '"category": "potency"' in instructions
    assert "- potency: include IC50, Kd, and selectivity unless clearly irrelevant." in instructions


def test_query_router_normalizes_potency_plan_to_include_kd_and_selectivity():
    plan = QueryPlan(
        category="potency",
        must_have_properties=["IC50"],
        expected_units=["nM"],
        preferred_sections=["Results"],
        follow_up_terms=["potency"],
        comparison_rules=["IC50 values from different assay types are methodological_variation not direct_conflict"],
    )
    client = FakeOpenAIClient(plan)
    router = QueryRouter(client=client, model="gpt-5-mini-2025-08-07")

    returned = router.plan_query("What is the IC50 of NVX-0228?")

    assert returned.must_have_properties == ["IC50", "Kd", "selectivity"]


def test_query_router_filters_context_fields_from_potency_properties():
    plan = QueryPlan(
        category="potency",
        must_have_properties=["IC50", "assay_type", "cell_line"],
        expected_units=["nM"],
        preferred_sections=["Results", "Discussion", "Abstract", "Methods"],
        follow_up_terms=["binding affinity"],
        comparison_rules=["IC50 values from different assay types are methodological_variation"],
    )
    client = FakeOpenAIClient(plan)
    router = QueryRouter(client=client, model="gpt-5-mini-2025-08-07")

    returned = router.plan_query("What is the IC50 of NVX-0228?")

    assert returned.must_have_properties == ["IC50", "Kd", "selectivity"]
    assert returned.preferred_sections == ["Results", "Discussion", "Abstract"]


def test_query_router_adds_focus_entities_disallowed_targets_and_adaptive_templates():
    plan = QueryPlan(
        category="potency",
        must_have_properties=["IC50"],
        expected_units=["nM"],
        preferred_sections=["Results"],
        follow_up_terms=["binding affinity"],
        comparison_rules=["IC50 values from different assay types are methodological_variation"],
        focus_entities=[],
        disallowed_targets=[],
        adaptive_query_templates=[],
    )
    client = FakeOpenAIClient(plan)
    router = QueryRouter(client=client, model="gpt-5-mini-2025-08-07")

    returned = router.plan_query("What is the IC50 of NVX-0228?")

    assert "NVX-0228" in returned.focus_entities
    assert "BRD4" in returned.focus_entities
    assert "BD1" in returned.focus_entities
    assert "BD2" in returned.focus_entities
    assert "CYP3A4" in returned.disallowed_targets
    assert len(returned.adaptive_query_templates) > 0
