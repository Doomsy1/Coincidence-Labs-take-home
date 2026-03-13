import json
from pathlib import Path


def test_potency_e2e_artifact_excludes_known_off_target_metabolism_claims():
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "example_adaptive_retrieval"
    answer_path = output_dir / "query_answer.md"
    results_path = output_dir / "query_results.json"

    if not answer_path.exists() or not results_path.exists():
        return

    answer_markdown = answer_path.read_text(encoding="utf-8")
    query_results = json.loads(results_path.read_text(encoding="utf-8"))

    assert "CYP3A4" not in answer_markdown
    assert "## Conflicts and How to Interpret Them" in answer_markdown
    assert "## Evidence From Multiple Papers" in answer_markdown
    assert len(query_results["answer_summary"]["short_answer"]) > 0
    assert "trace_summary" in query_results
    assert "answer_summary" in query_results
