import json
from pathlib import Path

from trace import TraceWriter


def test_trace_writer_records_event_with_latency_and_model(tmp_path: Path):
    writer = TraceWriter(tmp_path)

    writer.start("papers_ranked")
    writer.record(
        "papers_ranked",
        inputs={"query_count": 3},
        outputs={"top_paper_count": 4},
        model="text-embedding-3-small",
    )

    assert len(writer.events) == 1
    event = writer.events[0]
    assert event.event_type == "pipeline_step"
    assert event.step == "papers_ranked"
    assert event.outputs["_model"] == "text-embedding-3-small"
    assert event.latency_ms >= 0


def test_trace_writer_does_not_mutate_original_output_dict(tmp_path: Path):
    writer = TraceWriter(tmp_path)
    outputs = {"status": "received"}

    writer.record("query_received", inputs={"query": "test"}, outputs=outputs, model="gpt-5.4")

    assert "_model" not in outputs


def test_trace_writer_uses_zero_latency_when_step_not_started(tmp_path: Path):
    writer = TraceWriter(tmp_path)

    writer.record("query_received", inputs={"query": "test"}, outputs={"status": "received"})

    assert writer.events[0].latency_ms == 0


def test_trace_writer_flush_writes_trace_json(tmp_path: Path):
    writer = TraceWriter(tmp_path)
    writer.record("query_received", inputs={"query": "test"}, outputs={"status": "received"})

    writer.flush()

    payload = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert len(payload) == 1
    assert payload[0]["step"] == "query_received"


def test_trace_writer_flushes_incrementally_on_record(tmp_path: Path):
    writer = TraceWriter(tmp_path)

    writer.record("query_received", inputs={"query": "test"}, outputs={"status": "received"})

    payload = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert len(payload) == 1
    assert payload[0]["step"] == "query_received"


def test_trace_writer_record_flushes_incrementally(tmp_path: Path):
    writer = TraceWriter(tmp_path)

    writer.record("query_received", inputs={"query": "test"}, outputs={"status": "received"})

    payload = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert payload[0]["step"] == "query_received"


def test_trace_writer_summary_reports_steps_skipped_steps_and_models(tmp_path: Path):
    writer = TraceWriter(tmp_path)

    writer.record(
        "query_planned",
        inputs={"query": "What is the IC50 of NVX-0228?"},
        outputs={"category": "potency"},
        model="gpt-5.4",
    )
    writer.record(
        "claims_extracted",
        inputs={"selected_chunk_count": 8},
        outputs={"claim_count": 12},
        model="gpt-5-mini-2025-08-07",
    )
    writer.record(
        "adaptive_retrieval_skipped",
        inputs={"follow_up_query_count": 0},
        outputs={"status": "skipped", "reason": "adaptive retrieval loop not implemented"},
    )

    assert writer.summary() == {
        "event_count": 3,
        "steps": [
            "query_planned",
            "claims_extracted",
            "adaptive_retrieval_skipped",
        ],
        "skipped_steps": ["adaptive_retrieval_skipped"],
        "models_used": ["gpt-5-mini-2025-08-07", "gpt-5.4"],
    }
