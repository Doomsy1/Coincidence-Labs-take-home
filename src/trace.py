from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from schema import TraceEvent


class TraceWriter:
    def __init__(self, output_dir: str | Path, *, auto_flush: bool = True) -> None:
        self.output_dir = Path(output_dir)
        self.events: list[TraceEvent] = []
        self._started_at_by_step: dict[str, float] = {}
        self.auto_flush = auto_flush

    def start(self, step: str) -> None:
        self._started_at_by_step[step] = time.perf_counter()

    def record(
        self,
        step: str,
        *,
        inputs: dict[str, object] | None = None,
        outputs: dict[str, object] | None = None,
        model: str | None = None,
    ) -> TraceEvent:
        event = self._build_event(step, inputs=inputs, outputs=outputs, model=model)
        self.events.append(event)
        if self.auto_flush:
            self.flush()
        return event

    def flush(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "trace.json").write_text(
            json.dumps([event.model_dump(mode="json") for event in self.events], indent=2),
            encoding="utf-8",
        )

    def summary(self) -> dict[str, object]:
        return self._summary_for_events(self.events)

    def build_event(
        self,
        step: str,
        *,
        inputs: dict[str, object] | None = None,
        outputs: dict[str, object] | None = None,
        model: str | None = None,
    ) -> TraceEvent:
        return self._build_event(step, inputs=inputs, outputs=outputs, model=model)

    def summary_for(self, events: list[TraceEvent]) -> dict[str, object]:
        return self._summary_for_events(events)

    def _build_event(
        self,
        step: str,
        *,
        inputs: dict[str, object] | None = None,
        outputs: dict[str, object] | None = None,
        model: str | None = None,
    ) -> TraceEvent:
        event_outputs = dict(outputs or {})
        if model is not None:
            event_outputs["_model"] = model

        started_at = self._started_at_by_step.pop(step, None)
        latency_ms = 0 if started_at is None else max(int((time.perf_counter() - started_at) * 1000), 0)

        return TraceEvent(
            event_type="pipeline_step",
            step=step,
            timestamp=datetime.now(timezone.utc),
            inputs=dict(inputs or {}),
            outputs=event_outputs,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _summary_for_events(events: list[TraceEvent]) -> dict[str, object]:
        models_used = sorted(
            {
                event.outputs["_model"]
                for event in events
                if isinstance(event.outputs.get("_model"), str) and event.outputs["_model"]
            }
        )
        skipped_steps = [
            event.step
            for event in events
            if event.step.endswith("_skipped") or event.outputs.get("status") == "skipped"
        ]
        return {
            "event_count": len(events),
            "steps": [event.step for event in events],
            "skipped_steps": skipped_steps,
            "models_used": models_used,
        }
