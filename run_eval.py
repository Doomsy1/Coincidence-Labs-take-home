"""Run all 5 evaluation queries and write results to outputs/eval_runs/."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import AppConfig
from conflicts import ConflictClassifier
from embeddings import OpenAIEmbedder
from extractor import ClaimExtractor
from router import QueryRouter
from synthesize import Synthesizer
from cli import run_pipeline, _load_embedded_corpus_from_artifacts, run_query

EVAL_QUERIES: list[tuple[str, str]] = [
    ("ic50", "What is the IC50 of NVX-0228?"),
    ("mechanism", "What is the mechanism of action of NVX-0228?"),
    ("resistance", "What resistance mechanisms have been identified?"),
    ("toxicity", "What toxicity was observed with NVX-0228?"),
    ("trials", "What clinical trials have been conducted with NVX-0228?"),
]

SHARED_DIR = Path("outputs/eval_shared")


def main() -> int:
    config = AppConfig.from_env()

    # Build/load shared embedding artifacts once
    print(f"[1/6] Building shared artifacts in {SHARED_DIR} ...")
    run_pipeline(data_dir="data", output_dir=str(SHARED_DIR))
    embedded = _load_embedded_corpus_from_artifacts(SHARED_DIR)

    embedder = OpenAIEmbedder.from_config(config)
    router = QueryRouter.from_config(config)
    extractor = ClaimExtractor.from_config(config)
    conflict_classifier = ConflictClassifier.from_config(config)
    synthesizer = Synthesizer.from_config(config)

    results: list[tuple[str, str, float]] = []

    for i, (slug, query) in enumerate(EVAL_QUERIES, start=2):
        output_dir = Path("outputs/eval_runs") / slug
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/6] Running: {query}")
        t0 = time.time()
        run_query(
            embedded=embedded,
            embedder=embedder,
            router=router,
            extractor=extractor,
            conflict_classifier=conflict_classifier,
            synthesizer=synthesizer,
            query=query,
            output_dir=str(output_dir),
        )
        elapsed = time.time() - t0
        results.append((slug, query, elapsed))
        print(f"       Done in {elapsed:.1f}s -> {output_dir}/")

    print("\n=== Summary ===")
    for slug, query, elapsed in results:
        print(f"  {slug:12s}  {elapsed:5.1f}s  {query}")
    print(f"\nAll outputs in outputs/eval_runs/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
