"""Offline Q1 verification runner for M1-L1 structured restaurant extraction.

Demonstrates:
1. Lab-style `for` loop processing `sample_culinary_map.txt` with Pydantic v2 validation.
2. Atomic write to `data/processed/structured_restaurant_data.json` (`itemId >= 1000001`).
3. Fault-injection trace showing Attempt 1 malformed JSON -> ValidationError -> Attempt 2 repair.
4. Bounded retry cap raising `ExtractionRepairError` after 3 invalid responses.
"""

from __future__ import annotations

import json
from pathlib import Path

from connoisseur.extraction import (
    ExtractionRepairError,
    extract_single_restaurant,
    split_restaurant_paragraphs,
    write_structured_restaurants_atomic,
)
from connoisseur.llm import MockProvider
from connoisseur.models import ExtractionResult

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "sample_culinary_map.txt"
OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "structured_restaurant_data.json"


def _run_batch_extraction() -> list[ExtractionResult]:
    raw_text = FIXTURE_PATH.read_text(encoding="utf-8")
    restaurant_list = split_restaurant_paragraphs(raw_text, drop_header=True)
    provider = MockProvider()
    structured_results: list[ExtractionResult] = []

    print(f"Loaded {len(restaurant_list)} restaurant paragraphs (header removed).")
    for i, restaurant_paragraph in enumerate(restaurant_list):
        item_id = 1_000_001 + i
        result = extract_single_restaurant(
            restaurant_paragraph,
            provider,
            item_id=item_id,
            max_retries=3,
        )
        structured_results.append(result)
        print(
            f"[{i + 1}/{len(restaurant_list)}] itemId={result.restaurant.itemId} "
            f"name={result.restaurant.name!r} attempts={result.attempts_used} "
            f"repaired={result.repaired}"
        )

    write_structured_restaurants_atomic(structured_results, OUTPUT_PATH)
    print(f"ALL DONE!! Saved atomically to {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print("\n--- Sample Validated Record (itemId=1000001) ---")
    print(json.dumps(structured_results[0].restaurant.model_dump(), indent=2))
    return structured_results


def _run_fault_injection_demo(sample_paragraph: str) -> None:
    print("\n--- Fault-Injection Demo A: Malformed JSON -> Auto-Repair on Attempt 2/3 ---")
    malformed_attempt_1 = """{
  "name": "Mar de Cortez",
  "location": "Santa Monica",
  "type": "casual taqueria",
  "food_style": "Baja-style seafood",
  "rating": 6.8,
  "price_range": "$",
  "signatures": ["beer-battered snapper tacos"],
  "vibe": "salt-air energy",
  "environment": "sun-drenched patio near the pier."
  "shortcomings": []
}"""
    repair_provider = MockProvider(queued_responses=[malformed_attempt_1])
    repaired = extract_single_restaurant(
        sample_paragraph,
        repair_provider,
        item_id=1_000_002,
        max_retries=3,
    )
    for log in repaired.attempt_logs:
        state = "PASS" if log.succeeded else "FAIL"
        detail = log.error_summary or f"validated {repaired.restaurant.name!r}"
        print(f"  Attempt {log.attempt}/3 [{state}]: {detail}")
    print(
        f"  Final: attempts_used={repaired.attempts_used}, repaired={repaired.repaired}, "
        f"rating={repaired.restaurant.rating}, price_range={repaired.restaurant.price_range}"
    )

    print("\n--- Fault-Injection Demo B: Unrecoverable Output -> Cap Hit (3/3) ---")
    bad_payload = '{"name": "Broken", "rating": 9.9, "unexpected": true}'
    cap_provider = MockProvider(queued_responses=[bad_payload, bad_payload, bad_payload])
    try:
        extract_single_restaurant(
            sample_paragraph,
            cap_provider,
            item_id=1_000_003,
            max_retries=3,
        )
    except ExtractionRepairError as exc:
        print(f"  Halted cleanly: {exc}")
        print(f"  Escalation status: attempts={exc.attempts}, route=human_review_queue")


def main() -> int:
    results = _run_batch_extraction()
    raw_text = FIXTURE_PATH.read_text(encoding="utf-8")
    paragraphs = split_restaurant_paragraphs(raw_text, drop_header=True)
    second_paragraph = paragraphs[1] if len(paragraphs) > 1 else paragraphs[0]
    _run_fault_injection_demo(second_paragraph)
    return 0 if len(results) == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
