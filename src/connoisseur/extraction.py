"""Structured restaurant text extraction, validation, repair loop, and atomic persistence."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from connoisseur.llm import LLMProvider, safe_llm_call
from connoisseur.models import (
    ExtractionAttemptLog,
    ExtractionResult,
    IndexedRestaurant,
    Restaurant,
)

DEFAULT_EXAMPLE_PARAGRAPH = (
    "Mar de Cortez is a casual taqueria in Santa Monica serving Baja-style seafood. "
    "Diners rate it 4.2 out of 5 with a $ price range. "
    "Signature dishes include beer-battered snapper tacos and zesty octopus ceviche. "
    "The vibe is salt-air energy, set in a premier sun-drenched spot for open-air dining "
    "near the pier. Shortcomings: none."
)

# Valid JSON (fixes the missing comma after "environment" present in the 2025 lab notebook).
DEFAULT_EXAMPLE_OUTPUT = json.dumps(
    {
        "name": "Mar de Cortez",
        "location": "Santa Monica",
        "type": "casual taqueria",
        "food_style": "Baja-style seafood",
        "rating": 4.2,
        "price_range": 1,
        "signatures": [
            "beer-battered snapper tacos",
            "zesty octopus ceviche",
        ],
        "vibe": "salt-air energy",
        "environment": "a premier sun-drenched spot for open-air dining near the pier.",
        "shortcomings": [],
    },
    indent=2,
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class ExtractionRepairError(RuntimeError):
    """Raised when extraction output fails Pydantic validation after max_retries."""

    def __init__(
        self,
        *,
        attempts: int,
        last_output: str,
        last_error: str,
        attempt_logs: Sequence[ExtractionAttemptLog],
    ) -> None:
        self.attempts = attempts
        self.last_output = last_output
        self.last_error = last_error
        self.attempt_logs = list(attempt_logs)
        super().__init__(
            f"Extraction failed schema validation after {attempts} attempts: {last_error}"
        )


def strip_markdown_json_fence(raw_text: str) -> str:
    """Strip optional triple-backtick markdown fences around JSON payloads."""
    match = _CODE_FENCE_RE.match(raw_text)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def split_restaurant_paragraphs(raw_text: str, *, drop_header: bool = True) -> list[str]:
    """Split a blank-line-delimited dataset into paragraphs and optionally drop its header."""
    paragraphs = [chunk.strip() for chunk in re.split(r"\n\s*\n+", raw_text) if chunk.strip()]
    if drop_header and paragraphs:
        paragraphs = paragraphs[1:]
    if not paragraphs:
        raise ValueError("No restaurant paragraphs found in input text.")
    return paragraphs


def restaurant_data_structure_prompt_generation(
    restaurant_paragraph: str,
    *,
    example_paragraph: str = DEFAULT_EXAMPLE_PARAGRAPH,
    example_output: str = DEFAULT_EXAMPLE_OUTPUT,
) -> tuple[str, str]:
    """Build a one-shot extraction prompt pair (system_msg, user_prompt)."""
    system_msg = (
        "You are a precision data extraction system. Convert unstructured restaurant descriptions "
        "into a single valid JSON object matching the target schema. Convert price symbols "
        "('$'..'$$$$') into integers 1..4, use empty lists when dishes or shortcomings are "
        "absent, and return raw JSON only with no commentary."
    )
    user_prompt = (
        "Task:\n"
        "Extract name, location, type, food_style, rating, price_range, signatures, vibe, "
        "environment, and shortcomings from the restaurant description below.\n\n"
        "Restaurant description:\n"
        f"{restaurant_paragraph.strip()}\n\n"
        "Example:\n"
        f"Input Restaurant Description: {example_paragraph.strip()}\n"
        "Output:\n"
        f"{example_output.strip()}\n"
    )
    return system_msg, user_prompt


def JSON_auto_repair_prompts(  # noqa: N802 - preserves lab symbol for Q1/Checklist Q5 parity
    candidate_json_output: str,
    error_message: str,
    *,
    source_paragraph: str | None = None,
) -> tuple[str, str]:
    """Build a targeted JSON repair prompt pair fed with exact Pydantic validation errors."""
    system_msg = (
        "You are a strict JSON repair tool. Fix the syntax and schema validation errors in the "
        "candidate payload without inventing facts or adding extra keys. Return raw JSON only."
    )
    parts = [
        "Candidate JSON output:",
        candidate_json_output.strip(),
        "",
        "Validation error message:",
        error_message.strip(),
    ]
    if source_paragraph:
        parts.extend(
            [
                "",
                "Source restaurant paragraph:",
                source_paragraph.strip(),
            ]
        )
    parts.append("")
    parts.append("Return only the corrected JSON object.")
    return system_msg, "\n".join(parts)


build_json_auto_repair_prompts = JSON_auto_repair_prompts


def _summarize_validation_error(exc: ValidationError) -> str:
    """Format concise human-readable field paths and reasons from a ValidationError."""
    details: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        details.append(f"{loc}: {err.get('type', 'error')} ({err.get('msg', 'invalid')})")
    return "; ".join(details)


def extract_single_restaurant(
    paragraph: str,
    provider: LLMProvider,
    *,
    item_id: int = 1_000_001,
    max_retries: int = 3,
    use_native_schema: bool = True,
) -> ExtractionResult:
    """Extract, validate, and repair a single restaurant record with a strict retry cap."""
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")
    if item_id < 1_000_001:
        raise ValueError("item_id must be >= 1000001")

    schema = Restaurant.model_json_schema() if use_native_schema else None
    system_msg, user_prompt = restaurant_data_structure_prompt_generation(paragraph)
    attempt_logs: list[ExtractionAttemptLog] = []
    last_output = ""
    last_error = ""

    for attempt in range(1, max_retries + 1):
        raw_output = safe_llm_call(provider, system_msg, user_prompt, json_schema=schema)
        cleaned = strip_markdown_json_fence(raw_output)
        last_output = cleaned
        try:
            validated = Restaurant.model_validate_json(cleaned)
        except ValidationError as exc:
            last_error = _summarize_validation_error(exc)
            attempt_logs.append(
                ExtractionAttemptLog(
                    attempt=attempt,
                    raw_output=cleaned,
                    succeeded=False,
                    error_summary=last_error,
                )
            )
            if attempt < max_retries:
                system_msg, user_prompt = JSON_auto_repair_prompts(
                    cleaned,
                    exc.json(),
                    source_paragraph=paragraph,
                )
            continue

        indexed = IndexedRestaurant(itemId=item_id, **validated.model_dump())
        attempt_logs.append(
            ExtractionAttemptLog(
                attempt=attempt,
                raw_output=cleaned,
                succeeded=True,
                error_summary=None,
            )
        )
        return ExtractionResult(
            restaurant=indexed,
            attempts_used=attempt,
            repaired=attempt > 1,
            attempt_logs=attempt_logs,
        )

    raise ExtractionRepairError(
        attempts=max_retries,
        last_output=last_output,
        last_error=last_error,
        attempt_logs=attempt_logs,
    )


def extract_restaurant_dataset(
    raw_text: str,
    provider: LLMProvider,
    *,
    start_item_id: int = 1_000_001,
    max_retries: int = 3,
    use_native_schema: bool = True,
) -> list[ExtractionResult]:
    """Process every restaurant paragraph in raw_text into validated IndexedRestaurant records."""
    paragraphs = split_restaurant_paragraphs(raw_text, drop_header=True)
    results: list[ExtractionResult] = []
    for index, paragraph in enumerate(paragraphs):
        results.append(
            extract_single_restaurant(
                paragraph,
                provider,
                item_id=start_item_id + index,
                max_retries=max_retries,
                use_native_schema=use_native_schema,
            )
        )
    return results


def write_structured_restaurants_atomic(
    records: Sequence[IndexedRestaurant | ExtractionResult],
    output_path: Path,
) -> Path:
    """Atomically write validated restaurant JSON via temp file and os.replace."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        (item.restaurant if isinstance(item, ExtractionResult) else item).model_dump()
        for item in records
    ]
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, output_path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return output_path
