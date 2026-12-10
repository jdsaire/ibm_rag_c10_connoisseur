"""Module 1 Lesson 1: Structured text extraction and bounded JSON auto-repair."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from connoisseur.llm import TextLLMProtocol, llm_model
from connoisseur.models import Restaurant

DEFAULT_EXAMPLE_PARAGRAPH = (
    "Down in **Santa Monica**, **Mar de Cortez** serves as a **sun-drenched**, "
    "**casual taqueria** specializing in **Baja-style seafood**. With a **4.2/5** rating, "
    "it captures the salt-air energy of the coast through its signature beer-battered snapper "
    "tacos and zesty octopus ceviche, making it a premier spot for open-air dining near the "
    "pier. Price range: $"
)

DEFAULT_EXAMPLE_OUTPUT = json.dumps(
    {
        "name": "Mar de Cortez",
        "location": "Santa Monica",
        "type": "casual taqueria",
        "food_style": "Baja-style seafood",
        "rating": 4.2,
        "price_range": 1,
        "signatures": ["beer-battered snapper tacos", "zesty octopus ceviche"],
        "vibe": "salt-air energy",
        "environment": "a premier sun-drenched spot for open-air dining near the pier.",
        "shortcomings": [],
    },
    indent=4,
)


def load_restaurant_paragraphs(file_path: str | Path) -> list[str]:
    """Load unstructured culinary text and split paragraphs, skipping the title heading."""
    path = Path(file_path)
    raw = path.read_text(encoding="utf-8")
    blocks = [block.strip() for block in raw.split("\n\n") if block.strip()]
    if blocks and blocks[0].startswith("#"):
        blocks = blocks[1:]
    return blocks


def restaurant_data_structure_prompt_generation(
    restaurant_paragraph: str,
    example_paragraph: str = DEFAULT_EXAMPLE_PARAGRAPH,
) -> tuple[str, str]:
    """Build one-shot system and user prompts to structure a restaurant description."""
    base_system_msg = (
        "You are a culinary data extraction assistant. Return ONLY valid JSON matching the "
        "exact schema keys: name, location, type, food_style, rating, price_range, signatures, "
        "vibe, environment, shortcomings. Convert dollar-sign price indicators ($ to $$$$$) into "
        "an integer from 1 to 5. Do not wrap output in markdown fences."
    )
    base_user_prompt = (
        "Task:\n"
        "Extract structured restaurant attributes from the description below into valid JSON.\n\n"
        f"Restaurant description:\n{restaurant_paragraph.strip()}\n\n"
        "Example:\n"
        f"Input Restaurant Description: {example_paragraph.strip()}\n"
        f"Output:\n{DEFAULT_EXAMPLE_OUTPUT}"
    )
    return base_system_msg, base_user_prompt


def JSON_auto_repair_prompts(  # noqa: N802
    candidate_json_output: str,
    error_message: str,
) -> tuple[str, str]:
    """Build system and user prompts to repair malformed or schema-invalid JSON."""
    auto_repair_system_msg = (
        "You are a strict JSON schema repair assistant. Return ONLY corrected valid JSON "
        "conforming to the Restaurant schema with no prose or markdown fences."
    )
    auto_repair_prompt = (
        "Correct the JSON object below so it satisfies the schema error details.\n\n"
        f"Candidate JSON output:\n{candidate_json_output}\n\n"
        f"Validation error:\n{error_message}"
    )
    return auto_repair_system_msg, auto_repair_prompt


json_auto_repair_prompts = JSON_auto_repair_prompts


def strip_json_code_fences(raw_text: str) -> str:
    """Remove optional markdown code fence wrappers around model JSON output."""
    text = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def extract_single_restaurant(
    paragraph: str,
    llm_fn: TextLLMProtocol | None = None,
    max_repair_attempts: int = 3,
) -> Restaurant:
    """Extract and schema-check one restaurant record with bounded JSON auto-repair."""
    caller = llm_fn or llm_model
    sys_msg, user_prompt = restaurant_data_structure_prompt_generation(paragraph)
    candidate = strip_json_code_fences(caller(sys_msg, user_prompt))

    last_error: ValidationError | None = None
    for attempt in range(max_repair_attempts + 1):
        try:
            return Restaurant.model_validate_json(candidate)
        except ValidationError as exc:
            last_error = exc
            if attempt >= max_repair_attempts:
                break
            repair_sys, repair_prompt = JSON_auto_repair_prompts(candidate, exc.json())
            candidate = strip_json_code_fences(caller(repair_sys, repair_prompt))

    raise ValueError(
        f"Failed to verify Restaurant JSON after {max_repair_attempts} repair attempt(s): "
        f"{last_error}"
    )


def structure_restaurant_dataset(
    paragraphs: Sequence[str],
    llm_fn: TextLLMProtocol | None = None,
    max_repair_attempts: int = 3,
    start_item_id: int = 1000001,
) -> list[dict[str, Any]]:
    """Transform restaurant paragraphs into schema-checked JSON records with itemId."""
    structured: list[dict[str, Any]] = []
    for index, paragraph in enumerate(paragraphs):
        restaurant = extract_single_restaurant(
            paragraph=paragraph,
            llm_fn=llm_fn,
            max_repair_attempts=max_repair_attempts,
        )
        record = restaurant.to_record_dict()
        record["itemId"] = start_item_id + index
        structured.append(record)
    return structured


def save_structured_restaurants(records: Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    """Persist structured restaurant records to formatted UTF-8 JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(list(records), indent=4, ensure_ascii=False), encoding="utf-8")
    return target
