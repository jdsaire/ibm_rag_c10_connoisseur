"""Tests for Module 1 Lesson 1 schemas, prompting, auto-repair, and JSON extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from connoisseur.extraction import (
    JSON_auto_repair_prompts,
    extract_single_restaurant,
    load_restaurant_paragraphs,
    restaurant_data_structure_prompt_generation,
    save_structured_restaurants,
    structure_restaurant_dataset,
)
from connoisseur.llm import mock_text_llm, safe_llm_call
from connoisseur.models import Restaurant


def test_load_restaurant_paragraphs_skips_title_header(sample_culinary_map_path: Path) -> None:
    paragraphs = load_restaurant_paragraphs(sample_culinary_map_path)
    assert len(paragraphs) == 3
    assert paragraphs[0].startswith("**The Gilded Artichoke**")
    assert not any(p.startswith("#") for p in paragraphs)


def test_one_shot_prompt_includes_dollar_rule_and_example(sample_culinary_map_path: Path) -> None:
    paragraphs = load_restaurant_paragraphs(sample_culinary_map_path)
    sys_msg, user_prompt = restaurant_data_structure_prompt_generation(paragraphs[0])
    assert "price_range" in sys_msg
    assert "integer from 1 to 5" in sys_msg
    assert "Mar de Cortez" in user_prompt
    assert "The Gilded Artichoke" in user_prompt


def test_extract_single_restaurant_recovers_via_auto_repair_loop() -> None:
    calls: list[str] = []

    def flaky_llm(system_msg: str, prompt_txt: str) -> str:
        calls.append(prompt_txt)
        if len(calls) == 1:
            return '{"name": "Broken Bistro", "rating": "not-a-number"}'
        if "Validation error:" in prompt_txt:
            return json.dumps(
                {
                    "name": "Broken Bistro",
                    "location": "Carmel",
                    "type": "coastal cafe",
                    "food_style": "Californian",
                    "rating": 4.4,
                    "price_range": 2,
                    "signatures": ["garlic sourdough"],
                    "vibe": "breezy patio",
                    "environment": "Courtyard seating surrounded by cypress trees.",
                    "shortcomings": [],
                }
            )
        raise AssertionError("Unexpected prompt flow")

    restaurant = extract_single_restaurant(
        "Dummy paragraph",
        llm_fn=flaky_llm,
        max_repair_attempts=2,
    )
    assert isinstance(restaurant, Restaurant)
    assert restaurant.name == "Broken Bistro"
    assert restaurant.price_range == 2
    assert len(calls) == 2


def test_extract_single_restaurant_raises_when_repair_budget_exhausted() -> None:
    def always_invalid(_system_msg: str, _prompt_txt: str) -> str:
        return '{"name": "Incomplete Only"}'

    with pytest.raises(ValueError, match="Failed to verify Restaurant JSON after 2 repair"):
        extract_single_restaurant("Dummy", llm_fn=always_invalid, max_repair_attempts=2)


def test_json_auto_repair_prompts_embeds_candidate_and_error() -> None:
    sys_msg, user_prompt = JSON_auto_repair_prompts('{"bad": 1}', "Field required: location")
    assert "repair assistant" in sys_msg
    assert '{"bad": 1}' in user_prompt
    assert "Field required: location" in user_prompt


def test_structure_restaurant_dataset_assigns_sequential_item_ids_and_saves(
    sample_culinary_map_path: Path,
    tmp_path: Path,
) -> None:
    paragraphs = load_restaurant_paragraphs(sample_culinary_map_path)
    records = structure_restaurant_dataset(paragraphs, llm_fn=mock_text_llm)
    assert len(records) == 3
    assert [r["itemId"] for r in records] == [1000001, 1000002, 1000003]
    assert records[0]["name"] == "The Gilded Artichoke"
    assert records[0]["price_range"] == 3
    assert records[1]["name"] == "Mar de Cortez"
    assert records[1]["price_range"] == 1

    out_file = save_structured_restaurants(records, tmp_path / "structured_restaurant_data.json")
    reloaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(reloaded) == 3
    assert reloaded[2]["itemId"] == 1000003


def test_safe_llm_call_retries_and_returns_fallback_when_exhausted() -> None:
    attempts = 0

    def failing_caller(_sys: str, _usr: str) -> str:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("transient outage")

    result = safe_llm_call("sys", "usr", retries=3, delay_seconds=0.0, llm_fn=failing_caller)
    assert attempts == 3
    assert result == "Failed after retries"
