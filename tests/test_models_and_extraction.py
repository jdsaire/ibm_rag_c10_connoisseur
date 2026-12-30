"""Offline unit and contract tests for Gate M1-L1 schemas, adapters, and repair loop."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai._gaos.interactions import Interactions
from pydantic import ValidationError

from connoisseur.extraction import (
    DEFAULT_EXAMPLE_OUTPUT,
    ExtractionRepairError,
    JSON_auto_repair_prompts,
    extract_restaurant_dataset,
    extract_single_restaurant,
    restaurant_data_structure_prompt_generation,
    split_restaurant_paragraphs,
    strip_markdown_json_fence,
    write_structured_restaurants_atomic,
)
from connoisseur.llm import (
    GoogleGenAIProvider,
    LLMProvider,
    MockProvider,
    WatsonxProvider,
    get_llm_provider,
    safe_llm_call,
)
from connoisseur.models import IndexedRestaurant, Restaurant

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_culinary_map.txt"


def test_restaurant_schema_coerces_dollar_signs_and_strips_strings() -> None:
    record = Restaurant(
        name="  Harbor Oyster Bar  ",
        location="  Monterey ",
        type="seafood counter",
        food_style="coastal Californian",
        rating=4.5,
        price_range="$$$",
        signatures=["  grilled oysters ", "", " clam chowder "],
        vibe="breezy",
        environment="wharfside patio",
        shortcomings=["  "],
    )
    assert record.name == "Harbor Oyster Bar"
    assert record.location == "Monterey"
    assert record.price_range == 3
    assert record.signatures == ["grilled oysters", "clam chowder"]
    assert record.shortcomings == []


@pytest.mark.parametrize("bad_price", [0, 5, "$$$$$", "expensive", True, False])
def test_restaurant_schema_rejects_invalid_price_range(bad_price: Any) -> None:
    with pytest.raises(ValidationError):
        Restaurant(
            name="Test",
            location="Oakland",
            type="cafe",
            food_style="bakery",
            price_range=bad_price,
            environment="corner storefront",
        )


def test_restaurant_schema_forbids_extra_keys_and_out_of_range_rating() -> None:
    with pytest.raises(ValidationError):
        Restaurant(
            name="Test",
            location="Oakland",
            type="cafe",
            food_style="bakery",
            rating=5.5,
            environment="corner storefront",
        )
    with pytest.raises(ValidationError):
        Restaurant(
            name="Test",
            location="Oakland",
            type="cafe",
            food_style="bakery",
            environment="corner storefront",
            unexpected_key="not allowed",
        )


def test_indexed_restaurant_enforces_item_id_floor() -> None:
    with pytest.raises(ValidationError):
        IndexedRestaurant(
            itemId=1_000_000,
            name="Too Low",
            location="LA",
            type="diner",
            food_style="American",
            environment="retro booth",
        )
    valid = IndexedRestaurant(
        itemId=1_000_001,
        name="Valid Spot",
        location="LA",
        type="diner",
        food_style="American",
        environment="retro booth",
    )
    assert valid.itemId == 1_000_001


def test_split_restaurant_paragraphs_removes_dataset_header() -> None:
    raw = FIXTURE_PATH.read_text(encoding="utf-8")
    paragraphs = split_restaurant_paragraphs(raw, drop_header=True)
    assert len(paragraphs) == 4
    assert not paragraphs[0].startswith("California Culinary Map")
    assert paragraphs[0].startswith("Golden Gate Sourdough & Grill")


def test_split_restaurant_paragraphs_raises_when_empty() -> None:
    with pytest.raises(ValueError, match="No restaurant paragraphs"):
        split_restaurant_paragraphs("Header Only", drop_header=True)


def test_one_shot_prompt_contains_valid_json_example_output() -> None:
    parsed_example = Restaurant.model_validate_json(DEFAULT_EXAMPLE_OUTPUT)
    assert parsed_example.name == "Mar de Cortez"
    assert parsed_example.price_range == 1

    sys_msg, user_prompt = restaurant_data_structure_prompt_generation("Sample paragraph.")
    assert "JSON" in sys_msg
    assert "Example:" in user_prompt
    assert "Mar de Cortez" in user_prompt


def test_mock_provider_smoke_prompt_and_protocol_compliance() -> None:
    provider = MockProvider()
    assert isinstance(provider, LLMProvider)
    answer = safe_llm_call(
        provider,
        "You are a helpful assistant.",
        "Which place is warmer in winter? Hawaii or Greenland?",
    )
    assert "Hawaii" in answer and "warmer" in answer


def test_extract_dataset_clean_pass_assigns_sequential_ids() -> None:
    raw = FIXTURE_PATH.read_text(encoding="utf-8")
    provider = MockProvider()
    results = extract_restaurant_dataset(raw, provider)

    assert len(results) == 4
    assert [r.restaurant.itemId for r in results] == [1_000_001, 1_000_002, 1_000_003, 1_000_004]
    assert all(r.attempts_used == 1 and not r.repaired for r in results)
    assert results[0].restaurant.name == "Golden Gate Sourdough & Grill"
    assert results[0].restaurant.price_range == 2
    assert results[1].restaurant.name == "Mar de Cortez"
    assert results[1].restaurant.price_range == 1
    assert results[1].restaurant.shortcomings == []
    assert results[2].restaurant.price_range == 4
    assert provider.calls[0]["has_json_schema"] is True


def test_extract_recovers_from_malformed_json_on_second_attempt() -> None:
    raw = FIXTURE_PATH.read_text(encoding="utf-8")
    paragraph = split_restaurant_paragraphs(raw)[1]
    malformed = (
        '```json\n{\n  "name": "Mar de Cortez",\n  "location": "Santa Monica",\n'
        '  "environment": "patio near the pier."\n  "shortcomings": []\n}\n```'
    )
    provider = MockProvider(queued_responses=[malformed])
    result = extract_single_restaurant(paragraph, provider, item_id=1_000_002, max_retries=3)

    assert result.attempts_used == 2
    assert result.repaired is True
    assert result.attempt_logs[0].succeeded is False
    assert result.attempt_logs[0].error_summary is not None
    assert result.attempt_logs[1].succeeded is True
    assert "Validation error message:" in provider.calls[1]["prompt_txt"]
    assert result.restaurant.itemId == 1_000_002


def test_extract_enforces_max_retries_cap_and_raises() -> None:
    raw = FIXTURE_PATH.read_text(encoding="utf-8")
    paragraph = split_restaurant_paragraphs(raw)[0]
    bad = '{"name": "Invalid", "rating": 9.9}'
    provider = MockProvider(queued_responses=[bad, bad, bad])

    with pytest.raises(ExtractionRepairError) as exc_info:
        extract_single_restaurant(paragraph, provider, item_id=1_000_001, max_retries=3)

    err = exc_info.value
    assert err.attempts == 3
    assert len(err.attempt_logs) == 3
    assert len(provider.calls) == 3


def test_json_auto_repair_prompts_and_fence_stripping() -> None:
    sys_msg, user_prompt = JSON_auto_repair_prompts(
        '{"name": "A"}',
        "missing location",
        source_paragraph="A is a cafe in LA.",
    )
    assert "JSON repair" in sys_msg
    assert "missing location" in user_prompt
    assert "A is a cafe in LA." in user_prompt
    assert strip_markdown_json_fence('```json\n{"ok": true}\n```') == '{"ok": true}'


def test_google_genai_provider_matches_installed_sdk_signature() -> None:
    recorded_calls: list[dict[str, Any]] = []

    class FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            recorded_calls.append(kwargs)
            return SimpleNamespace(output_text='{"ok": true}')

    provider = GoogleGenAIProvider(
        model_id="test-model-id",
        client=SimpleNamespace(interactions=FakeInteractions()),
    )
    schema = Restaurant.model_json_schema()
    output = provider.generate("sys", "user", json_schema=schema)

    assert output == '{"ok": true}'
    assert len(recorded_calls) == 1
    call = recorded_calls[0]
    assert call["model"] == "test-model-id"
    assert call["system_instruction"] == "sys"
    assert call["input"] == "user"
    assert call["store"] is False
    assert call["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": schema,
    }
    # Verify every keyword argument exists on the installed google-genai SDK overload.
    create_sig = inspect.signature(Interactions.create)
    assert "request" in create_sig.parameters or set(call).issubset(create_sig.parameters)


def test_watsonx_provider_and_safe_llm_call_retry_exhaustion() -> None:
    seen_messages: list[list[dict[str, str]]] = []

    class FakeModel:
        def chat(self, *, messages: list[dict[str, str]]) -> dict[str, Any]:
            seen_messages.append(messages)
            return {"choices": [{"message": {"content": '{"status": "ok"}'}}]}

    wx = WatsonxProvider(model_id="ibm/granite-4-h-small", model_inference=FakeModel())
    assert wx.generate("sys", "usr", json_schema={"type": "object"}) == '{"status": "ok"}'
    assert seen_messages[0][0]["role"] == "system"
    assert "strictly valid JSON" in seen_messages[0][0]["content"]

    class AlwaysFailProvider:
        def __init__(self) -> None:
            self.attempts = 0

        def generate(
            self,
            system_msg: str,
            prompt_txt: str,
            *,
            json_schema: dict[str, Any] | None = None,
        ) -> str:
            self.attempts += 1
            raise ConnectionError("network down")

    failing = AlwaysFailProvider()
    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        safe_llm_call(failing, "sys", "usr", retries=2, backoff_seconds=0.0)
    assert failing.attempts == 2


def test_get_llm_provider_honors_mock_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONNOISSEUR_MOCK_LLM", "1")
    assert isinstance(get_llm_provider(), MockProvider)


def test_write_structured_restaurants_atomic_persists_valid_json(tmp_path: Path) -> None:
    raw = FIXTURE_PATH.read_text(encoding="utf-8")
    results = extract_restaurant_dataset(raw, MockProvider())
    out_file = tmp_path / "nested" / "structured_restaurant_data.json"
    written = write_structured_restaurants_atomic(results, out_file)

    assert written == out_file
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(data) == 4
    assert data[0]["itemId"] == 1_000_001
    assert list(out_file.parent.glob("*.tmp")) == []
