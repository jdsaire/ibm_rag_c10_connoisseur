"""Tests for Module 1 Lesson 2 multimodal image encoding and caption augmentation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from connoisseur.llm import encode_image_base64, mock_vision_llm
from connoisseur.multimodal import (
    augment_recipes_with_captions,
    augment_reviews_with_captions,
    get_data_with_retry,
    image_caption_prompt_template,
    parse_review_image_urls,
    resolve_recipe_image_path,
    review_context_image_caption_prompt_template,
    save_json_records,
)


def test_encode_image_base64_returns_mime_and_payload(recipe_images_dir: Path) -> None:
    image_path = resolve_recipe_image_path(recipe_images_dir, 1)
    mime_type, payload = encode_image_base64(image_path)
    assert mime_type == "image/png"
    assert len(payload) > 20


def test_resolve_recipe_image_path_supports_jpg_fallback_and_missing(tmp_path: Path) -> None:
    jpg_path = tmp_path / "recipe9.jpg"
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(jpg_path, format="JPEG")
    assert resolve_recipe_image_path(tmp_path, 9) == jpg_path

    with pytest.raises(FileNotFoundError):
        resolve_recipe_image_path(tmp_path, 999)


def test_augment_recipes_with_captions_populates_image_description(
    sample_recipes: list[dict],
    recipe_images_dir: Path,
    tmp_path: Path,
) -> None:
    sys_msg, prompt_txt = image_caption_prompt_template("Classic Margherita Pizza")
    assert "culinary vision analyst" in sys_msg
    assert "Dish name: Classic Margherita Pizza" in prompt_txt

    enriched = augment_recipes_with_captions(
        recipes=sample_recipes,
        images_dir=recipe_images_dir,
        vision_fn=mock_vision_llm,
    )
    assert len(enriched) == 3
    for item in enriched:
        assert item["name"] in item["image_description"]
        assert "32x32" in item["image_description"]

    out_path = save_json_records(enriched, tmp_path / "augmented_food_recipe.json")
    assert out_path.is_file()


def test_parse_review_image_urls_handles_strings_lists_and_invalid_input() -> None:
    assert parse_review_image_urls("['https://a.test/1.png', 'https://a.test/2.jpg']") == [
        "https://a.test/1.png",
        "https://a.test/2.jpg",
    ]
    assert parse_review_image_urls(["https://a.test/only.png"]) == ["https://a.test/only.png"]
    assert parse_review_image_urls("[]") == []
    assert parse_review_image_urls(None) == []

    with pytest.raises(ValueError):
        parse_review_image_urls("not-valid-python")
    with pytest.raises(ValueError):
        parse_review_image_urls("{'url': 'wrong-type'}")


def test_augment_reviews_with_captions_handles_partial_fetch_failures(
    sample_reviews: list[dict],
    png_bytes: bytes,
    tmp_path: Path,
) -> None:
    sys_msg, prompt_txt = review_context_image_caption_prompt_template("Crisp fish tacos")
    assert "culinary specialist" in sys_msg
    assert "Customer review: Crisp fish tacos" in prompt_txt

    seen_urls: list[str] = []

    def flaky_fetcher(url: str) -> bytes:
        seen_urls.append(url)
        if "tomato-tart" in url:
            raise OSError("Simulated CDN 404")
        return png_bytes

    enriched = augment_reviews_with_captions(
        reviews=sample_reviews,
        vision_fn=mock_vision_llm,
        fetcher_fn=flaky_fetcher,
        temp_dir=tmp_path,
    )
    assert len(enriched) == 3
    assert len(seen_urls) == 3
    assert len(enriched[0]["image_captions"]) == 1
    assert len(enriched[1]["image_captions"]) == 1
    assert enriched[2]["image_captions"] == []
    assert "24x24" in enriched[0]["image_captions"][0]


def test_get_data_with_retry_succeeds_after_transient_error(png_bytes: bytes) -> None:
    mock_session = MagicMock()
    fail_resp = MagicMock()
    fail_resp.raise_for_status.side_effect = RuntimeError("temporary 503")
    ok_resp = MagicMock()
    ok_resp.content = png_bytes
    ok_resp.raise_for_status.return_value = None
    mock_session.get.side_effect = [fail_resp, ok_resp]

    get_data_with_retry.retry.sleep = lambda _secs: None
    result = get_data_with_retry("https://example.test/dish.png", session=mock_session)
    assert result.content == png_bytes
    assert mock_session.get.call_count == 2
