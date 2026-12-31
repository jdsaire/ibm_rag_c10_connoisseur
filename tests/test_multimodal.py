"""Offline unit and contract tests for Gate M1-L2 multimodal captioning and guards."""

from __future__ import annotations

import base64
import inspect
import json
import urllib.error
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai._gaos.interactions import Interactions
from PIL import Image, ImageDraw
from pydantic import ValidationError

from connoisseur.models import (
    AugmentedRecipe,
    EncodedImagePayload,
    UserReviewRecord,
    VisionCaptionPayload,
    coerce_string_list_literal,
)
from connoisseur.multimodal import (
    DEFAULT_WATSONX_VISION_MODEL,
    GoogleGenAIVisionProvider,
    ImageValidationError,
    MockVisionProvider,
    TransientVisionError,
    VisionProvider,
    VisionRetryExhaustedError,
    WatsonxVisionProvider,
    call_with_exponential_backoff,
    caption_recipe_dataset,
    caption_user_reviews,
    detect_image_mime_type,
    get_data_with_retry,
    get_vision_provider,
    image_caption_prompt_template,
    is_transient_vision_error,
    parse_review_image_list,
    review_context_image_caption_prompt_template,
    validate_and_encode_image,
    validate_and_encode_image_bytes,
    vision_llm,
    write_json_records_atomic,
)


def _make_image_bytes(
    fmt: str = "PNG",
    *,
    size: tuple[int, int] = (64, 64),
    blurry: bool = False,
) -> bytes:
    """Synthesize a tiny in-memory PNG, JPEG, or WEBP fixture with controlled contrast."""
    if blurry:
        img = Image.new("RGB", size, (190, 190, 190))
        draw = ImageDraw.Draw(img)
        draw.rectangle((10, 10, size[0] - 10, size[1] - 10), fill=(192, 192, 192))
    else:
        img = Image.new("RGB", size, (240, 236, 228))
        draw = ImageDraw.Draw(img)
        if size[0] > 24 and size[1] > 24:
            draw.rectangle((2, 2, size[0] - 3, size[1] - 3), outline=(18, 22, 26), width=4)
            draw.ellipse((12, 12, size[0] - 12, size[1] - 12), fill=(210, 72, 48))
        else:
            draw.rectangle((0, 0, size[0] - 1, size[1] - 1), outline=(18, 22, 26), width=1)
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _sample_recipe(recipe_id: int = 1, name: str = "Classic Margherita Pizza") -> dict[str, Any]:
    return {
        "id": recipe_id,
        "name": name,
        "cuisine": "Italian",
        "servings": 2,
        "prep_time": "20 mins",
        "cook_time": "15 mins",
        "total_time": "35 mins",
        "ingredients": ["dough", "tomato sauce", "mozzarella"],
        "directions": ["Roll dough", "Bake"],
    }


def _sample_review(
    review_id: int = 900000001,
    images: Any = "['https://example.test/reviews/dish_1.png']",
) -> dict[str, Any]:
    return {
        "reviewId": review_id,
        "userId": "USER_TASTER_01",
        "itemId": 1000001,
        "title": "Crisp plating",
        "text": "Fresh flavors with balanced citrus and clean presentation.",
        "date": "2026-12-10",
        "rating": 4.5,
        "language": "en",
        "images": images,
    }


@pytest.mark.parametrize(
    ("fmt", "expected_mime", "ext"),
    [
        ("PNG", "image/png", ".png"),
        ("JPEG", "image/jpeg", ".jpg"),
        ("WEBP", "image/webp", ".webp"),
    ],
)
def test_validate_and_encode_supported_formats(
    fmt: str,
    expected_mime: str,
    ext: str,
) -> None:
    raw = _make_image_bytes(fmt)
    assert detect_image_mime_type(raw) == expected_mime
    payload = validate_and_encode_image_bytes(raw, source_ref=f"dish{ext}")
    assert payload.mime_type == expected_mime
    assert payload.byte_length == len(raw)
    assert payload.width == 64
    assert payload.height == 64
    assert payload.is_blurry is False
    assert base64.b64decode(payload.base64_data) == raw


def test_rejects_mime_spoofing_and_extension_mismatch() -> None:
    html_bytes = b"<!DOCTYPE html><html>not an image</html>"
    with pytest.raises(ImageValidationError, match="magic bytes"):
        validate_and_encode_image_bytes(html_bytes, source_ref="receipt.jpg")

    png_bytes = _make_image_bytes("PNG")
    with pytest.raises(ImageValidationError, match="MIME spoofing"):
        validate_and_encode_image_bytes(png_bytes, source_ref="receipt.jpg")


def test_rejects_empty_oversized_tiny_pixel_bomb_and_truncated_jpeg() -> None:
    with pytest.raises(ImageValidationError, match="empty"):
        validate_and_encode_image_bytes(b"", source_ref="empty.png")

    png_bytes = _make_image_bytes("PNG")
    with pytest.raises(ImageValidationError, match="exceeds"):
        validate_and_encode_image_bytes(png_bytes, source_ref="big.png", max_image_bytes=32)

    tiny_bytes = _make_image_bytes("PNG", size=(8, 8))
    with pytest.raises(ImageValidationError, match="min_dimension"):
        validate_and_encode_image_bytes(tiny_bytes, source_ref="tiny.png", min_dimension=16)

    with pytest.raises(ImageValidationError, match="max_pixels"):
        validate_and_encode_image_bytes(png_bytes, source_ref="bomb.png", max_pixels=1000)

    jpeg_bytes = _make_image_bytes("JPEG")
    truncated = jpeg_bytes[: len(jpeg_bytes) // 2]
    with pytest.raises(ImageValidationError, match="integrity decode failed"):
        validate_and_encode_image_bytes(truncated, source_ref="dropped_3g.jpg")


def test_detects_blurry_low_contrast_image() -> None:
    blurry = _make_image_bytes("PNG", blurry=True)
    payload = validate_and_encode_image_bytes(blurry, source_ref="blurry.png")
    assert payload.is_blurry is True
    assert payload.contrast_std < 12.0


def test_exponential_backoff_retries_transient_then_recovers() -> None:
    attempts_seen = 0
    sleeps: list[float] = []

    def flaky() -> str:
        nonlocal attempts_seen
        attempts_seen += 1
        if attempts_seen < 3:
            raise TransientVisionError("service unavailable", status_code=503)
        return "recovered"

    result, attempts, delays = call_with_exponential_backoff(
        flaky,
        max_retries=3,
        base_backoff_seconds=1.0,
        max_backoff_seconds=10.0,
        sleep_fn=sleeps.append,
    )
    assert result == "recovered"
    assert attempts == 3
    assert delays == [1.0, 2.0]
    assert sleeps == [1.0, 2.0]


def test_exponential_backoff_caps_and_exhausts() -> None:
    sleeps: list[float] = []

    def rate_limited() -> str:
        raise TransientVisionError("rate limited", status_code=429)

    with pytest.raises(VisionRetryExhaustedError) as exc_info:
        call_with_exponential_backoff(
            rate_limited,
            max_retries=4,
            base_backoff_seconds=1.0,
            max_backoff_seconds=3.0,
            sleep_fn=sleeps.append,
        )
    assert exc_info.value.attempts == 4
    assert exc_info.value.delays == [1.0, 2.0, 3.0]
    assert sleeps == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    "permanent_exc",
    [
        ImageValidationError("spoofed"),
        FileNotFoundError("missing"),
        ValueError("bad input"),
        urllib.error.HTTPError("https://example.test/x.png", 404, "Not Found", {}, None),  # type: ignore[arg-type]
        urllib.error.HTTPError("https://example.test/x.png", 400, "Bad Request", {}, None),  # type: ignore[arg-type]
    ],
)
def test_permanent_errors_fail_fast_without_sleep(permanent_exc: Exception) -> None:
    assert is_transient_vision_error(permanent_exc) is False
    sleeps: list[float] = []
    calls = 0

    def fail_once() -> str:
        nonlocal calls
        calls += 1
        raise permanent_exc

    with pytest.raises(type(permanent_exc)):
        call_with_exponential_backoff(
            fail_once,
            max_retries=3,
            base_backoff_seconds=1.0,
            sleep_fn=sleeps.append,
        )
    assert calls == 1
    assert sleeps == []


def test_get_data_with_retry_guards_scheme_and_retries_http_503() -> None:
    with pytest.raises(ValueError, match="Unsupported or invalid"):
        get_data_with_retry("file:///etc/passwd")

    png = _make_image_bytes("PNG")
    calls = 0
    sleeps: list[float] = []

    def fetcher(_url: str, _timeout: float) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError(
                "https://example.test/a.png",
                503,
                "Service Unavailable",
                {},  # type: ignore[arg-type]
                None,
            )
        return png

    fetched = get_data_with_retry(
        "https://example.test/a.png",
        max_retries=3,
        base_backoff_seconds=1.0,
        sleep_fn=sleeps.append,
        url_fetcher=fetcher,
    )
    assert fetched == png
    assert calls == 2
    assert sleeps == [1.0]


def test_parse_review_image_list_handles_python_json_and_invalid_inputs() -> None:
    raw_list = "['https://example.test/a.png', 'https://example.test/b.png']"
    assert parse_review_image_list(raw_list) == [
        "https://example.test/a.png",
        "https://example.test/b.png",
    ]
    assert parse_review_image_list('["https://example.test/c.png", "  "]') == [
        "https://example.test/c.png"
    ]
    assert parse_review_image_list("[]") == []
    assert coerce_string_list_literal(None) == []
    with pytest.raises(ValueError, match="Could not parse"):
        parse_review_image_list("not a list literal")
    with pytest.raises(ValueError, match="must be a list"):
        parse_review_image_list("{'a': 1}")
    with pytest.raises(ValueError, match="must be a string"):
        parse_review_image_list("[123]")

    record = UserReviewRecord.model_validate(_sample_review())
    assert record.images == ["https://example.test/reviews/dish_1.png"]


def test_google_genai_vision_provider_matches_installed_sdk_signature() -> None:
    recorded_calls: list[dict[str, Any]] = []

    class FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            recorded_calls.append(kwargs)
            return SimpleNamespace(
                output_text=VisionCaptionPayload(
                    caption="Fresh ceviche garnished with red onion.",
                    clarity="clear",
                    visual_elements=["ceviche", "red onion"],
                ).model_dump_json()
            )

    encoded = validate_and_encode_image_bytes(_make_image_bytes("PNG"), source_ref="dish.png")
    provider = GoogleGenAIVisionProvider(
        model_id="test-vision-model",
        client=SimpleNamespace(interactions=FakeInteractions()),
    )
    assert isinstance(provider, VisionProvider)
    schema = VisionCaptionPayload.model_json_schema()
    output = provider.caption_image("sys", "usr", encoded, json_schema=schema)

    parsed = VisionCaptionPayload.model_validate_json(output)
    assert parsed.clarity == "clear"
    assert len(recorded_calls) == 1
    call = recorded_calls[0]
    assert call["model"] == "test-vision-model"
    assert call["system_instruction"] == "sys"
    assert call["store"] is False
    assert call["input"] == [
        {"type": "text", "text": "usr"},
        {"type": "image", "data": encoded.base64_data, "mime_type": "image/png"},
    ]
    assert call["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": schema,
    }
    create_sig = inspect.signature(Interactions.create)
    assert "request" in create_sig.parameters or set(call).issubset(create_sig.parameters)


def test_watsonx_vision_provider_formats_data_uri_payload() -> None:
    seen_messages: list[list[dict[str, Any]]] = []

    class FakeModel:
        def chat(self, *, messages: list[dict[str, Any]]) -> dict[str, Any]:
            seen_messages.append(messages)
            return {"choices": [{"message": {"content": "Plated dish caption."}}]}

    encoded = validate_and_encode_image_bytes(_make_image_bytes("JPEG"), source_ref="dish.jpg")
    wx = WatsonxVisionProvider(model_inference=FakeModel())
    assert wx.model_id == DEFAULT_WATSONX_VISION_MODEL
    result = wx.caption_image("sys", "usr", encoded)
    assert result == "Plated dish caption."
    user_content = seen_messages[0][1]["content"]
    assert user_content[0] == {"type": "text", "text": "usr"}
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_get_vision_provider_and_vision_llm_mock_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONNOISSEUR_MOCK_LLM", "1")
    provider = get_vision_provider()
    assert isinstance(provider, MockVisionProvider)

    img_path = tmp_path / "recipe1.png"
    img_path.write_bytes(_make_image_bytes("PNG"))
    encoded = validate_and_encode_image(img_path)
    assert encoded.mime_type == "image/png"
    with pytest.raises(FileNotFoundError):
        validate_and_encode_image(tmp_path / "does_not_exist.png")

    sys_msg, prompt_txt = image_caption_prompt_template("Classic Margherita Pizza")
    caption = vision_llm(sys_msg, prompt_txt, img_path, provider=provider)
    assert "Classic Margherita Pizza" in caption


def test_caption_recipe_dataset_isolates_edge_cases(tmp_path: Path) -> None:
    (tmp_path / "recipe1.png").write_bytes(_make_image_bytes("PNG"))
    (tmp_path / "recipe3.png").write_bytes(_make_image_bytes("PNG", blurry=True))
    (tmp_path / "recipe4.jpg").write_bytes(b"<!DOCTYPE html>bad</html>")
    (tmp_path / "recipe5.png").write_bytes(_make_image_bytes("PNG"))

    recipes = [
        _sample_recipe(1, "Margherita"),
        _sample_recipe(2, "Missing Photo"),
        _sample_recipe(3, "Blurry Photo"),
        _sample_recipe(4, "Spoofed Upload"),
        _sample_recipe(5, "Rate Limited Photo"),
    ]
    provider = MockVisionProvider(
        queued_responses=[
            VisionCaptionPayload(caption="Sharp pizza photo.").model_dump_json(),
            TransientVisionError("HTTP 429", status_code=429),
            TransientVisionError("HTTP 429", status_code=429),
        ]
    )
    sleeps: list[float] = []
    results = caption_recipe_dataset(
        recipes,
        image_dir=tmp_path,
        provider=provider,
        max_retries=2,
        base_backoff_seconds=1.0,
        sleep_fn=sleeps.append,
    )
    by_id = {r.id: r for r in results}
    assert by_id[1].caption_status == "ok"
    assert by_id[1].needs_human_review is False
    assert by_id[1].image_description == "Sharp pizza photo."
    assert by_id[2].caption_status == "missing_image"
    assert by_id[2].needs_human_review is True
    assert by_id[3].caption_status == "blurry_image"
    assert by_id[3].needs_human_review is True
    assert by_id[3].caption_attempts == 0
    assert by_id[4].caption_status == "invalid_image"
    assert by_id[4].needs_human_review is True
    assert by_id[5].caption_status == "retry_exhausted"
    assert by_id[5].needs_human_review is True
    assert by_id[5].caption_attempts == 2
    assert sleeps == [1.0]


def test_caption_user_reviews_and_atomic_writer(tmp_path: Path) -> None:
    sharp_png = _make_image_bytes("PNG")
    sys_msg, prompt_txt = review_context_image_caption_prompt_template("Fresh citrus")
    assert "culinary expert" in sys_msg
    assert "Review context:" in prompt_txt

    def fake_fetcher(url: str, _timeout: float) -> bytes:
        if "fail" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
        if "spoof" in url:
            return b"not-an-image"
        return sharp_png

    reviews = [
        _sample_review(900000001, "['https://example.test/reviews/dish_1.png']"),
        _sample_review(900000002, "[]"),
        _sample_review(900000003, "['https://example.test/reviews/fail.png']"),
        _sample_review(900000004, "['https://example.test/reviews/spoof.jpg']"),
    ]
    results = caption_user_reviews(
        reviews,
        provider=MockVisionProvider(),
        url_fetcher=fake_fetcher,
    )
    assert results[0].caption_status == "ok"
    assert len(results[0].image_captions) == 1
    assert results[0].needs_human_review is False
    assert results[1].caption_status == "ok"
    assert results[1].image_captions == []
    assert results[2].caption_status == "fetch_failed"
    assert results[2].needs_human_review is True
    assert results[3].caption_status == "invalid_image"
    assert results[3].needs_human_review is True

    out_path = tmp_path / "processed" / "augmented_user_review.json"
    write_json_records_atomic(results, out_path)
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(loaded) == 4
    assert list(out_path.parent.glob("*.tmp")) == []


def test_models_reject_extra_fields() -> None:
    with pytest.raises(ValidationError):
        AugmentedRecipe(**_sample_recipe(), unexpected="nope")
    with pytest.raises(ValidationError):
        EncodedImagePayload(
            source_ref="a.png",
            mime_type="image/gif",  # type: ignore[arg-type]
            base64_data="abcd",
            byte_length=4,
            width=16,
            height=16,
            contrast_std=20.0,
        )
