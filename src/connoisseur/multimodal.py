"""Multimodal image validation, vision adapters, retry backoff, and captioning pipelines."""

from __future__ import annotations

import base64
import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ValidationError

from connoisseur.models import (
    AugmentedRecipe,
    AugmentedUserReview,
    CaptionStatus,
    EncodedImagePayload,
    RecipeRecord,
    SupportedImageMime,
    UserReviewRecord,
    VisionCaptionPayload,
    coerce_string_list_literal,
)

DEFAULT_WATSONX_VISION_MODEL = "meta-llama/llama-4-maverick-17b-128e-instruct-fp8"
DEFAULT_WATSONX_URL = "https://us-south.ml.cloud.ibm.com"
DEFAULT_WATSONX_PROJECT_ID = "skills-network"

MAX_IMAGE_BYTES_DEFAULT = 5 * 1024 * 1024
MAX_IMAGE_PIXELS_DEFAULT = 16_000_000
MIN_IMAGE_DIMENSION_DEFAULT = 16
MIN_CONTRAST_STD_DEFAULT = 12.0

TRANSIENT_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_SUPPORTED_EXTENSIONS: dict[str, SupportedImageMime] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"

T = TypeVar("T")


class ImageValidationError(ValueError):
    """Raised when image bytes fail magic-byte, size, pixel, or decode integrity checks."""


class TransientVisionError(RuntimeError):
    """Raised for retryable transport, timeout, or rate-limit failures."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class VisionRetryExhaustedError(RuntimeError):
    """Raised when a retryable operation exhausts its bounded attempt cap."""

    def __init__(
        self,
        *,
        attempts: int,
        delays: Sequence[float],
        last_error: Exception,
    ) -> None:
        self.attempts = attempts
        self.delays = list(delays)
        self.last_error = last_error
        super().__init__(
            f"Operation failed after {attempts} attempts "
            f"(backoff_delays={self.delays}): {last_error}"
        )


def detect_image_mime_type(raw_bytes: bytes) -> SupportedImageMime:
    """Identify supported image MIME type solely from leading binary magic bytes."""
    if raw_bytes.startswith(_PNG_MAGIC):
        return "image/png"
    if raw_bytes.startswith(_JPEG_MAGIC):
        return "image/jpeg"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    raise ImageValidationError("Unsupported or spoofed image format (magic bytes mismatch).")


def _grayscale_contrast_std(image: Image.Image) -> float:
    """Compute exact grayscale pixel standard deviation from a 256-bin histogram."""
    gray = ImageOps.grayscale(image)
    histogram = gray.histogram()
    total_pixels = sum(histogram)
    if total_pixels == 0:
        return 0.0
    mean = sum(intensity * count for intensity, count in enumerate(histogram)) / total_pixels
    variance = (
        sum(((intensity - mean) ** 2) * count for intensity, count in enumerate(histogram))
        / total_pixels
    )
    return round(math.sqrt(max(variance, 0.0)), 3)


def validate_and_encode_image_bytes(
    raw_bytes: bytes,
    *,
    source_ref: str = "<memory>",
    max_image_bytes: int = MAX_IMAGE_BYTES_DEFAULT,
    max_pixels: int = MAX_IMAGE_PIXELS_DEFAULT,
    min_dimension: int = MIN_IMAGE_DIMENSION_DEFAULT,
    min_contrast_std: float = MIN_CONTRAST_STD_DEFAULT,
    enforce_extension_match: bool = True,
) -> EncodedImagePayload:
    """Validate untrusted image bytes with magic-byte and Pillow guards, then base64-encode."""
    byte_length = len(raw_bytes)
    if byte_length == 0:
        raise ImageValidationError(f"Image payload is empty: {source_ref}")
    if byte_length > max_image_bytes:
        raise ImageValidationError(
            f"Image payload exceeds {max_image_bytes} bytes ({byte_length} bytes): {source_ref}"
        )

    mime_type = detect_image_mime_type(raw_bytes)
    if enforce_extension_match:
        parsed_path = urllib.parse.urlparse(source_ref).path
        suffix = Path(parsed_path).suffix.lower()
        if suffix in _SUPPORTED_EXTENSIONS and _SUPPORTED_EXTENSIONS[suffix] != mime_type:
            raise ImageValidationError(
                f"MIME spoofing detected for {source_ref}: extension {suffix!r} "
                f"expects {_SUPPORTED_EXTENSIONS[suffix]!r}, magic bytes indicate {mime_type!r}."
            )

    # Guard against decompression bombs before decoding pixel buffers.
    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            width, height = probe.size
            if width * height > max_pixels:
                raise ImageValidationError(
                    f"Image dimensions {width}x{height} exceed max_pixels={max_pixels}: "
                    f"{source_ref}"
                )
            if width < min_dimension or height < min_dimension:
                raise ImageValidationError(
                    f"Image dimensions {width}x{height} are below min_dimension={min_dimension}: "
                    f"{source_ref}"
                )
            probe.verify()

        # Pillow invalidates the handle after verify(), so reopen cleanly for pixel analysis.
        with Image.open(BytesIO(raw_bytes)) as decoded:
            decoded.load()
            contrast_std = _grayscale_contrast_std(decoded)
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            f"Image exceeds max_pixels={max_pixels} (decompression bomb guard) for {source_ref}"
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            f"Image integrity decode failed for {source_ref}: {exc}"
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels

    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return EncodedImagePayload(
        source_ref=source_ref,
        mime_type=mime_type,
        base64_data=encoded,
        byte_length=byte_length,
        width=width,
        height=height,
        contrast_std=contrast_std,
        is_blurry=contrast_std < min_contrast_std,
    )


def validate_and_encode_image(image_path: str | Path, **kwargs: Any) -> EncodedImagePayload:
    """Read a local image file, validate its bytes/integrity, and return an EncodedImagePayload."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    return validate_and_encode_image_bytes(
        path.read_bytes(),
        source_ref=str(path),
        **kwargs,
    )


def is_transient_vision_error(exc: Exception) -> bool:
    """Return True only for transient transport, timeout, or HTTP 408/429/5xx failures."""
    if isinstance(
        exc,
        ImageValidationError | FileNotFoundError | ValueError | TypeError | KeyError,
    ):
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in TRANSIENT_HTTP_STATUS_CODES
    if isinstance(exc, TransientVisionError):
        return exc.status_code is None or exc.status_code in TRANSIENT_HTTP_STATUS_CODES
    if isinstance(exc, TimeoutError | ConnectionError | urllib.error.URLError):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code in TRANSIENT_HTTP_STATUS_CODES
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code in TRANSIENT_HTTP_STATUS_CODES
    return False


def call_with_exponential_backoff(
    operation: Callable[[], T],
    *,
    max_retries: int = 3,
    base_backoff_seconds: float = 1.0,
    max_backoff_seconds: float = 10.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, int, list[float]]:
    """Run an operation with capped exponential backoff on transient failures only."""
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")
    if base_backoff_seconds < 0 or max_backoff_seconds < 0:
        raise ValueError("backoff durations must be >= 0")

    delays: list[float] = []
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return operation(), attempt, delays
        except Exception as exc:
            last_error = exc
            if not is_transient_vision_error(exc):
                raise
            if attempt < max_retries:
                delay = min(max_backoff_seconds, base_backoff_seconds * (2 ** (attempt - 1)))
                delays.append(delay)
                if delay > 0:
                    sleep_fn(delay)

    if last_error is None:  # pragma: no cover - defensive guard
        raise RuntimeError("Exponential backoff exited without capturing an error.")
    raise VisionRetryExhaustedError(
        attempts=max_retries,
        delays=delays,
        last_error=last_error,
    ) from last_error


def _default_url_fetcher(url: str, timeout_seconds: float) -> bytes:
    """Fetch remote HTTP/HTTPS image bytes with an explicit scheme guard."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in {"https", "http"} or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid image URL scheme: {url!r}")
    request = urllib.request.Request(  # noqa: S310
        url,
        headers={"User-Agent": "connoisseur-companion/0.1"},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
        return bytes(response.read())


def get_data_with_retry(
    url: str,
    *,
    max_retries: int = 3,
    timeout_seconds: float = 5.0,
    base_backoff_seconds: float = 1.0,
    max_backoff_seconds: float = 10.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    url_fetcher: Callable[[str, float], bytes] | None = None,
) -> bytes:
    """Download HTTP(S) image bytes with bounded exponential backoff on transient errors."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in {"https", "http"} or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid image URL scheme: {url!r}")
    fetcher = url_fetcher or _default_url_fetcher
    data, _, _ = call_with_exponential_backoff(
        lambda: fetcher(url, timeout_seconds),
        max_retries=max_retries,
        base_backoff_seconds=base_backoff_seconds,
        max_backoff_seconds=max_backoff_seconds,
        sleep_fn=sleep_fn,
    )
    return data


@runtime_checkable
class VisionProvider(Protocol):
    """Contract implemented by every multimodal vision backend adapter."""

    def caption_image(
        self,
        system_msg: str,
        prompt_txt: str,
        image: EncodedImagePayload,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Return raw caption text or structured JSON for an encoded image."""


class MockVisionProvider:
    """Deterministic offline vision adapter with queued response/exception fault injection."""

    def __init__(self, queued_responses: Sequence[str | Exception] | None = None) -> None:
        self._queued: deque[str | Exception] = deque(queued_responses or ())
        self.calls: list[dict[str, Any]] = []

    def caption_image(
        self,
        system_msg: str,
        prompt_txt: str,
        image: EncodedImagePayload,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Emit queued faults/strings first, otherwise deterministic culinary caption output."""
        self.calls.append(
            {
                "system_msg": system_msg,
                "prompt_txt": prompt_txt,
                "source_ref": image.source_ref,
                "mime_type": image.mime_type,
                "byte_length": image.byte_length,
                "has_json_schema": json_schema is not None,
            }
        )
        if self._queued:
            next_item = self._queued.popleft()
            if isinstance(next_item, Exception):
                raise next_item
            return next_item

        subject = Path(urllib.parse.urlparse(image.source_ref).path).stem.replace("_", " ")
        for line in prompt_txt.splitlines():
            if line.lower().startswith("dish name:"):
                subject = line.split(":", 1)[1].strip() or subject
                break

        if "review context:" in prompt_txt.lower():
            caption = (
                f"Customer photo ({image.width}x{image.height}, {image.mime_type}) matching the "
                "review's plating, portion, and atmosphere cues."
            )
            elements = ["plating", "portion size", "table lighting"]
        else:
            caption = (
                f"Well-lit presentation of {subject or 'prepared dish'} "
                f"({image.width}x{image.height}, {image.mime_type}) highlighting "
                "visible ingredients, color contrast, and garnish."
            )
            elements = [subject or "prepared dish", "garnish", "plating"]

        if json_schema is not None:
            payload = VisionCaptionPayload(
                caption=caption,
                clarity="blurry" if image.is_blurry else "clear",
                visual_elements=elements,
            )
            return payload.model_dump_json(indent=2)
        return caption


class GoogleGenAIVisionProvider:
    """Primary live vision adapter using the official google-genai Interactions API."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_model = (
            model_id
            or os.getenv("CONNOISSEUR_GENAI_VISION_MODEL")
            or os.getenv("CONNOISSEUR_GENAI_MODEL")
        )
        if not resolved_model:
            raise ValueError(
                "Set CONNOISSEUR_GENAI_VISION_MODEL (or CONNOISSEUR_GENAI_MODEL) "
                "or pass model_id to use GoogleGenAIVisionProvider."
            )
        self.model_id = resolved_model
        if client is not None:
            self.client = client
        else:
            from google import genai

            self.client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def caption_image(
        self,
        system_msg: str,
        prompt_txt: str,
        image: EncodedImagePayload,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Invoke client.interactions.create with inline base64 image blocks and store=False."""
        request_kwargs: dict[str, Any] = {
            "model": self.model_id,
            "system_instruction": system_msg,
            "input": [
                {"type": "text", "text": prompt_txt},
                {
                    "type": "image",
                    "data": image.base64_data,
                    "mime_type": image.mime_type,
                },
            ],
            "store": False,
        }
        if json_schema is not None:
            request_kwargs["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": json_schema,
            }
        interaction = self.client.interactions.create(**request_kwargs)
        return interaction.output_text or ""


class WatsonxVisionProvider:
    """Secondary IBM watsonx.ai multimodal adapter with lazy SDK import."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        url: str | None = None,
        project_id: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 300,
        model_inference: Any | None = None,
    ) -> None:
        self.model_id = model_id or os.getenv(
            "CONNOISSEUR_VISION_MODEL", DEFAULT_WATSONX_VISION_MODEL
        )
        self.url = url or os.getenv("WATSONX_URL", DEFAULT_WATSONX_URL)
        self.project_id = project_id or os.getenv(
            "WATSONX_PROJECT_ID", DEFAULT_WATSONX_PROJECT_ID
        )
        self._api_key = api_key or os.getenv("WATSONX_APIKEY")
        self.max_tokens = max_tokens
        self._model = model_inference

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from ibm_watsonx_ai import Credentials
            from ibm_watsonx_ai.foundation_models import ModelInference
        except ImportError as exc:
            raise ImportError(
                'Install the optional watsonx extra via `pip install -e ".[watsonx]"`.'
            ) from exc
        credentials = Credentials(url=self.url, api_key=self._api_key)
        self._model = ModelInference(
            model_id=self.model_id,
            credentials=credentials,
            project_id=self.project_id,
            params={"max_tokens": self.max_tokens},
        )
        return self._model

    def caption_image(
        self,
        system_msg: str,
        prompt_txt: str,
        image: EncodedImagePayload,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Invoke watsonx.ai chat completion with a data-URI image_url content block."""
        effective_system = system_msg
        if json_schema is not None:
            effective_system = (
                f"{system_msg}\nReturn strictly valid JSON conforming to: {json.dumps(json_schema)}"
            )
        data_uri = f"data:{image.mime_type};base64,{image.base64_data}"
        messages = [
            {"role": "system", "content": effective_system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_txt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ]
        response = self._get_model().chat(messages=messages)
        return str(response["choices"][0]["message"]["content"])


def get_vision_provider(provider_name: str | None = None, **kwargs: Any) -> VisionProvider:
    """Build the configured VisionProvider, honoring CONNOISSEUR_MOCK_LLM offline mode."""
    mock_flag = os.getenv("CONNOISSEUR_MOCK_LLM", "").strip().lower()
    if provider_name == "mock" or (provider_name is None and mock_flag in _TRUTHY_ENV):
        return MockVisionProvider(**kwargs)

    selected = (
        provider_name
        or os.getenv("CONNOISSEUR_VISION_PROVIDER")
        or os.getenv("CONNOISSEUR_LLM_PROVIDER", "google_genai")
    ).lower()
    if selected == "mock":
        return MockVisionProvider(**kwargs)
    if selected in {"google_genai", "genai"}:
        return GoogleGenAIVisionProvider(**kwargs)
    if selected == "watsonx":
        return WatsonxVisionProvider(**kwargs)
    raise ValueError(f"Unsupported vision provider: {selected!r}")


def _extract_caption_text(raw_output: str, *, use_structured_output: bool) -> str:
    """Validate structured VisionCaptionPayload JSON when enabled, else strip plain text."""
    stripped = raw_output.strip()
    if not stripped:
        raise ValueError("Vision provider returned an empty caption.")
    if use_structured_output:
        try:
            payload = VisionCaptionPayload.model_validate_json(stripped)
            return payload.caption
        except ValidationError:
            return stripped
    return stripped


def vision_llm(
    system_msg: str,
    prompt_txt: str,
    image_path: str | Path,
    *,
    provider: VisionProvider | None = None,
    max_retries: int = 3,
    base_backoff_seconds: float = 0.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    use_structured_output: bool = True,
) -> str:
    """Coursera Checklist Q1-compatible helper validating, encoding, and captioning one image."""
    encoded = validate_and_encode_image(image_path)
    active_provider = provider or get_vision_provider()
    schema = VisionCaptionPayload.model_json_schema() if use_structured_output else None
    raw_output, _, _ = call_with_exponential_backoff(
        lambda: active_provider.caption_image(
            system_msg,
            prompt_txt,
            encoded,
            json_schema=schema,
        ),
        max_retries=max_retries,
        base_backoff_seconds=base_backoff_seconds,
        sleep_fn=sleep_fn,
    )
    return _extract_caption_text(raw_output, use_structured_output=use_structured_output)


def image_caption_prompt_template(food_name: str) -> tuple[str, str]:
    """Build Exercise 1 system and user prompts tailored to a specific recipe name."""
    cleaned_name = food_name.strip() or "dish"
    system_msg = (
        "You are a precise culinary vision analyst. Describe only clearly visible details: "
        "primary ingredients, cooking style, plating, garnish, and portion cues. "
        "Avoid speculation or unverified nutrition claims."
    )
    prompt_txt = (
        f"Dish name: {cleaned_name}\n"
        "Write one concise, factual caption grounded strictly in what is visible in the image."
    )
    return system_msg, prompt_txt


def review_context_image_caption_prompt_template(reviews: str) -> tuple[str, str]:
    """Build Exercise 2 system and user prompts grounded in accompanying diner review text."""
    cleaned_review = reviews.strip()
    system_msg = (
        "You are a culinary expert aligning customer photos with written dining reviews. "
        "Summarize visible food, presentation, and atmosphere details without contradicting "
        "the photo."
    )
    prompt_txt = (
        f"Review context:\n{cleaned_review}\n\n"
        "Write one concise caption linking the visible image cues to the review context."
    )
    return system_msg, prompt_txt


def parse_review_image_list(raw_images: str | Sequence[str] | None) -> list[str]:
    """Safely parse stringified or native review image URL/path lists."""
    return coerce_string_list_literal(raw_images)


def _find_recipe_image(image_dir: Path, recipe_id: int) -> Path | None:
    """Find recipe{id} image across supported extensions without guessing unrelated files."""
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        candidate = image_dir / f"recipe{recipe_id}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _caption_encoded_image(
    encoded: EncodedImagePayload,
    system_msg: str,
    prompt_txt: str,
    provider: VisionProvider,
    *,
    max_retries: int,
    base_backoff_seconds: float,
    max_backoff_seconds: float,
    sleep_fn: Callable[[float], None],
    use_structured_output: bool,
) -> tuple[str, CaptionStatus, bool, int, str | None]:
    """Caption one validated image payload with blur pre-check and bounded backoff."""
    if encoded.is_blurry:
        return (
            "",
            "blurry_image",
            True,
            0,
            f"Low contrast detected (std={encoded.contrast_std:.2f}); manual review required.",
        )

    schema = VisionCaptionPayload.model_json_schema() if use_structured_output else None
    try:
        raw_output, attempts, _ = call_with_exponential_backoff(
            lambda: provider.caption_image(
                system_msg,
                prompt_txt,
                encoded,
                json_schema=schema,
            ),
            max_retries=max_retries,
            base_backoff_seconds=base_backoff_seconds,
            max_backoff_seconds=max_backoff_seconds,
            sleep_fn=sleep_fn,
        )
    except VisionRetryExhaustedError as exc:
        return ("", "retry_exhausted", True, exc.attempts, str(exc.last_error))
    except Exception as exc:
        return ("", "fetch_failed", True, 1, str(exc))

    caption_text = _extract_caption_text(raw_output, use_structured_output=use_structured_output)
    return (caption_text, "ok", False, attempts, None)


def caption_recipe_dataset(
    recipes: Sequence[RecipeRecord | dict[str, Any]],
    image_dir: str | Path,
    provider: VisionProvider,
    *,
    max_retries: int = 3,
    base_backoff_seconds: float = 0.0,
    max_backoff_seconds: float = 10.0,
    min_contrast_std: float = MIN_CONTRAST_STD_DEFAULT,
    sleep_fn: Callable[[float], None] = time.sleep,
    use_structured_output: bool = True,
) -> list[AugmentedRecipe]:
    """Augment recipe records with vision captions and per-record human-review flags."""
    base_dir = Path(image_dir)
    results: list[AugmentedRecipe] = []
    for raw_recipe in recipes:
        recipe = (
            raw_recipe
            if isinstance(raw_recipe, RecipeRecord)
            else RecipeRecord.model_validate(raw_recipe)
        )
        image_path = _find_recipe_image(base_dir, recipe.id)
        if image_path is None:
            results.append(
                AugmentedRecipe(
                    **recipe.model_dump(),
                    image_description="",
                    caption_status="missing_image",
                    needs_human_review=True,
                    caption_attempts=0,
                    caption_error=f"No image found for recipe{recipe.id} in {base_dir}.",
                )
            )
            continue

        try:
            encoded = validate_and_encode_image(
                image_path,
                min_contrast_std=min_contrast_std,
            )
        except ImageValidationError as exc:
            results.append(
                AugmentedRecipe(
                    **recipe.model_dump(),
                    image_description="",
                    caption_status="invalid_image",
                    needs_human_review=True,
                    caption_attempts=0,
                    caption_error=str(exc),
                )
            )
            continue

        system_msg, prompt_txt = image_caption_prompt_template(recipe.name)
        caption, status, needs_review, attempts, error = _caption_encoded_image(
            encoded,
            system_msg,
            prompt_txt,
            provider,
            max_retries=max_retries,
            base_backoff_seconds=base_backoff_seconds,
            max_backoff_seconds=max_backoff_seconds,
            sleep_fn=sleep_fn,
            use_structured_output=use_structured_output,
        )
        results.append(
            AugmentedRecipe(
                **recipe.model_dump(),
                image_description=caption,
                caption_status=status,
                needs_human_review=needs_review,
                caption_attempts=attempts,
                caption_error=error,
            )
        )
    return results


def _load_review_image_bytes(
    image_ref: str,
    *,
    max_retries: int,
    timeout_seconds: float,
    base_backoff_seconds: float,
    max_backoff_seconds: float,
    sleep_fn: Callable[[float], None],
    url_fetcher: Callable[[str, float], bytes] | None,
) -> bytes:
    """Load review image bytes in memory from HTTP(S) URLs or local paths (no temp file race)."""
    parsed = urllib.parse.urlparse(image_ref)
    if parsed.scheme.lower() in {"http", "https"}:
        return get_data_with_retry(
            image_ref,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            base_backoff_seconds=base_backoff_seconds,
            max_backoff_seconds=max_backoff_seconds,
            sleep_fn=sleep_fn,
            url_fetcher=url_fetcher,
        )
    path = Path(image_ref)
    if not path.is_file():
        raise FileNotFoundError(f"Review image file not found: {image_ref}")
    return path.read_bytes()


def caption_user_reviews(
    reviews: Sequence[UserReviewRecord | dict[str, Any]],
    provider: VisionProvider,
    *,
    max_retries: int = 3,
    timeout_seconds: float = 5.0,
    base_backoff_seconds: float = 0.0,
    max_backoff_seconds: float = 10.0,
    min_contrast_std: float = MIN_CONTRAST_STD_DEFAULT,
    sleep_fn: Callable[[float], None] = time.sleep,
    url_fetcher: Callable[[str, float], bytes] | None = None,
    use_structured_output: bool = True,
) -> list[AugmentedUserReview]:
    """Augment review records with in-memory image captions and isolated exception flags."""
    results: list[AugmentedUserReview] = []
    for raw_review in reviews:
        review = (
            raw_review
            if isinstance(raw_review, UserReviewRecord)
            else UserReviewRecord.model_validate(raw_review)
        )
        if not review.images:
            results.append(
                AugmentedUserReview(
                    **review.model_dump(),
                    image_captions=[],
                    caption_status="ok",
                    needs_human_review=False,
                    caption_attempts=0,
                    caption_error=None,
                )
            )
            continue

        captions: list[str] = []
        errors: list[str] = []
        total_attempts = 0
        final_status: CaptionStatus = "ok"
        needs_review = False
        system_msg, prompt_txt = review_context_image_caption_prompt_template(review.text)

        for image_ref in review.images:
            try:
                raw_bytes = _load_review_image_bytes(
                    image_ref,
                    max_retries=max_retries,
                    timeout_seconds=timeout_seconds,
                    base_backoff_seconds=base_backoff_seconds,
                    max_backoff_seconds=max_backoff_seconds,
                    sleep_fn=sleep_fn,
                    url_fetcher=url_fetcher,
                )
            except FileNotFoundError as exc:
                final_status = "missing_image"
                needs_review = True
                errors.append(str(exc))
                continue
            except VisionRetryExhaustedError as exc:
                final_status = "retry_exhausted"
                needs_review = True
                total_attempts += exc.attempts
                errors.append(f"{image_ref}: {exc.last_error}")
                continue
            except Exception as exc:
                final_status = "fetch_failed"
                needs_review = True
                errors.append(f"{image_ref}: {exc}")
                continue

            try:
                encoded = validate_and_encode_image_bytes(
                    raw_bytes,
                    source_ref=image_ref,
                    min_contrast_std=min_contrast_std,
                )
            except ImageValidationError as exc:
                final_status = "invalid_image"
                needs_review = True
                errors.append(str(exc))
                continue

            caption, status, item_needs_review, attempts, error = _caption_encoded_image(
                encoded,
                system_msg,
                prompt_txt,
                provider,
                max_retries=max_retries,
                base_backoff_seconds=base_backoff_seconds,
                max_backoff_seconds=max_backoff_seconds,
                sleep_fn=sleep_fn,
                use_structured_output=use_structured_output,
            )
            total_attempts += attempts
            if caption:
                captions.append(caption)
            if item_needs_review:
                needs_review = True
                final_status = status
                if error:
                    errors.append(f"{image_ref}: {error}")

        results.append(
            AugmentedUserReview(
                **review.model_dump(),
                image_captions=captions,
                caption_status=final_status,
                needs_human_review=needs_review,
                caption_attempts=total_attempts,
                caption_error="; ".join(errors) if errors else None,
            )
        )
    return results


def write_json_records_atomic(
    records: Sequence[BaseModel | dict[str, Any]],
    output_path: Path,
) -> Path:
    """Atomically write JSON records via a sibling temp file, fsync, and os.replace."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        item.model_dump() if isinstance(item, BaseModel) else dict(item)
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
