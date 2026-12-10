"""Module 1 Lesson 2: Multimodal captioning for recipes and user review images."""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from connoisseur.llm import VisionLLMProtocol, vision_llm
from connoisseur.models import RecipeRecord, UserReviewRecord, parse_image_url_list

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def resolve_recipe_image_path(images_dir: str | Path, recipe_id: int) -> Path:
    """Locate a recipe image across flat or synthetic_recipe_images/ subdirectories."""
    base_dir = Path(images_dir)
    candidates = [
        base_dir / f"recipe{recipe_id}{ext}" for ext in _IMAGE_EXTENSIONS
    ] + [
        base_dir / "synthetic_recipe_images" / f"recipe{recipe_id}{ext}"
        for ext in _IMAGE_EXTENSIONS
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No image file found for recipe id={recipe_id} under {base_dir}"
    )


def image_caption_prompt_template(food_name: str) -> tuple[str, str]:
    """Create system and user prompts for food recipe image captioning."""
    image_caption_system_msg = (
        "You are a culinary vision analyst. Describe visible ingredients, cooking method, "
        "plating, and portion presentation concisely without speculation."
    )
    image_caption_prompt_txt = (
        f"Dish name: {food_name}\n"
        "Generate a focused description summarizing the visual presentation, primary "
        "ingredients, and texture shown in this dish photograph."
    )
    return image_caption_system_msg, image_caption_prompt_txt


def augment_recipes_with_captions(
    recipes: Sequence[dict[str, Any]],
    images_dir: str | Path,
    vision_fn: VisionLLMProtocol | None = None,
) -> list[dict[str, Any]]:
    """Enrich recipe records with image_description captions from local recipe images."""
    caller = vision_fn or vision_llm
    enriched: list[dict[str, Any]] = []
    for raw_recipe in recipes:
        recipe = RecipeRecord.model_validate(raw_recipe)
        image_path = resolve_recipe_image_path(images_dir, recipe.id)
        sys_msg, prompt_txt = image_caption_prompt_template(recipe.name)
        caption = caller(sys_msg, prompt_txt, image_path)
        record = dict(raw_recipe)
        record["image_description"] = caption.strip()
        enriched.append(record)
    return enriched


def parse_review_image_urls(raw_images_field: str | Sequence[str] | None) -> list[str]:
    """Parse stringified or sequence review image fields into clean URL strings."""
    return parse_image_url_list(raw_images_field)


@retry(
    stop=stop_after_attempt(10),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    reraise=True,
)
def get_data_with_retry(
    url: str,
    session: requests.Session | None = None,
    timeout: float = 5.0,
) -> requests.Response:
    """Fetch remote binary content with bounded exponential backoff retries."""
    client = session or requests
    response = client.get(url, timeout=timeout)
    response.raise_for_status()
    return response


def _default_image_fetcher(url: str) -> bytes:
    """Fetch image bytes via retry-wrapped HTTP GET."""
    return get_data_with_retry(url).content


def review_context_image_caption_prompt_template(reviews: str) -> tuple[str, str]:
    """Create system and user prompts linking customer review text with food imagery."""
    review_context_system_msg = (
        "You are a culinary specialist combining visual dish details with customer review "
        "context. Produce a concise description aligned with the sentiment and dishes mentioned."
    )
    review_context_prompt_txt = (
        f"Customer review: {reviews.strip()}\n"
        "Describe the food image concisely while aligning visual cues with the review details."
    )
    return review_context_system_msg, review_context_prompt_txt


def augment_reviews_with_captions(
    reviews: Sequence[dict[str, Any]],
    vision_fn: VisionLLMProtocol | None = None,
    fetcher_fn: Callable[[str], bytes] | None = None,
    temp_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Download review images, caption each with review text context, and append image_captions."""
    caller = vision_fn or vision_llm
    fetch = fetcher_fn or _default_image_fetcher
    enriched: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(dir=temp_dir) as tmp_root:
        tmp_path = Path(tmp_root) / "review_image_placeholder.jpg"
        for raw_review in reviews:
            review = UserReviewRecord.model_validate(raw_review)
            urls = parse_review_image_urls(review.images)
            captions: list[str] = []
            for img_url in urls:
                try:
                    image_bytes = fetch(img_url)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed fetching review image %s: %s", img_url, exc)
                    continue
                tmp_path.write_bytes(image_bytes)
                sys_msg, prompt_txt = review_context_image_caption_prompt_template(review.text)
                captions.append(caller(sys_msg, prompt_txt, tmp_path).strip())

            record = dict(raw_review)
            record["image_captions"] = captions
            enriched.append(record)

    return enriched


def save_json_records(records: Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    """Write enriched JSON records with UTF-8 encoding and clean indentation."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(list(records), indent=4, ensure_ascii=False), encoding="utf-8")
    return target
