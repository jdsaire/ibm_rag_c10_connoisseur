"""Offline Q2 verification runner for M1-L2 multimodal food and review captioning.

Demonstrates:
1. Coursera Q2-style `for` loop calling `vision_llm` to assign `image_description` per recipe.
2. Atomic writes to `data/processed/augmented_food_recipe.json` and `augmented_user_review.json`.
3. Fault-Injection Trace A: transient HTTP 503 retries with bounded backoff (1.0s -> 2.0s -> OK).
4. Fault-Injection Trace B: blurry image and MIME-spoofed `.jpg` escalation to human review.
"""

from __future__ import annotations

import json
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from connoisseur.models import VisionCaptionPayload
from connoisseur.multimodal import (
    MockVisionProvider,
    TransientVisionError,
    call_with_exponential_backoff,
    caption_recipe_dataset,
    caption_user_reviews,
    image_caption_prompt_template,
    validate_and_encode_image,
    vision_llm,
    write_json_records_atomic,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECIPE_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "augmented_food_recipe.json"
REVIEW_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "augmented_user_review.json"


def _make_sharp_png_bytes(accent: tuple[int, int, int]) -> bytes:
    """Create a tiny high-contrast synthetic PNG so Pillow contrast checks pass offline."""
    img = Image.new("RGB", (64, 64), (242, 238, 230))
    draw = ImageDraw.Draw(img)
    draw.rectangle((4, 4, 59, 59), outline=(28, 32, 36), width=4)
    draw.ellipse((14, 14, 50, 50), fill=accent, outline=(20, 20, 20), width=3)
    draw.line((10, 54, 54, 10), fill=(250, 250, 245), width=3)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_blurry_png_bytes() -> bytes:
    """Create a flat, washed-out low-contrast PNG simulating an unusable blurry capture."""
    img = Image.new("RGB", (64, 64), (195, 196, 198))
    draw = ImageDraw.Draw(img)
    draw.rectangle((16, 16, 48, 48), fill=(198, 199, 201))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_sample_recipes() -> list[dict[str, Any]]:
    return [
        {
            "id": 1,
            "name": "Classic Margherita Pizza",
            "cuisine": "Italian",
            "servings": 2,
            "prep_time": "20 mins",
            "cook_time": "15 mins",
            "total_time": "35 mins",
            "ingredients": ["pizza dough", "tomato sauce", "mozzarella", "basil"],
            "directions": ["Roll dough", "Top with sauce and cheese", "Bake until crisp"],
        },
        {
            "id": 2,
            "name": "Nikkei Tiradito",
            "cuisine": "Peruvian",
            "servings": 2,
            "prep_time": "15 mins",
            "cook_time": "0 mins",
            "total_time": "15 mins",
            "ingredients": ["fresh sea bass", "lime juice", "aji amarillo", "chives"],
            "directions": ["Slice fish thinly", "Dress with leche de tigre", "Garnish"],
        },
    ]


def _build_sample_reviews() -> list[dict[str, Any]]:
    return [
        {
            "reviewId": 900000001,
            "userId": "USER_TASTER_01",
            "itemId": 1000001,
            "title": "Bright citrus balance and crisp presentation",
            "text": "The tiradito arrived chilled with vibrant yellow sauce and generous portions.",
            "date": "2026-12-10",
            "rating": 4.6,
            "language": "en",
            "images": "['https://example.test/reviews/dish_1.png']",
        },
        {
            "reviewId": 900000002,
            "userId": "USER_TASTER_02",
            "itemId": 1000002,
            "title": "Solid neighborhood spot",
            "text": "Fast service and warm lighting, though I did not snap any photos.",
            "date": "2026-12-12",
            "rating": 4.1,
            "language": "en",
            "images": "[]",
        },
    ]


def _run_q2_recipe_loop(image_dir: Path) -> None:
    print("=== Coursera Q2 Recipe Captioning Loop ===")
    recipe_data = _build_sample_recipes()
    provider = MockVisionProvider()

    for i in range(len(recipe_data)):
        image_path = image_dir / f"recipe{recipe_data[i]['id']}.png"
        system_msg, prompt_txt = image_caption_prompt_template(recipe_data[i]["name"])
        response = vision_llm(
            system_msg,
            prompt_txt,
            image_path,
            provider=provider,
            max_retries=3,
            base_backoff_seconds=1.0,
        )
        recipe_data[i]["image_description"] = response
        print(f"[{i + 1}/{len(recipe_data)}] recipe{recipe_data[i]['id']}: {response}")
    print("ALL DONE!")

    augmented_recipes = caption_recipe_dataset(
        _build_sample_recipes(),
        image_dir=image_dir,
        provider=provider,
    )
    write_json_records_atomic(augmented_recipes, RECIPE_OUTPUT_PATH)
    print(f"\nSaved atomically to {RECIPE_OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print("--- Sample AugmentedRecipe (id=1) ---")
    print(json.dumps(augmented_recipes[0].model_dump(), indent=2))


def _run_review_captioning(sharp_png: bytes) -> None:
    print("\n=== Review Image Captioning (In-Memory Fetch) ===")
    provider = MockVisionProvider()
    reviews = caption_user_reviews(
        _build_sample_reviews(),
        provider=provider,
        url_fetcher=lambda _url, _timeout: sharp_png,
        max_retries=3,
        base_backoff_seconds=1.0,
    )
    write_json_records_atomic(reviews, REVIEW_OUTPUT_PATH)
    print(f"Saved atomically to {REVIEW_OUTPUT_PATH.relative_to(REPO_ROOT)}")
    print("--- Sample AugmentedUserReview (reviewId=900000001) ---")
    print(json.dumps(reviews[0].model_dump(), indent=2))


def _run_fault_traces(image_dir: Path) -> None:
    print("\n--- Fault-Injection Trace A: HTTP 503 x2 -> Exponential Backoff -> Attempt 3/3 OK ---")
    encoded = validate_and_encode_image(image_dir / "recipe1.png")
    ok_payload = VisionCaptionPayload(
        caption="Crisp Margherita pizza with melted mozzarella and fresh basil leaves.",
        clarity="clear",
        visual_elements=["pizza crust", "mozzarella", "basil"],
    ).model_dump_json()
    flaky_provider = MockVisionProvider(
        queued_responses=[
            TransientVisionError("HTTP 503 Service Unavailable", status_code=503),
            TransientVisionError("HTTP 503 Service Unavailable", status_code=503),
            ok_payload,
        ]
    )
    recorded_sleeps: list[float] = []
    raw_output, attempts, delays = call_with_exponential_backoff(
        lambda: flaky_provider.caption_image(
            "Vision analyst.",
            "Dish name: Classic Margherita Pizza",
            encoded,
            json_schema=VisionCaptionPayload.model_json_schema(),
        ),
        max_retries=3,
        base_backoff_seconds=1.0,
        max_backoff_seconds=10.0,
        sleep_fn=recorded_sleeps.append,
    )
    parsed = VisionCaptionPayload.model_validate_json(raw_output)
    print(f"  attempts={attempts}/3 delays={delays} recorded_sleeps={recorded_sleeps}")
    print(f"  recovered caption={parsed.caption!r}")

    print("\n--- Fault-Injection Trace B: Blurry PNG & Spoofed .jpg Escalation ---")
    edge_recipes = [
        {**_build_sample_recipes()[0], "id": 3, "name": "Blurry Receipt Scan"},
        {**_build_sample_recipes()[1], "id": 4, "name": "Spoofed HTML Upload"},
    ]
    edge_results = caption_recipe_dataset(
        edge_recipes,
        image_dir=image_dir,
        provider=MockVisionProvider(),
    )
    for rec in edge_results:
        print(
            f"  id={rec.id} status={rec.caption_status} "
            f"needs_human_review={rec.needs_human_review} "
            f"attempts={rec.caption_attempts} error={rec.caption_error}"
        )


def main() -> int:
    sharp_pizza = _make_sharp_png_bytes((198, 64, 48))
    sharp_tiradito = _make_sharp_png_bytes((225, 180, 42))
    blurry_png = _make_blurry_png_bytes()

    with tempfile.TemporaryDirectory(prefix="connoisseur-m1l2-") as tmp_dir:
        image_dir = Path(tmp_dir)
        (image_dir / "recipe1.png").write_bytes(sharp_pizza)
        (image_dir / "recipe2.png").write_bytes(sharp_tiradito)
        (image_dir / "recipe3.png").write_bytes(blurry_png)
        (image_dir / "recipe4.jpg").write_bytes(b"<!DOCTYPE html><html>error</html>")

        _run_q2_recipe_loop(image_dir)
        _run_review_captioning(sharp_tiradito)
        _run_fault_traces(image_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
