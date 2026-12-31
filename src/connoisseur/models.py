"""Pydantic v2 domain schemas for structured extraction and multimodal captioning."""

from __future__ import annotations

import ast
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Restaurant(BaseModel):
    """Strict schema representing a single extracted restaurant record."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, description="Official restaurant name.")
    location: str = Field(min_length=1, description="City or neighborhood location.")
    type: str = Field(min_length=1, description="Venue format, e.g., casual taqueria.")
    food_style: str = Field(min_length=1, description="Cuisine or culinary focus.")
    rating: float | None = Field(
        default=None,
        ge=0.0,
        le=5.0,
        description="Average diner rating on a 0.0 to 5.0 scale.",
    )
    price_range: int | None = Field(
        default=None,
        ge=1,
        le=4,
        description="Price tier encoded as 1 ($) through 4 ($$$$).",
    )
    signatures: list[str] = Field(
        default_factory=list,
        description="Notable or signature dishes highlighted in the text.",
    )
    vibe: str | None = Field(
        default=None,
        description="Atmosphere or energy descriptor.",
    )
    environment: str = Field(
        min_length=1,
        description="Physical setting or dining-room description.",
    )
    shortcomings: list[str] = Field(
        default_factory=list,
        description="Reported drawbacks, caveats, or friction points.",
    )

    @field_validator("price_range", mode="before")
    @classmethod
    def _coerce_price_range(cls, value: Any) -> Any:
        """Convert '$'-'$$$$' or digit strings into integers before bounds checks."""
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("price_range must be an integer 1..4 or '$'-'$$$$', not bool")
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            if set(stripped) == {"$"}:
                return len(stripped)
            if stripped.isdigit():
                return int(stripped)
            raise ValueError(
                f"price_range string {value!r} must contain only '$' symbols or digits 1..4"
            )
        return value

    @field_validator("signatures", "shortcomings", mode="after")
    @classmethod
    def _clean_string_list(cls, items: list[str]) -> list[str]:
        """Strip whitespace and remove blank entries from list fields."""
        return [item.strip() for item in items if item and item.strip()]


class IndexedRestaurant(Restaurant):
    """Validated restaurant record stamped with a review-compatible itemId."""

    itemId: int = Field(
        ge=1_000_001,
        description="Sequential restaurant identifier starting at 1000001.",
    )


class ExtractionAttemptLog(BaseModel):
    """Audit record for a single extraction or repair attempt."""

    model_config = ConfigDict(extra="forbid")

    attempt: int = Field(ge=1)
    raw_output: str
    succeeded: bool
    error_summary: str | None = None


class ExtractionResult(BaseModel):
    """Result envelope pairing a validated record with its repair audit trail."""

    model_config = ConfigDict(extra="forbid")

    restaurant: IndexedRestaurant
    attempts_used: int = Field(ge=1)
    repaired: bool
    attempt_logs: list[ExtractionAttemptLog] = Field(default_factory=list)


CaptionStatus = Literal[
    "ok",
    "missing_image",
    "invalid_image",
    "blurry_image",
    "fetch_failed",
    "retry_exhausted",
]
SupportedImageMime = Literal["image/png", "image/jpeg", "image/webp"]


def coerce_string_list_literal(value: Any) -> list[str]:
    """Normalize list/tuple values, JSON arrays, or Python list literals into clean strings."""
    if value is None:
        return []
    raw_items: Any
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            raw_items = json.loads(stripped)
        except json.JSONDecodeError:
            try:
                raw_items = ast.literal_eval(stripped)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"Could not parse image list string: {value!r}") from exc
    elif isinstance(value, list | tuple):
        raw_items = value
    else:
        raise ValueError(f"Expected a list or list string, got {type(value).__name__}")

    if not isinstance(raw_items, list | tuple):
        raise ValueError(
            f"Parsed image list must be a list or tuple, got {type(raw_items).__name__}"
        )

    cleaned: list[str] = []
    for entry in raw_items:
        if not isinstance(entry, str):
            raise ValueError(f"Each image entry must be a string, got {type(entry).__name__}")
        item = entry.strip()
        if item:
            cleaned.append(item)
    return cleaned


class VisionCaptionPayload(BaseModel):
    """Structured response contract emitted by vision captioning adapters."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    caption: str = Field(min_length=1, description="Concise visual description of the image.")
    clarity: Literal["clear", "blurry", "unusable"] = Field(
        default="clear",
        description="Assessed legibility/clarity of the inspected image.",
    )
    visual_elements: list[str] = Field(
        default_factory=list,
        description="Notable ingredients, dishes, presentation, or setting cues.",
    )

    @field_validator("visual_elements", mode="after")
    @classmethod
    def _clean_elements(cls, items: list[str]) -> list[str]:
        return [item.strip() for item in items if item and item.strip()]


class EncodedImagePayload(BaseModel):
    """Validated in-memory image metadata and base64 content passed to VisionProvider adapters."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_ref: str = Field(min_length=1, description="Origin file path, URL, or memory label.")
    mime_type: SupportedImageMime
    base64_data: str = Field(min_length=1, description="Pure UTF-8 base64 payload (no data URI).")
    byte_length: int = Field(ge=1)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    contrast_std: float = Field(ge=0.0)
    is_blurry: bool = False


class RecipeRecord(BaseModel):
    """Schema mirroring the 9 fields in Recipes.json."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: int = Field(ge=1)
    name: str = Field(min_length=1)
    cuisine: str = Field(min_length=1)
    servings: int = Field(ge=1)
    prep_time: str = Field(min_length=1)
    cook_time: str = Field(min_length=1)
    total_time: str = Field(min_length=1)
    ingredients: list[str] = Field(default_factory=list)
    directions: list[str] = Field(default_factory=list)


class AugmentedRecipe(RecipeRecord):
    """Recipe record enriched with Coursera image_description and banking audit flags."""

    image_description: str = ""
    caption_status: CaptionStatus = "ok"
    needs_human_review: bool = False
    caption_attempts: int = Field(default=1, ge=0)
    caption_error: str | None = None


class UserReviewRecord(BaseModel):
    """Schema mirroring the 9 fields in Synthetic-User-Reviews.json."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reviewId: int = Field(ge=1)
    userId: str = Field(min_length=1)
    itemId: int = Field(ge=1_000_001)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    date: str = Field(min_length=1)
    rating: float = Field(ge=0.0, le=5.0)
    language: str = "en"
    images: list[str] = Field(default_factory=list)

    @field_validator("images", mode="before")
    @classmethod
    def _normalize_images(cls, value: Any) -> list[str]:
        return coerce_string_list_literal(value)


class AugmentedUserReview(UserReviewRecord):
    """User review record enriched with Coursera image_captions and banking audit flags."""

    image_captions: list[str] = Field(default_factory=list)
    caption_status: CaptionStatus = "ok"
    needs_human_review: bool = False
    caption_attempts: int = Field(default=0, ge=0)
    caption_error: str | None = None

