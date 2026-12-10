"""Pydantic data contracts for restaurants, recipes, and user reviews."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def parse_image_url_list(raw_images: str | Sequence[str] | None) -> list[str]:
    """Parse a stringified Python list of image URLs into a normalized string list."""
    if raw_images is None:
        return []
    if isinstance(raw_images, str):
        stripped = raw_images.strip()
        if not stripped:
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid image URL list literal: {raw_images!r}") from exc
        if not isinstance(parsed, (list, tuple)):
            raise ValueError(f"Expected list or tuple of URLs, got {type(parsed).__name__}")
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [str(item).strip() for item in raw_images if str(item).strip()]


class Restaurant(BaseModel):
    """Structured schema for extracted restaurant descriptions."""

    model_config = ConfigDict(populate_by_name=True)

    item_id: int | None = Field(default=None, alias="itemId")
    name: str = Field(min_length=1)
    location: str = Field(min_length=1)
    type: str = Field(min_length=1)
    food_style: str = Field(min_length=1)
    rating: float | None = Field(default=None, ge=0.0, le=5.0)
    price_range: int | None = Field(default=None, ge=1, le=5)
    signatures: list[str] = Field(default_factory=list)
    vibe: str | None = None
    environment: str = Field(min_length=1)
    shortcomings: list[str] = Field(default_factory=list)

    def to_record_dict(self) -> dict[str, Any]:
        """Serialize to JSON-ready dict using schema aliases."""
        payload = self.model_dump(by_alias=True)
        if payload.get("itemId") is None:
            payload.pop("itemId", None)
        return payload


class RecipeRecord(BaseModel):
    """Structured schema for food recipes enriched with multimodal descriptions."""

    id: int
    name: str = Field(min_length=1)
    cuisine: str = Field(min_length=1)
    servings: int | str
    prep_time: str
    cook_time: str
    total_time: str
    ingredients: list[str] = Field(default_factory=list)
    directions: list[str] = Field(default_factory=list)
    image_description: str | None = None

    def to_record_dict(self) -> dict[str, Any]:
        """Serialize to JSON-ready dict preserving optional image description."""
        payload = self.model_dump()
        if payload.get("image_description") is None:
            payload.pop("image_description", None)
        return payload


class UserReviewRecord(BaseModel):
    """Structured schema for customer restaurant reviews and attached image captions."""

    model_config = ConfigDict(populate_by_name=True)

    review_id: int = Field(alias="reviewId")
    user_id: str = Field(alias="userId")
    item_id: int = Field(alias="itemId")
    title: str
    text: str
    date: str
    rating: float = Field(ge=0.0, le=5.0)
    language: str = "en"
    images: str | list[str] = "[]"
    image_captions: list[str] = Field(default_factory=list)

    def parsed_image_urls(self) -> list[str]:
        """Extract normalized list of review image URLs."""
        return parse_image_url_list(self.images)

    def to_record_dict(self) -> dict[str, Any]:
        """Serialize to JSON-ready dict using camelCase dataset aliases."""
        return self.model_dump(by_alias=True)
