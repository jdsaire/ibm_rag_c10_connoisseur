"""Pydantic v2 domain schemas for structured restaurant extraction."""

from __future__ import annotations

from typing import Any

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
