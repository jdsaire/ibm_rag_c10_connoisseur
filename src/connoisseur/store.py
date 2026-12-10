"""Structured JSON knowledge store for restaurants, recipes, and multimodal reviews."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from connoisseur.extraction import extract_single_restaurant
from connoisseur.llm import TextLLMProtocol
from connoisseur.models import RecipeRecord, Restaurant, UserReviewRecord


class RestaurantDataStore:
    """In-memory and atomic-JSON repository for Connoisseur Companion records."""

    def __init__(
        self,
        restaurants_path: str | Path,
        restaurants: list[Restaurant] | None = None,
        recipes: list[RecipeRecord] | None = None,
        reviews: list[UserReviewRecord] | None = None,
        recipes_path: str | Path | None = None,
        reviews_path: str | Path | None = None,
    ) -> None:
        self.restaurants_path = Path(restaurants_path)
        self.recipes_path = Path(recipes_path) if recipes_path else None
        self.reviews_path = Path(reviews_path) if reviews_path else None
        self.restaurants: list[Restaurant] = list(restaurants or [])
        self.recipes: list[RecipeRecord] = list(recipes or [])
        self.reviews: list[UserReviewRecord] = list(reviews or [])

    @classmethod
    def load(
        cls,
        restaurants_path: str | Path,
        recipes_path: str | Path | None = None,
        reviews_path: str | Path | None = None,
    ) -> RestaurantDataStore:
        """Load restaurant, recipe, and review datasets from disk when present."""
        rest_file = Path(restaurants_path)
        restaurants: list[Restaurant] = []
        if rest_file.is_file():
            raw_list = json.loads(rest_file.read_text(encoding="utf-8"))
            for idx, item in enumerate(raw_list):
                parsed = Restaurant.model_validate(item)
                if parsed.item_id is None:
                    parsed.item_id = 1000001 + idx
                restaurants.append(parsed)

        recipes: list[RecipeRecord] = []
        if recipes_path is not None and Path(recipes_path).is_file():
            raw_recipes = json.loads(Path(recipes_path).read_text(encoding="utf-8"))
            recipes = [RecipeRecord.model_validate(item) for item in raw_recipes]

        reviews: list[UserReviewRecord] = []
        if reviews_path is not None and Path(reviews_path).is_file():
            raw_reviews = json.loads(Path(reviews_path).read_text(encoding="utf-8"))
            reviews = [UserReviewRecord.model_validate(item) for item in raw_reviews]

        return cls(
            restaurants_path=rest_file,
            restaurants=restaurants,
            recipes=recipes,
            reviews=reviews,
            recipes_path=recipes_path,
            reviews_path=reviews_path,
        )

    def next_item_id(self) -> int:
        """Return the next monotonic itemId starting at 1000001."""
        highest = max((r.item_id or 1000000 for r in self.restaurants), default=1000000)
        return highest + 1

    def list_restaurants(self) -> list[Restaurant]:
        """Return all stored restaurant records."""
        return list(self.restaurants)

    def get_by_id(self, item_id: int) -> Restaurant | None:
        """Look up a single restaurant by itemId."""
        for restaurant in self.restaurants:
            if restaurant.item_id == item_id:
                return restaurant
        return None

    def search(
        self,
        *,
        query: str | None = None,
        location: str | None = None,
        food_style: str | None = None,
        min_rating: float | None = None,
        max_price_range: int | None = None,
    ) -> list[Restaurant]:
        """Filter restaurants across text fields, location, style, rating, and price tier."""
        results: list[Restaurant] = []
        q_norm = query.strip().lower() if query else None
        loc_norm = location.strip().lower() if location else None
        style_norm = food_style.strip().lower() if food_style else None

        for item in self.restaurants:
            if q_norm:
                haystack = " ".join(
                    [
                        item.name,
                        item.location,
                        item.type,
                        item.food_style,
                        item.vibe or "",
                        item.environment,
                        " ".join(item.signatures),
                    ]
                ).lower()
                if q_norm not in haystack:
                    continue
            if loc_norm and loc_norm not in item.location.lower():
                continue
            if style_norm and style_norm not in item.food_style.lower():
                continue
            if min_rating is not None and (item.rating is None or item.rating < min_rating):
                continue
            if max_price_range is not None and (
                item.price_range is None or item.price_range > max_price_range
            ):
                continue
            results.append(item)
        return results

    def add_restaurant(self, data: Restaurant | dict[str, Any]) -> Restaurant:
        """Validate and append a restaurant record, assigning itemId if missing."""
        record = data if isinstance(data, Restaurant) else Restaurant.model_validate(data)
        if record.item_id is None:
            record = record.model_copy(update={"item_id": self.next_item_id()})
        elif self.get_by_id(record.item_id) is not None:
            raise ValueError(f"Restaurant with itemId={record.item_id} already exists")
        self.restaurants.append(record)
        return record

    def add_from_unstructured_text(
        self,
        paragraph: str,
        llm_fn: TextLLMProtocol | None = None,
        max_repair_attempts: int = 3,
    ) -> Restaurant:
        """Extract a Restaurant record from raw prose and store it."""
        extracted = extract_single_restaurant(
            paragraph=paragraph,
            llm_fn=llm_fn,
            max_repair_attempts=max_repair_attempts,
        )
        return self.add_restaurant(extracted)

    def update_restaurant(self, item_id: int, updates: dict[str, Any]) -> Restaurant:
        """Apply partial field updates to an existing restaurant after schema checks."""
        for idx, existing in enumerate(self.restaurants):
            if existing.item_id == item_id:
                merged = existing.model_dump(by_alias=True)
                for key, value in updates.items():
                    if key == "item_id":
                        merged["itemId"] = value
                    else:
                        merged[key] = value
                merged["itemId"] = item_id
                updated = Restaurant.model_validate(merged)
                self.restaurants[idx] = updated
                return updated
        raise KeyError(f"Restaurant with itemId={item_id} not found")

    def delete_restaurant(self, item_id: int) -> Restaurant:
        """Delete a restaurant record by itemId and return the removed object."""
        for idx, existing in enumerate(self.restaurants):
            if existing.item_id == item_id:
                return self.restaurants.pop(idx)
        raise KeyError(f"Restaurant with itemId={item_id} not found")

    def get_reviews_for_restaurant(self, item_id: int) -> list[UserReviewRecord]:
        """Return customer reviews linked to a restaurant itemId."""
        return [rev for rev in self.reviews if rev.item_id == item_id]

    def list_recipes(self, cuisine: str | None = None) -> list[RecipeRecord]:
        """List stored recipes optionally filtered by cuisine substring."""
        if not cuisine:
            return list(self.recipes)
        needle = cuisine.strip().lower()
        return [rec for rec in self.recipes if needle in rec.cuisine.lower()]

    def summary_stats(self) -> dict[str, Any]:
        """Compute inventory and enrichment metrics across loaded datasets."""
        rated = [r.rating for r in self.restaurants if r.rating is not None]
        avg_rating = round(sum(rated) / len(rated), 2) if rated else None
        return {
            "restaurant_count": len(self.restaurants),
            "recipe_count": len(self.recipes),
            "recipes_with_captions": sum(1 for r in self.recipes if r.image_description),
            "review_count": len(self.reviews),
            "reviews_with_captions": sum(1 for r in self.reviews if r.image_captions),
            "average_rating": avg_rating,
            "unique_locations": len({r.location for r in self.restaurants}),
            "unique_food_styles": len({r.food_style for r in self.restaurants}),
        }

    def save(self, output_path: str | Path | None = None) -> Path:
        """Atomically persist restaurant records to disk via a temporary file swap."""
        target = Path(output_path) if output_path else self.restaurants_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.tmp")
        payload = [record.to_record_dict() for record in self.restaurants]
        tmp_path.write_text(json.dumps(payload, indent=4, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, target)
        return target
