"""Tests for Module 1 Lesson 3 RestaurantDataStore CRUD and InteractiveDataManager CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from connoisseur.cli import InteractiveDataManager, main
from connoisseur.extraction import load_restaurant_paragraphs, structure_restaurant_dataset
from connoisseur.llm import mock_text_llm
from connoisseur.store import RestaurantDataStore


def _build_populated_store(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> RestaurantDataStore:
    paragraphs = load_restaurant_paragraphs(sample_culinary_map_path)
    structured = structure_restaurant_dataset(paragraphs, llm_fn=mock_text_llm)
    rest_path = tmp_path / "structured_restaurant_data.json"
    rest_path.write_text(json.dumps(structured, indent=2), encoding="utf-8")

    rec_path = tmp_path / "augmented_food_recipe.json"
    for rec in sample_recipes:
        rec["image_description"] = f"Plated {rec['name']} with fresh herbs."
    rec_path.write_text(json.dumps(sample_recipes, indent=2), encoding="utf-8")

    rev_path = tmp_path / "augmented_user_review.json"
    for rev in sample_reviews:
        rev["image_captions"] = ["Bright plated dish close-up."]
    rev_path.write_text(json.dumps(sample_reviews, indent=2), encoding="utf-8")

    return RestaurantDataStore.load(rest_path, recipes_path=rec_path, reviews_path=rev_path)


def test_store_crud_search_and_atomic_save(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store = _build_populated_store(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    assert len(store.list_restaurants()) == 3
    assert store.next_item_id() == 1000004

    matches = store.search(location="Santa Monica", min_rating=4.0, max_price_range=2)
    assert [m.name for m in matches] == ["Mar de Cortez"]

    added = store.add_from_unstructured_text(
        "**Solstice Table** in **Pasadena** is a **cozy cafe** specializing in "
        "**seasonal pastries** with a **4.6/5** rating. Price range: $$",
        llm_fn=mock_text_llm,
    )
    assert added.item_id == 1000004
    assert added.name == "Solstice Table"

    updated = store.update_restaurant(1000004, {"rating": 4.8, "vibe": "sunlit patio"})
    assert updated.rating == 4.8
    assert updated.vibe == "sunlit patio"

    with pytest.raises(KeyError):
        store.update_restaurant(9999999, {"rating": 4.0})

    deleted = store.delete_restaurant(1000004)
    assert deleted.item_id == 1000004
    assert len(store.list_restaurants()) == 3

    saved_path = store.save()
    assert saved_path.is_file()
    assert not saved_path.with_name(f".{saved_path.name}.tmp").exists()

    stats = store.summary_stats()
    assert stats["restaurant_count"] == 3
    assert stats["recipe_count"] == 3
    assert stats["recipes_with_captions"] == 3
    assert stats["reviews_with_captions"] == 3


def test_interactive_cli_manager_full_workflow(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store = _build_populated_store(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    scripted_inputs = iter(
        [
            "99",  # invalid choice check
            "1",  # list
            "2",
            "1000001",  # view details + linked review captions
            "3",
            "",
            "Santa Monica",
            "",
            "4.0",
            "2",  # search
            "4",
            "Harbor Hearth",
            "Monterey",
            "seafood grill",
            "California Coastal",
            "4.6",
            "3",
            "grilled squid, fennel salad",
            "warm cedar dining room",
            "Harborfront dining room with oak beams.",
            "5",
            "**Nectar Cafe** in **Berkeley** is a **bright bakery** specializing in "
            "**organic sourdough** with a **4.5/5** rating. Price range: $",
            "6",
            "1000004",
            "Carmel",
            "4.9",
            "candlelit hearth",
            "7",
            "1000005",
            "8",
            "Italian",
            "9",
            "0",
        ]
    )
    outputs: list[str] = []

    manager = InteractiveDataManager(
        store=store,
        input_fn=lambda _prompt: next(scripted_inputs),
        output_fn=outputs.append,
        llm_fn=mock_text_llm,
    )
    manager.run()

    rendered = "\n".join(outputs)
    assert "Unknown option: 99" in rendered
    assert "The Gilded Artichoke" in rendered
    assert "Image caption 1: Bright plated dish close-up." in rendered
    assert "Found 1 matching restaurant(s):" in rendered
    assert "Added restaurant [1000004] Harbor Hearth." in rendered
    assert "Extracted and added [1000005] Nectar Cafe" in rendered
    assert "Updated [1000004] Harbor Hearth." in rendered
    assert "Deleted [1000005] Nectar Cafe." in rendered
    assert "Classic Margherita Pizza" in rendered
    assert '"restaurant_count": 4' in rendered
    assert "Goodbye." in rendered


def test_interactive_cli_handles_eof_gracefully(tmp_path: Path) -> None:
    store = RestaurantDataStore(tmp_path / "empty.json")
    outputs: list[str] = []

    def raise_eof(_prompt: str) -> str:
        raise EOFError

    InteractiveDataManager(store=store, input_fn=raise_eof, output_fn=outputs.append).run()
    assert any("Session ended." in line for line in outputs)


def test_cli_subcommands_run_offline_with_mock_flags(
    sample_culinary_map_path: Path,
    recipe_images_dir: Path,
    tmp_path: Path,
) -> None:
    rest_out = tmp_path / "out_restaurants.json"
    rec_out = tmp_path / "out_recipes.json"
    rev_out = tmp_path / "out_reviews.json"

    fixtures_dir = sample_culinary_map_path.parent
    assert (
        main(
            [
                "extract-restaurants",
                "--input",
                str(sample_culinary_map_path),
                "--output",
                str(rest_out),
                "--limit",
                "2",
                "--mock",
            ]
        )
        == 0
    )
    assert len(json.loads(rest_out.read_text(encoding="utf-8"))) == 2

    assert (
        main(
            [
                "caption-recipes",
                "--recipes",
                str(fixtures_dir / "sample_recipes.json"),
                "--images-dir",
                str(recipe_images_dir),
                "--output",
                str(rec_out),
                "--limit",
                "2",
                "--mock",
            ]
        )
        == 0
    )
    assert len(json.loads(rec_out.read_text(encoding="utf-8"))) == 2

    assert (
        main(
            [
                "caption-reviews",
                "--reviews",
                str(fixtures_dir / "sample_user_reviews.json"),
                "--output",
                str(rev_out),
                "--limit",
                "2",
                "--mock",
            ]
        )
        == 0
    )
    rev_payload = json.loads(rev_out.read_text(encoding="utf-8"))
    assert len(rev_payload) == 2
    assert len(rev_payload[0]["image_captions"]) == 2
