"""Offline unit tests for AtomicJsonStore, interactive/argparse CLI, and dataset fetcher."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from connoisseur.cli import load_data, main, manage_restaurants, new_data_entry_process, save_data
from connoisseur.llm import MockProvider
from connoisseur.store import (
    StoreCorruptionError,
    StoreRecordNotFoundError,
    atomic_write_json,
    create_recipe_store,
    create_restaurant_store,
    create_review_store,
)

MAR_PARAGRAPH = (
    "Mar de Cortez is a casual taqueria in Santa Monica serving Baja-style seafood. "
    "Diners rate it 4.2 out of 5 with a $ price range. "
    "Signature dishes include beer-battered snapper tacos and zesty octopus ceviche. "
    "The vibe is salt-air energy, set in a sun-drenched spot near the pier. "
    "Shortcomings: none."
)

COPPER_PARAGRAPH = (
    "The Copper Sprout is a farm-to-table bistro in Portland serving Modern Pacific cuisine. "
    "Diners rate it 4.7 out of 5 with a $$ price range. "
    "Signature dishes include smoked trout and wild mushroom risotto. "
    "The vibe is intimate and cozy, set inside a reclaimed-wood dining room. "
    "Shortcomings: none."
)

THIRD_PARAGRAPH = (
    "Hearth & Fig is a bakery cafe in Lima serving sourdough plates. "
    "Diners rate it 4.5 out of 5 with a $$ price range. "
    "Signature dishes include fig focaccia. "
    "The vibe is warm and bright, set inside a sunlit courtyard. "
    "Shortcomings: weekend wait."
)


def _load_fetch_datasets_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_datasets.py"
    spec = importlib.util.spec_from_file_location("fetch_datasets", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _restaurant_dict(item_id: int, name: str = "Mar de Cortez", rating: float = 4.2) -> dict:
    return {
        "itemId": item_id,
        "name": name,
        "location": "Santa Monica",
        "type": "casual taqueria",
        "food_style": "Baja-style seafood",
        "rating": rating,
        "price_range": 1,
        "signatures": ["snapper tacos"],
        "vibe": "salt-air energy",
        "environment": "open-air patio near the pier.",
        "shortcomings": [],
    }


def _recipe_dict(recipe_id: int, name: str = "Tiradito") -> dict:
    return {
        "id": recipe_id,
        "name": name,
        "cuisine": "Peruvian",
        "servings": 2,
        "prep_time": "15 mins",
        "cook_time": "0 mins",
        "total_time": "15 mins",
        "ingredients": ["sea bass", "lime"],
        "directions": ["Slice", "Dress"],
        "image_description": "Chilled tiradito plate.",
    }


def _review_dict(review_id: int, item_id: int = 1_000_001) -> dict:
    return {
        "reviewId": review_id,
        "userId": "USER_01",
        "itemId": item_id,
        "title": "Fresh citrus balance",
        "text": "Great presentation and prompt service.",
        "date": "2026-12-30",
        "rating": 4.6,
        "language": "en",
        "images": ["https://example.test/reviews/dish_1.png"],
        "image_captions": ["Chilled yellow-sauce dish."],
    }


def test_atomic_write_json_round_trip_and_no_tmp_leftover(tmp_path: Path) -> None:
    target = tmp_path / "records.json"
    atomic_write_json(target, [_restaurant_dict(1_000_001)])
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded[0]["itemId"] == 1_000_001
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_write_crash_preserves_live_file_and_cleans_tmp(tmp_path: Path) -> None:
    store = create_restaurant_store(tmp_path / "restaurants.json")
    store.append(_restaurant_dict(1_000_001, name="Original Venue"))
    before_bytes = store.file_path.read_bytes()

    with (
        patch("connoisseur.store.os.replace", side_effect=OSError("simulated power loss")),
        pytest.raises(OSError, match="simulated power loss"),
    ):
        store.update_by_id(1_000_001, {"name": "Should Never Persist"})

    assert store.file_path.read_bytes() == before_bytes
    assert list(tmp_path.glob("*.tmp")) == []


def test_load_corruption_errors(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text('[{"itemId": 1000001, "name": "Cut...', encoding="utf-8")
    with pytest.raises(StoreCorruptionError, match="Malformed JSON"):
        create_restaurant_store(bad_json).load_all()

    non_list = tmp_path / "obj.json"
    non_list.write_text('{"itemId": 1000001}', encoding="utf-8")
    with pytest.raises(StoreCorruptionError, match="Expected a JSON array"):
        create_restaurant_store(non_list).load_all()

    with pytest.raises(StoreCorruptionError, match="Malformed JSON"):
        load_data(bad_json)


def test_multi_dataset_crud_restaurants_recipes_reviews(tmp_path: Path) -> None:
    rest_store = create_restaurant_store(tmp_path / "restaurants.json")
    r1 = rest_store.append({k: v for k, v in _restaurant_dict(1).items() if k != "itemId"})
    assert r1.itemId == 1_000_001
    updated = rest_store.update_by_id(r1.itemId, {"rating": 4.9})
    assert updated.rating == 4.9
    deleted = rest_store.delete_by_id(r1.itemId)
    assert deleted.itemId == 1_000_001
    assert rest_store.load_all() == []

    recipe_store = create_recipe_store(tmp_path / "recipes.json")
    rec = recipe_store.append({k: v for k, v in _recipe_dict(1).items() if k != "id"})
    assert rec.id == 1
    assert recipe_store.get_by_id(1).name == "Tiradito"
    recipe_store.update_by_index(0, {"servings": 4})
    assert recipe_store.get_by_index(0).servings == 4
    recipe_store.delete_by_index(0)
    assert recipe_store.load_all() == []

    review_store = create_review_store(tmp_path / "reviews.json")
    rev = review_store.append({k: v for k, v in _review_dict(1).items() if k != "reviewId"})
    assert rev.reviewId == 1
    assert review_store.get_by_id(1).itemId == 1_000_001
    review_store.delete_by_id(1)
    assert review_store.load_all() == []


def test_monotonic_id_after_deletion_avoids_collision(tmp_path: Path) -> None:
    store = create_restaurant_store(tmp_path / "restaurants.json")
    store.append(_restaurant_dict(1_000_001, name="First"))
    store.append(_restaurant_dict(1_000_002, name="Second"))
    store.delete_by_id(1_000_001)

    third_payload = {k: v for k, v in _restaurant_dict(1, name="Third").items() if k != "itemId"}
    third = store.append(third_payload)
    assert third.itemId == 1_000_003
    assert [rec.itemId for rec in store.load_all()] == [1_000_002, 1_000_003]


def test_rolling_backups_prune_at_max_five_and_restore(tmp_path: Path) -> None:
    store = create_restaurant_store(tmp_path / "restaurants.json", max_backups=5)
    for idx in range(1, 8):
        store.append(_restaurant_dict(1_000_000 + idx, name=f"Venue {idx}"))

    snapshots = store.list_backups()
    assert len(snapshots) == 5
    assert store.backup_path.is_file()
    assert len(store.load_all()) == 7

    restored_1 = store.restore_latest_backup()
    assert len(restored_1) == 6
    assert len(store.list_backups()) == 4

    restored_2 = store.restore_latest_backup()
    assert len(restored_2) == 5


def test_restore_rejects_corrupted_backup_without_overwriting_live(tmp_path: Path) -> None:
    store = create_restaurant_store(tmp_path / "restaurants.json")
    store.append(_restaurant_dict(1_000_001, name="One"))
    store.append(_restaurant_dict(1_000_002, name="Two"))
    live_before = store.file_path.read_bytes()

    newest_bak = store.list_backups()[-1]
    newest_bak.write_text("{corrupt backup", encoding="utf-8")

    with pytest.raises(StoreCorruptionError):
        store.restore_latest_backup()

    assert store.file_path.read_bytes() == live_before


def test_in_memory_validation_fails_closed_before_backup(tmp_path: Path) -> None:
    store = create_restaurant_store(tmp_path / "restaurants.json")
    store.append(_restaurant_dict(1_000_001))
    assert store.list_backups() == []

    with pytest.raises(ValidationError):
        store.update_by_id(1_000_001, {"rating": 9.9})

    assert store.list_backups() == []
    assert store.get_by_id(1_000_001).rating == 4.2

    with pytest.raises(ValueError, match="Duplicate itemId"):
        store.append(_restaurant_dict(1_000_001, name="Dup"))

    assert store.list_backups() == []


def test_get_and_delete_missing_record_raise_not_found(tmp_path: Path) -> None:
    store = create_restaurant_store(tmp_path / "restaurants.json")
    store.append(_restaurant_dict(1_000_001))
    with pytest.raises(StoreRecordNotFoundError):
        store.get_by_id(1_999_999)
    with pytest.raises(StoreRecordNotFoundError):
        store.get_by_index(-1)
    with pytest.raises(StoreRecordNotFoundError):
        store.delete_by_index(5)


def test_new_data_entry_process_repairs_invalid_output() -> None:
    bad_first = json.dumps({"name": "The Copper Sprout", "rating": 7.5})
    provider = MockProvider(queued_responses=[bad_first])
    record = new_data_entry_process(COPPER_PARAGRAPH, 1_000_002, provider=provider, max_retries=3)
    assert record["itemId"] == 1_000_002
    assert record["rating"] == 4.7
    assert record["price_range"] == 2
    assert len(provider.calls) == 2


def test_coursera_exercise3_partial_fixture_and_int_input(tmp_path: Path) -> None:
    test_file = tmp_path / "structured_restaurant_data_unit_test.json"
    backup_file = tmp_path / "structured_restaurant_data_unit_test.json.bak"
    save_data([{"name": "Test Cafe", "location": "Test City"}], test_file, backup_file)

    with (
        patch("builtins.input", side_effect=["3", "yes", COPPER_PARAGRAPH, "6"]),
        patch("sys.stdout", new_callable=io.StringIO) as stdout_buf,
        patch("connoisseur.cli.get_llm_provider", return_value=MockProvider()),
    ):
        manage_restaurants(test_file, backup_file)

    data_after_add = load_data(test_file)
    assert len(data_after_add) == 2
    assert "✅ Restaurant added." in stdout_buf.getvalue()

    # Exercise 3 passes integer 1 (not string '1') to delete the newly added row.
    with (
        patch("builtins.input", side_effect=["5", "yes", 1, "6"]),
        patch("sys.stdout", new_callable=io.StringIO),
    ):
        manage_restaurants(test_file, backup_file)

    assert len(load_data(test_file)) == 1
    assert backup_file.is_file()

    with (
        patch("builtins.input", side_effect=["5", "no", "6"]),
        patch("sys.stdout", new_callable=io.StringIO) as cancel_buf,
    ):
        manage_restaurants(test_file, backup_file)

    assert len(load_data(test_file)) == 1
    assert "Operation cancelled." in cancel_buf.getvalue()


def test_interactive_browse_view_edit_and_invalid_inputs(tmp_path: Path) -> None:
    data_file = tmp_path / "restaurants.json"
    backup_file = tmp_path / "restaurants.json.bak"
    store = create_restaurant_store(data_file, backup_path=backup_file)
    store.append(_restaurant_dict(1_000_001, name="Mar de Cortez"))

    # Invalid rating during edit must fail closed and leave disk untouched.
    bad_edit_inputs = iter(
        [
            "4",
            "yes",
            "0",
            "",  # name
            "",  # location
            "",  # type
            "",  # food_style
            "9.9",  # rating (invalid > 5.0)
            "",  # price_range
            "",  # signatures
            "",  # vibe
            "",  # environment
            "",  # shortcomings
            "6",
        ]
    )
    out_lines: list[str] = []
    manage_restaurants(
        data_file,
        backup_file,
        input_fn=lambda _prompt: next(bad_edit_inputs),
        output_fn=out_lines.append,
    )
    assert any("Validation failed" in line for line in out_lines)
    assert store.get_by_id(1_000_001).rating == 4.2

    # Browse, view invalid negative index, view valid index, edit location + Enter-to-skip others.
    flow_inputs = iter(
        [
            "1",
            "2",
            "-1",
            "2",
            "0",
            "4",
            "yes",
            "0",
            "",  # name
            "Miraflores",  # location
            "",  # type
            "",  # food_style
            "",  # rating
            "$$",  # price_range
            "",  # signatures
            "",  # vibe
            "",  # environment
            "",  # shortcomings
            "6",
        ]
    )
    flow_out: list[str] = []
    manage_restaurants(
        data_file,
        backup_file,
        input_fn=lambda _prompt: next(flow_inputs),
        output_fn=flow_out.append,
    )
    assert any("invalid index." in line for line in flow_out)
    assert any("Restaurant [0]" in line for line in flow_out)
    assert any("✅ Record updated." in line for line in flow_out)
    edited = store.get_by_id(1_000_001)
    assert edited.location == "Miraflores"
    assert edited.price_range == 2


def test_interactive_add_repair_exhaustion_fails_closed(tmp_path: Path) -> None:
    data_file = tmp_path / "restaurants.json"
    store = create_restaurant_store(data_file)
    store.append(_restaurant_dict(1_000_001))

    bad_payload = '{"name": "Broken", "rating": 9.9, "extra_field": true}'
    failing_provider = MockProvider(queued_responses=[bad_payload, bad_payload, bad_payload])
    inputs = iter(["3", "yes", MAR_PARAGRAPH, "6"])
    out_lines: list[str] = []
    manage_restaurants(
        data_file,
        input_fn=lambda _prompt: next(inputs),
        output_fn=out_lines.append,
        provider=failing_provider,
        max_retries=3,
    )
    assert any("Extraction failed (database unchanged)" in line for line in out_lines)
    assert len(store.load_all()) == 1


def test_interactive_post_delete_add_uses_monotonic_id(tmp_path: Path) -> None:
    data_file = tmp_path / "restaurants.json"
    store = create_restaurant_store(data_file)
    store.append(_restaurant_dict(1_000_001, name="First"))
    store.append(_restaurant_dict(1_000_002, name="Second"))

    inputs = iter(["5", "yes", "0", "3", "yes", THIRD_PARAGRAPH, "6"])
    manage_restaurants(
        data_file,
        input_fn=lambda _prompt: next(inputs),
        output_fn=lambda _line: None,
        provider=MockProvider(),
    )
    assert [rec.itemId for rec in store.load_all()] == [1_000_002, 1_000_003]


def test_argparse_subcommands_end_to_end(tmp_path: Path) -> None:
    target = tmp_path / "restaurants.json"
    out: list[str] = []
    provider = MockProvider()

    assert (
        main(
            ["add", "--file", str(target), "--paragraph", MAR_PARAGRAPH, "--yes"],
            output_fn=out.append,
            provider=provider,
        )
        == 0
    )
    assert "Added itemId=1000001." in out[-1]

    assert main(["list", "--file", str(target)], output_fn=out.append) == 0
    assert any("itemId=1000001" in line for line in out)

    assert main(["view", "1000001", "--file", str(target)], output_fn=out.append) == 0
    assert json.loads(out[-1])["name"] == "Mar de Cortez"

    assert (
        main(
            ["edit", "1000001", "--file", str(target), "--set", "rating=4.8", "--yes"],
            output_fn=out.append,
        )
        == 0
    )
    assert create_restaurant_store(target).get_by_id(1_000_001).rating == 4.8

    # Declined confirmation leaves the record untouched.
    assert (
        main(
            ["delete", "1000001", "--file", str(target)],
            input_fn=lambda _prompt: "no",
            output_fn=out.append,
        )
        == 0
    )
    assert out[-1] == "Operation cancelled."
    assert len(create_restaurant_store(target).load_all()) == 1

    assert (
        main(
            ["delete", "1000001", "--file", str(target), "--yes"],
            output_fn=out.append,
        )
        == 0
    )
    assert create_restaurant_store(target).load_all() == []

    assert main(["restore", "--file", str(target), "--yes"], output_fn=out.append) == 0
    assert len(create_restaurant_store(target).load_all()) == 1


def test_argparse_recipes_json_add_and_error_exit(tmp_path: Path) -> None:
    target = tmp_path / "recipes.json"
    out: list[str] = []
    payload = json.dumps(_recipe_dict(1))
    assert (
        main(
            ["add", "--dataset", "recipes", "--file", str(target), "--json", payload, "--yes"],
            output_fn=out.append,
        )
        == 0
    )
    assert out[-1] == "Added id=1."

    # --paragraph is rejected on non-restaurant datasets.
    assert (
        main(
            ["add", "--dataset", "recipes", "--file", str(target), "--paragraph", "x", "--yes"],
            output_fn=out.append,
        )
        == 1
    )
    assert "restaurants only" in out[-1]


def test_fetch_datasets_url_allowlist_and_zip_slip_guard(tmp_path: Path) -> None:
    mod = _load_fetch_datasets_module()
    ok_url = (
        "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
        "hpTjb6liKBLVHQK0UgMi5A/Recipes.json"
    )
    assert mod.validate_dataset_url(ok_url) == ok_url

    with pytest.raises(ValueError, match="https://"):
        mod.validate_dataset_url(
            "http://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/a"
        )

    with pytest.raises(ValueError, match="allowlist"):
        mod.validate_dataset_url("https://untrusted.example.test/Recipes.json")

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as archive:
        archive.writestr("../escape.txt", "boom")

    with pytest.raises(ValueError, match="Unsafe archive entry"):
        mod.safe_extract_zip(evil_zip, tmp_path / "extract")

    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as archive:
        archive.writestr("recipe1.txt", "safe content")

    extracted = mod.safe_extract_zip(good_zip, tmp_path / "safe_out")
    assert len(extracted) == 1
    assert extracted[0].read_text(encoding="utf-8") == "safe content"


def test_fetch_datasets_offline_manifest_and_injected_download(tmp_path: Path) -> None:
    mod = _load_fetch_datasets_module()
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    manifest_path = raw_dir / "dataset_manifest.json"

    assert (
        mod.main(
            [
                "--offline-manifest",
                "--raw-dir",
                str(raw_dir),
                "--processed-dir",
                str(processed_dir),
                "--write-manifest",
                str(manifest_path),
            ]
        )
        == 0
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert all(item["status"] == "missing" for item in manifest["raw_datasets"])

    sample_spec = mod.DatasetSpec(
        name="recipes_test",
        filename="Recipes.json",
        url=(
            "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
            "hpTjb6liKBLVHQK0UgMi5A/Recipes.json"
        ),
        description="Test fixture download.",
    )
    outcomes = mod.fetch_all_datasets(
        raw_dir,
        specs=(sample_spec,),
        url_fetcher=lambda _url, _timeout: b"[]\n",
    )
    assert outcomes[0]["status"] == "downloaded"
    assert (raw_dir / "Recipes.json").read_bytes() == b"[]\n"
    assert len(outcomes[0]["sha256"]) == 64

    skipped = mod.fetch_all_datasets(
        raw_dir,
        specs=(sample_spec,),
        url_fetcher=lambda _url, _timeout: b"should-not-run",
    )
    assert skipped[0]["status"] == "skipped_existing"
