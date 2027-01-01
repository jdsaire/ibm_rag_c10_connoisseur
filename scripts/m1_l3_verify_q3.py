"""Offline Q3 verification runner for M1-L3 interactive CLI, atomic store, and repair loop.

Demonstrates:
1. Coursera Q3-compatible `new_data_entry_process(paragraph, itemId)` with validation + repair.
2. Scripted interactive `manage_restaurants` CRUD session (Browse, Add, View, Edit, Delete
   cancel/confirm, post-delete monotonic ID assignment skipping lab len+1 collision).
3. Rolling `.backups/` snapshot listing and atomic `restore_latest_backup()` rollback.
4. Simulated mid-write `OSError` crash leaving live JSON untouched and zero `.tmp` orphans.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

from connoisseur.cli import manage_restaurants, new_data_entry_process
from connoisseur.llm import MockProvider
from connoisseur.store import create_restaurant_store

MAR_DE_CORTEZ_PARAGRAPH = (
    "Mar de Cortez is a casual taqueria in Santa Monica serving Baja-style seafood. "
    "Diners rate it 4.2 out of 5 with a $ price range. "
    "Signature dishes include beer-battered snapper tacos and zesty octopus ceviche. "
    "The vibe is salt-air energy, set in a sun-drenched spot near the pier. "
    "Shortcomings: limited parking."
)

COPPER_SPROUT_PARAGRAPH = (
    "The Copper Sprout is a farm-to-table bistro in Portland serving Modern Pacific cuisine. "
    "Diners rate it 4.7 out of 5 with a $$ price range. "
    "Signature dishes include smoked trout and wild mushroom risotto. "
    "The vibe is intimate and cozy, set inside a reclaimed-wood dining room. "
    "Shortcomings: none."
)

HEARTH_FIG_PARAGRAPH = (
    "Hearth & Fig is a wood-fired bakery in Lima serving sourdough and seasonal plates. "
    "Diners rate it 4.5 out of 5 with a $$ price range. "
    "Signature dishes include fig focaccia and roasted leek tart. "
    "The vibe is warm neighborhood energy, set inside a sunlit courtyard. "
    "Shortcomings: weekend wait."
)


def _make_scripted_input(responses: list[str]) -> Iterator[str]:
    return iter(responses)


def _demo_q3_new_data_entry() -> dict[str, object]:
    print("=== 1. Coursera Q3: new_data_entry_process (Clean + Auto-Repair) ===")
    clean_record = new_data_entry_process(
        MAR_DE_CORTEZ_PARAGRAPH,
        1_000_001,
        provider=MockProvider(),
        max_retries=3,
    )
    print(f"Clean extraction: itemId={clean_record['itemId']} name={clean_record['name']!r}")

    malformed_attempt_1 = json.dumps(
        {
            "name": "The Copper Sprout",
            "location": "Portland",
            "type": "farm-to-table bistro",
            "food_style": "Modern Pacific cuisine",
            "rating": 6.4,
            "price_range": "$$",
            "signatures": ["smoked trout"],
            "vibe": "cozy",
            "environment": "reclaimed-wood dining room.",
            "shortcomings": [],
        }
    )
    repair_provider = MockProvider(queued_responses=[malformed_attempt_1])
    repaired_record = new_data_entry_process(
        COPPER_SPROUT_PARAGRAPH,
        1_000_002,
        provider=repair_provider,
        max_retries=3,
    )
    print(
        f"Auto-repair loop: calls={len(repair_provider.calls)}/3 "
        f"itemId={repaired_record['itemId']} rating={repaired_record['rating']} "
        f"price_range={repaired_record['price_range']}"
    )
    return clean_record


def _demo_interactive_crud(data_file: Path, backup_file: Path) -> None:
    print("\n=== 2. Scripted Interactive CLI CRUD Session ===")
    seed_store = create_restaurant_store(data_file, backup_path=backup_file)
    seed_store.append(
        new_data_entry_process(MAR_DE_CORTEZ_PARAGRAPH, 1_000_001, provider=MockProvider())
    )
    seed_store.append(
        new_data_entry_process(COPPER_SPROUT_PARAGRAPH, 1_000_002, provider=MockProvider())
    )

    inputs = _make_scripted_input(
        [
            "1",  # Browse all
            "2",
            "0",  # View index 0
            "5",
            "no",  # Delete cancelled by security prompt
            "5",
            "yes",
            "0",  # Delete index 0 (1000001) confirmed
            "3",
            "yes",
            HEARTH_FIG_PARAGRAPH,  # Add after delete -> must mint 1000003, not 1000002
            "1",  # Browse final list
            "6",  # Exit
        ]
    )
    transcript: list[str] = []
    manage_restaurants(
        data_file,
        backup_file,
        input_fn=lambda _prompt: next(inputs),
        output_fn=transcript.append,
        provider=MockProvider(),
    )
    for line in transcript:
        if any(
            token in line
            for token in (
                "Current Listings",
                "[0]",
                "[1]",
                "Restaurant [0]",
                "Operation cancelled.",
                "Deleted restaurant:",
                "Restaurant added.",
            )
        ):
            print("  " + line)

    final_records = seed_store.load_all()
    ids = [rec.itemId for rec in final_records]
    print(f"Post-delete monotonic IDs: {ids} (len+1 would have collided on 1000002!)")


def _demo_backups_and_crash_safety(data_file: Path, backup_file: Path) -> None:
    print("\n=== 3. Rolling .backups/ Inspection & Atomic Rollback ===")
    store = create_restaurant_store(data_file, backup_path=backup_file)
    snapshots = store.list_backups()
    print(f"Rolling snapshots ({len(snapshots)}/5):")
    for snap in snapshots:
        print(f"  - {snap.name}")
    print(f"Parity .bak exists: {backup_file.is_file()}")

    restored = store.restore_latest_backup()
    print(f"After restore_latest_backup(): ids={[rec.itemId for rec in restored]}")

    print("\n=== 4. Simulated Mid-Write Crash Safety Check ===")
    before_bytes = data_file.read_bytes()
    try:
        with patch("connoisseur.store.os.replace", side_effect=OSError("simulated power loss")):
            store.update_by_id(restored[0].itemId, {"rating": 4.9})
    except OSError as exc:
        print(f"Caught simulated crash: {exc}")

    after_bytes = data_file.read_bytes()
    leftover_tmps = list(data_file.parent.glob("*.tmp"))
    print(
        f"Live JSON identical={before_bytes == after_bytes} | "
        f"leftover .tmp files={len(leftover_tmps)}"
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="connoisseur-m1l3-") as tmp_dir:
        root = Path(tmp_dir)
        data_file = root / "structured_restaurant_data.json"
        backup_file = root / "structured_restaurant_data.json.bak"

        _demo_q3_new_data_entry()
        _demo_interactive_crud(data_file, backup_file)
        _demo_backups_and_crash_safety(data_file, backup_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
