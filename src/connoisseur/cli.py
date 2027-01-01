"""Interactive Coursera-compatible CLI manager and argparse subcommands for M1 datasets."""

from __future__ import annotations

import argparse
import builtins
import itertools
import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from connoisseur.extraction import ExtractionRepairError, extract_single_restaurant
from connoisseur.llm import LLMProvider, get_llm_provider
from connoisseur.models import IndexedRestaurant, Restaurant
from connoisseur.store import (
    AtomicJsonStore,
    StoreCorruptionError,
    StoreError,
    atomic_write_bytes,
    atomic_write_json,
    create_recipe_store,
    create_restaurant_store,
    create_review_store,
)

DatasetName = Literal["restaurants", "recipes", "reviews"]

DEFAULT_RESTAURANT_PATH = Path("data/processed/structured_restaurant_data.json")
DEFAULT_RECIPE_PATH = Path("data/processed/augmented_food_recipe.json")
DEFAULT_REVIEW_PATH = Path("data/processed/augmented_user_review.json")

_DEFAULT_PATHS: dict[DatasetName, Path] = {
    "restaurants": DEFAULT_RESTAURANT_PATH,
    "recipes": DEFAULT_RECIPE_PATH,
    "reviews": DEFAULT_REVIEW_PATH,
}
_LAB_BACKUP_SEQ = itertools.count(1)
_LIST_FIELDS = frozenset({"signatures", "shortcomings", "ingredients", "directions", "images"})
_RESTAURANT_MODEL_FIELDS = frozenset(IndexedRestaurant.model_fields.keys())


def _safe_input(input_fn: Callable[[str], Any], prompt: str) -> str | None:
    """Read input and coerce non-string mock values (e.g. int 1) cleanly; return None on EOF."""
    try:
        raw = input_fn(prompt)
    except EOFError:
        return None
    return str(raw).strip()


def _parse_non_negative_index(raw_value: str, count: int) -> int | None:
    """Parse a 0-based integer index inside [0, count); reject negative or malformed inputs."""
    try:
        index = int(raw_value)
    except ValueError:
        return None
    if index < 0 or index >= count:
        return None
    return index


def _parse_cli_value(raw_value: str) -> Any:
    """Parse JSON literals for --set KEY=VALUE, falling back to plain stripped strings."""
    stripped = raw_value.strip()
    if not stripped:
        return ""
    if stripped[0] in {"[", "{", '"'} or stripped in {"true", "false", "null"}:
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    try:
        if "." in stripped:
            return float(stripped)
        return int(stripped)
    except ValueError:
        return stripped


def _parse_edit_field_value(key: str, raw_value: str) -> Any:
    """Convert interactive edit input string to a field-appropriate Python type."""
    if key in _LIST_FIELDS:
        stripped = raw_value.strip()
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            if not isinstance(parsed, list):
                raise ValueError(f"{key} JSON value must be a list.")
            return [str(entry).strip() for entry in parsed if str(entry).strip()]
        return [item.strip() for item in stripped.split(",") if item.strip()]
    if key == "rating":
        if raw_value.lower() in {"none", "null"}:
            return None
        return float(raw_value)
    if key == "price_range":
        if raw_value.lower() in {"none", "null"}:
            return None
        return raw_value
    if key == "vibe" and raw_value.lower() in {"none", "null"}:
        return None
    return raw_value


def _validate_restaurant_edit_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Validate full restaurant records via Pydantic v2, or field-check partial legacy fixtures."""
    if _RESTAURANT_MODEL_FIELDS.issubset(candidate.keys()):
        return IndexedRestaurant.model_validate(candidate).model_dump()

    base_keys = set(Restaurant.model_fields.keys())
    if base_keys.issubset(candidate.keys()):
        return Restaurant.model_validate(candidate).model_dump()

    # Legacy partial Coursera fixture (e.g. {"name": "Test Cafe", "location": "Test City"}):
    # validate edited numeric/enum fields without rejecting missing non-edited schema columns.
    if "rating" in candidate and candidate["rating"] is not None:
        rating_val = float(candidate["rating"])
        if not (0.0 <= rating_val <= 5.0):
            raise ValueError("rating must be between 0.0 and 5.0")
        candidate["rating"] = rating_val
    if "price_range" in candidate and candidate["price_range"] is not None:
        probe = Restaurant.model_validate(
            {
                "name": str(candidate.get("name") or "Probe"),
                "location": str(candidate.get("location") or "Probe"),
                "type": str(candidate.get("type") or "restaurant"),
                "food_style": str(candidate.get("food_style") or "cuisine"),
                "environment": str(candidate.get("environment") or "dining room"),
                "price_range": candidate["price_range"],
            }
        )
        candidate["price_range"] = probe.price_range
    return candidate


def _build_store(dataset: DatasetName, file_path: Path | None) -> AtomicJsonStore[Any]:
    target = file_path or _DEFAULT_PATHS[dataset]
    if dataset == "restaurants":
        return create_restaurant_store(target)
    if dataset == "recipes":
        return create_recipe_store(target)
    return create_review_store(target)


def _format_summary_line(dataset: DatasetName, index: int, record: BaseModel) -> str:
    data = record.model_dump()
    if dataset == "restaurants":
        return (
            f"[{index}] itemId={data['itemId']} | {data['name']} "
            f"({data['location']}, rating={data.get('rating')}, price={data.get('price_range')})"
        )
    if dataset == "recipes":
        return (
            f"[{index}] id={data['id']} | {data['name']} "
            f"({data['cuisine']}, status={data.get('caption_status')})"
        )
    return (
        f"[{index}] reviewId={data['reviewId']} | itemId={data['itemId']} "
        f"| {data['title']} (rating={data.get('rating')})"
    )


def _next_lab_item_id(records: Sequence[dict[str, Any]]) -> int:
    """Assign a monotonic itemId >= 1000001 that never collides after deletions."""
    existing_ids = [
        int(rec["itemId"])
        for rec in records
        if isinstance(rec, dict) and isinstance(rec.get("itemId"), int)
    ]
    baseline = 1_000_000 + len(records)
    return max([baseline, *existing_ids]) + 1


def load_data(file_path: str | Path) -> list[dict[str, Any]]:
    """Load a JSON list of restaurant dictionaries; return [] when the file does not exist."""
    path = Path(file_path)
    if not path.exists():
        return []
    try:
        decoded = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StoreCorruptionError(f"Malformed JSON in {path}: {exc}") from exc
    if not isinstance(decoded, list):
        raise StoreCorruptionError(
            f"Expected a JSON array in {path}, got {type(decoded).__name__}"
        )
    return [dict(item) if isinstance(item, dict) else item for item in decoded]


def save_data(
    data: Sequence[BaseModel | dict[str, Any]],
    file_path: str | Path,
    backup_path: str | Path | None = None,
    *,
    max_backups: int = 5,
    backup_dir: str | Path | None = None,
) -> Path:
    """Rotate rolling UTC backups + single .bak parity copy, then atomically save JSON."""
    if max_backups < 0:
        raise ValueError("max_backups must be >= 0")

    target = Path(file_path)
    explicit_bak = Path(backup_path) if backup_path is not None else Path(f"{target}.bak")
    rolling_dir = Path(backup_dir) if backup_dir is not None else target.parent / ".backups"
    payload = [item.model_dump() if isinstance(item, BaseModel) else dict(item) for item in data]

    if target.is_file():
        existing_bytes = target.read_bytes()
        atomic_write_bytes(explicit_bak, existing_bytes)
        if max_backups > 0:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            seq = next(_LAB_BACKUP_SEQ)
            snapshot = rolling_dir / f"{target.name}.{stamp}.{seq:04d}.bak"
            atomic_write_bytes(snapshot, existing_bytes)
            snapshots = sorted(rolling_dir.glob(f"{target.name}.*.bak"))
            excess = len(snapshots) - max_backups
            for obsolete in snapshots[: max(excess, 0)]:
                obsolete.unlink(missing_ok=True)

    return atomic_write_json(target, payload)


def new_data_entry_process(
    paragraph: str,
    itemId: int = 1_000_001,  # noqa: N803 - preserves Coursera Q3 parameter name
    *,
    provider: LLMProvider | None = None,
    max_retries: int = 3,
    use_native_schema: bool = True,
) -> dict[str, Any]:
    """Extract, validate, and auto-repair a raw restaurant paragraph into an IndexedRestaurant."""
    active_provider = provider if provider is not None else get_llm_provider()
    result = extract_single_restaurant(
        paragraph,
        active_provider,
        item_id=itemId,
        max_retries=max_retries,
        use_native_schema=use_native_schema,
    )
    return result.restaurant.model_dump()


def show_restaurant_card(
    record: BaseModel | dict[str, Any],
    index: int,
    *,
    output_fn: Callable[[str], None] | None = None,
) -> None:
    """Display a formatted restaurant record card for terminal inspection."""
    output_fn = builtins.print if output_fn is None else output_fn
    data = record.model_dump() if isinstance(record, BaseModel) else record
    signatures = ", ".join(data.get("signatures") or []) or "N/A"
    shortcomings = ", ".join(data.get("shortcomings") or []) or "None"
    output_fn(f"\n--- Restaurant [{index}] ---")
    output_fn(f"itemId:       {data.get('itemId', 'N/A')}")
    output_fn(f"Name:         {data.get('name', 'N/A')}")
    output_fn(f"Location:     {data.get('location', 'N/A')}")
    output_fn(f"Type/Style:   {data.get('type', 'N/A')} | {data.get('food_style', 'N/A')}")
    output_fn(f"Rating/Price: {data.get('rating', 'N/A')} | {data.get('price_range', 'N/A')}")
    output_fn(f"Signatures:   {signatures}")
    output_fn(f"Vibe:         {data.get('vibe', 'N/A')}")
    output_fn(f"Environment:  {data.get('environment', 'N/A')}")
    output_fn(f"Shortcomings: {shortcomings}")


def manage_restaurants(
    file_path: str | Path = DEFAULT_RESTAURANT_PATH,
    backup_path: str | Path | None = None,
    *,
    input_fn: Callable[[str], Any] | None = None,
    output_fn: Callable[[str], None] | None = None,
    provider: LLMProvider | None = None,
    max_retries: int = 3,
    max_backups: int = 5,
) -> None:
    """Run the 6-option interactive restaurant management menu with write confirmation."""
    input_fn = builtins.input if input_fn is None else input_fn
    output_fn = builtins.print if output_fn is None else output_fn
    target = Path(file_path)
    resolved_backup = Path(backup_path) if backup_path is not None else Path(f"{target}.bak")

    while True:
        data = load_data(target)
        output_fn(f"\nRESTAURANT DATABASE | Records: {len(data)}")
        output_fn("1. Browse All (Names)")
        output_fn("2. View Detailed Record")
        output_fn("3. Add New Restaurant")
        output_fn("4. Edit Restaurant Info")
        output_fn("5. Delete Restaurant")
        output_fn("6. Exit")

        choice = _safe_input(input_fn, "\nAction: ")
        if choice is None or choice == "6":
            break

        if choice == "1":
            output_fn("\n--- Current Listings ---")
            if not data:
                output_fn("(No records found.)")
            for idx, record in enumerate(data):
                name = record.get("name", "N/A") if isinstance(record, dict) else "N/A"
                item_id = record.get("itemId", "N/A") if isinstance(record, dict) else "N/A"
                output_fn(f"[{idx}] {name} (itemId={item_id})")
            continue

        if choice == "2":
            raw_index = _safe_input(input_fn, "Record index: ")
            index = _parse_non_negative_index(raw_index or "", len(data))
            if index is None:
                output_fn("invalid index.")
                continue
            show_restaurant_card(data[index], index, output_fn=output_fn)
            continue

        if choice in {"3", "4", "5"}:
            output_fn("\n! SECURITY WARNING: You are entering write-mode.")
            output_fn("Changes will be saved to the database immediately.")
            confirm = _safe_input(input_fn, "Are you sure? (type 'yes' to proceed): ")
            if confirm is None or confirm.lower() != "yes":
                output_fn("Operation cancelled.")
                continue

            if choice == "3":
                paragraph = _safe_input(input_fn, "New restaurant description: ")
                if not paragraph:
                    output_fn("Operation cancelled: description cannot be empty.")
                    continue
                new_item_id = _next_lab_item_id(data)
                try:
                    entry = new_data_entry_process(
                        paragraph,
                        new_item_id,
                        provider=provider,
                        max_retries=max_retries,
                    )
                except (ExtractionRepairError, ValidationError, RuntimeError, ValueError) as exc:
                    output_fn(f"Extraction failed (database unchanged): {exc}")
                    continue
                data.append(entry)
                save_data(data, target, resolved_backup, max_backups=max_backups)
                output_fn("✅ Restaurant added.")
                continue

            if choice == "4":
                raw_index = _safe_input(input_fn, "Record index to edit: ")
                index = _parse_non_negative_index(raw_index or "", len(data))
                if index is None:
                    output_fn("invalid index.")
                    continue
                current = dict(data[index])
                updated = dict(current)
                parse_failed = False
                for key, value in current.items():
                    if key == "itemId":
                        continue
                    new_raw = _safe_input(input_fn, f"{key} [{value}] (Enter to skip): ")
                    if new_raw is None or new_raw == "":
                        continue
                    try:
                        updated[key] = _parse_edit_field_value(key, new_raw)
                    except (ValueError, json.JSONDecodeError) as exc:
                        output_fn(f"Invalid value for '{key}' (database unchanged): {exc}")
                        parse_failed = True
                        break
                if parse_failed:
                    continue
                try:
                    validated = _validate_restaurant_edit_candidate(updated)
                except (ValidationError, ValueError) as exc:
                    output_fn(f"Validation failed (database unchanged): {exc}")
                    continue
                data[index] = validated
                save_data(data, target, resolved_backup, max_backups=max_backups)
                output_fn("✅ Record updated.")
                continue

            raw_index = _safe_input(input_fn, "Record index to delete: ")
            index = _parse_non_negative_index(raw_index or "", len(data))
            if index is None:
                output_fn("invalid index.")
                continue
            removed = data.pop(index)
            save_data(data, target, resolved_backup, max_backups=max_backups)
            removed_name = removed.get("name", "N/A") if isinstance(removed, dict) else "N/A"
            output_fn(f"✅ Deleted restaurant: {removed_name}.")
            continue

        output_fn("Invalid input.")


def _add_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        choices=("restaurants", "recipes", "reviews"),
        default="restaurants",
        help="Target dataset schema (default: restaurants).",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Override path to the JSON dataset file.",
    )


def build_cli_parser() -> argparse.ArgumentParser:
    """Build the argparse CLI parser for interactive and non-interactive operations."""
    parser = argparse.ArgumentParser(
        prog="connoisseur",
        description="Connoisseur Companion interactive CLI and atomic JSON dataset manager.",
    )
    subparsers = parser.add_subparsers(dest="command")

    interactive_parser = subparsers.add_parser(
        "interactive",
        help="Launch the 6-option interactive restaurant manager menu.",
    )
    interactive_parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_RESTAURANT_PATH,
        help="Path to structured restaurant JSON file.",
    )
    interactive_parser.add_argument(
        "--backup",
        type=Path,
        default=None,
        help="Optional explicit single-file backup path.",
    )

    list_parser = subparsers.add_parser("list", help="List records in a dataset store.")
    _add_dataset_args(list_parser)

    view_parser = subparsers.add_parser("view", help="Inspect one record by ID or index.")
    _add_dataset_args(view_parser)
    view_parser.add_argument("target", type=int, help="Primary key ID or 0-based index.")
    view_parser.add_argument("--by-index", action="store_true", help="Treat target as index.")

    add_parser = subparsers.add_parser("add", help="Add a validated record atomically.")
    _add_dataset_args(add_parser)
    source_group = add_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--paragraph",
        type=str,
        help="Raw restaurant description to extract (restaurants dataset only).",
    )
    source_group.add_argument(
        "--json",
        dest="json_payload",
        type=str,
        help="JSON object string representing a validated record.",
    )
    add_parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation.")

    edit_parser = subparsers.add_parser("edit", help="Patch fields on an existing record by ID.")
    _add_dataset_args(edit_parser)
    edit_parser.add_argument("record_id", type=int, help="Primary key ID of the record to edit.")
    edit_parser.add_argument(
        "--set",
        dest="assignments",
        action="append",
        required=True,
        metavar="KEY=VALUE",
        help="Field update pair (repeatable).",
    )
    edit_parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation.")

    delete_parser = subparsers.add_parser("delete", help="Delete a record by ID or index.")
    _add_dataset_args(delete_parser)
    delete_parser.add_argument("target", type=int, help="Primary key ID or 0-based index.")
    delete_parser.add_argument("--by-index", action="store_true", help="Treat target as index.")
    delete_parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation.")

    restore_parser = subparsers.add_parser(
        "restore",
        help="Atomically restore the newest backup snapshot.",
    )
    _add_dataset_args(restore_parser)
    restore_parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation.")

    return parser


def _confirm_cli_write(
    skip_prompt: bool,
    input_fn: Callable[[str], Any],
    output_fn: Callable[[str], None],
) -> bool:
    if skip_prompt:
        return True
    reply = _safe_input(input_fn, "Confirm write operation? (type 'yes' to proceed): ")
    if reply is None or reply.lower() != "yes":
        output_fn("Operation cancelled.")
        return False
    return True


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], Any] | None = None,
    output_fn: Callable[[str], None] | None = None,
    provider: LLMProvider | None = None,
) -> int:
    """Entrypoint for the connoisseur console script and python -m connoisseur.cli."""
    input_fn = builtins.input if input_fn is None else input_fn
    output_fn = builtins.print if output_fn is None else output_fn
    parser = build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command is None or args.command == "interactive":
        target_file = args.file if args.command == "interactive" else DEFAULT_RESTAURANT_PATH
        backup_file = args.backup if args.command == "interactive" else None
        manage_restaurants(
            target_file,
            backup_file,
            input_fn=input_fn,
            output_fn=output_fn,
            provider=provider,
        )
        return 0

    dataset: DatasetName = args.dataset
    store = _build_store(dataset, args.file)

    try:
        if args.command == "list":
            records = store.load_all()
            output_fn(f"{dataset} ({len(records)} record(s)): {store.file_path}")
            for idx, record in enumerate(records):
                output_fn(_format_summary_line(dataset, idx, record))
            return 0

        if args.command == "view":
            record = store.get_by_index(args.target) if args.by_index else store.get_by_id(
                args.target
            )
            output_fn(json.dumps(record.model_dump(), indent=2, ensure_ascii=False))
            return 0

        if args.command == "add":
            if not _confirm_cli_write(args.yes, input_fn, output_fn):
                return 0
            if args.paragraph is not None:
                if dataset != "restaurants":
                    raise ValueError("--paragraph extraction is supported for restaurants only.")
                next_id = store.next_id()
                entry = new_data_entry_process(args.paragraph, next_id, provider=provider)
                created = store.append(entry)
            else:
                decoded = json.loads(args.json_payload)
                if not isinstance(decoded, dict):
                    raise ValueError("--json payload must be a JSON object.")
                created = store.append(decoded)
            output_fn(f"Added {store.id_field}={getattr(created, store.id_field)}.")
            return 0

        if args.command == "edit":
            updates: dict[str, Any] = {}
            for pair in args.assignments:
                if "=" not in pair:
                    raise ValueError(f"Expected KEY=VALUE assignment, got {pair!r}.")
                key, raw_value = pair.split("=", 1)
                clean_key = key.strip()
                if not clean_key:
                    raise ValueError(f"Empty field name in {pair!r}.")
                updates[clean_key] = _parse_cli_value(raw_value)
            if not _confirm_cli_write(args.yes, input_fn, output_fn):
                return 0
            updated = store.update_by_id(args.record_id, updates)
            output_fn(f"Updated {store.id_field}={getattr(updated, store.id_field)}.")
            return 0

        if args.command == "delete":
            if not _confirm_cli_write(args.yes, input_fn, output_fn):
                return 0
            removed = (
                store.delete_by_index(args.target)
                if args.by_index
                else store.delete_by_id(args.target)
            )
            output_fn(f"Deleted {store.id_field}={getattr(removed, store.id_field)}.")
            return 0

        if args.command == "restore":
            if not _confirm_cli_write(args.yes, input_fn, output_fn):
                return 0
            restored = store.restore_latest_backup()
            output_fn(f"Restored {len(restored)} record(s) to {store.file_path}.")
            return 0
    except (
        StoreError,
        ExtractionRepairError,
        ValidationError,
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        output_fn(f"Error: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
