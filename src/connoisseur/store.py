"""Crash-safe atomic JSON persistence with rolling UTC backups and multi-dataset CRUD."""

from __future__ import annotations

import itertools
import json
import os
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from connoisseur.models import AugmentedRecipe, AugmentedUserReview, IndexedRestaurant

RecordT = TypeVar("RecordT", bound=BaseModel)

_BACKUP_SEQUENCE = itertools.count(1)


class StoreError(RuntimeError):
    """Base error raised by AtomicJsonStore operations."""


class StoreCorruptionError(StoreError):
    """Raised when a JSON data file or backup snapshot fails parsing or schema validation."""


class StoreRecordNotFoundError(StoreError, LookupError):
    """Raised when a requested record ID or index does not exist in the store."""


def _fsync_directory_best_effort(directory: Path) -> None:
    """Flush parent directory metadata on POSIX so renames survive sudden power loss."""
    if os.name != "posix":
        return
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        return
    finally:
        os.close(dir_fd)


def atomic_write_bytes(target_path: str | Path, payload: bytes) -> Path:
    """Write bytes to a sibling temp file, fsync to storage, and swap via os.replace."""
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        _fsync_directory_best_effort(path.parent)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(target_path: str | Path, data: Any) -> Path:
    """Serialize data as UTF-8 JSON in memory before performing an atomic file swap."""
    serialized = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return atomic_write_bytes(target_path, serialized)


class AtomicJsonStore(Generic[RecordT]):
    """Pydantic-validated JSON list store with monotonic IDs, rolling backups, and rollback."""

    def __init__(
        self,
        file_path: str | Path,
        *,
        model_cls: type[RecordT],
        id_field: str,
        min_id: int = 1,
        max_backups: int = 5,
        backup_dir: str | Path | None = None,
        backup_path: str | Path | None = None,
    ) -> None:
        if min_id < 1:
            raise ValueError("min_id must be >= 1")
        if max_backups < 0:
            raise ValueError("max_backups must be >= 0")

        self.file_path = Path(file_path)
        self.model_cls = model_cls
        self.id_field = id_field
        self.min_id = min_id
        self.max_backups = max_backups
        self.backup_dir = (
            Path(backup_dir) if backup_dir is not None else self.file_path.parent / ".backups"
        )
        self.backup_path = (
            Path(backup_path) if backup_path is not None else Path(f"{self.file_path}.bak")
        )

    def _validate_records_payload(self, raw_bytes: bytes, source_label: str) -> list[RecordT]:
        """Parse UTF-8 JSON bytes and validate every list entry against model_cls."""
        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StoreCorruptionError(f"Malformed JSON in {source_label}: {exc}") from exc

        if not isinstance(decoded, list):
            raise StoreCorruptionError(
                f"Expected a JSON array in {source_label}, got {type(decoded).__name__}"
            )

        validated: list[RecordT] = []
        for idx, item in enumerate(decoded):
            try:
                validated.append(self.model_cls.model_validate(item))
            except ValidationError as exc:
                raise StoreCorruptionError(
                    f"Schema validation failed for {source_label}[{idx}]: {exc}"
                ) from exc
        return validated

    def _ensure_unique_ids(self, records: Sequence[RecordT]) -> None:
        seen: set[int] = set()
        for record in records:
            record_id = int(getattr(record, self.id_field))
            if record_id in seen:
                raise ValueError(f"Duplicate {self.id_field}={record_id} rejected.")
            seen.add(record_id)

    def list_backups(self) -> list[Path]:
        """Return rolling UTC backup snapshots sorted oldest-to-newest."""
        if not self.backup_dir.is_dir():
            return []
        return sorted(self.backup_dir.glob(f"{self.file_path.name}.*.bak"))

    def _create_backups(self) -> Path | None:
        """Snapshot the existing live file to backup_path and the rolling backup ring."""
        if not self.file_path.is_file():
            return None

        existing_bytes = self.file_path.read_bytes()
        atomic_write_bytes(self.backup_path, existing_bytes)

        if self.max_backups == 0:
            return self.backup_path

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        seq = next(_BACKUP_SEQUENCE)
        snapshot_path = self.backup_dir / f"{self.file_path.name}.{stamp}.{seq:04d}.bak"
        atomic_write_bytes(snapshot_path, existing_bytes)

        snapshots = self.list_backups()
        excess = len(snapshots) - self.max_backups
        for obsolete in snapshots[: max(excess, 0)]:
            obsolete.unlink(missing_ok=True)

        return snapshot_path

    def load_all(self) -> list[RecordT]:
        """Load and validate all records from disk; return [] when the file does not exist."""
        if not self.file_path.exists():
            return []
        return self._validate_records_payload(self.file_path.read_bytes(), str(self.file_path))

    def save_all(self, records: Sequence[RecordT | dict[str, Any]]) -> list[RecordT]:
        """Validate all records in memory, rotate backups, and atomically swap the live file."""
        validated: list[RecordT] = []
        for item in records:
            if isinstance(item, self.model_cls):
                validated.append(item)
            elif isinstance(item, BaseModel):
                validated.append(self.model_cls.model_validate(item.model_dump()))
            else:
                validated.append(self.model_cls.model_validate(item))

        self._ensure_unique_ids(validated)
        payload = [record.model_dump() for record in validated]
        # Serialize completely before rotating backups or touching the target directory.
        serialized = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        self._create_backups()
        atomic_write_bytes(self.file_path, serialized)
        return validated

    def next_id(self, records: Sequence[RecordT] | None = None) -> int:
        """Compute a monotonic next primary key without reusing deleted IDs."""
        current = self.load_all() if records is None else list(records)
        if not current:
            return self.min_id
        return max(int(getattr(record, self.id_field)) for record in current) + 1

    def get_by_index(self, index: int) -> RecordT:
        """Fetch a record by non-negative 0-based position."""
        records = self.load_all()
        if index < 0 or index >= len(records):
            raise StoreRecordNotFoundError(
                f"Index {index} out of range (records={len(records)})."
            )
        return records[index]

    def get_by_id(self, record_id: int) -> RecordT:
        """Fetch a record by its primary key."""
        for record in self.load_all():
            if int(getattr(record, self.id_field)) == record_id:
                return record
        raise StoreRecordNotFoundError(f"Record with {self.id_field}={record_id} not found.")

    def append(self, record: RecordT | dict[str, Any]) -> RecordT:
        """Validate and append a new record, auto-assigning a monotonic ID when omitted."""
        records = self.load_all()
        if isinstance(record, self.model_cls):
            candidate = record
        elif isinstance(record, BaseModel):
            data = record.model_dump()
            if data.get(self.id_field) is None:
                data[self.id_field] = self.next_id(records)
            candidate = self.model_cls.model_validate(data)
        else:
            data = dict(record)
            if data.get(self.id_field) is None:
                data[self.id_field] = self.next_id(records)
            candidate = self.model_cls.model_validate(data)

        records.append(candidate)
        self.save_all(records)
        return candidate

    def update_by_index(self, index: int, updates: dict[str, Any]) -> RecordT:
        """Merge field updates at a 0-based index, validate in memory, and save atomically."""
        records = self.load_all()
        if index < 0 or index >= len(records):
            raise StoreRecordNotFoundError(
                f"Index {index} out of range (records={len(records)})."
            )
        merged = {**records[index].model_dump(), **updates}
        updated = self.model_cls.model_validate(merged)
        records[index] = updated
        self.save_all(records)
        return updated

    def update_by_id(self, record_id: int, updates: dict[str, Any]) -> RecordT:
        """Merge field updates by primary key, validate in memory, and save atomically."""
        records = self.load_all()
        for idx, record in enumerate(records):
            if int(getattr(record, self.id_field)) == record_id:
                merged = {**record.model_dump(), **updates}
                updated = self.model_cls.model_validate(merged)
                records[idx] = updated
                self.save_all(records)
                return updated
        raise StoreRecordNotFoundError(f"Record with {self.id_field}={record_id} not found.")

    def delete_by_index(self, index: int) -> RecordT:
        """Remove a record by non-negative 0-based index and persist atomically."""
        records = self.load_all()
        if index < 0 or index >= len(records):
            raise StoreRecordNotFoundError(
                f"Index {index} out of range (records={len(records)})."
            )
        removed = records.pop(index)
        self.save_all(records)
        return removed

    def delete_by_id(self, record_id: int) -> RecordT:
        """Remove a record by primary key and persist atomically."""
        records = self.load_all()
        for idx, record in enumerate(records):
            if int(getattr(record, self.id_field)) == record_id:
                removed = records.pop(idx)
                self.save_all(records)
                return removed
        raise StoreRecordNotFoundError(f"Record with {self.id_field}={record_id} not found.")

    def restore_latest_backup(self, *, consume_snapshot: bool = True) -> list[RecordT]:
        """Validate and atomically restore the newest backup snapshot over the live file."""
        snapshots = self.list_backups()
        used_snapshot = False
        if snapshots:
            source = snapshots[-1]
            used_snapshot = True
        elif self.backup_path.is_file():
            source = self.backup_path
        else:
            raise FileNotFoundError(f"No backup snapshots found for {self.file_path}.")

        backup_bytes = source.read_bytes()
        validated = self._validate_records_payload(backup_bytes, str(source))
        self._ensure_unique_ids(validated)
        atomic_write_bytes(self.file_path, backup_bytes)

        if consume_snapshot and used_snapshot:
            source.unlink(missing_ok=True)
            remaining = self.list_backups()
            if remaining:
                atomic_write_bytes(self.backup_path, remaining[-1].read_bytes())

        return validated


def create_restaurant_store(
    file_path: str | Path,
    *,
    max_backups: int = 5,
    backup_dir: str | Path | None = None,
    backup_path: str | Path | None = None,
) -> AtomicJsonStore[IndexedRestaurant]:
    """Create a typed AtomicJsonStore for IndexedRestaurant records (itemId >= 1000001)."""
    return AtomicJsonStore(
        file_path,
        model_cls=IndexedRestaurant,
        id_field="itemId",
        min_id=1_000_001,
        max_backups=max_backups,
        backup_dir=backup_dir,
        backup_path=backup_path,
    )


def create_recipe_store(
    file_path: str | Path,
    *,
    max_backups: int = 5,
    backup_dir: str | Path | None = None,
    backup_path: str | Path | None = None,
) -> AtomicJsonStore[AugmentedRecipe]:
    """Create a typed AtomicJsonStore for AugmentedRecipe records (id >= 1)."""
    return AtomicJsonStore(
        file_path,
        model_cls=AugmentedRecipe,
        id_field="id",
        min_id=1,
        max_backups=max_backups,
        backup_dir=backup_dir,
        backup_path=backup_path,
    )


def create_review_store(
    file_path: str | Path,
    *,
    max_backups: int = 5,
    backup_dir: str | Path | None = None,
    backup_path: str | Path | None = None,
) -> AtomicJsonStore[AugmentedUserReview]:
    """Create a typed AtomicJsonStore for AugmentedUserReview records (reviewId >= 1)."""
    return AtomicJsonStore(
        file_path,
        model_cls=AugmentedUserReview,
        id_field="reviewId",
        min_id=1,
        max_backups=max_backups,
        backup_dir=backup_dir,
        backup_path=backup_path,
    )
