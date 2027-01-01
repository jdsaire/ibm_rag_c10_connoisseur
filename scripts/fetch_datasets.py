"""Scheme-guarded dataset fetcher and offline manifest verifier for Module 1 raw assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from connoisseur.store import atomic_write_bytes, atomic_write_json

ALLOWED_DATASET_HOSTS = frozenset(
    {"cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud"}
)

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_IMAGES_DIR = Path("data/raw/synthetic_recipe_images")
DEFAULT_MANIFEST_PATH = Path("data/raw/dataset_manifest.json")


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata describing an upstream raw dataset file."""

    name: str
    filename: str
    url: str
    description: str
    expected_sha256_prefix: str | None = None
    extract_zip: bool = False


DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="california_culinary_map",
        filename="California-Culinary-Map.txt",
        url=(
            "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
            "1r_mM6ZPYNxcFv65QkzubA/California-Culinary-Map.txt"
        ),
        description="Unstructured restaurant paragraph dataset (M1-L1).",
    ),
    DatasetSpec(
        name="recipes",
        filename="Recipes.json",
        url=(
            "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
            "hpTjb6liKBLVHQK0UgMi5A/Recipes.json"
        ),
        description="Structured recipe records without image captions (M1-L2).",
    ),
    DatasetSpec(
        name="synthetic_user_reviews",
        filename="Synthetic-User-Reviews.json",
        url=(
            "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
            "fQUs9wQ6aB6ts6fmkD2V2w/Synthetic-User-Reviews.json"
        ),
        description="Synthetic diner reviews linked by itemId >= 1000001 (M1-L2).",
        expected_sha256_prefix="ccf1917579a5",
    ),
    DatasetSpec(
        name="synthetic_recipe_images",
        filename="synthetic-recipe-images.zip",
        url=(
            "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
            "5_Rr6ohviItzucyWk6nkrw/synthetic-recipe-images.zip"
        ),
        description="Archive of recipe food images (M1-L2).",
        extract_zip=True,
    ),
)

PROCESSED_FILENAMES: tuple[str, ...] = (
    "structured_restaurant_data.json",
    "augmented_food_recipe.json",
    "augmented_user_review.json",
)


def validate_dataset_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] = ALLOWED_DATASET_HOSTS,
) -> str:
    """Enforce https:// scheme and explicit host allowlist before fetching remote datasets."""
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme != "https":
        raise ValueError(f"Only https:// dataset URLs are permitted, got {scheme!r}: {url}")
    if not host or host not in {entry.lower() for entry in allowed_hosts}:
        raise ValueError(f"Host {host!r} is not in the dataset allowlist: {url}")
    return url


def compute_sha256(file_path: str | Path) -> str:
    """Compute a lowercase hexadecimal SHA-256 digest in 64 KiB streaming chunks."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while chunk := handle.read(65_536):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract_zip(zip_path: str | Path, extract_dir: str | Path) -> list[Path]:
    """Extract zip members safely while rejecting absolute paths, symlinks, and Zip-Slip."""
    source = Path(zip_path)
    base_dir = Path(extract_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []

    with zipfile.ZipFile(source, "r") as archive:
        for member in archive.infolist():
            member_name = member.filename
            if member_name.endswith("/"):
                continue
            member_path = Path(member_name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe archive entry path rejected: {member_name!r}")

            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symlink archive entry rejected: {member_name!r}")

            destination = (base_dir / member_path).resolve()
            if not destination.is_relative_to(base_dir):
                raise ValueError(f"Archive entry escapes target directory: {member_name!r}")

            payload = archive.read(member)
            atomic_write_bytes(destination, payload)
            extracted.append(destination)

    return extracted


def _default_url_fetcher(url: str, timeout_seconds: float) -> bytes:
    """Download dataset bytes via urllib after validating https:// and host allowlist."""
    validated_url = validate_dataset_url(url)
    request = urllib.request.Request(  # noqa: S310
        validated_url,
        headers={"User-Agent": "connoisseur-companion/0.1"},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
        return bytes(response.read())


def build_offline_manifest(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
) -> dict[str, Any]:
    """Inspect local raw and processed dataset directories without making network calls."""
    raw_root = Path(raw_dir)
    processed_root = Path(processed_dir)

    raw_entries: list[dict[str, Any]] = []
    for spec in DATASET_SPECS:
        path = raw_root / spec.filename
        if path.is_file():
            sha256 = compute_sha256(path)
            prefix_ok = (
                spec.expected_sha256_prefix is None
                or sha256.startswith(spec.expected_sha256_prefix)
            )
            raw_entries.append(
                {
                    "name": spec.name,
                    "filename": spec.filename,
                    "status": "present" if prefix_ok else "checksum_mismatch",
                    "bytes": path.stat().st_size,
                    "sha256": sha256,
                    "expected_sha256_prefix": spec.expected_sha256_prefix,
                }
            )
        else:
            raw_entries.append(
                {
                    "name": spec.name,
                    "filename": spec.filename,
                    "status": "missing",
                    "bytes": 0,
                    "sha256": None,
                    "expected_sha256_prefix": spec.expected_sha256_prefix,
                }
            )

    processed_entries: list[dict[str, Any]] = []
    for filename in PROCESSED_FILENAMES:
        path = processed_root / filename
        if path.is_file():
            processed_entries.append(
                {
                    "filename": filename,
                    "status": "present",
                    "bytes": path.stat().st_size,
                    "sha256": compute_sha256(path),
                }
            )
        else:
            processed_entries.append(
                {
                    "filename": filename,
                    "status": "missing",
                    "bytes": 0,
                    "sha256": None,
                }
            )

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "raw_dir": str(raw_root),
        "processed_dir": str(processed_root),
        "allowed_hosts": sorted(ALLOWED_DATASET_HOSTS),
        "raw_datasets": raw_entries,
        "processed_datasets": processed_entries,
    }


def fetch_all_datasets(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    *,
    images_dir: str | Path = DEFAULT_IMAGES_DIR,
    specs: Sequence[DatasetSpec] = DATASET_SPECS,
    force: bool = False,
    timeout_seconds: float = 30.0,
    allowed_hosts: frozenset[str] = ALLOWED_DATASET_HOSTS,
    url_fetcher: Callable[[str, float], bytes] | None = None,
) -> list[dict[str, Any]]:
    """Fetch allowlisted datasets atomically into raw_dir with SHA-256 and zip safety checks."""
    raw_root = Path(raw_dir)
    raw_root.mkdir(parents=True, exist_ok=True)
    fetcher = url_fetcher or _default_url_fetcher
    results: list[dict[str, Any]] = []

    for spec in specs:
        validate_dataset_url(spec.url, allowed_hosts=allowed_hosts)
        destination = raw_root / spec.filename
        if destination.is_file() and not force:
            sha256 = compute_sha256(destination)
            results.append(
                {
                    "name": spec.name,
                    "filename": spec.filename,
                    "status": "skipped_existing",
                    "bytes": destination.stat().st_size,
                    "sha256": sha256,
                }
            )
            continue

        try:
            payload = fetcher(spec.url, timeout_seconds)
        except urllib.error.HTTPError as exc:
            results.append(
                {
                    "name": spec.name,
                    "filename": spec.filename,
                    "status": "failed",
                    "error": f"HTTP {exc.code}: {exc.reason}",
                }
            )
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            results.append(
                {
                    "name": spec.name,
                    "filename": spec.filename,
                    "status": "failed",
                    "error": str(exc),
                }
            )
            continue

        atomic_write_bytes(destination, payload)
        sha256 = compute_sha256(destination)
        if (
            spec.expected_sha256_prefix is not None
            and not sha256.startswith(spec.expected_sha256_prefix)
        ):
            destination.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for {spec.filename}: got {sha256[:12]}, "
                f"expected prefix {spec.expected_sha256_prefix}"
            )

        extracted_count = 0
        if spec.extract_zip:
            extracted_count = len(safe_extract_zip(destination, images_dir))

        entry: dict[str, Any] = {
            "name": spec.name,
            "filename": spec.filename,
            "status": "downloaded",
            "bytes": len(payload),
            "sha256": sha256,
        }
        if spec.extract_zip:
            entry["extracted_files"] = extracted_count
        results.append(entry)

    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify local raw/processed dataset manifests or fetch allowlisted raw assets."
    )
    parser.add_argument(
        "--offline-manifest",
        action="store_true",
        help="Inspect local directories only without network access (default mode).",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing raw datasets over https:// from the allowlisted host.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing raw files.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Optional path to write manifest JSON atomically.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.fetch:
        outcomes = fetch_all_datasets(args.raw_dir, force=args.force)
        print(json.dumps(outcomes, indent=2))
        failed = [item for item in outcomes if item["status"] == "failed"]
        if args.write_manifest is not None:
            manifest = build_offline_manifest(args.raw_dir, args.processed_dir)
            atomic_write_json(args.write_manifest, manifest)
        return 1 if failed else 0

    manifest = build_offline_manifest(args.raw_dir, args.processed_dir)
    if args.write_manifest is not None:
        atomic_write_json(args.write_manifest, manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
