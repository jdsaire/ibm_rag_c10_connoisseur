"""Shared pytest fixtures for offline Module 1 tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture()
def sample_culinary_map_path() -> Path:
    """Path to the clean 3-restaurant culinary map text fixture."""
    return FIXTURES_DIR / "sample_culinary_map.txt"


@pytest.fixture()
def sample_recipes() -> list[dict]:
    """Loaded synthetic recipes matching the course dataset schema."""
    return json.loads((FIXTURES_DIR / "sample_recipes.json").read_text(encoding="utf-8"))


@pytest.fixture()
def sample_reviews() -> list[dict]:
    """Loaded synthetic user reviews matching the course dataset schema."""
    return json.loads((FIXTURES_DIR / "sample_user_reviews.json").read_text(encoding="utf-8"))


@pytest.fixture()
def recipe_images_dir(tmp_path: Path) -> Path:
    """Create temporary 32x32 PNG recipe images under synthetic_recipe_images/."""
    img_dir = tmp_path / "synthetic_recipe_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for idx, color in [(1, (220, 60, 50)), (2, (40, 170, 140)), (3, (161, 0, 255))]:
        img_path = img_dir / f"recipe{idx}.png"
        Image.new("RGB", (32, 32), color=color).save(img_path, format="PNG")
    return tmp_path


@pytest.fixture()
def png_bytes() -> bytes:
    """Generate small deterministic in-memory PNG bytes for mock HTTP image fetches."""
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=(161, 0, 255)).save(buf, format="PNG")
    return buf.getvalue()
