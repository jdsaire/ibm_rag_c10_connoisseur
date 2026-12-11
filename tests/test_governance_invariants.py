"""Repository governance and hard-invariant verification tests."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tracked_files() -> list[Path]:
    output = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True)
    return [REPO_ROOT / line for line in output.splitlines() if line.strip()]


def test_license_and_adr_m1_required_sections_exist() -> None:
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "Copyright 2026 Juan Diego Saire" in license_text

    for adr_name in ("ADR-M1.md", "ADR-M2.md", "ADR-M3.md", "ADR-M4.md"):
        adr_path = REPO_ROOT / "docs" / adr_name
        assert adr_path.is_file(), f"docs/{adr_name} must exist"
        adr_text = adr_path.read_text(encoding="utf-8")
        for heading in (
            "## 1. Rubric Checklist Traceability",
            "## 2. Data and Control Flow Diagram",
            "## 3. Key Architectural Decisions and Trade-Offs",
            "## 4. Failure Modes and Guardrails",
            "## 5. Local Verification Commands",
            "## 6. Enterprise Banking Architecture Talking Points",
        ):
            assert heading in adr_text, f"Missing heading {heading!r} in docs/{adr_name}"


def test_tracked_files_pass_zero_ai_emdash_and_fence_invariants() -> None:
    ai_tokens = (
        "co-" + "authored-by",
        "generated " + "with",
        "cla" + "ude",
        "anth" + "ropic",
        "gem" + "ini",
        "antig" + "ravity",
        "copi" + "lot",
        "ai-" + "generated",
    )
    fenced_words = (
        "fi" + "fa",
        "bc" + "p",
        "credi" + "corp",
        "ya" + "pe",
        "sec" + "ure",
        "sec" + "ured",
        "sec" + "ures",
        "sec" + "urely",
        "safe" + "ly",
        "fa" + "st",
        "fa" + "ster",
        "fa" + "stest",
        "high-" + "performing",
        "seam" + "less",
        "bullet" + "proof",
        "vali" + "dated",
        "engineering " + "lab",
    )
    ai_re = re.compile("|".join(re.escape(tok) for tok in ai_tokens), re.IGNORECASE)
    fence_re = re.compile(
        r"\b(?:" + "|".join(re.escape(word) for word in fenced_words) + r")\b",
        re.IGNORECASE,
    )

    for path in _tracked_files():
        if not path.is_file():
            continue
        if path.suffix.lower() in {".webp", ".png", ".jpg", ".jpeg", ".ico", ".gif"}:
            continue
        content = path.read_text(encoding="utf-8")
        assert "\u2014" not in content, f"Em-dash found in {path.relative_to(REPO_ROOT)}"
        assert not ai_re.search(content), f"AI token found in {path.relative_to(REPO_ROOT)}"
        if path.name != "LICENSE":
            match = fence_re.search(content)
            assert match is None, (
                f"Fenced word {match.group(0)!r} found in {path.relative_to(REPO_ROOT)}"
            )


def test_preview_media_assets_exist_and_stay_under_250kb() -> None:
    for filename in ("preview-desktop.webp", "preview-mobile.webp"):
        media_path = REPO_ROOT / "docs" / "media" / filename
        assert media_path.is_file(), f"docs/media/{filename} must exist"
        size_bytes = media_path.stat().st_size
        assert 0 < size_bytes < 250 * 1024, (
            f"docs/media/{filename} must be under 250 KB (got {size_bytes} bytes)"
        )
