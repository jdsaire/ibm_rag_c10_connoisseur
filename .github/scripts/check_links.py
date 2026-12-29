#!/usr/bin/env python3
"""Verify every relative link in repository Markdown resolves.

Standard library only. Checks `[text](path)`, `![alt](path)`, and linked badges
`[![alt](img)](target)` outside HTML comments and fenced code blocks.
Skips URLs with a scheme (`https:`, `mailto:`, ...) and same-page `#anchors`.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "ENV",
        "node_modules",
        ".chroma",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "build",
        "dist",
    }
)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
FENCE_RE = re.compile(r"(^|\n)(```+|~~~+)[^\n]*\n.*?\n\2[ \t]*(?=\n|$)", re.DOTALL)
BADGE_LINK_RE = re.compile(
    r"\[!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)"
)
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def _extract_targets(markdown: str) -> list[str]:
    text = COMMENT_RE.sub("", markdown)
    text = FENCE_RE.sub(lambda m: m.group(1), text)
    targets: list[str] = []

    def _consume_badge(match: re.Match[str]) -> str:
        targets.append(match.group(1))
        targets.append(match.group(2))
        return " "

    remainder = BADGE_LINK_RE.sub(_consume_badge, text)
    targets.extend(m.group(1) for m in LINK_RE.finditer(remainder))
    return targets


def main() -> int:
    files = 0
    checked = 0
    broken: list[str] = []

    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if not name.endswith(".md"):
                continue
            full_path = Path(dirpath) / name
            rel = full_path.relative_to(ROOT).as_posix()
            files += 1
            content = full_path.read_text(encoding="utf-8")
            for url in _extract_targets(content):
                if SCHEME_RE.match(url) or url.startswith("#"):
                    continue
                target_part = url.split("#", 1)[0].split("?", 1)[0]
                if not target_part:
                    continue
                checked += 1
                resolved = (full_path.parent / target_part).resolve()
                if not resolved.exists():
                    broken.append(f"{rel}: {url}")

    print(f"{files} Markdown files, {checked} relative links, {len(broken)} broken")
    for item in broken:
        print(f"  broken: {item}")
    print(f"failures: {len(broken)}")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
