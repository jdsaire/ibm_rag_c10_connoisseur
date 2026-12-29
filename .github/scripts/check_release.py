#!/usr/bin/env python3
"""Verify SemVer parity, bump versions atomically, and render release notes.

Standard library only (Python 3.11+ `tomllib`). Enforces 4-way parity across:
  1. pyproject.toml `[project].version`
  2. src/connoisseur/__init__.py `__version__`
  3. CHANGELOG.md top row `Version` cell (`vX.Y.Z` or `vX.Y.Z-prerelease`)
  4. README.md Shields version badge (`--` escaped for pre-release hyphens)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = ROOT / "pyproject.toml"
INIT_FILE = ROOT / "src/connoisseur/__init__.py"
CHANGELOG = ROOT / "CHANGELOG.md"
README = ROOT / "README.md"
REPO_BLOB = "https://github.com/jdsaire/ibm_rag_c10_connoisseur/blob/main/"

SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$")
TOML_VER_RE = re.compile(r'(?m)^(version\s*=\s*")([^"]+)(")')
INIT_VER_RE = re.compile(r'(?m)^(__version__\s*=\s*["\'])([^"\']+)(["\'])')
BADGE_RE = re.compile(
    r"(\[!\[Version\]\(https://img\.shields\.io/badge/version-v)"
    r"([0-9]+\.[0-9]+\.[0-9]+(?:--[0-9A-Za-z.]+)*)"
    r"(-[0-9A-Za-z]+)?(\)\])"
)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _shields_escape(version: str) -> str:
    return version.replace("-", "--")


def _normalize_ver(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("v"):
        cleaned = cleaned[1:]
    if not SEMVER_RE.match(cleaned):
        raise ValueError(f"invalid SemVer version: {raw!r}")
    return cleaned


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def read_pyproject_version() -> str:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    ver = data.get("project", {}).get("version")
    if not isinstance(ver, str) or not ver.strip():
        raise RuntimeError("pyproject.toml missing [project].version")
    return ver.strip()


def read_init_version() -> str | None:
    text = INIT_FILE.read_text(encoding="utf-8")
    match = INIT_VER_RE.search(text)
    return match.group(2).strip() if match else None


def read_readme_badge_version() -> str | None:
    text = README.read_text(encoding="utf-8")
    match = BADGE_RE.search(text)
    return match.group(2).replace("--", "-") if match else None


def _split_md_row(line: str) -> list[str] | None:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return None
    parts = re.split(r"(?<!\\)\|", stripped[1:-1])
    if len(parts) != 5:
        return None
    return [p.strip().replace(r"\|", "|") for p in parts]


def parse_changelog_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in CHANGELOG.read_text(encoding="utf-8").splitlines():
        cols = _split_md_row(line)
        if not cols:
            continue
        pr_cell, issue_cell, version_cell, merged_cell, summary = cols
        ver_match = re.match(r"^`v([^`\s]+)`$", version_cell)
        if not ver_match:
            continue
        rows.append(
            {
                "pr": pr_cell,
                "issue": issue_cell,
                "version": ver_match.group(1),
                "merged": merged_cell,
                "summary": summary,
            }
        )
    return rows


def absolutize_links(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "#")):
            return match.group(0)
        return f"[{label}]({REPO_BLOB}{target.removeprefix('./')})"

    return MD_LINK_RE.sub(_repl, text)


def run_check() -> int:
    failures: list[str] = []
    try:
        canonical = read_pyproject_version()
    except (RuntimeError, tomllib.TOMLDecodeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print("failures: 1")
        return 1

    if not SEMVER_RE.match(canonical):
        failures.append(f"pyproject.toml version {canonical!r} is not valid SemVer")

    init_ver = read_init_version()
    if init_ver is None:
        failures.append("src/connoisseur/__init__.py missing __version__ assignment")
    elif init_ver != canonical:
        failures.append(f"src/connoisseur/__init__.py __version__={init_ver!r} != {canonical!r}")

    badge_ver = read_readme_badge_version()
    if badge_ver is None:
        failures.append("README.md missing Shields version badge")
    elif badge_ver != canonical:
        failures.append(f"README.md version badge {badge_ver!r} != {canonical!r}")

    rows = parse_changelog_rows()
    if not rows:
        failures.append("CHANGELOG.md contains no valid release table rows")
    elif rows[0]["version"] != canonical:
        failures.append(f"CHANGELOG.md top row version {rows[0]['version']!r} != {canonical!r}")

    if failures:
        for item in failures:
            print(f"FAIL: {item}", file=sys.stderr)
        print(f"failures: {len(failures)}")
        return 1

    print(
        f"release ok (version: v{canonical}, init: v{init_ver}, "
        f"badge: v{badge_ver}, changelog_top: v{rows[0]['version']}, failures: 0)"
    )
    return 0


def run_bump(raw_target: str) -> int:
    target = _normalize_ver(raw_target)
    pyproject_text = PYPROJECT.read_text(encoding="utf-8")
    init_text = INIT_FILE.read_text(encoding="utf-8")
    readme_text = README.read_text(encoding="utf-8")

    new_pyproject, n_toml = TOML_VER_RE.subn(rf"\g<1>{target}\g<3>", pyproject_text, count=1)
    if n_toml != 1:
        raise RuntimeError("could not update [project].version in pyproject.toml")

    new_init, n_init = INIT_VER_RE.subn(rf"\g<1>{target}\g<3>", init_text, count=1)
    if n_init != 1:
        raise RuntimeError("could not update __version__ in src/connoisseur/__init__.py")

    escaped = _shields_escape(target)
    new_readme, n_badge = BADGE_RE.subn(rf"\g<1>{escaped}\g<3>\g<4>", readme_text, count=1)
    if n_badge != 1:
        raise RuntimeError("could not update Shields version badge in README.md")

    _atomic_write(PYPROJECT, new_pyproject)
    _atomic_write(INIT_FILE, new_init)
    _atomic_write(README, new_readme)
    print(f"bumped pyproject.toml, src/connoisseur/__init__.py, and README.md badge to v{target}")
    print("next: prepend or update the top CHANGELOG.md row before running --check")
    return 0


def build_title(version: str) -> str:
    return f"Release v{version}"


def build_notes(version: str) -> str:
    rows = [row for row in parse_changelog_rows() if row["version"] == version]
    if not rows:
        raise RuntimeError(f"CHANGELOG.md has no rows for v{version}")
    lines = [f"Highlights for `v{version}`:", ""]
    for row in rows:
        pr_label = row["pr"] if row["pr"] != "-" else "Baseline"
        issue_label = f", Issue {row['issue']}" if row["issue"] != "-" else ""
        lines.append(f"- **{pr_label}{issue_label}:** {absolutize_links(row['summary'])}")
    lines.append("")
    lines.append(f"Full ledger in [`CHANGELOG.md`]({REPO_BLOB}CHANGELOG.md).")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SemVer parity check and release manager.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Verify 4-way SemVer parity")
    group.add_argument("--version", action="store_true", help="Print canonical vX.Y.Z version")
    group.add_argument(
        "--is-prerelease",
        action="store_true",
        help="Print 'true' if canonical version has a pre-release suffix",
    )
    group.add_argument("--bump", metavar="X.Y.Z", help="Atomically bump version files")
    group.add_argument("--title", action="store_true", help="Print GitHub Release title")
    group.add_argument("--notes", action="store_true", help="Print GitHub Release notes")
    parser.add_argument("--out", help="Write --notes output to a file path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.bump:
            return run_bump(args.bump)
        canonical = read_pyproject_version()
        if args.version:
            print(f"v{canonical}")
            return 0
        if args.is_prerelease:
            match = SEMVER_RE.match(canonical)
            print("true" if match and match.group(4) else "false")
            return 0
        if args.title:
            print(build_title(canonical))
            return 0
        if args.notes:
            notes = build_notes(canonical)
            if args.out:
                Path(args.out).write_text(notes, encoding="utf-8")
            else:
                print(notes, end="")
            return 0
        return run_check()
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print("failures: 1")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
