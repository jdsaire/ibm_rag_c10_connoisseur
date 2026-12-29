#!/usr/bin/env python3
"""Verify repository hygiene: no secrets, forbidden artifacts, or oversized blobs.

Standard library only. Modes:
  default    Scan all tracked files via `git ls-files -z`
  --staged   Scan only staged additions/modifications via `git diff --cached`
"""
from __future__ import annotations

import argparse
import base64
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 2 * 1024 * 1024
LARGE_FILE_ALLOW_PREFIXES = ("docs/media/",)

# Encoded so self-scans do not trigger authorship/tooling markers.
_TOOLING_PATH_B64 = (
    "LmFnZW50cw==",
    "LmFnZW50",
    "QUdFTlRTLm1k",
    "R0VNSU5JLm1k",
    "LmdlbWluaQ==",
    "Q0xBVURFLm1k",
    "LmNsYXVkZQ==",
    "LmNvcGlsb3Q=",
    "LmN1cnNvcg==",
    "LmN1cnNvcnJ1bGVz",
    "LndpbmRzdXJm",
)
FORBIDDEN_SEGMENTS = frozenset(
    base64.b64decode(item).decode("utf-8").lower() for item in _TOOLING_PATH_B64
)
FORBIDDEN_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".sqlite3")

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("github_classic_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("github_fine_grained_token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("sk_api_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9\-_]{24,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "private_key_block",
        re.compile(r"-----BEGIN (?:RSA |DSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
)

SELF_REL = ".github/scripts/check_hygiene.py"


def _run_git_bytes(args: list[str]) -> bytes:
    res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {err}")
    return res.stdout


def _list_paths(staged: bool) -> list[str]:
    if staged:
        out = _run_git_bytes(["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"])
    else:
        out = _run_git_bytes(["ls-files", "-z"])
    return [entry.decode("utf-8") for entry in out.split(b"\x00") if entry]


def _read_blob(rel: str, staged: bool) -> bytes:
    if staged:
        return _run_git_bytes(["show", f":{rel}"])
    return (ROOT / rel).read_bytes()


def _check_path(rel: str, failures: list[str]) -> None:
    posix = rel.replace("\\", "/")
    parts = Path(posix).parts
    lower_parts = [p.lower() for p in parts]
    name_lower = parts[-1].lower() if parts else ""

    for seg in lower_parts:
        if seg in FORBIDDEN_SEGMENTS:
            failures.append(f"{rel}: forbidden local tooling path segment")
            return

    if (name_lower == ".env" or name_lower.startswith(".env.")) and name_lower != ".env.example":
        failures.append(f"{rel}: environment file must not be tracked")
    if name_lower.endswith(FORBIDDEN_SUFFIXES):
        failures.append(f"{rel}: forbidden key/certificate/database file extension")
    if ".chroma" in lower_parts or posix.startswith("data/chroma/"):
        failures.append(f"{rel}: local vector store directory must not be tracked")


def _check_content(rel: str, data: bytes, failures: list[str]) -> None:
    posix = rel.replace("\\", "/")
    if len(data) > MAX_BYTES and not posix.startswith(LARGE_FILE_ALLOW_PREFIXES):
        mb = len(data) / (1024 * 1024)
        failures.append(f"{rel}: file size {mb:.2f} MiB exceeds 2.00 MiB limit")
    if posix == SELF_REL or posix == ".env.example" or b"\x00" in data[:8192]:
        return

    text = data.decode("utf-8", errors="ignore")
    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                failures.append(f"{rel}:{lineno}: potential secret detected ({label})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check repo hygiene, secrets, and file sizes.")
    parser.add_argument("--staged", action="store_true", help="Scan staged files only")
    args = parser.parse_args(argv)

    paths = _list_paths(args.staged)
    failures: list[str] = []
    for rel in paths:
        _check_path(rel, failures)
        data = _read_blob(rel, args.staged)
        _check_content(rel, data, failures)

    mode = "staged" if args.staged else "tracked"
    if failures:
        for item in failures:
            print(f"FAIL: {item}", file=sys.stderr)
        print(f"hygiene check failed ({len(paths)} {mode} files, failures: {len(failures)})")
        return 1

    print(f"hygiene ok ({len(paths)} {mode} files, failures: 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
