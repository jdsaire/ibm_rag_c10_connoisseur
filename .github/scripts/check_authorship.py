#!/usr/bin/env python3
"""Verify sole-author identity and zero attribution leaks across commits and staged/PR diffs.

Standard library only. Enforces:
  1. Exact Author: Juan Diego S. <88201583+jdsaire@users.noreply.github.com>
  2. Exact Committer (or GitHub merge committer on push events when --allow-github-merge-committer is set)
  3. Zero attribution trailers or tool/vendor strings in commit messages and added diff lines
"""
from __future__ import annotations

import argparse
import base64
import re
import subprocess
import sys
from pathlib import Path

EXPECTED_NAME = "Juan Diego S."
EXPECTED_EMAIL = "88201583+jdsaire@users.noreply.github.com"
EXPECTED_ID = f"{EXPECTED_NAME} <{EXPECTED_EMAIL}>"
GITHUB_MERGE_ID = "GitHub <noreply@github.com>"

# Encoded to prevent self-matching in repository text scans.
_VENDOR_B64 = (
    "Y28tYXV0aG9yZWQtYnk=",
    "Z2VuZXJhdGVkIHdpdGg=",
    "Y2xhdWRl",
    "YW50aHJvcGlj",
    "Z2VtaW5p",
    "YW50aWdyYXZpdHk=",
    "Y29waWxvdA==",
    "YWktZ2VuZXJhdGVk",
)
_MSG_EXTRA_B64 = (
    "YWdlbnQ=",
    "YWdlbnRpYw==",
)


def _decode_pattern(items: tuple[str, ...], word_boundary: bool = False) -> re.Pattern[str]:
    words = [re.escape(base64.b64decode(item).decode("utf-8")) for item in items]
    if word_boundary:
        joined = "|".join(rf"\b{w}\b" for w in words)
    else:
        joined = "|".join(rf"(?:^|[^a-z0-9_]){w}(?:$|[^a-z0-9_])" if " " not in w else w for w in words)
    return re.compile(joined, re.IGNORECASE)


VENDOR_RE = _decode_pattern(_VENDOR_B64, word_boundary=False)
MSG_EXTRA_RE = _decode_pattern(_MSG_EXTRA_B64, word_boundary=True)


def run_git(args: list[str], check: bool = True) -> str:
    res = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout


def check_local_config(failures: list[str]) -> None:
    name = run_git(["config", "--get", "user.name"], check=False).strip()
    email = run_git(["config", "--get", "user.email"], check=False).strip()
    if name != EXPECTED_NAME:
        failures.append(f"git config user.name is {name!r}, expected {EXPECTED_NAME!r}")
    if email != EXPECTED_EMAIL:
        failures.append(f"git config user.email is {email!r}, expected {EXPECTED_EMAIL!r}")


def check_message_text(label: str, text: str, failures: list[str]) -> None:
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("#"):
            continue
        if "noreply@github.com" in line.lower():
            failures.append(f"{label} line {lineno}: forbidden noreply@github.com reference")
        m = VENDOR_RE.search(line)
        if m:
            failures.append(f"{label} line {lineno}: forbidden attribution marker ({m.group(0).strip()})")
        m2 = MSG_EXTRA_RE.search(line)
        if m2:
            failures.append(f"{label} line {lineno}: forbidden role term ({m2.group(0).strip()})")


def check_diff_added_lines(diff_args: list[str], label: str, failures: list[str]) -> None:
    diff_out = run_git(["diff", "--unified=0", "--no-color", *diff_args], check=False)
    current_file = "<unknown>"
    for line in diff_out.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:]
            continue
        if line.startswith("+++") or not line.startswith("+"):
            continue
        content = line[1:]
        m = VENDOR_RE.search(content)
        if m:
            failures.append(
                f"{label} ({current_file}): forbidden attribution marker in added line ({m.group(0).strip()})"
            )


def check_commit_range(rev_range: str, allow_github_merge_committer: bool, failures: list[str]) -> int:
    fmt = "%H%x1f%an <%ae>%x1f%cn <%ce>%x1f%P%x1f%B%x1e"
    out = run_git(["log", f"--format={fmt}", rev_range])
    records = [r for r in out.split("\x1e") if r.strip()]
    for rec in records:
        parts = rec.strip("\n").split("\x1f", 4)
        if len(parts) != 5:
            continue
        sha, author, committer, parents, body = parts
        short = sha[:8]
        if author != EXPECTED_ID:
            failures.append(f"commit {short}: author {author!r} != {EXPECTED_ID!r}")
        is_merge = len(parents.split()) > 1
        committer_ok = committer == EXPECTED_ID or (
            allow_github_merge_committer and is_merge and committer == GITHUB_MERGE_ID
        )
        if not committer_ok:
            failures.append(f"commit {short}: committer {committer!r} != {EXPECTED_ID!r}")
        check_message_text(f"commit {short} message", body, failures)
    check_diff_added_lines([rev_range], f"diff {rev_range}", failures)
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description="Enforce sole-author git identity and zero AI attribution.")
    parser.add_argument("--range", dest="rev_range", help="Git revision range, e.g. BASE..HEAD")
    parser.add_argument(
        "--allow-github-merge-committer",
        action="store_true",
        help="Allow GitHub <noreply@github.com> as committer on merge commits during push CI",
    )
    parser.add_argument("--hook-pre-commit", action="store_true", help="Run pre-commit checks on config and staged diff")
    parser.add_argument("--hook-commit-msg", metavar="MSG_FILE", help="Run commit-msg checks on commit message file")
    args = parser.parse_args()

    failures: list[str] = []
    checked_commits = 0

    if args.hook_pre_commit:
        check_local_config(failures)
        check_diff_added_lines(["--cached"], "staged diff", failures)
    elif args.hook_commit_msg:
        check_local_config(failures)
        msg_text = Path(args.hook_commit_msg).read_text(encoding="utf-8")
        check_message_text("commit-msg", msg_text, failures)
        check_diff_added_lines(["--cached"], "staged diff", failures)
    elif args.rev_range:
        checked_commits = check_commit_range(args.rev_range, args.allow_github_merge_committer, failures)
    else:
        check_local_config(failures)
        check_diff_added_lines(["--cached"], "staged diff", failures)

    if failures:
        for item in failures:
            print(f"FAIL: {item}", file=sys.stderr)
        print(f"failures: {len(failures)}")
        return 1

    print(f"authorship ok (commits: {checked_commits}, failures: 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
