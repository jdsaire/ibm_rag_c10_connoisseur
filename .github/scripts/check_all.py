#!/usr/bin/env python3
"""Run all local governance, lint, test, and optional packaging checks in one command.

Standard library only. Passes `PYTHONPATH=src` and `CONNOISSEUR_MOCK_LLM=1` to pytest
so offline verification runs reliably even before editable wheel installation.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _has_branch_commits() -> bool:
    check = subprocess.run(
        ["git", "rev-parse", "--verify", "origin/main"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if check.returncode != 0:
        return False
    count = subprocess.run(
        ["git", "rev-list", "--count", "origin/main..HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return count.returncode == 0 and int(count.stdout.strip() or "0") > 0


def _run_step(label: str, cmd: list[str], env: dict[str, str] | None = None) -> bool:
    start = time.monotonic()
    print(f"\n=== {label} ===")
    print(f"$ {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
    elapsed = time.monotonic() - start
    status = "PASS" if res.returncode == 0 else f"FAIL (exit {res.returncode})"
    print(f"--- {label}: {status} ({elapsed:.2f}s)")
    return res.returncode == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run all local verification gates.")
    parser.add_argument(
        "--build",
        action="store_true",
        help="Also run `uv build` wheel/sdist packaging smoke check",
    )
    args = parser.parse_args(argv)

    py = sys.executable
    steps: list[tuple[str, list[str], dict[str, str] | None]] = []

    if _has_branch_commits():
        steps.append(
            (
                "authorship (origin/main..HEAD)",
                [py, ".github/scripts/check_authorship.py", "--range", "origin/main..HEAD"],
                None,
            )
        )
    else:
        steps.append(
            (
                "authorship (local config + staged)",
                [py, ".github/scripts/check_authorship.py", "--hook-pre-commit"],
                None,
            )
        )

    steps.extend(
        [
            ("hygiene", [py, ".github/scripts/check_hygiene.py"], None),
            ("links", [py, ".github/scripts/check_links.py"], None),
            ("release parity", [py, ".github/scripts/check_release.py", "--check"], None),
        ]
    )

    if shutil.which("ruff"):
        steps.append(("ruff lint", ["ruff", "check", "src", "tests", ".github/scripts"], None))
    else:
        print("WARN: ruff not found on PATH; skipping ruff lint")

    pytest_env = os.environ.copy()
    pytest_env["CONNOISSEUR_MOCK_LLM"] = "1"
    existing_pp = pytest_env.get("PYTHONPATH", "")
    pytest_env["PYTHONPATH"] = f"src:{existing_pp}" if existing_pp else "src"
    if shutil.which("pytest"):
        steps.append(("pytest (offline mock)", ["pytest", "-v"], pytest_env))
    else:
        print("WARN: pytest not found on PATH; skipping pytest")

    failed: list[str] = []
    total_start = time.monotonic()
    for label, cmd, env in steps:
        if not _run_step(label, cmd, env):
            failed.append(label)

    total_steps = len(steps)
    if args.build:
        if shutil.which("uv"):
            total_steps += 1
            with tempfile.TemporaryDirectory(prefix="connoisseur-dist-") as out_dir:
                if not _run_step("uv build smoke check", ["uv", "build", "--out-dir", out_dir]):
                    failed.append("uv build smoke check")
        else:
            print("WARN: uv not found on PATH; skipping --build")

    total_elapsed = time.monotonic() - total_start
    print(f"\nSummary: {total_steps - len(failed)}/{total_steps} passed ({total_elapsed:.2f}s)")
    if failed:
        print(f"Failed checks: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
