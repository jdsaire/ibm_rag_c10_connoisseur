#!/usr/bin/env python3
"""Validate and create pull requests with explicit GitHub issue declarations.

Standard library only. Prevents silent auto-close omissions (e.g. closing keywords
wrapped in inline code backticks, `Partial` instead of `Closes`, or multi-issue
shorthand like `Closes #1, #2` that GitHub does not link).

Modes:
  --check --body-file PATH   Validate a PR description Markdown file locally
  --check --body TEXT        Validate a PR description string locally
  --verify-pr NUMBER         Validate a PR body on GitHub AND cross-check
                             GraphQL `closingIssuesReferences`
  --create [...]             Build a validated PR body from explicit flags,
                             run `gh pr create`, and verify `closingIssuesReferences`

Required `- Issue:` line contract (plain text, outside code blocks and backticks):
  - Full close:   - Issue: Closes #1
  - Multi-close:  - Issue: Closes #1, Closes #2
  - Partial/ref:  - Issue: Partial #1 (Lesson 1 only)
  - Mixed:        - Issue: Closes #1, Partial #2 (docs only)
  - No issue:     - Issue: None (S0.5 governance hardening only)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

CLOSE_KEYWORDS = (
    "closes", "close", "closed", "fixes", "fix", "fixed", "resolves", "resolve", "resolved",
)
REF_KEYWORDS = ("partial", "refs", "ref", "related", "follow-up")
ALL_KW_RE = "|".join(CLOSE_KEYWORDS)
REF_KW_RE = "|".join(REF_KEYWORDS)

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
FENCED_CODE_RE = re.compile(r"(^|\n)(```+|~~~+)[^\n]*\n.*?\n\2[ \t]*(?=\n|$)", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

ISSUE_LINE_RE = re.compile(r"^\s*[-*]\s+Issue:\s*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)
PLACEHOLDER_RE = re.compile(rf"\b(?:{ALL_KW_RE}|{REF_KW_RE})\s+#(?!\d)", re.IGNORECASE)
SHORTHAND_MULTI_RE = re.compile(
    rf"\b(?:{ALL_KW_RE})\s+#\d+(?:\s*[,;/]\s*|\s+and\s+|\s*[-–—]\s*)#\d+",
    re.IGNORECASE,
)
TRAPPED_CLOSE_RE = re.compile(rf"\b(?:{ALL_KW_RE})\s+#(\d+)\b", re.IGNORECASE)
TRAPPED_PARTIAL_RE = re.compile(rf"\b(?:{REF_KW_RE})\s+#(\d+)\b", re.IGNORECASE)
SPLIT_BACKTICK_CLOSE_RE = re.compile(rf"\b({ALL_KW_RE})\s+`#(\d+)`", re.IGNORECASE)
SPLIT_BACKTICK_PARTIAL_RE = re.compile(rf"\b({REF_KW_RE})\s+`#(\d+)`", re.IGNORECASE)

ENTRY_CLOSE_RE = re.compile(rf"^(?:{ALL_KW_RE})\s+#(\d+)(?:\s*\(([^)]+)\))?$", re.IGNORECASE)
ENTRY_REF_RE = re.compile(rf"^(?:{REF_KW_RE})\s+#(\d+)(?:\s*\(([^)]+)\))?$", re.IGNORECASE)
ENTRY_NONE_RE = re.compile(r"^none\s*\(([^)]+)\)$", re.IGNORECASE)

PROSE_CLOSE_RE = re.compile(rf"\b(?:{ALL_KW_RE})\s+#(\d+)\b", re.IGNORECASE)
PROSE_PARTIAL_RE = re.compile(r"\bpartial\s+#(\d+)\b", re.IGNORECASE)

DEFAULT_TEMPLATE = Path(".github/pull_request_template.md")
GRAPHQL_QUERY = """
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      number
      title
      url
      isDraft
      baseRefName
      body
      closingIssuesReferences(first: 50) {
        nodes {
          number
          state
          repository { nameWithOwner }
        }
      }
    }
  }
}
"""


@dataclass
class ValidationResult:
    closes: list[int] = field(default_factory=list)
    refs: list[int] = field(default_factory=list)
    none_reason: str | None = None
    issue_line: str | None = None
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def _strip_comments(text: str) -> str:
    return HTML_COMMENT_RE.sub("", text)


def _strip_code(text: str) -> str:
    without_fences = FENCED_CODE_RE.sub(lambda m: m.group(1), text)
    return INLINE_CODE_RE.sub("", without_fences)


def _split_entries(raw: str) -> list[str]:
    """Split on ',' or ';' outside parentheses."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in (",", ";") and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _unique_preserve(items: list[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for n in items:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def validate_pr_body(body: str) -> ValidationResult:
    result = ValidationResult()
    cleaned = _strip_comments(body or "")

    # 1. Collect keywords trapped in fenced code blocks or inline code backticks.
    #    Classified after parsing `- Issue:` so redundant backticked echoes in
    #    prose warn instead of failing when `- Issue:` already declares them.
    trapped_close: list[tuple[int, str]] = []
    trapped_partial: list[tuple[int, str]] = []

    for fence_match in FENCED_CODE_RE.finditer(cleaned):
        block = fence_match.group(0)
        for m in TRAPPED_CLOSE_RE.finditer(block):
            trapped_close.append(
                (
                    int(m.group(1)),
                    f"closing keyword for #{m.group(1)} is inside a fenced code block "
                    "(GitHub ignores keywords inside code)",
                )
            )
        for m in TRAPPED_PARTIAL_RE.finditer(block):
            if m.group(0).lower().startswith("partial"):
                trapped_partial.append(
                    (
                        int(m.group(1)),
                        f"partial reference for #{m.group(1)} is inside a fenced code block; "
                        "declare it in plain text on the '- Issue:' line",
                    )
                )

    no_fences = FENCED_CODE_RE.sub(lambda m: m.group(1), cleaned)
    for inline_match in INLINE_CODE_RE.finditer(no_fences):
        span = inline_match.group(1)
        for m in TRAPPED_CLOSE_RE.finditer(span):
            trapped_close.append(
                (
                    int(m.group(1)),
                    f"closing keyword `{m.group(0)}` is wrapped in inline code backticks "
                    f"(GitHub will not auto-close #{m.group(1)}; remove the backticks)",
                )
            )
        for m in TRAPPED_PARTIAL_RE.finditer(span):
            if m.group(0).lower().startswith("partial"):
                trapped_partial.append(
                    (
                        int(m.group(1)),
                        f"`{m.group(0)}` is wrapped in inline code backticks; "
                        "declare it in plain text on the '- Issue:' line",
                    )
                )

    for m in SPLIT_BACKTICK_CLOSE_RE.finditer(no_fences):
        kw = m.group(1)
        num = int(m.group(2))
        # Past-tense changelog phrases like "closed `#12`" in prose are not closing directives.
        if kw.lower() in ("closed", "fixed", "resolved"):
            continue
        trapped_close.append(
            (
                num,
                f"'{kw} `#{num}`' wraps the issue number in backticks "
                f"(GitHub will not auto-close #{num}; write '{kw} #{num}')",
            )
        )
    for m in SPLIT_BACKTICK_PARTIAL_RE.finditer(no_fences):
        if m.group(1).lower() == "partial":
            num = int(m.group(2))
            trapped_partial.append(
                (
                    num,
                    f"'{m.group(1)} `#{num}`' wraps the issue number in backticks; "
                    f"write 'Partial #{num}' in plain text on the '- Issue:' line",
                )
            )

    def _emit_traps(declared_closes: set[int], declared_refs: set[int]) -> None:
        for num, msg in trapped_close:
            if num in declared_closes:
                result.warnings.append(f"{msg} (already declared in plain text on '- Issue:')")
            else:
                result.failures.append(msg)
        for num, msg in trapped_partial:
            if num in declared_refs or num in declared_closes:
                result.warnings.append(f"{msg} (already declared in plain text on '- Issue:')")
            else:
                result.failures.append(msg)

    # 2. Validate plain-text body (outside code blocks & inline code).
    plain = _strip_code(cleaned)

    for m in PLACEHOLDER_RE.finditer(plain):
        token = m.group(0).strip()
        result.failures.append(
            f"unfilled issue placeholder '{token}' (specify an issue number or 'None (reason)')"
        )

    for m in SHORTHAND_MULTI_RE.finditer(plain):
        result.failures.append(
            f"multi-issue shorthand '{m.group(0)}' does not link every issue on GitHub; "
            "repeat the keyword per issue (e.g. 'Closes #1, Closes #2')"
        )

    issue_lines = ISSUE_LINE_RE.findall(plain)
    if len(issue_lines) == 0:
        _emit_traps(set(), set())
        result.failures.append(
            "missing required '- Issue:' line in plain text "
            "(examples: '- Issue: Closes #1', '- Issue: Partial #1 (Lesson 1)', "
            "'- Issue: None (release bump only)')"
        )
        return result
    if len(issue_lines) > 1:
        _emit_traps(set(), set())
        result.failures.append(
            f"found {len(issue_lines)} '- Issue:' lines; keep exactly one single source of truth"
        )
        return result

    raw_line = issue_lines[0].strip()
    result.issue_line = raw_line
    if not raw_line:
        _emit_traps(set(), set())
        result.failures.append(
            "'- Issue:' line is empty (use 'Closes #N', 'Partial #N (note)', or 'None (reason)')"
        )
        return result

    # 3. Parse every entry on the `- Issue:` line strictly.
    entries = _split_entries(raw_line)
    closes: list[int] = []
    refs: list[int] = []
    none_reasons: list[str] = []

    for entry in entries:
        if m := ENTRY_CLOSE_RE.match(entry):
            closes.append(int(m.group(1)))
        elif m := ENTRY_REF_RE.match(entry):
            refs.append(int(m.group(1)))
        elif m := ENTRY_NONE_RE.match(entry):
            reason = m.group(1).strip()
            if not reason:
                result.failures.append(
                    "'- Issue: None ()' requires a non-empty reason in parentheses"
                )
            else:
                none_reasons.append(reason)
        else:
            result.failures.append(
                f"invalid '- Issue:' entry {entry!r}; expected 'Closes #N', "
                "'Partial #N (note)', 'Refs #N', or 'None (reason)'"
            )

    if none_reasons and (closes or refs):
        result.failures.append(
            "cannot combine 'None (...)' with issue references on the '- Issue:' line"
        )
    if len(none_reasons) > 1:
        result.failures.append("provide a single 'None (reason)' entry")

    closes = _unique_preserve(closes)
    refs = _unique_preserve(refs)
    overlap = sorted(set(closes) & set(refs))
    if overlap:
        joined = ", ".join(f"#{n}" for n in overlap)
        result.failures.append(
            f"contradictory '- Issue:' declaration: {joined} listed as both closing and partial/ref"
        )

    result.closes = closes
    result.refs = refs
    result.none_reason = none_reasons[0] if none_reasons else None

    if not result.failures and not closes and not refs and not result.none_reason:
        result.failures.append("'- Issue:' must declare at least one issue or 'None (reason)'")

    close_set = set(closes)
    ref_set = set(refs)
    _emit_traps(close_set, ref_set)

    # 4. Ensure body prose does not sneak in undeclared Closes/Partial references.
    body_without_issue_line = ISSUE_LINE_RE.sub("", plain)

    for m in PROSE_CLOSE_RE.finditer(body_without_issue_line):
        num = int(m.group(1))
        if num not in close_set:
            result.failures.append(
                f"body contains '{m.group(0)}' outside '- Issue:', "
                f"but #{num} is not declared as closing there"
            )

    for m in PROSE_PARTIAL_RE.finditer(body_without_issue_line):
        num = int(m.group(1))
        if num not in ref_set and num not in close_set:
            result.failures.append(
                f"body contains '{m.group(0)}' outside '- Issue:', "
                f"but #{num} is not listed on the '- Issue:' line"
            )

    return result


def _detect_repo() -> str:
    env_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if env_repo:
        return env_repo
    res = subprocess.run(
        ["gh", "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    raise RuntimeError("could not detect repository; pass --repo OWNER/REPO")


def _fetch_pr_graphql(repo: str, pr_number: int) -> dict:
    if "/" not in repo:
        raise ValueError(f"invalid repo format {repo!r}; expected OWNER/REPO")
    owner, name = repo.split("/", 1)

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        payload = json.dumps(
            {
                "query": GRAPHQL_QUERY,
                "variables": {"owner": owner, "repo": name, "number": pr_number},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.github.com/graphql",
            data=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "connoisseur-pr-issues",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"GitHub GraphQL HTTP {exc.code}: {detail}") from exc
    else:
        res = subprocess.run(
            [
                "gh",
                "api",
                "graphql",
                "-f",
                f"query={GRAPHQL_QUERY}",
                "-F",
                f"owner={owner}",
                "-F",
                f"repo={name}",
                "-F",
                f"number={pr_number}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"gh api graphql failed: {res.stderr.strip() or res.stdout.strip()}")
        data = json.loads(res.stdout)

    if data.get("errors"):
        raise RuntimeError(f"GitHub GraphQL errors: {json.dumps(data['errors'])}")
    pr = ((data.get("data") or {}).get("repository") or {}).get("pullRequest")
    if not pr:
        raise RuntimeError(f"pull request #{pr_number} not found in {repo}")
    return pr


def verify_pr_remote(repo: str, pr_number: int) -> tuple[ValidationResult, dict]:
    pr = _fetch_pr_graphql(repo, pr_number)
    result = validate_pr_body(pr.get("body") or "")

    nodes = ((pr.get("closingIssuesReferences") or {}).get("nodes")) or []
    same_repo_nodes = [
        node
        for node in nodes
        if ((node.get("repository") or {}).get("nameWithOwner") or "").lower() == repo.lower()
    ]
    linked_map = {int(node["number"]): node.get("state", "UNKNOWN") for node in same_repo_nodes}
    linked_nums = sorted(linked_map.keys())
    declared_nums = sorted(result.closes)

    missing_links = sorted(set(declared_nums) - set(linked_nums))
    extra_links = sorted(set(linked_nums) - set(declared_nums))

    if missing_links:
        joined = ", ".join(f"#{n}" for n in missing_links)
        base = pr.get("baseRefName", "unknown")
        result.failures.append(
            f"declared closing issue(s) {joined} are NOT in GitHub closingIssuesReferences "
            f"(base branch: {base}; linked: {linked_nums or 'none'})"
        )
    if extra_links:
        joined = ", ".join(f"#{n}" for n in extra_links)
        result.failures.append(
            f"GitHub closingIssuesReferences includes undeclared issue(s) {joined}; "
            "add them explicitly as 'Closes #N' on the '- Issue:' line"
        )

    for num in declared_nums:
        if linked_map.get(num) == "CLOSED":
            result.warnings.append(f"declared closing issue #{num} is already CLOSED")

    pr["_linked_closing_numbers"] = linked_nums
    return result, pr


def _write_step_summary(result: ValidationResult, repo: str | None, pr: dict | None) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path:
        return
    status = "PASS" if result.ok else "FAIL"
    closes_txt = ", ".join(f"`#{n}`" for n in result.closes) or "—"
    refs_txt = ", ".join(f"`#{n}`" for n in result.refs) or "—"
    none_txt = result.none_reason or "—"
    linked_txt = "—"
    header = "PR Issue Link Check"
    if pr is not None:
        header = f"PR Issue Link Check — #{pr['number']}"
        linked = pr.get("_linked_closing_numbers") or []
        linked_txt = ", ".join(f"`#{n}`" for n in linked) or "none"

    lines = [
        f"### {header}: **{status}**",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Repository | `{repo or 'local'}` |",
        f"| `- Issue:` line | `{result.issue_line or 'missing'}` |",
        f"| Declared closing | {closes_txt} |",
        f"| Declared partial / refs | {refs_txt} |",
        f"| No-issue reason | {none_txt} |",
        f"| GitHub `closingIssuesReferences` | {linked_txt} |",
        "",
    ]
    if result.warnings:
        lines.append("**Warnings:**")
        lines.extend(f"- {w}" for w in result.warnings)
        lines.append("")
    if result.failures:
        lines.append("**Failures:**")
        lines.extend(f"- {f}" for f in result.failures)
        lines.append("")
        lines.append("**Valid formats:**")
        lines.append("```markdown")
        lines.append("- Issue: Closes #1")
        lines.append("- Issue: Closes #1, Closes #2")
        lines.append("- Issue: Partial #1 (Lesson 1 only)")
        lines.append("- Issue: None (release version bump only)")
        lines.append("```")

    Path(summary_path).open("a", encoding="utf-8").write("\n".join(lines) + "\n")


def _print_result(result: ValidationResult, label: str, linked: list[int] | None = None) -> None:
    print(f"pr-issues ({label}):")
    print(f"  closes: {', '.join(f'#{n}' for n in result.closes) or 'none'}")
    print(f"  refs:   {', '.join(f'#{n}' for n in result.refs) or 'none'}")
    if result.none_reason:
        print(f"  none:   {result.none_reason}")
    if linked is not None:
        print(f"  github closingIssuesReferences: {', '.join(f'#{n}' for n in linked) or 'none'}")
    for w in result.warnings:
        print(f"  warning: {w}")
    for f in result.failures:
        print(f"  FAIL: {f}")
    print(f"failures: {len(result.failures)}")


def _parse_issue_numbers(values: list[str] | None) -> list[int]:
    if not values:
        return []
    nums: list[int] = []
    for raw in values:
        for token in re.split(r"[,\s]+", raw.strip()):
            if not token:
                continue
            token = token.lstrip("#")
            if not token.isdigit():
                raise ValueError(f"invalid issue number {token!r}")
            nums.append(int(token))
    return _unique_preserve(nums)


def _build_issue_line(
    closes: list[int],
    partials: list[int],
    refs: list[int],
    no_issue: str | None,
    note: str | None,
) -> str:
    if no_issue:
        reason = no_issue.strip()
        if not reason:
            raise ValueError("--no-issue requires a non-empty reason")
        return f"None ({reason})"

    parts: list[str] = [f"Closes #{n}" for n in closes]
    note_suffix = f" ({note.strip()})" if note and note.strip() else ""
    parts.extend(f"Partial #{n}{note_suffix}" for n in partials)
    parts.extend(f"Refs #{n}" for n in refs)
    if not parts:
        raise ValueError("specify at least one of --closes, --partial, --refs, or --no-issue")
    return ", ".join(parts)


def _apply_issue_line(body: str, issue_value: str) -> str:
    replacement = f"- Issue: {issue_value}"
    # Replace only the first non-commented, non-fenced `- Issue:` line if present.
    lines = body.splitlines()
    in_fence = False
    replaced = False
    out: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence and not replaced and re.match(r"^\s*[-*]\s+Issue:\s*", line, re.IGNORECASE):
            out.append(replacement)
            replaced = True
            continue
        out.append(line)

    if replaced:
        return "\n".join(out) + ("\n" if body.endswith("\n") else "")

    header = f"## Linked Issue & Target Release\n\n{replacement}\n"
    if body.strip():
        return f"{body.rstrip()}\n\n{header}"
    return header


def _cmd_create(args: argparse.Namespace) -> int:
    closes = _parse_issue_numbers(args.closes)
    partials = _parse_issue_numbers(args.partial)
    refs = _parse_issue_numbers(args.refs)
    no_issue = args.no_issue.strip() if args.no_issue is not None else None

    if no_issue is not None and (closes or partials or refs):
        print(
            "error: --no-issue cannot be combined with --closes, --partial, or --refs",
            file=sys.stderr,
        )
        return 1
    if not no_issue and not closes and not partials and not refs:
        print(
            "error: pass at least one of --closes N, --partial N, --refs N, or --no-issue REASON",
            file=sys.stderr,
        )
        return 1

    if args.body_file:
        body_raw = Path(args.body_file).read_text(encoding="utf-8")
    elif args.body is not None:
        body_raw = args.body
    elif DEFAULT_TEMPLATE.is_file():
        body_raw = DEFAULT_TEMPLATE.read_text(encoding="utf-8")
    else:
        body_raw = ""

    issue_value = _build_issue_line(closes, partials, refs, no_issue, args.note)
    final_body = _apply_issue_line(body_raw, issue_value)

    validation = validate_pr_body(final_body)
    if not validation.ok:
        _print_result(validation, "create preflight")
        return 1

    if args.dry_run:
        _print_result(validation, "dry-run")
        print("--- generated body ---")
        print(final_body, end="" if final_body.endswith("\n") else "\n")
        return 0

    if not args.title:
        print("error: --title is required when creating a PR (unless --dry-run)", file=sys.stderr)
        return 1

    repo = args.repo or _detect_repo()
    cmd = [
        "gh",
        "pr",
        "create",
        "--repo",
        repo,
        "--base",
        args.base,
        "--title",
        args.title,
        "--body",
        final_body,
    ]
    if args.head:
        cmd.extend(["--head", args.head])
    if args.draft:
        cmd.append("--draft")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(proc.stderr.strip() or proc.stdout.strip(), file=sys.stderr)
        return proc.returncode

    pr_url = proc.stdout.strip().splitlines()[-1]
    print(pr_url)

    m = re.search(r"/pull/(\d+)\b", pr_url)
    if not m:
        print(
            "warning: could not parse PR number from gh output for GraphQL verification",
            file=sys.stderr,
        )
        return 0

    pr_number = int(m.group(1))
    remote_result, pr = verify_pr_remote(repo, pr_number)
    _print_result(remote_result, f"{repo}#{pr_number}", linked=pr.get("_linked_closing_numbers"))
    return 0 if remote_result.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and create PRs with explicit GitHub issue declarations."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="Validate a PR body string or file locally"
    )
    mode.add_argument(
        "--verify-pr",
        type=int,
        metavar="NUMBER",
        help="Validate a GitHub PR body and cross-check GraphQL closingIssuesReferences",
    )
    mode.add_argument(
        "--create", action="store_true", help="Create a validated PR via gh pr create"
    )

    parser.add_argument("--body-file", help="Path to Markdown PR body file")
    parser.add_argument("--body", help="Markdown PR body string")
    parser.add_argument("--repo", help="GitHub repository in OWNER/REPO format")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Append Markdown report to $GITHUB_STEP_SUMMARY",
    )

    # --create options
    parser.add_argument(
        "--closes", nargs="+", help="Issue number(s) closed on merge (e.g. 1 or 1 2)"
    )
    parser.add_argument(
        "--partial",
        nargs="+",
        help="Issue number(s) partially addressed (not auto-closed)",
    )
    parser.add_argument(
        "--refs", nargs="+", help="Related issue number(s) referenced (not auto-closed)"
    )
    parser.add_argument("--note", help="Short note appended to --partial entries")
    parser.add_argument("--no-issue", help="Reason when PR does not close or reference any issue")
    parser.add_argument("--title", help="Pull request title (for --create)")
    parser.add_argument("--base", default="main", help="Base branch (default: main)")
    parser.add_argument("--head", help="Head branch (optional)")
    parser.add_argument("--draft", action="store_true", help="Open PR as draft")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print and validate PR body without calling gh",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.check:
            if args.body_file:
                body = Path(args.body_file).read_text(encoding="utf-8")
                label = args.body_file
            elif args.body is not None:
                body = args.body
                label = "inline"
            else:
                body = sys.stdin.read()
                label = "stdin"
            result = validate_pr_body(body)
            _print_result(result, label)
            if args.summary:
                _write_step_summary(result, args.repo, None)
            return 0 if result.ok else 1

        if args.verify_pr is not None:
            repo = args.repo or _detect_repo()
            result, pr = verify_pr_remote(repo, args.verify_pr)
            _print_result(
                result, f"{repo}#{args.verify_pr}", linked=pr.get("_linked_closing_numbers")
            )
            if args.summary:
                _write_step_summary(result, repo, pr)
            return 0 if result.ok else 1

        return _cmd_create(args)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("failures: 1")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
