# .github/

Repository templates, local hooks, governance scripts, Dependabot rules, and CI/CD workflows.

| Path | Purpose |
|---|---|
| [`INDEX.md`](INDEX.md) | Directory map for `.github/` governance and automation |
| [`dependabot.yml`](dependabot.yml) | Weekly grouped dependency updates for `github-actions` and `pip` |
| [`ISSUE_TEMPLATE/user-story.md`](ISSUE_TEMPLATE/user-story.md) | Agile user story and fenced Gherkin acceptance-criteria template |
| [`pull_request_template.md`](pull_request_template.md) | Plain-text `- Issue:` contract (`Closes #N` / `None (reason)`), target SemVer, verification gates, and authorship check |
| [`hooks/pre-commit`](hooks/pre-commit) · [`hooks/commit-msg`](hooks/commit-msg) | Local git hooks enforcing sole-author identity, zero attribution leaks, and staged hygiene (`git config core.hooksPath .github/hooks`) |
| [`scripts/check_authorship.py`](scripts/check_authorship.py) | Stdlib sole-author identity and attribution guard run by local hooks and CI |
| [`scripts/check_hygiene.py`](scripts/check_hygiene.py) | Stdlib secret, forbidden-path, and oversized-blob guard run by `pre-commit` and CI |
| [`scripts/check_links.py`](scripts/check_links.py) | Stdlib relative Markdown link and linked-badge target verifier |
| [`scripts/check_release.py`](scripts/check_release.py) | Stdlib 4-surface SemVer parity checker, atomic `--bump` helper, and release-notes generator |
| [`scripts/check_pr_issues.py`](scripts/check_pr_issues.py) | Stdlib PR `- Issue:` parser, creator, and GraphQL `closingIssuesReferences` verifier |
| [`scripts/check_all.py`](scripts/check_all.py) | Unified local verification runner (authorship, hygiene, links, release parity, `ruff`, offline `pytest`, optional `--build`) |
| [`workflows/ci.yml`](workflows/ci.yml) | SHA-pinned fail-fast governance checks, `uv`-cached `ruff` (`S` Bandit rules) + offline `pytest`, and wheel/sdist build smoke check |
| [`workflows/pr-issues.yml`](workflows/pr-issues.yml) | Dedicated PR body `- Issue:` and GraphQL linkage verification workflow |
| [`workflows/release.yml`](workflows/release.yml) | Push-to-`main` build and idempotent GitHub Release publisher (auto-skips `-dev` pre-releases) |
