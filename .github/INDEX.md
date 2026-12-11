# .github/

Repository templates and continuous integration workflows.

| Path | Purpose |
|---|---|
| [`ISSUE_TEMPLATE/user-story.md`](ISSUE_TEMPLATE/user-story.md) | Agile user story and fenced Gherkin acceptance-criteria template |
| [`pull_request_template.md`](pull_request_template.md) | Issue linkage (`Closes #N`), target SemVer, verification gates, and authorship check |
| [`hooks/pre-commit`](hooks/pre-commit) · [`hooks/commit-msg`](hooks/commit-msg) | Local git hooks enforcing sole-author identity and zero attribution leaks (`git config core.hooksPath .github/hooks`) |
| [`scripts/check_authorship.py`](scripts/check_authorship.py) | Python standard-library authorship and attribution guard run by local hooks and CI |
| [`workflows/ci.yml`](workflows/ci.yml) | Automated pull-request lint (`ruff`) and offline test (`pytest`) gate |
