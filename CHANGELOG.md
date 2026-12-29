# Changelog

All notable milestone releases for `jdsaire/ibm_rag_c10_connoisseur` are recorded below.

| PR | Issue | Version | Merged | Summary of Changes |
|---|---|---|---|---|
| [#14](https://github.com/jdsaire/ibm_rag_c10_connoisseur/pull/14) | - | `v0.1.0-dev` | Pending | Gate `S0.5` governance hardening: add `.github/scripts/{check_hygiene,check_links,check_release,check_pr_issues,check_all}.py`, chain `check_hygiene.py --staged` in `pre-commit`, add `src/connoisseur/__init__.py` `__version__`, enable Ruff `S` security rules and `.chroma/`/`*.sqlite3` ignores, adopt plain-text `- Issue:` PR template, SHA-pin least-privilege `ci.yml` (`uv` cache + `uv build`), add `pr-issues.yml`, `release.yml`, and `dependabot.yml`, and update `.github/INDEX.md`. |
| [#13](https://github.com/jdsaire/ibm_rag_c10_connoisseur/pull/13) | [#12](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/12) | `v0.1.0-dev` | 2026-12-11 | Add sole-author git identity and attribution CI gate (`.github/scripts/check_authorship.py`) and local `.github/hooks/`. |
| - | - | `v0.1.0-dev` | 2026-12-11 | Initial Repository & Agile Baseline (`S0` starter): `Apache-2.0` `LICENSE`, `.github/` Agile templates (`INDEX.md`, fenced-Gherkin `user-story.md`, `pull_request_template.md`, `ci.yml` with `ruff` + `pytest`), `.gitignore`, `.env.example`, minimal `pyproject.toml`, empty `src/connoisseur/__init__.py`, `tests/test_smoke.py` (`1` passing smoke test), and honest `IN PROGRESS` `README.md`. |
