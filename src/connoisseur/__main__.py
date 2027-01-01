"""Module entrypoint supporting `python -m connoisseur`."""

from __future__ import annotations

from connoisseur.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
