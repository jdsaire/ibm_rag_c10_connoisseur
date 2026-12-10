"""Helper script to download Module 1 raw datasets into ignored data/raw/."""

from __future__ import annotations

import sys

from connoisseur.cli import main

if __name__ == "__main__":
    sys.exit(main(["fetch-data", *sys.argv[1:]]))
