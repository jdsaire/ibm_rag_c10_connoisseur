"""Enable `python -m connoisseur` invocation."""

from __future__ import annotations

import sys

from connoisseur.cli import main

if __name__ == "__main__":
    sys.exit(main())
