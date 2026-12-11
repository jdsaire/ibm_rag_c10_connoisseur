"""Starter smoke test for the Connoisseur Companion S0 repository baseline."""

import connoisseur


def test_package_importable() -> None:
    """Verify the connoisseur package imports cleanly in the starter baseline."""
    assert connoisseur.__name__ == "connoisseur"
