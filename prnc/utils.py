"""
Shared utilities for the PRNC pipeline.
"""

from typing import Dict, TypeVar

T = TypeVar("T")


def lookup_by_region(region: str, database: Dict[str, T]) -> T:
    """
    Match a free-text region string against a keyed database.

    Performs a case-insensitive substring match against each key.
    Falls back to the ``"default"`` entry if no key matches.

    Raises
    ------
    KeyError
        If no key matches and no ``"default"`` entry exists.
    """
    normalized = region.strip().lower()
    for key, value in database.items():
        if key != "default" and key in normalized:
            return value
    if "default" not in database:
        raise KeyError(
            f"No match for region '{region}' and no 'default' entry in database"
        )
    return database["default"]
