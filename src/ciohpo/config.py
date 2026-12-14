"""Load config.yaml and resolve project paths."""
from functools import lru_cache
from pathlib import Path

import yaml

# src/ciohpo/config.py -> project root is two levels above the package
ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(relative: str) -> Path:
    """Resolve a config path (relative to the project root)."""
    return ROOT / relative
