"""Settings from configs/*.yml. Code reads thresholds, budgets and incidents from here, never literals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Config:
    world: dict[str, Any]
    train: dict[str, Any]
    policy: dict[str, Any]
    lab: dict[str, Any]
    root: Path


def load(root: Path | str = ".") -> Config:
    root = Path(root)

    def read(name: str) -> dict[str, Any]:
        return yaml.safe_load((root / "configs" / f"{name}.yml").read_text())

    return Config(read("world"), read("train"), read("policy"), read("lab"), root)
