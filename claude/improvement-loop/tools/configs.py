"""What a track's config does, in one form however its file is written."""

from __future__ import annotations

import hashlib
import json
import tomllib
from typing import TYPE_CHECKING, Any

from guard import LOOP, Refused

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

TASTE = {
    "l2": 1000.0,
    "keep": 1.0,
    "keep_by": "photo",
    "keep_seed": 0.0,
    "embedder": "",
    "offset": None,
}
MODELS = {"aesthetic": None, "share": 1.0}


def resolved(
    defaults: Mapping[str, Any], given: Mapping[str, Any], what: str, name: str
) -> dict[str, Any]:
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise Refused(f"{name}: [{what}] has settings the harness does not read: {unknown}")
    numbers = {k: float(v) if isinstance(v, int) else v for k, v in given.items()}
    return {**defaults, **numbers}


def canonical(raw: Mapping[str, Any]) -> dict[str, Any]:
    from calico.plugins import TASKS_GROUP, Registry

    registry: Registry[Any] = Registry.from_entry_points(TASKS_GROUP, "task")
    task = registry.get(raw["task"])()
    name = str(raw.get("name", ""))
    return {
        "track": raw["track"],
        "task": raw["task"],
        "template": raw["template"],
        "options": task.parse_options(raw.get("options", {})).model_dump(mode="json"),
        "taste": resolved(TASTE, raw.get("taste", {}), "taste", name),
        "models": resolved(MODELS, raw.get("models", {}), "models", name),
    }


def sha256_of(raw: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(canonical(raw), sort_keys=True).encode()).hexdigest()


def canonical_of(path: Path) -> dict[str, Any]:
    return canonical(tomllib.loads(path.read_text()))


def options_sha256(path: Path) -> str:
    return sha256_of(tomllib.loads(path.read_text()))


def champion(track: str) -> Path:
    return LOOP / "tracks" / track / "champion.toml"


def champion_sha256(track: str) -> str:
    return options_sha256(champion(track))
