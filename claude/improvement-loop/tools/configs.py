"""What a track's config does, in one form however its file is written."""

from __future__ import annotations

import contextlib
import hashlib
import json
import tomllib
from typing import TYPE_CHECKING, Any

from guard import LOOP, REPO, Refused, git

from calico.errors import InvalidRequestError

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

OPTION_DEFAULTS = LOOP / "tools" / "option-defaults.json"
KEYS = frozenset({"track", "name", "task", "template", "options", "taste", "models"})
TASTE = {
    "l2": 1000.0,
    "keep": 1.0,
    "keep_by": "photo",
    "keep_seed": 0.0,
    "embedder": "",
    "offset": None,
}
MODELS = {"aesthetic": None, "share": 1.0}


def recorded() -> dict[str, dict[str, Any]]:
    """Each task option's default when it was first recorded."""
    return dict(json.loads(OPTION_DEFAULTS.read_text()))


def refuse_rewritten(before: str, after: str) -> None:
    now = json.loads(after)
    for task, options in json.loads(before or "{}").items():
        for name, value in options.items():
            if name not in now.get(task, {}) or now[task][name] != value:
                raise Refused(
                    f"{OPTION_DEFAULTS.name} no longer says {task}.{name} = {json.dumps(value)}: "
                    "a recorded default is never rewritten, whatever the task's default is now"
                )


def task_options(task: str, given: Mapping[str, Any]) -> dict[str, Any]:
    from calico.plugins import TASKS_GROUP, Registry

    registry: Registry[Any] = Registry.from_entry_points(TASKS_GROUP, "task")
    return dict(registry.get(task)().parse_options(given).model_dump(mode="json"))


def refuse_misrecorded(before: str, after: str) -> None:
    held = json.loads(before or "{}")
    for task, options in json.loads(after).items():
        new = {k: v for k, v in options.items() if k not in held.get(task, {})}
        real = task_options(task, {}) if new else {}
        for name, value in new.items():
            if name not in real or real[name] != value:
                raise Refused(
                    f"{OPTION_DEFAULTS.name} records {task}.{name} = {json.dumps(value)}, but the "
                    f"task's default is {json.dumps(real.get(name))}"
                )


def changed_options(task: str, options: Mapping[str, Any]) -> dict[str, Any]:
    known = recorded().get(task, {})
    missing = {name: value for name, value in options.items() if name not in known}
    if missing:
        raise Refused(
            f"the {task} task has options with no default on record: add {json.dumps(missing)} "
            f"to {task!r} in tools/{OPTION_DEFAULTS.name}"
        )
    return {name: value for name, value in options.items() if value != known[name]}


def changed_settings(
    defaults: Mapping[str, Any], given: Mapping[str, Any], what: str, name: str
) -> dict[str, Any]:
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise Refused(f"{name}: [{what}] has settings the harness does not read: {unknown}")
    numbers = {k: float(v) if isinstance(v, int) else v for k, v in given.items()}
    return {k: v for k, v in numbers.items() if v != defaults[k]}


def taste(raw: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The taste settings that have an effect and are not at their default."""
    found = changed_settings(TASTE, raw.get("taste", {}), "taste", name)
    if raw["template"] != "yours":
        return {}
    if "keep" not in found:
        return {k: v for k, v in found.items() if k not in ("keep_by", "keep_seed")}
    return found


def canonical(raw: Mapping[str, Any]) -> dict[str, Any]:
    name = str(raw.get("name", ""))
    options = task_options(raw["task"], raw.get("options", {}))
    null = raw.get("null")
    return {
        "track": raw["track"],
        "task": raw["task"],
        "template": raw["template"],
        "options": changed_options(raw["task"], options),
        "taste": taste(raw, name),
        "models": changed_settings(MODELS, raw.get("models", {}), "models", name),
        **({"null": null} if null else {}),
    }


def sha256_of(raw: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(canonical(raw), sort_keys=True).encode()).hexdigest()


def parsed(text: str, name: str) -> dict[str, Any]:
    raw = tomllib.loads(text)
    unknown = sorted(set(raw) - KEYS)
    if unknown:
        raise Refused(f"{name}: a track's config has no {unknown}; it holds {sorted(KEYS)}")
    return raw


def canonical_of(path: Path) -> dict[str, Any]:
    return canonical(parsed(path.read_text(), path.name))


def options_sha256(path: Path) -> str:
    return sha256_of(parsed(path.read_text(), path.name))


def champion(track: str) -> Path:
    return LOOP / "tracks" / track / "champion.toml"


def champion_sha256(track: str) -> str:
    return options_sha256(champion(track))


def with_options(track: str, wanted: str) -> Path:
    """A track's config that does what a hash on record says, other than `champion.toml`."""
    folder = champion(track).parent
    for path in sorted(folder.glob("*.toml")):
        with contextlib.suppress(Refused, InvalidRequestError):
            if path != champion(track) and options_sha256(path) == wanted:
                return path
    raise Refused(
        f"no config of {track} does what {wanted[:12]} did: ask the owner to restore it to "
        f"tracks/{track}/"
    )


def versions(path: Path) -> Iterator[str]:
    """What a file holds now, then what each commit of it held."""
    if path.exists():
        yield path.read_text()
    name = path.relative_to(REPO).as_posix()
    for commit in git("log", "--format=%H", "--", name).split():
        yield git("show", f"{commit}:{name}", check=False)


def options_sha256_then(path: Path, source: str) -> str | None:
    """What a file did when a report named it by the start of its bytes' hash."""
    for text in versions(path):
        if hashlib.sha256(text.encode()).hexdigest().startswith(source):
            try:
                return sha256_of(parsed(text, path.name))
            except InvalidRequestError:
                return "its options are retired"
    return None
