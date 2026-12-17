from __future__ import annotations

import ast
import hashlib
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

import ledger
from guard import LOOP, REPO, Refused, git

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

MEASURE_FILES = ("tools/summarize.py", "tools/calibrate_repeats.py")
HARNESS = "tools/harness.py"
SPLITS = "tools/splits.py"
CATALOGUE = "tools/catalogue.py"
MEASURES_IN_HARNESS = (
    "SEED",
    "REPEAT_VIEW",
    "NEAR_DUP",
    "TRAINS_WITH",
    "Grid",
    "is_plain",
    "null_configs",
    "Jittered",
    "Nulled",
    "place_words",
    "low_priority_words",
    "left_out_words",
    "file_number",
    "file_numbers",
    "is_low_priority",
    "places_left_out",
    "Labels",
    "World",
    "open_world",
    "fold_map",
    "Fits",
    "fitted",
    "taste_for",
    "window",
    "pack",
    "same_subject",
    "repeat_share",
    "random_repeat",
    "auc",
    "burst_mates",
    "Runner",
    "dev_keys",
    "first_of_their_view",
    "strongest_eval",
    "unfit_located",
    "story_eval",
    "set_measures",
    "random_sets",
    "trained_on",
    "evaluate",
)
MEASURES_IN = {
    HARNESS: MEASURES_IN_HARNESS,
    SPLITS: ("LATE", "tier_of_key", "late_files", "photos_in"),
    CATALOGUE: ("CURATION", "Catalogue", "build", "FIELDS", "load"),
}
RULE_FILES = ("tools/verdict.py", "tools/margins.py", "tools/configs.py")
DATA_FILES = ("places.json", "look-alikes-*.json")


def names_of(node: ast.stmt) -> list[str]:
    if isinstance(node, ast.FunctionDef | ast.ClassDef):
        return [node.name]
    if isinstance(node, ast.Assign | ast.AnnAssign):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return [target.id for target in targets if isinstance(target, ast.Name)]
    return []


def definitions(file: str, text: str, names: tuple[str, ...]) -> list[str]:
    found = {
        name: ast.get_source_segment(text, node) or ""
        for node in ast.parse(text).body
        for name in names_of(node)
    }
    missing = [name for name in names if name not in found]
    if missing:
        raise Refused(f"{file} no longer defines {missing}, which tools/lock.py names")
    return [f"{name}\n{found[name]}" for name in names]


def digest(read: Callable[[str], str]) -> str:
    parts = [f"{name}\n{read(name)}" for name in MEASURE_FILES]
    for file, names in MEASURES_IN.items():
        parts += definitions(file, read(file), names)
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def data_digest() -> str:
    """The data files that decide what is in a pool, as they stand in this checkout."""
    frozen = LOOP / "splits"
    places, late = DATA_FILES
    named = (REPO / ".private" / "place-words.toml", frozen / places, *sorted(frozen.glob(late)))
    parts = [
        f"{path.name} {hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else '-'}"
        for path in named
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def rules_now(track: str) -> str:
    parts = [(LOOP / name).read_text() for name in RULE_FILES]
    parts.append(ledger.margins_mark(track) or "")
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def repo_path(name: str) -> str:
    return (LOOP / name).relative_to(REPO).as_posix()


def at(commit: str) -> str:
    return digest(lambda name: git("show", f"{commit}:{repo_path(name)}"))


def now() -> str:
    code = digest(lambda name: (LOOP / name).read_text())
    return hashlib.sha256(f"{code}\n{data_digest()}".encode()).hexdigest()


def with_files(commit: str, chosen: Iterable[str]) -> str:
    picked = set(chosen)

    def read(name: str) -> str:
        path = repo_path(name)
        if path in picked:
            return (REPO / path).read_text()
        return git("show", f"{commit}:{path}")

    return digest(read)


def refuse_change(before: str, after: str, open_attempts: list[str]) -> None:
    if before != after and open_attempts:
        raise Refused(
            f"this changes the measures (the files, functions and constants tools/lock.py names) "
            f"while {open_attempts} are open: decide or record them first. A candidate's "
            "option is built and committed before its attempt is registered"
        )


def refuse_rules_change(chosen: Iterable[str], open_attempts: list[str]) -> None:
    changed = sorted({repo_path(name) for name in RULE_FILES} & set(chosen))
    if changed and open_attempts:
        raise Refused(
            f"{changed} are the rules {open_attempts} will be judged by: close them first. If "
            "the rule itself is broken, the owner voids the attempt in voids.txt"
        )


def refuse_data_change(chosen: Iterable[str], open_attempts: list[str]) -> None:
    frozen = PurePosixPath(repo_path("splits"))
    changed = sorted(
        path
        for path in chosen
        if PurePosixPath(path).parent == frozen
        and any(PurePosixPath(path).match(pattern) for pattern in DATA_FILES)
    )
    if changed and open_attempts:
        raise Refused(
            f"{changed} decide what is in a pool, which changes the measures {open_attempts} were "
            "registered with: close them first"
        )


def refuse_other_rules(registered: str, track: str, go_on: str) -> None:
    if registered != rules_now(track):
        raise Refused(
            f"the verdict's rules ({', '.join(RULE_FILES)} or the track's margins) changed since "
            f"this attempt was registered: {go_on}"
        )


def refuse_stale(
    *,
    registered: str | None,
    ladder: str | None,
    current: str,
    track: str,
    tier: str,
    go_on: str = "",
) -> None:
    if registered is not None and registered != current:
        raise Refused(f"the measures changed since this attempt was registered: {go_on}")
    if ladder != current:
        flag = "" if tier == "validation" else f" --tier {tier}"
        raise Refused(
            f"{track}'s {tier} null ladder was measured with other measures: "
            f"run `loop null {track}{flag}` first"
        )
