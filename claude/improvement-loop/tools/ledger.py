from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import tomllib
from typing import TYPE_CHECKING, Any

import verdict
from guard import LOOP, REPO, TIERS, TRACKS, Refused

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

BOOKS = LOOP / "ledger"
REGISTRATIONS = BOOKS / "registrations.jsonl"
LEDGER = BOOKS / "ledger.jsonl"
LOOKS = BOOKS / "looks.jsonl"
BARS = BOOKS / "bars.jsonl"
MARGINS = BOOKS / "margins.jsonl"
VOIDS = BOOKS / "voids.txt"
SPLITS = LOOP / "splits"
SHIPPED = REPO / "src" / "calico" / "tracks"
DEV_REPORT = re.compile(rf"reports/(?:{'|'.join(TRACKS)})/dev/[\w.-]+\.json\.gz")

REGISTER_FIELDS = (
    "track",
    "candidate",
    "hypothesis",
    "change",
    "quick_test",
    "worth_building_if",
    "validation_test",
    "pass_rule",
)
OPTIONAL_REGISTER_FIELDS = ("guard_lines",)
PIN_FIELDS = ("candidate", "champion", "ladders", "rules", "measures")
REVIEW_FIELDS = (
    "review",
    "review_sha256",
    "receipt",
    "prompt",
    "attempt_sha256",
    "trees",
    "earlier_reviews",
    "acknowledged",
    "changes",
)
UNNEEDED_REVIEW_FIELDS = ("prompt", "changes")
RECORD_FIELDS = ("id", "quick_result", "built", "validation", "guardrails", "decision", "reason")
OPTIONAL = ("validation", "guardrails")
BY_HAND = ("fail", "not-built")
DECISIONS = ("pass", "partial", "fail", "not-built")
BAR_FIELDS = ("track", "name", "value", "reason")


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def stamp() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def need(row: dict[str, Any], fields: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    missing = [f for f in fields if f not in optional and (f not in row or row[f] in ("", None))]
    if missing:
        raise Refused(f"missing fields {missing}")
    extra = sorted(set(row) - set(fields))
    if extra:
        raise Refused(f"unknown fields {extra}; allowed {list(fields)}")


def check_attempt(row: dict[str, Any]) -> None:
    need(row, (*REGISTER_FIELDS, *OPTIONAL_REGISTER_FIELDS), OPTIONAL_REGISTER_FIELDS)
    if row["track"] not in TRACKS:
        raise Refused(f"track {row['track']!r} is not one of {TRACKS}")
    problem = verdict.line_problem(row["track"], row.get("guard_lines", {}))
    if problem:
        raise Refused(problem)


def register(
    row: dict[str, Any], *, review: dict[str, Any], pins: dict[str, Any], head: str
) -> dict[str, Any]:
    check_attempt(row)
    need(review, REVIEW_FIELDS, UNNEEDED_REVIEW_FIELDS)
    need(pins, PIN_FIELDS)
    done = read(REGISTRATIONS)
    n = 1 + sum(1 for r in done if r["track"] == row["track"])
    entry = {
        **row,
        **review,
        **pins,
        "id": f"{row['track']}-{n:03d}",
        "at": stamp(),
        "head": head,
    }
    append(REGISTRATIONS, entry)
    return entry


def voids() -> dict[str, str]:
    """The attempts the owner has voided, each with why."""
    out = {}
    for n, line in enumerate(VOIDS.read_text().splitlines() if VOIDS.exists() else [], 1):
        if not line.strip() or line.startswith("#"):
            continue
        attempt, _, why = (part.strip() for part in line.partition("\t"))
        if not attempt or not why:
            raise Refused(f"{VOIDS.name} line {n} is not ATTEMPT<tab>reason; the owner corrects it")
        out[attempt] = why
    return out


def void_of(attempt: str) -> str | None:
    return voids().get(attempt)


def record(
    row: dict[str, Any], *, head: str, registered_in: str, decided: bool = False
) -> dict[str, Any]:
    need(row, RECORD_FIELDS, OPTIONAL)
    row = {**dict.fromkeys(OPTIONAL), **row}
    if row["decision"] not in DECISIONS:
        raise Refused(f"decision {row['decision']!r} is not one of {DECISIONS}")
    if not decided and row["decision"] not in BY_HAND:
        raise Refused(
            f"{row['decision']!r} is computed from the validation look by `loop decide`; "
            f"`loop record` writes only {BY_HAND}"
        )
    if not decided and row["validation"]:
        raise Refused("an attempt that had its validation look is closed by `loop decide`")
    if row["decision"] == "not-built" and row["built"]:
        raise Refused("a change that was built cannot be 'not-built'")
    if row["decision"] in ("pass", "partial") and not row["validation"]:
        raise Refused("pass and partial need the validation look's report")
    reg = {r["id"]: r for r in read(REGISTRATIONS)}.get(row["id"])
    if reg is None:
        raise Refused(f"{row['id']} was never registered: register before testing")
    if any(r["id"] == row["id"] for r in read(LEDGER)):
        raise Refused(f"{row['id']} already has its ledger row; a tweak is a new registration")
    void = void_of(row["id"])
    if decided and void is not None:
        raise Refused(f"the owner voided {row['id']}: close it as 'fail' with `loop record`")
    if not decided and has_looked(row["id"]):
        if void is None:
            raise Refused(
                f"{row['id']} had its validation look, so `loop decide` closes it. If the verdict "
                f"itself is broken, the owner voids it with a line in {VOIDS.name}"
            )
        if row["decision"] != "fail":
            raise Refused("a voided attempt is closed as 'fail'; its look stays spent")
        row["reason"] = f"void: {void}. {row['reason']}"
    entry = {
        **row,
        "track": reg["track"],
        "hypothesis": reg["hypothesis"],
        "validation_test": reg["validation_test"],
        "pass_rule": reg["pass_rule"],
        "registered_at": reg["at"],
        "registered_in": registered_in,
        "at": stamp(),
        "commit": head,
    }
    append(LEDGER, entry)
    return entry


def bar(row: dict[str, Any]) -> dict[str, Any]:
    need(row, BAR_FIELDS)
    if row["track"] not in TRACKS:
        raise Refused(f"track {row['track']!r} is not one of {TRACKS}")
    entry = {**row, "at": stamp()}
    append(BARS, entry)
    return entry


def bars() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {t: {} for t in TRACKS}
    for r in read(BARS):
        out[r["track"]][r["name"]] = r["value"]
    return out


def budget(track: str) -> tuple[int, int]:
    limit = int(bars()[track].get("validation_looks", 0))
    epoch = int(bars()[track].get("validation_epoch", 1))
    used = sum(r.get("epoch", 1) == epoch for r in validation_looks(track))
    return used, limit


def accepted_since_locked(track: str) -> int:
    looks = [r for r in read(LOOKS) if r["track"] == track and r["tier"] == "locked"]
    since = looks[-1]["at"] if looks else ""
    return sum(
        1
        for r in read(LEDGER)
        if r["track"] == track and r["decision"] == "pass" and r["at"] > since
    )


def open_attempts(track: str) -> list[str]:
    closed = {r["id"] for r in read(LEDGER)}
    return [r["id"] for r in read(REGISTRATIONS) if r["track"] == track and r["id"] not in closed]


def validation_looks(track: str | None = None) -> list[dict[str, Any]]:
    return [
        r
        for r in read(LOOKS)
        if r["tier"] == "validation"
        and r.get("kind", "look") == "look"
        and track in (None, r["track"])
    ]


def has_looked(attempt: str) -> bool:
    return any(r.get("attempt") == attempt for r in validation_looks())


def look_of(attempt: str) -> dict[str, Any]:
    mine = [r for r in validation_looks() if r.get("attempt") == attempt]
    if not mine:
        raise Refused(f"{attempt} has had no validation look: run `loop look` first")
    return mine[-1]


def quick_of(attempt: str, src: str) -> dict[str, Any] | None:
    """The dev reading that binds an attempt: the first logged for its candidate against its
    champion by its measures, on this code, whichever attempt logged it."""
    mine = registration(attempt)
    same = {
        r["id"]
        for r in read(REGISTRATIONS)
        if r["track"] == mine["track"]
        and r.get("champion") == mine["champion"]
        and r.get("measures") == mine["measures"]
        and r.get("candidate", {}).get("options_sha256") == mine["candidate"]["options_sha256"]
    }
    return next(
        (
            r
            for r in read(LOOKS)
            if r.get("kind") == "quick" and r.get("attempt") in same and r.get("src") == src
        ),
        None,
    )


def references(track: str) -> list[dict[str, Any]]:
    return [r["reference"] for r in read(MARGINS) if r["track"] == track and "reference" in r]


def margins_row(track: str) -> dict[str, Any] | None:
    """The newest row that marks a track's fixed margins."""
    rows = [r for r in read(MARGINS) if r["track"] == track and "mark" in r]
    return rows[-1] if rows else None


def margins_mark(track: str) -> str | None:
    """The keyed hash of a track's fixed margins, as last written."""
    row = margins_row(track)
    return None if row is None else str(row["mark"])


LADDERS = {"validation": "ladder", "dev": "dev_ladder"}
LADDER_PARTS = ("_measures", "_champion", "_src")


def ladder_name(tier: str) -> str:
    """The bar that holds a tier's null ladder: validation's decides looks, dev's reads
    quick tests. The locked tier has none."""
    if tier not in LADDERS:
        raise Refused(f"a null ladder is for {sorted(LADDERS)}, not {tier!r}")
    return LADDERS[tier]


def ladder(track: str, tier: str = "validation") -> list[dict[str, Any]]:
    return list(bars()[track].get(ladder_name(tier), []))


def ladder_measures(track: str, tier: str = "validation") -> str | None:
    value = bars()[track].get(f"{ladder_name(tier)}_measures")
    return None if value is None else str(value)


def ladder_champion(track: str, tier: str = "validation") -> str | None:
    value = bars()[track].get(f"{ladder_name(tier)}_champion")
    return None if value is None else str(value)


def ladder_src(track: str, tier: str = "validation") -> str | None:
    value = bars()[track].get(f"{ladder_name(tier)}_src")
    return None if value is None else str(value)


def sha256_of(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def ladder_rows(track: str, tier: str) -> list[dict[str, Any]]:
    name = ladder_name(tier)
    return [r for r in read(BARS) if (r["track"], r["name"]) == (track, name)]


def ladder_sha256(track: str, tier: str) -> str:
    rows = ladder_rows(track, tier)
    if not rows:
        raise Refused(f"{track} has no {tier} null ladder")
    return sha256_of(rows[-1])


def pinned_ladder(attempt: dict[str, Any], tier: str) -> list[dict[str, Any]]:
    """The ladder an attempt was registered with, whatever has been written since."""
    for row in ladder_rows(attempt["track"], tier):
        if sha256_of(row) == attempt["ladders"][tier]:
            return list(row["value"])
    raise Refused(f"{BARS.name} no longer holds the {tier} ladder it was registered with")


NOT_BY_HAND = (
    *(f"{name}{part}" for name in LADDERS.values() for part in ("", *LADDER_PARTS)),
    "validation_looks",
    "validation_epoch",
)


def refuse_by_hand(name: str) -> None:
    if name in NOT_BY_HAND:
        raise Refused(
            f"{name!r} is not set by hand: `loop null` writes the ladders, and the budget and the "
            "epoch change by a patch the owner applies"
        )


def registration(attempt: str) -> dict[str, Any]:
    for row in read(REGISTRATIONS):
        if row["id"] == attempt:
            return row
    raise Refused(f"{attempt} was never registered")


def may_look(track: str, tier: str, attempt: str | None, *, final: bool = False) -> int:
    if track not in TRACKS:
        raise Refused(f"track {track!r} is not one of {TRACKS}")
    if tier not in TIERS or tier == "dev":
        raise Refused("only validation and locked looks are counted; dev is free")
    if tier == "validation":
        if not attempt or attempt not in open_attempts(track):
            raise Refused(
                "a validation look belongs to a registered attempt of this track that has "
                "no ledger row yet (--attempt ID)"
            )
        if has_looked(attempt):
            raise Refused(f"{attempt} has had its look; a tweak is a new registration")
        if not ladder(track):
            raise Refused(f"{track} has no null ladder to judge by: run `loop null {track}`")
        used, limit = budget(track)
        if used >= limit:
            raise Refused(
                f"{track}: validation budget spent ({used}/{limit}); refresh it as "
                "the verification rules say, or stop"
            )
        return used + 1
    every = int(bars()[track].get("locked_every", 5))
    ready = accepted_since_locked(track)
    if ready < every and not final:
        raise Refused(
            f"{track}: the locked test opens after {every} accepted changes ({ready} so far), "
            "or once with --final when the loop stops"
        )
    if final and any(
        r["track"] == track and r["tier"] == "locked" and r.get("final") for r in read(LOOKS)
    ):
        raise Refused(f"{track}: the final locked look was already taken")
    return 1 + sum(1 for r in read(LOOKS) if r["track"] == track and r["tier"] == "locked")


def log_look(row: dict[str, Any]) -> dict[str, Any]:
    entry = {**row, "at": stamp()}
    append(LOOKS, entry)
    return entry


def verify_splits(absent_ok: Callable[[str], bool] = lambda _: False) -> list[str]:
    sums = SPLITS / "SHA256SUMS"
    if not sums.exists():
        return ["no frozen splits"]
    bad = []
    for line in sums.read_text().splitlines():
        digest, name = line.split("  ", 1)
        try:
            data = (SPLITS / name).read_bytes()
        except FileNotFoundError:
            if not absent_ok(name):
                bad.append(name)
            continue
        if hashlib.sha256(data).hexdigest() != digest:
            bad.append(name)
    return bad


def dev_reports(row: dict[str, Any]) -> list[str]:
    """The dev reports a record's quick result names, as paths from the repo root, in
    order of first mention."""
    text = row.get("quick_result")
    if not isinstance(text, str):
        return []
    return [f"claude/improvement-loop/{m}" for m in dict.fromkeys(DEV_REPORT.findall(text))]


def reports_to_commit(row: dict[str, Any], *, changed: set[str], root: Path) -> list[str]:
    """The dev reports a closing row names that are not committed yet; refuses a named report
    that does not exist."""
    reports = dev_reports(row)
    missing = [r for r in reports if not (root / r).exists()]
    if missing:
        raise Refused(f"the quick result names reports that do not exist: {missing}")
    return [r for r in reports if r in changed]


def drift(champion: dict[str, Any], shipped: dict[str, Any]) -> list[str]:
    """The options on which a champion and the track file Calico ships differ."""
    return sorted(k for k in {*champion, *shipped} if champion.get(k) != shipped.get(k))


def shipped_drift(track: str) -> list[str]:
    champion = tomllib.loads((LOOP / "tracks" / track / "champion.toml").read_text())
    shipped = tomllib.loads((SHIPPED / f"{track}.toml").read_text())
    return drift(champion.get("options", {}), shipped.get("options", {}))
