"""The fixed margins, and the only code that opens their file.

A validation margin leaves this module only as a check's yes or no."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import ledger
import lock
import summarize
import verdict
from guard import REPO, SEALED_GIT, Refused, git

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

FILE = ledger.BOOKS / "fixed-margins.json"
SAVE = "ask the owner to run `make sealed-save`"


@dataclass(frozen=True)
class Pair:
    """The two configs a margin lies between, by what they do."""

    past: str
    then: str


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def sealed_blob() -> str | None:
    """Git's hash of the file in the sealed store: never its content."""
    path = FILE.relative_to(REPO).as_posix()
    store = f"--git-dir={SEALED_GIT}"
    out = git(store, "ls-tree", "--full-tree", "HEAD", "--", path, check=False).split()
    return out[2] if out else None


def mark(key: str, rows: dict[str, Any], nonce: str) -> str:
    text = (nonce + json.dumps(rows, sort_keys=True)).encode()
    return hmac.new(bytes.fromhex(key), text, hashlib.sha256).hexdigest()


def load() -> dict[str, Any]:
    if not FILE.is_file():
        raise Refused(f"{FILE.name} is missing: ask the owner to restore it from the sealed store")
    data = FILE.read_bytes()
    if blob(data) != sealed_blob():
        raise Refused(
            f"{FILE.name} is not as the sealed store holds it. If `loop margins` or a pass has "
            f"just changed it, {SAVE}; if not, tell the owner it was changed"
        )
    held = dict(json.loads(data))
    for track, rows in held["tracks"].items():
        row = ledger.margins_row(track) or {}
        if mark(held["key"], rows, row.get("nonce", "")) != row.get("mark"):
            raise Refused(f"{FILE.name} does not match the ledger's newest row for {track}")
    return held


def save(held: dict[str, Any]) -> None:
    FILE.write_text(json.dumps(held, indent=1, sort_keys=True) + "\n")


def undo() -> Callable[[], None]:
    before = FILE.read_bytes() if FILE.exists() else None

    def put_back() -> None:
        if before is not None:
            FILE.write_bytes(before)
        else:
            FILE.unlink(missing_ok=True)

    return put_back


def last(track: str, field: str) -> Any:
    """What the newest of a track's rows that holds a field says."""
    rows = [r for r in ledger.read(ledger.MARGINS) if r["track"] == track and field in r]
    return rows[-1][field] if rows else None


def outdated(track: str) -> str | None:
    if ledger.margins_mark(track) is None or last(track, "measures") == lock.now():
        return None
    return (
        f"{track}'s fixed margins were measured with other measures: put the measures back, "
        f"or ask the owner to run `loop carry {track} --reason …`"
    )


def refuse_other_measures(track: str) -> None:
    problem = outdated(track)
    if problem:
        raise Refused(problem)


def guards(track: str) -> list[list[Any]]:
    return [[f.measure, f.sign, list(f.tiers)] for f in verdict.RULES[track].fixed]


def refuse_other_guards(track: str) -> None:
    if last(track, "guards") != guards(track):
        raise Refused(
            f"{track} has other fixed guards than its margins were measured for: put them back, "
            "or change them by a patch that also says what becomes of the margins"
        )


def allowances(track: str, tier: str) -> dict[str, float]:
    if ledger.margins_mark(track) is None:
        return {}
    rows = load()["tracks"][track].get(tier, {})
    refuse_other_guards(track)
    refuse_other_measures(track)
    return {name: float(row["allowance"]) for name, row in rows.items()}


def held(track: str, tier: str) -> set[str]:
    return set(allowances(track, tier))


def decide(
    track: str,
    paired: dict[str, Any],
    ladder: list[dict[str, Any]],
    *,
    tier: str,
    lines: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    return verdict.decide(
        track, paired, ladder, tier=tier, allowances=allowances(track, tier), lines=lines
    )


def refuse_unfixed(track: str) -> None:
    if not verdict.RULES[track].fixed:
        raise Refused(f"{track} has no fixed guard")


def refuse_written(track: str) -> None:
    refuse_unfixed(track)
    if ledger.margins_mark(track) is not None:
        raise Refused(f"{track}'s margins are already written; they are measured once")


def refer(row: dict[str, Any]) -> dict[str, Any]:
    refuse_written(row["track"])
    entry = {
        **row,
        "kind": "reference",
        "guards": guards(row["track"]),
        "margin": "max(0, what the champion gave up against the reference)",
        "at": ledger.stamp(),
    }
    ledger.append(ledger.MARGINS, entry)
    return entry


def reference(track: str) -> dict[str, Any]:
    refuse_written(track)
    rows = [r for r in ledger.read(ledger.MARGINS) if r["track"] == track]
    if not rows:
        raise Refused(f"{track} has no reference: run `loop reference {track} --config …` first")
    return rows[-1]


def to_carry(track: str) -> Pair:
    """The pair a track's margins were measured from, if the margins may be carried."""
    if ledger.margins_mark(track) is None:
        refuse_unfixed(track)
        raise Refused(f"{track} has no margins to carry: {verdict.how_to_fix(track)}")
    load()
    refuse_other_guards(track)
    if outdated(track) is None:
        raise Refused(f"{track}'s margins are of the measures as they are: nothing to carry")
    return Pair(past=last(track, "reference")["options_sha256"], then=last(track, "champion"))


def named(report: dict[str, Any], options_sha256: str) -> str:
    for name, config in report["configs"].items():
        if config["options_sha256"] == options_sha256:
            return str(name)
    raise Refused(f"the report does not hold the config that does {options_sha256[:12]}")


def changes(
    track: str, tier: str, report: dict[str, Any], before: str, after: str
) -> dict[str, float]:
    """What each fixed guard's measure gained from one config to another."""
    if (report["track"], report["tier"]) != (track, tier):
        raise Refused(f"the report is of {report['track']} on {report['tier']}")
    paired = summarize.paired(report, before, after)
    gains = {}
    for fixed in verdict.RULES[track].fixed:
        if tier not in fixed.tiers:
            continue
        found = paired.get(fixed.measure, {})
        if found.get("difference") is None or found.get("units", 0) < verdict.MIN_UNITS:
            raise Refused(
                f"{fixed.measure!r} on {tier} rests on fewer than {verdict.MIN_UNITS} places"
            )
        gains[fixed.measure] = fixed.sign * float(found["difference"])
    return gains


def fall(gain: float) -> float:
    return max(0.0, -gain)


def measured(track: str, tier: str, report: dict[str, Any]) -> dict[str, Any]:
    (past,) = (name for name in report["configs"] if name != report["champion"])
    return {
        name: {"gain": gain, "m": fall(gain), "allowance": fall(gain), "excess": 0.0}
        for name, gain in changes(track, tier, report, past, report["champion"]).items()
    }


def write(
    track: str,
    reports: Mapping[str, dict[str, Any]],
    hashes: Mapping[str, str],
    *,
    trees: Mapping[str, str],
) -> dict[str, Any]:
    reference(track)
    rows = {tier: measured(track, tier, report) for tier, report in reports.items()}
    others = any(ledger.margins_mark(t) for t in verdict.RULES)
    kept: dict[str, Any] = load() if others else {"key": secrets.token_hex(32), "tracks": {}}
    kept["tracks"][track] = rows
    save(kept)
    return logged(track, kept, {"kind": "written", **made_from(reports, hashes, trees)})


def made_from(
    reports: Mapping[str, dict[str, Any]], hashes: Mapping[str, str], trees: Mapping[str, str]
) -> dict[str, Any]:
    return {
        "reports": dict(hashes),
        "trees": dict(trees),
        "snapshot": reports["dev"]["snapshot"],
    }


def tightened(row: dict[str, float], gain: float, since: float) -> dict[str, float]:
    """A margin by new measures: `gain` is the first pair's, `since` today's champion's on it."""
    m = min(row["m"], fall(gain))
    left_then = row["allowance"] - (row["m"] - m)
    left_now = m - fall(since)
    return {
        "gain": gain,
        "m": m,
        "allowance": max(0.0, min(left_then, left_now)),
        "excess": max(row["excess"] + fall(left_then), fall(left_now)),
    }


def carry(
    track: str,
    reports: Mapping[str, dict[str, Any]],
    hashes: Mapping[str, str],
    *,
    trees: Mapping[str, str],
    reason: str,
) -> dict[str, Any]:
    """Takes a track's margins over a change of measures. No allowance grows."""
    pair = to_carry(track)
    kept = load()
    rows = kept["tracks"][track]
    for tier, report in reports.items():
        then, now = named(report, pair.then), report["champion"]
        gains = changes(track, tier, report, named(report, pair.past), then)
        since = changes(track, tier, report, then, now) if now != then else {}
        for name, gain in gains.items():
            rows[tier][name] = tightened(rows[tier][name], gain, since.get(name, 0.0))
    entry = {
        "kind": "carried",
        "reason": reason,
        "from": last(track, "measures"),
        **made_from(reports, hashes, trees),
    }
    save(kept)
    return logged(track, kept, entry)


def logged(track: str, held: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    rows = held["tracks"][track]
    nonce = secrets.token_hex(16)
    entry = {
        "track": track,
        **row,
        "nonce": nonce,
        "mark": mark(held["key"], rows, nonce),
        "measures": lock.now(),
        "guards": guards(track),
        "dev": rows["dev"],
        "at": ledger.stamp(),
    }
    ledger.append(ledger.MARGINS, entry)
    return entry


def lower(
    track: str, attempt: str, validation: dict[str, Any], dev: dict[str, Any]
) -> dict[str, Any] | None:
    """Takes what a pass gave up off what is left, and counts what went past it."""
    if not verdict.RULES[track].fixed:
        return None
    held = load()
    for tier, found in (("validation", validation), ("dev", dev)):
        gains = {c["measure"]: float(c["gain"]) for c in found["checks"] if c["check"] == "fixed"}
        for name, row in held["tracks"][track][tier].items():
            left = row["allowance"] - fall(gains[name])
            row["excess"] += fall(left)
            row["allowance"] = max(0.0, left)
    save(held)
    return logged(track, held, {"kind": "lowered", "attempt": attempt})
