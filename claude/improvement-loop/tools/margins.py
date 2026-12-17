"""The fixed margins, and the only code that opens their file.

A validation margin leaves this module only as a check's yes or no."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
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


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def sealed_blob() -> str | None:
    """Git's hash of the file in the sealed store: never its content."""
    path = FILE.relative_to(REPO).as_posix()
    store = f"--git-dir={SEALED_GIT}"
    out = git(store, "ls-tree", "--full-tree", "HEAD", "--", path, check=False).split()
    return out[2] if out else None


def mark(key: str, rows: dict[str, Any]) -> str:
    text = json.dumps(rows, sort_keys=True).encode()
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
        if mark(held["key"], rows) != ledger.margins_mark(track):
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


def refuse_other_measures(track: str) -> None:
    made_with = [r.get("measures") for r in ledger.read(ledger.MARGINS) if r["track"] == track][-1]
    if made_with != lock.now():
        raise Refused(
            f"{track}'s fixed margins were measured with other measures, and they are measured "
            "once: put the measures back, or ask the owner how the margins carry over"
        )


def allowances(track: str, tier: str) -> dict[str, float]:
    if ledger.margins_mark(track) is None:
        return {}
    rows = load()["tracks"][track].get(tier, {})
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


def refuse_written(track: str) -> None:
    if not verdict.RULES[track].fixed:
        raise Refused(f"{track} has no fixed guard")
    if ledger.margins_mark(track) is not None:
        raise Refused(f"{track}'s margins are already written; they are measured once")


def refer(row: dict[str, Any]) -> dict[str, Any]:
    refuse_written(row["track"])
    entry = {
        **row,
        "kind": "reference",
        "guards": [[f.measure, list(f.tiers)] for f in verdict.RULES[row["track"]].fixed],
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


def measured(track: str, tier: str, report: dict[str, Any]) -> dict[str, Any]:
    if (report["track"], report["tier"]) != (track, tier):
        raise Refused(f"the report is of {report['track']} on {report['tier']}")
    (past,) = (name for name in report["configs"] if name != report["champion"])
    paired = summarize.paired(report, past, report["champion"])
    rows = {}
    for fixed in verdict.RULES[track].fixed:
        if tier not in fixed.tiers:
            continue
        found = paired.get(fixed.measure, {})
        if found.get("difference") is None or found.get("units", 0) < verdict.MIN_UNITS:
            raise Refused(
                f"{fixed.measure!r} on {tier} rests on fewer than {verdict.MIN_UNITS} places"
            )
        margin = max(0.0, -fixed.sign * float(found["difference"]))
        rows[fixed.measure] = {"m": margin, "allowance": margin, "excess": 0.0}
    return rows


def write(
    track: str, reports: Mapping[str, dict[str, Any]], hashes: Mapping[str, str]
) -> dict[str, Any]:
    reference(track)
    rows = {tier: measured(track, tier, report) for tier, report in reports.items()}
    others = any(ledger.margins_mark(t) for t in verdict.RULES)
    kept: dict[str, Any] = load() if others else {"key": secrets.token_hex(32), "tracks": {}}
    kept["tracks"][track] = rows
    save(kept)
    return logged(track, kept, {"kind": "written", "reports": dict(hashes)})


def logged(track: str, held: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    rows = held["tracks"][track]
    entry = {
        "track": track,
        **row,
        "mark": mark(held["key"], rows),
        "measures": lock.now(),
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
            fall = max(0.0, -gains[name])
            row["excess"] += max(0.0, fall - row["allowance"])
            row["allowance"] = max(0.0, row["allowance"] - fall)
    save(held)
    return logged(track, held, {"kind": "lowered", "attempt": attempt})
