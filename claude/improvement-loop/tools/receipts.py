from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import ledger
import review_prompt
import reviews
from guard import LOOP, REPO, Refused, git
from reviews import CRITIC

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

RECEIVED = LOOP / "reviews" / "received"
DECISIONS = LOOP / "ledger" / "review-decisions.txt"
LAUNCH_KEYS = frozenset({"description", "prompt", "subagent_type", "run_in_background"})
NO_RECEIPT = "none"
NO_REPORT = "no report"
DECISION = re.compile(
    r"(accepted|declined) ([0-9a-f]{64}) ([0-9a-f]{64}) ([0-9a-f]{64})"
    r" (\d{4}-\d\d-\d\d)(?: (\S.*))?"
)


@dataclass(frozen=True)
class Decision:
    answer: str
    review_sha256: str
    attempt_sha256: str
    code: str
    date: str
    reason: str = ""

    def line(self) -> str:
        hashes = f"{self.review_sha256} {self.attempt_sha256} {self.code}"
        return f"{self.answer} {hashes} {self.date} {self.reason}".strip() + "\n"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code(track: str) -> str:
    """One hash of the committed `src/` and the track's configs."""
    folders = ("src", f"claude/improvement-loop/tracks/{track}")
    return sha256("".join(git("rev-parse", f"HEAD:{folder}") for folder in folders).encode())


def rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def recorded(path: str) -> bytes:
    """A file that a row names, or nothing if it is gone."""
    found = REPO / path
    return found.read_bytes() if found.is_file() else b""


def events() -> list[dict[str, Any]]:
    path = RECEIVED / "_events.jsonl"
    rows = []
    for n, line in enumerate(path.read_text().splitlines() if path.exists() else [], 1):
        try:
            row = json.loads(line)
            row["event"], row["agent"], when(row["time"])
        except (ValueError, KeyError, TypeError):
            raise Refused(
                f"{rel(path)} line {n} cannot be read; ask the owner to look at it"
            ) from None
        rows.append(row)
    return rows


def when(stamp: str) -> dt.datetime:
    return dt.datetime.fromisoformat(stamp)


def decisions() -> list[Decision]:
    out = []
    for n, line in enumerate(DECISIONS.read_text().splitlines() if DECISIONS.exists() else [], 1):
        if not line.strip() or line.startswith("#"):
            continue
        found = DECISION.fullmatch(line.strip())
        if not found:
            raise Refused(f"{DECISIONS.name} line {n} cannot be read; the owner corrects it")
        out.append(Decision(*(part or "" for part in found.groups())))
    return out


def decision_on(review_sha256: str, attempt_sha256: str) -> Decision | None:
    mine = [
        d
        for d in decisions()
        if (d.review_sha256, d.attempt_sha256) == (review_sha256, attempt_sha256)
    ]
    return mine[-1] if mine else None


def attempt(raw: bytes) -> dict[str, Any]:
    try:
        row = json.loads(raw)
    except ValueError as error:
        raise Refused(f"the attempt is not JSON: {error}") from None
    if not isinstance(row, dict):
        raise Refused("the attempt is not one JSON object")
    ledger.check_attempt(row)
    field = review_prompt.planted(row)
    if field:
        raise Refused(
            f"the attempt's {field!r} looks like a review: no line of it may start "
            "'Reviewer:' or 'Verdict:'"
        )
    return row


def prompt_named(launch: Mapping[str, Any]) -> Path | None:
    """The prompt file of `loop`'s that a launch names, if it is as it was written."""
    found = review_prompt.NAMED.search(str(launch["input"].get("prompt", "")))
    if not found:
        return None
    path = RECEIVED / "prompts" / f"{found[1]}.md"
    return path if path.is_file() and sha256(path.read_bytes()) == found[1] else None


def track_of(launch: Mapping[str, Any]) -> str | None:
    path = prompt_named(launch)
    found = review_prompt.TRACK.search(path.read_text()) if path else None
    return found[1] if found else None


def is_launch(row: Mapping[str, Any]) -> bool:
    return row["event"] == "launch" and row.get("type") == CRITIC


def is_report(row: Mapping[str, Any]) -> bool:
    return row["event"] == "handback" and row.get("type") == CRITIC


def report_path(row: Mapping[str, Any]) -> Path:
    return RECEIVED / str(row["agent"]) / f"review-{row['n']}.md"


def since_registration(track: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    registered = [when(r["at"]) for r in ledger.read(ledger.REGISTRATIONS) if r["track"] == track]
    return [r for r in rows if not registered or when(r["time"]) > max(registered)]


def verdict_in(path: Path) -> str:
    text = path.read_text() if path.is_file() else ""
    return reviews.verdict_of(text) or "no Verdict line"


def declined(track: str) -> list[dict[str, str]]:
    refused = {(d.review_sha256, d.attempt_sha256): d for d in decisions()}
    out = []
    for row in ledger.read(ledger.REGISTRATIONS):
        found = refused.get((row.get("review_sha256", ""), row.get("attempt_sha256", "")))
        if row["track"] == track and found and found.answer == "declined":
            out.append(
                {
                    "agent": row["receipt"],
                    "report": row["review"],
                    "verdict": verdict_in(REPO / row["review"]),
                    "declined": found.reason,
                }
            )
    return out


def earlier_reviews(
    track: str,
    rows: list[dict[str, Any]],
    launch: dict[str, Any] | None = None,
    *,
    as_asked: bool = False,
) -> list[dict[str, str]]:
    """The track's launches since its last registration and before `launch`, then every review
    of it that the owner declined. `as_asked` reads only the reports that came before `launch`."""
    before = rows if launch is None else rows[: rows.index(launch)]
    reports = [r for r in (before if as_asked else rows) if is_report(r)]
    out = []
    for row in since_registration(track, before):
        if not is_launch(row) or track_of(row) != track:
            continue
        report = next((r for r in reports if r["agent"] == row["agent"]), None)
        out.append(
            {
                "agent": str(row["agent"]),
                "report": rel(report_path(report)) if report else "",
                "verdict": verdict_in(report_path(report)) if report else NO_REPORT,
            }
        )
    return out + declined(track)


def prompt_text(raw: bytes, trees: Mapping[str, str], launch: dict[str, Any] | None = None) -> str:
    track = attempt(raw)["track"]
    return review_prompt.render(
        track=track,
        attempt=raw,
        trees=trees,
        earlier=earlier_reviews(track, events(), launch, as_asked=True),
    )


def write_prompt(raw: bytes, trees: Mapping[str, str]) -> str:
    """Writes the reviewer's prompt, named by its hash, and returns the line to launch with."""
    data = prompt_text(raw, trees).encode()
    path = RECEIVED / "prompts" / f"{sha256(data)}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return review_prompt.launch_line(path.stem)


def launch_problems(launch: dict[str, Any], raw: bytes, trees: Mapping[str, str]) -> list[str]:
    asked = launch["input"]
    problems = []
    extra = sorted(set(asked) - LAUNCH_KEYS)
    if extra:
        problems.append(f"it was launched with {extra}; a loop review takes {sorted(LAUNCH_KEYS)}")
    path = prompt_named(launch)
    if path is None:
        return [*problems, "its prompt names no file that `loop review-prompt` wrote"]
    if asked["prompt"] != review_prompt.launch_line(path.stem):
        problems.append("its prompt must be only the line `loop review-prompt` printed")
    then, now = path.read_text(), prompt_text(raw, trees, launch)
    if then != now:
        problems.append(
            f"{review_prompt.first_difference(then, now)}. Run `loop review-prompt` and have "
            "the attempt reviewed as it stands"
        )
    return problems


def asks_for_changes(text: str) -> bool:
    return "WITH CHANGES" in (reviews.verdict_of(text) or "")


def late_objections(track: str, rows: list[dict[str, Any]], launch: dict[str, Any]) -> list[str]:
    """Earlier reviewers that reported after `launch`, with anything but a plain PROCEED."""
    earlier = {r["agent"] for r in earlier_reviews(track, rows, launch) if "declined" not in r}
    out = []
    for row in rows[rows.index(launch) + 1 :]:
        if is_report(row) and row["agent"] in earlier and row["n"] == 1:
            path = rel(report_path(row))
            text = recorded(path).decode(errors="replace")
            if reviews.verdict_problem(path, text) or asks_for_changes(text):
                out.append(str(row["agent"]))
    return out


def unexplained(track: str, rows: list[dict[str, Any]], reviewer: str) -> list[str]:
    """The critic's launches and reports, since the track's last registration, that no prompt
    of `loop`'s accounts for."""
    launched = {r["agent"] for r in rows if is_launch(r)}
    found = [
        str(r["agent"])
        for r in since_registration(track, rows)
        if r["agent"] != reviewer
        and (
            (is_launch(r) and prompt_named(r) is None)
            or (is_report(r) and r["agent"] not in launched)
        )
    ]
    return list(dict.fromkeys(found))


def acknowledgement_problems(waiting: list[str], given: Mapping[str, str]) -> list[str]:
    problems = [f"say what {a} was" for a, what in given.items() if not what.strip()]
    missing = [a for a in waiting if a not in given]
    if missing:
        problems.append(
            f"{CRITIC} also ran as {', '.join(missing)}, and no loop prompt says why: add "
            "`--acknowledge AGENT=WHAT` for each, which the owner is shown"
        )
    extra = [a for a in given if a not in waiting]
    if extra:
        problems.append(f"{', '.join(extra)} needs no acknowledging")
    return problems


def review_problems(
    path: str, data: bytes, agent: str, changes: str, *, received: str | None
) -> list[str]:
    problems = []
    digest = sha256(data)
    if received is not None and digest != received:
        problems.append(f"{path} is not the report that was received")
    for row in ledger.read(ledger.REGISTRATIONS):
        used = (
            row.get("receipt") == agent
            if agent != NO_RECEIPT
            else row.get("review_sha256") == digest
        )
        if used:
            problems.append(f"{path} was already used by {row['id']}")
    text = data.decode(errors="replace")
    problem = reviews.verdict_problem(path, text)
    if problem:
        problems.append(problem)
    elif asks_for_changes(text) and not changes.strip():
        problems.append("it asks for changes: say what was done about them with `--changes`")
    return problems


def refuse_registration(
    raw: bytes,
    review: str,
    *,
    trees: Mapping[str, str],
    acknowledge: Mapping[str, str],
    changes: str,
) -> dict[str, Any]:
    """The registration row's account of its review, or a refusal that names every problem."""
    track = attempt(raw)["track"]
    if review.endswith(".md"):
        return unrecorded(raw, review, trees=trees, changes=changes)
    rows = events()
    mine = [r for r in rows if r["agent"] == review]
    launch = next((r for r in mine if is_launch(r)), None)
    report = next((r for r in mine if is_report(r)), None)
    if launch is None:
        raise Refused(
            f"there is no record of {CRITIC} being launched as {review!r}: `loop review-prompt` "
            "prints the line to launch it with, and its result names the agent"
        )
    if report is None:
        raise Refused(
            f"{review} has not handed back a report: wait for it, or if it ended without one, run "
            "`loop review-prompt` again and launch a new one"
        )
    path = report_path(report)
    data = path.read_bytes() if path.is_file() else b""
    problems = launch_problems(launch, raw, trees)
    later = [
        str(r["agent"])
        for r in rows[rows.index(launch) + 1 :]
        if is_launch(r) and track_of(r) == track
    ]
    if later:
        problems.append(f"{', '.join(later)} was launched after it for {track}; use the newest")
    late = late_objections(track, rows, launch)
    if late:
        problems.append(
            f"{', '.join(late)} reported after it was launched, with objections it did not see: "
            "run `loop review-prompt` again, so that the next review answers them"
        )
    if any(r["event"] == "message" for r in mine if rows.index(r) < rows.index(report)):
        problems.append("it was sent a message before it reported")
    problems += acknowledgement_problems(unexplained(track, rows, review), acknowledge)
    problems += review_problems(rel(path), data, review, changes, received=report["sha256"])
    if problems:
        raise Refused(f"{review}'s review cannot register this attempt: {'; '.join(problems)}")
    prompt = prompt_named(launch)
    return {
        "review": rel(path),
        "review_sha256": sha256(data),
        "receipt": review,
        "prompt": rel(prompt) if prompt else "",
        "attempt_sha256": sha256(raw),
        "trees": dict(trees),
        "earlier_reviews": earlier_reviews(track, rows, launch),
        "acknowledged": dict(acknowledge),
        "changes": changes,
    }


def unrecorded(
    raw: bytes, review: str, *, trees: Mapping[str, str], changes: str
) -> dict[str, Any]:
    review, data = saved_review(review)
    found = decision_on(sha256(data), sha256(raw))
    if found and found.answer == "declined":
        raise Refused(
            f"the owner declined {review} for this attempt ({found.reason}): have it reviewed again"
        )
    if found is None:
        raise Refused(
            f"{review} has no receipt. Register with the reviewer's agent id; if the hook failed, "
            "the owner can run `make accept-review ATTEMPT=<attempt.json> REVIEW=<review.md>`"
        )
    problems = review_problems(review, data, NO_RECEIPT, changes, received=None)
    if problems:
        raise Refused("; ".join(problems))
    return {
        "review": review,
        "review_sha256": sha256(data),
        "receipt": NO_RECEIPT,
        "prompt": "",
        "attempt_sha256": sha256(raw),
        "trees": dict(trees),
        "earlier_reviews": earlier_reviews(attempt(raw)["track"], events()),
        "acknowledged": {},
        "changes": changes,
    }


def saved_review(review: str) -> tuple[str, bytes]:
    """A review saved by hand: its path from the repository's root, and its bytes."""
    path = (REPO / review).resolve()
    if not path.is_relative_to((REPO / reviews.REVIEWS).resolve()):
        raise Refused(f"{review}: a review saved by hand is a .md file under {reviews.REVIEWS}")
    if not path.is_file():
        raise Refused(f"{review} does not exist")
    return path.relative_to(REPO.resolve()).as_posix(), path.read_bytes()


def files(row: Mapping[str, Any]) -> list[str]:
    """What a registration commits beside its row, as files or folders."""
    if row["receipt"] == NO_RECEIPT:
        return [str(row["review"]), rel(DECISIONS)]
    folder = str(row["review"]).rsplit("/", 1)[0]
    return [str(row["prompt"]), folder, rel(RECEIVED / "_events.jsonl")]


def refuse_look(attempt_id: str) -> None:
    row = ledger.registration(attempt_id)
    if not row.get("review_sha256"):
        raise Refused(f"{attempt_id} has no recorded review: close it and register it again")
    found = decision_on(row["review_sha256"], row["attempt_sha256"])
    if found is None:
        raise Refused(
            f"the owner has not accepted {attempt_id}'s review: ask them to run "
            "`make accept-review`"
        )
    if found.answer == "declined":
        raise Refused(
            f"the owner declined {attempt_id}'s review ({found.reason}): close it with "
            '`loop record` as "not-built" with "built": false, giving that reason'
        )
    if found.code != code(row["track"]):
        raise Refused(
            f"src/ or {row['track']}'s configs changed since the owner accepted {attempt_id}'s "
            "review: put them back, or ask the owner to run `make accept-review` again, which "
            "shows them what changed"
        )
