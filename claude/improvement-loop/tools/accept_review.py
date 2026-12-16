"""`make accept-review`: the owner reads each waiting attempt's review and answers it."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ledger
import receipts
import reviews
from guard import TRACKS, Refused, git
from receipts import Decision, sha256

if TYPE_CHECKING:
    from collections.abc import Callable

    Ask = Callable[[str], str]

QUESTION = "Accept this review for the validation look? [y/n, Enter to leave it] "
TYPED = "no receipt"


def say(text: str) -> None:
    sys.stdout.write(text + "\n")


def heading(text: str) -> None:
    say(f"\n=== {text} " + "=" * max(4, 90 - len(text)))


def changed_since(track: str, head: str) -> list[str]:
    folders = ("src", f"claude/improvement-loop/tracks/{track}")
    changed = git("diff", "--name-only", head, "--", *folders)
    new = git("ls-files", "--others", "--exclude-standard", "--", *folders)
    return sorted({*changed.splitlines(), *new.splitlines()})


def hook_errors(row: dict[str, Any]) -> list[str]:
    """The hook's errors since the first launch the registration lists."""
    path = receipts.RECEIVED / "_errors.log"
    if not path.exists():
        return []
    listed = {row["receipt"], *(r["agent"] for r in row["earlier_reviews"])}
    launches = [
        receipts.when(r["time"])
        for r in receipts.events()
        if r["event"] == "launch" and r["agent"] in listed
    ]
    lines = path.read_text().splitlines()
    if not launches:
        return lines
    return [line for line in lines if receipts.when(line.split(" ", 1)[0]) >= min(launches)]


def waiting() -> list[dict[str, Any]]:
    looked = {r.get("attempt") for r in ledger.validation_looks()}
    rows = [ledger.registration(a) for track in TRACKS for a in ledger.open_attempts(track)]
    return [
        r
        for r in rows
        if r["id"] not in looked
        and r.get("review_sha256")
        and ((found := answered(r)) is None or outdated(found, receipts.code(r["track"])))
    ]


def answered(row: dict[str, Any]) -> Decision | None:
    return receipts.decision_on(row["review_sha256"], row["attempt_sha256"])


def outdated(found: Decision, code: str) -> bool:
    return found.answer == "accepted" and found.code != code


def recorded(row: dict[str, Any], path: str, expected: str) -> str:
    data = receipts.recorded(path)
    if sha256(data) != expected:
        raise Refused(
            f"{path} is not as it was registered with {row['id']}, so it is not shown. Restore it "
            "from the private overlay and run this again, or have the attempt closed"
        )
    return data.decode(errors="replace")


def listed(title: str, lines: list[str]) -> None:
    heading(title)
    say("\n".join(lines) or "none")


def show(row: dict[str, Any]) -> None:
    prompt = recorded(row, row["prompt"], Path(row["prompt"]).stem) if row["prompt"] else ""
    review = recorded(row, row["review"], row["review_sha256"])
    heading(f"{row['id']}: what the reviewer was asked")
    say(prompt or "NO RECEIPT: nothing recorded what the reviewer was asked")
    heading(f"the review ({row['review']})")
    say(review)
    listed(
        "earlier reviews of this track",
        [
            f"{r['agent']}: {r['verdict']}"
            + (f" (you declined it: {r['declined']})" if "declined" in r else "")
            for r in row["earlier_reviews"]
        ],
    )
    listed(
        "other runs of the reviewer, as the agent explains them",
        [f"{agent}: {what}" for agent, what in row["acknowledged"].items()],
    )
    listed(
        "what the agent did about the changes asked for", [row["changes"]] * bool(row["changes"])
    )
    listed(
        "code and configs changed since it was registered", changed_since(row["track"], row["head"])
    )
    if answered(row):
        say(
            "\nYou accepted this review before, and src/ or this track's configs have changed "
            "since then. The list above covers everything since the registration."
        )
    listed("errors of the hook that records reviews", hook_errors(row))


def write(
    answer: str, review_sha256: str, attempt_sha256: str, code: str, reason: str = ""
) -> None:
    today = ledger.stamp()[:10]
    receipts.DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    with receipts.DECISIONS.open("a") as handle:
        handle.write(Decision(answer, review_sha256, attempt_sha256, code, today, reason).line())


def answer(row: dict[str, Any], code: str, ask: Ask) -> None:
    given = None
    while given not in ("", "y", "n"):
        given = ask(QUESTION).strip().lower()
    if given == "y":
        write("accepted", row["review_sha256"], row["attempt_sha256"], code)
        say(f"{row['id']}: accepted")
    elif given == "n":
        reason = ""
        while not reason:
            reason = " ".join(ask("Why? (one line, for the record) ").split())
        write("declined", row["review_sha256"], row["attempt_sha256"], code, reason)
        say(f"{row['id']}: declined")
    else:
        say(f"{row['id']}: left for later")


def without_receipt(attempt: str, review: str, ask: Ask) -> None:
    raw = Path(attempt).read_bytes()
    code = receipts.code(receipts.attempt(raw)["track"])
    name, data = receipts.saved_review(review)
    text = data.decode(errors="replace")
    problem = reviews.verdict_problem(name, text)
    if problem:
        raise Refused(problem)
    heading(f"the attempt ({attempt})")
    say(raw.decode())
    heading(f"the review ({name})")
    say(text)
    say(
        "\nNO RECEIPT: nothing shows that this review was run, or what the reviewer was asked. "
        "Accepting it lets this attempt register and have its validation look."
    )
    if ask(f"Type '{TYPED}' to accept it all the same: ").strip().lower() == TYPED:
        write("accepted", sha256(data), sha256(raw), code)
        say("accepted")
    else:
        say("not accepted")


def main(argv: list[str] | None = None, ask: Ask = input) -> int:
    if os.environ.get("SANDBOX_RUNTIME"):
        raise Refused("this is the owner's to run, in their own terminal: `make accept-review`")
    parser = argparse.ArgumentParser(prog="make accept-review")
    parser.add_argument("--attempt", default="")
    parser.add_argument("--review", default="")
    args = parser.parse_args(argv)
    if args.attempt or args.review:
        if not (args.attempt and args.review):
            raise Refused("give both ATTEMPT=<attempt.json> and REVIEW=<review.md>, or neither")
        without_receipt(args.attempt, args.review, ask)
        return 0
    rows = waiting()
    unshown = 0
    for row in rows:
        code = receipts.code(row["track"])
        try:
            show(row)
        except Refused as problem:
            say(str(problem))
            unshown += 1
            continue
        answer(row, code, ask)
    if not rows:
        say("nothing is waiting for your answer")
    return 1 if unshown else 0


if __name__ == "__main__":
    raise SystemExit(main())
