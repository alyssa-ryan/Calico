from __future__ import annotations

REVIEWS = "claude/improvement-loop/reviews/"
CRITIC = "plan-critic-stats"
REFUSING = "DO NOT PROCEED"


def verdict_of(text: str) -> str | None:
    found = [line for line in text.splitlines() if line.startswith("Verdict:")]
    return found[-1].removeprefix("Verdict:").strip() if found else None


def verdict_problem(path: str, text: str) -> str | None:
    """Why a review's own text lets nothing register, or None."""
    if f"Reviewer: {CRITIC}" not in text:
        return f"{path} must be {CRITIC}'s review, with the line 'Reviewer: {CRITIC}'"
    verdict = verdict_of(text)
    if verdict is None or not verdict.startswith(("PROCEED", REFUSING)):
        return f"{path} has no 'Verdict:' line (PROCEED, PROCEED WITH CHANGES or {REFUSING})"
    if verdict.startswith(REFUSING):
        return (
            f"{path} says {verdict!r}: revise the attempt and have it reviewed again, "
            "or ask the owner"
        )
    return None
