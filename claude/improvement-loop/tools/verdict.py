from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

SPEED_RATIO = 1.5
SPEED_SLACK = 1.0
MARGIN_SDS = 2.0
STORY_YOURS_GAIN_SDS = 2.52
SIGMAS = (0.03, 0.1, 0.3, 0.5, 1.0, 2.0)
MIN_NULLS = 16
MIN_UNITS = 3
BAND_SLACK = 0.03
PLACES_LOST = 1.5
CELL_CAP_SDS = 2.0
POOLED_SDS = 3.0
LONG_FALL = 0.5
CHAMPION_SLOW = 1.5
TIMING_RUNS = 3
TIMING_GOES = 2
ROUNDING = 1e-12
OUTSIDE = "outside the ladder"


@dataclass(frozen=True)
class Fixed:
    measure: str
    sign: int
    tiers: tuple[str, ...]
    capped: bool


@dataclass(frozen=True)
class Cells:
    measure: str
    name: str
    long: tuple[str, ...]
    mixed: tuple[str, ...]

    def key(self, cell: str) -> str:
        return f"{self.measure}:{cell}"

    def of(self, names: Collection[str]) -> list[str]:
        prefix = f"{self.measure}:"
        found = (n.removeprefix(prefix) for n in names if n.startswith(prefix))
        return sorted(c for c in found if c not in self.long)


@dataclass(frozen=True)
class Rule:
    gains: tuple[tuple[str, int], ...]
    guards: tuple[tuple[str, int], ...]
    flags: tuple[tuple[str, int], ...]
    cells: str | None = None
    gain_sds: float = MARGIN_SDS
    fixed: tuple[Fixed, ...] = ()
    centred: tuple[str, ...] = ()
    averaged: Cells | None = None

    @property
    def not_worse(self) -> tuple[tuple[str, int], ...]:
        return (*self.gains, *self.guards)


KINDS = (("auc_close_up", 1), ("auc_portrait", 1))
RULES = {
    "strongest-yours": Rule(
        (("auc_within", 1),),
        (("precision", 1), ("repeat_excess", -1)),
        KINDS,
        "precision",
        centred=("auc_within",),
    ),
    "strongest-general": Rule(
        (("kept_auc", 1),),
        (
            ("precision", 1),
            ("repeat_excess", -1),
            ("kept_lift_cells", 1),
            ("laion_pct", 1),
            ("auc_within", 1),
        ),
        KINDS,
        "kept_lift",
        centred=("auc_within",),
        averaged=Cells(
            "kept_lift",
            "kept_lift_cells",
            long=("place@200", "5000@200"),
            mixed=("5000@12", "5000@50", "5000@200"),
        ),
    ),
    "story-yours": Rule(
        (("rated_auc", 1), ("set_repetition", -1)),
        (("within", -1), ("filled", 1)),
        (),
        gain_sds=STORY_YOURS_GAIN_SDS,
        fixed=(
            Fixed("siglip", 1, ("dev", "validation"), capped=True),
            Fixed("finished_beats_swaps", 1, ("validation",), capped=False),
        ),
    ),
    "story-general": Rule(
        (("unfit_located", 1), ("set_repetition", -1)),
        (("within", -1), ("siglip", 1), ("filled", 1)),
        (("finished_beats_swaps", 1),),
    ),
}


class NoBarError(ValueError):
    pass


class OutsideLadderError(NoBarError):
    pass


class NoMarginError(NoBarError):
    pass


@dataclass(frozen=True)
class Spread:
    value: float
    rungs: tuple[dict[str, float], ...]


def in_order(ladder: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not ladder:
        raise NoBarError("no null ladder for this track: run `loop null TRACK` first")
    return sorted(ladder, key=lambda r: float(r["overlap"]))


def ends(ladder: list[dict[str, Any]]) -> tuple[float, float]:
    rungs = in_order(ladder)
    return float(rungs[0]["overlap"]), float(rungs[-1]["overlap"])


def either_side(
    ladder: list[dict[str, Any]], overlap: float | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    rungs = in_order(ladder)
    low, high = ends(ladder)
    if overlap is None or not low <= overlap <= high:
        raise OutsideLadderError(
            f"overlap {overlap} is {OUTSIDE} ({low:.3f} to {high:.3f}): no bar can be read, so a "
            "look would be spent for nothing"
        )
    below = [r for r in rungs if float(r["overlap"]) <= overlap][-1]
    above = next(r for r in rungs if float(r["overlap"]) >= overlap)
    return (below, below) if float(above["overlap"]) == float(below["overlap"]) else (below, above)


def read(rung: dict[str, Any], table: str, name: str) -> float:
    value = rung.get(table, {}).get(name)
    if value is None:
        what = "spread about their own mean" if table == "sd_centred" else "spread"
        raise NoBarError(f"the null ladder has no {what} for {name!r}")
    return float(value)


def spread(
    ladder: list[dict[str, Any]], name: str, overlap: float | None, table: str = "sd"
) -> Spread:
    below, above = either_side(ladder, overlap)
    low, high = read(below, table, name), read(above, table, name)
    if below is above or overlap is None:
        return Spread(low, (place(below),))
    start, stop = float(below["overlap"]), float(above["overlap"])
    share = (overlap - start) / (stop - start)
    if low > 0 and high > 0:
        value = math.exp((1 - share) * math.log(low) + share * math.log(high))
    else:
        value = (1 - share) * low + share * high
    return Spread(value, (place(below), place(above)))


def place(rung: dict[str, Any]) -> dict[str, float]:
    return {"sigma": rung["sigma"], "overlap": rung["overlap"]}


def moved(paired: dict[str, Any], name: str, sign: int) -> tuple[float, float] | None:
    got = paired.get(name)
    if not got or got.get("difference") is None or "interval_90" not in got:
        return None
    low, high = got["interval_90"]
    return sign * float(got["difference"]), float(low if sign > 0 else -high)


def needed(paired: dict[str, Any], name: str, sign: int) -> tuple[float, float]:
    got = moved(paired, name, sign)
    if got is None:
        raise NoBarError(f"the report does not measure {name!r}")
    return got


def own_error(paired: dict[str, Any], name: str) -> float:
    error = paired[name].get("se")
    if error is None:
        raise NoBarError(f"the report has no error for {name!r}")
    return float(error)


@dataclass(frozen=True)
class Bars:
    rule: Rule
    paired: dict[str, Any]
    ladder: list[dict[str, Any]]

    def ordinary(self, name: str) -> Spread:
        return spread(self.ladder, name, self.paired.get("overlap"))

    def centred(self, name: str) -> tuple[Spread, float]:
        overlap = self.paired.get("overlap")
        return (
            spread(self.ladder, name, overlap, "sd_centred"),
            spread(self.ladder, name, overlap, "se").value,
        )

    def gain(self, name: str) -> Spread:
        if name not in self.rule.centred:
            return self.ordinary(name)
        about_mean, _ = self.centred(name)
        both = math.hypot(about_mean.value, own_error(self.paired, name))
        return Spread(both, about_mean.rungs)

    def guard(self, name: str) -> Spread:
        if name not in self.rule.centred:
            return self.ordinary(name)
        about_mean, error = self.centred(name)
        return Spread(max(about_mean.value, error), about_mean.rungs)


def holds(gain: float, bar: float) -> bool:
    return gain >= bar - ROUNDING


def read_from(found: Spread) -> dict[str, Any]:
    return {"spread": found.value, "rungs": list(found.rungs)}


def gain_check(rule: Rule, bars: Bars, name: str, sign: int) -> dict[str, Any]:
    gain, low = needed(bars.paired, name, sign)
    found = bars.gain(name)
    bar = rule.gain_sds * found.value
    ok = gain >= bar and low > 0
    return {
        "check": "gain", "measure": name, "gain": gain, "low_90": low, "bar": bar,
        **read_from(found), "ok": ok,
    }  # fmt: skip


def cells_check(bars: Bars, cells: Cells, sign: int, line: float | None) -> dict[str, Any]:
    """The mean of a measure's cells, each gain capped at its own null spread's bar."""
    mine = [c for c in cells.of(bars.paired) if moved(bars.paired, cells.key(c), sign)]
    laddered = cells.of(bars.ladder[0]["sd"])
    missing = sorted(set(laddered) - set(mine))
    unladdered = sorted(set(mine) - set(laddered))
    out: dict[str, Any] = {"check": "not worse", "measure": cells.name, "cells": laddered}
    if missing or unladdered or not laddered:
        return {**out, "missing": missing, "unladdered": unladdered, "ok": False}
    spreads = {c: bars.ordinary(cells.key(c)) for c in laddered}
    gains = [
        min(needed(bars.paired, cells.key(c), sign)[0], CELL_CAP_SDS * spreads[c].value)
        for c in laddered
    ]
    gain = sum(gains) / len(gains)
    x = MARGIN_SDS * sum(found.value for found in spreads.values()) / len(spreads)
    bar = x if line is None else min(x, line)
    registered = {} if line is None else {"x": x, "line": line}
    rungs = next(iter(spreads.values())).rungs
    return {
        **out, "gain": gain, "bar": -bar, **registered, "spread": x / MARGIN_SDS,
        "rungs": list(rungs), "ok": holds(gain, -bar),
    }  # fmt: skip


def pooled_checks(bars: Bars, cells: Cells, sign: int) -> list[dict[str, Any]]:
    out = []
    laddered = set(cells.of(bars.ladder[0]["sd"]))
    for cell in cells.mixed:
        name = cells.key(cell)
        if cell in cells.long or cell not in laddered or moved(bars.paired, name, sign) is None:
            continue
        gain, _ = needed(bars.paired, name, sign)
        found = bars.ordinary(name)
        bar = -POOLED_SDS * found.value
        check = {
            "check": "pooled cell", "measure": name, "gain": gain, "bar": bar,
            **read_from(found), "ok": holds(gain, bar),
        }  # fmt: skip
        out.append(check)
    return out


def guard_check(bars: Bars, name: str, sign: int, line: float | None) -> dict[str, Any]:
    gain, _ = needed(bars.paired, name, sign)
    found = bars.guard(name)
    x = MARGIN_SDS * found.value
    bar = x if line is None else min(x, line)
    registered = {} if line is None else {"x": x, "line": line}
    return {
        "check": "not worse", "measure": name, "gain": gain, "bar": -bar, **registered,
        **read_from(found), "ok": holds(gain, -bar),
    }  # fmt: skip


def fixed_check(
    track: str, bars: Bars, guard: Fixed, tier: str, allowances: Mapping[str, float]
) -> dict[str, Any]:
    if guard.measure not in allowances:
        raise NoMarginError(f"{guard.measure!r} has no margin on {tier}: {how_to_fix(track)}")
    gain, _ = needed(bars.paired, guard.measure, guard.sign)
    allowance = float(allowances[guard.measure])
    own_noise = MARGIN_SDS * own_error(bars.paired, guard.measure)
    detail: dict[str, Any] = {"allowance": allowance, "own_noise": own_noise}
    if guard.capped:
        found = bars.ordinary(guard.measure)
        x = MARGIN_SDS * found.value
        detail |= {"x": x, **read_from(found)}
    else:
        measure = bars.paired[guard.measure]
        x = PLACES_LOST * float(measure["champion"]) / int(measure["units"])
        detail |= {"x": x}
    noise = min(own_noise, x)
    bar = -max(allowance, noise)
    shown = {} if tier == "validation" else {**detail, "bar": bar}
    return {
        "check": "fixed", "measure": guard.measure, "gain": gain, **shown, "ok": holds(gain, bar),
    }  # fmt: skip


def cell_check(paired: dict[str, Any], cells: str, skip: Collection[str] = ()) -> dict[str, Any]:
    worse = sorted(
        cell
        for name, got in paired.items()
        if name.startswith(f"{cells}:")
        and (cell := name.split(":", 1)[1]) not in skip
        and "interval_99" in got
        and got["interval_99"][1] < 0
    )
    return {"check": "no cell shown worse", "worse": worse, "ok": not worse}


def fast_enough(champion: float, candidate: float) -> bool:
    return candidate <= max(SPEED_RATIO * champion, champion + SPEED_SLACK)


def timed(runs: Sequence[Mapping[str, Mapping[str, float]]]) -> dict[str, Any]:
    """Each side's slowest pool by its fastest run there."""
    held = [set(r[side]) for r in runs for side in ("champion", "candidate")]
    pools = held[0] if held else set()
    if not pools or any(other != pools for other in held):
        raise NoBarError("the timing runs do not hold the same pools on both sides")
    champion, candidate = (
        max(min(float(r[side][pool]) for r in runs) for pool in pools)
        for side in ("champion", "candidate")
    )
    return {
        "champion": champion, "candidate": candidate, "runs": len(runs),
        "ok": fast_enough(champion, candidate),
    }  # fmt: skip


def long_flags(paired: dict[str, Any], cells: Cells, sign: int) -> list[dict[str, Any]]:
    out = []
    for cell in cells.long:
        name = cells.key(cell)
        got = moved(paired, name, sign)
        if got is None:
            continue
        bar = -LONG_FALL * float(paired[name]["champion"])
        if not holds(got[0], bar):
            out.append({"measure": name, "gain": got[0], "bar": bar})
    return out


def flagged(rule: Rule, bars: Bars, tier: str) -> list[dict[str, Any]]:
    out = []
    if rule.averaged:
        out += long_flags(bars.paired, rule.averaged, dict(rule.guards)[rule.averaged.name])
    seconds = bars.paired.get("seconds")
    if seconds and not fast_enough(float(seconds["champion"]), float(seconds["candidate"])):
        out.append({"measure": "seconds", **seconds})
    here = [(f.measure, f.sign) for f in rule.fixed if tier not in f.tiers]
    for name, sign in (*rule.flags, *here):
        got = moved(bars.paired, name, sign)
        if got is None:
            continue
        try:
            bar = -MARGIN_SDS * bars.ordinary(name).value
        except NoBarError as problem:
            out.append({"measure": name, "gain": got[0], "unread": str(problem)})
            continue
        if not holds(got[0], bar):
            out.append({"measure": name, "gain": got[0], "bar": bar})
    return out


def decide(
    track: str,
    paired: dict[str, Any],
    ladder: list[dict[str, Any]],
    *,
    tier: str,
    allowances: Mapping[str, float] | None = None,
    lines: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    rule = RULES[track]
    overlap = paired.get("overlap")
    try:
        sides = either_side(ladder, overlap)
    except OutsideLadderError:
        if tier != "validation":
            raise
        out = {"check": OUTSIDE, "overlap": overlap, "range": list(ends(ladder)), "ok": False}
        return {"decision": "fail", "overlap": overlap, "rungs": [], "checks": [out], "flags": []}
    bars = Bars(rule, paired, ladder)
    gains = [gain_check(rule, bars, name, sign) for name, sign in rule.gains]
    averaged = rule.averaged
    guards = [
        cells_check(bars, averaged, sign, (lines or {}).get(name))
        if averaged and name == averaged.name
        else guard_check(bars, name, sign, (lines or {}).get(name))
        for name, sign in rule.not_worse
    ]
    if averaged:
        guards += pooled_checks(bars, averaged, dict(rule.guards)[averaged.name])
    guards += [
        fixed_check(track, bars, fixed, tier, allowances or {})
        for fixed in rule.fixed
        if tier in fixed.tiers
    ]
    if rule.cells:
        skip = averaged.mixed if averaged and averaged.measure == rule.cells else ()
        guards.append(cell_check(paired, rule.cells, skip))
    decision = "fail"
    if all(c["ok"] for c in guards):
        if any(c["ok"] for c in gains):
            decision = "pass"
        elif any(c["gain"] > 0 for c in gains):
            decision = "partial"
    return {
        "decision": decision,
        "overlap": overlap,
        "rungs": [place(r) for n, r in enumerate(sides) if n == 0 or r is not sides[0]],
        "checks": [*gains, *guards],
        "flags": flagged(rule, bars, tier),
    }


def how_to_fix(track: str) -> str:
    return f"the owner runs `loop margins {track}`"


def line_problem(track: str, lines: Any) -> str | None:
    """What is wrong with a registration's own lines on its "not worse" checks."""
    if not isinstance(lines, dict):
        return "guard_lines is one JSON object of measure: positive number"
    rule = RULES[track]
    for name, line in lines.items():
        if rule.averaged and name == rule.averaged.measure:
            return f"{name!r} is judged by its cells: set the line on {rule.averaged.name!r}"
        if name in {f.measure for f in rule.fixed}:
            return f"{name!r} is a fixed guard of {track}: its line is its margin"
        if name not in dict(rule.not_worse):
            return f"{track} has no 'not worse' check on {name!r}"
        number = isinstance(line, int | float) and not isinstance(line, bool)
        if not number or not 0 < line <= sys.float_info.max:
            return f"the line on {name!r} is not a positive number"
    return None


def cell_problems(
    cells: Cells, rungs: list[dict[str, Any]], champion: Mapping[str, float] | None
) -> list[str]:
    sets = {tuple(cells.of(r.get("sd", {}))) for r in rungs}
    if len(sets) > 1:
        every = [set(found) for found in sets]
        differ = sorted(set[str]().union(*every) - every[0].intersection(*every[1:]))
        return [f"the rungs do not hold the same {cells.measure} cells ({', '.join(differ)})"]
    if sets == {()}:
        return [f"the null ladder has no {cells.measure} cells"]
    wide = sorted(
        {
            cell
            for rung in rungs
            for cell in cells.of(rung["sd"])
            if champion is not None
            and cells.key(cell) in champion
            and rung["sd"][cells.key(cell)] > LONG_FALL * float(champion[cells.key(cell)])
        }
    )
    if wide:
        why = (
            f"the null spread of {cells.measure} in {', '.join(wide)} is more than half the "
            f"champion's {cells.measure} there, so one photo may decide it: the cells "
            f"{cells.name} averages are to be chosen again, by a patch to verdict.py"
        )
        return [why]
    return []


def unreadable(rule: Rule, rungs: list[dict[str, Any]], tier: str) -> list[str]:
    names = [
        name
        for name, _ in rule.not_worse
        if name not in rule.centred and not (rule.averaged and name == rule.averaged.name)
    ]
    names += [f.measure for f in rule.fixed if f.capped and tier in f.tiers]
    tables = [(name, "sd") for name in names]
    tables += [(name, table) for name in rule.centred for table in ("sd_centred", "se")]
    problems = []
    for name, table in tables:
        try:
            for rung in rungs:
                read(rung, table, name)
        except NoBarError as problem:
            problems.append(str(problem))
    return problems


def band(dev: list[dict[str, Any]], validation: list[dict[str, Any]]) -> tuple[float, float] | None:
    there = {float(r["sigma"]): float(r["overlap"]) for r in validation}
    kept = [
        there[float(r["sigma"])] / float(r["overlap"])
        for r in dev
        if float(r["sigma"]) in there and r["overlap"]
    ]
    return (min(kept) - BAND_SLACK, max(kept) + BAND_SLACK) if kept else None


def ready(
    track: str,
    ladder: list[dict[str, Any]],
    *,
    tier: str,
    held: Collection[str],
    overlap: float | None = None,
    dev: list[dict[str, Any]] | None = None,
    champion: Mapping[str, float] | None = None,
) -> list[str]:
    """What a verdict on this tier would lack, each with the command that mends it."""
    rule = RULES[track]
    null = f"`loop null {track}{'' if tier == 'validation' else f' --tier {tier}'}`"
    if not ladder:
        return [f"{tier} has no null ladder: run {null}"]
    rungs = in_order(ladder)
    problems = []
    if not set(SIGMAS) <= {float(r["sigma"]) for r in rungs}:
        problems.append(f"{tier}'s null ladder lacks some of the rungs {SIGMAS}: run {null}")
    if any(int(r["nulls"]) < MIN_NULLS for r in rungs):
        problems.append(f"{tier}'s null ladder has fewer than {MIN_NULLS} nulls a rung: run {null}")
    problems += [f"{tier}: {p}: run {null}" for p in unreadable(rule, rungs, tier)]
    if rule.averaged:
        problems += [f"{tier}: {p}" for p in cell_problems(rule.averaged, rungs, champion)]
    for fixed in rule.fixed:
        if tier not in fixed.tiers:
            continue
        if min(int(r.get("units", {}).get(fixed.measure, 0)) for r in rungs) < MIN_UNITS:
            problems.append(f"{tier}: {fixed.measure!r} rests on fewer than {MIN_UNITS} places")
        if fixed.measure not in held:
            problems.append(f"{tier}: {fixed.measure!r} has no margin: {how_to_fix(track)}")
    share = band(dev or [], ladder) if tier == "validation" else (1.0, 1.0)
    if overlap is not None and share is None:
        problems.append(
            f"dev's null ladder shares no rung with validation's: run `loop null {track} "
            "--tier dev`"
        )
    elif overlap is not None and share is not None:
        low, high = ends(ladder)
        if not (low <= overlap * share[0] and overlap * share[1] <= high):
            problems.append(
                f"{tier}'s null ladder spans overlaps {low:.3f} to {high:.3f}, not the "
                f"candidate's {overlap:.3f} on dev times {share[0]:.3f} to {share[1]:.3f}: a look "
                "could fall outside it, so this candidate gets none: close it with `loop record`"
            )
    return problems
