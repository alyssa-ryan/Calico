from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

SEED = 20261113
DRAWS = 2000
MIN_JUDGED = 20
MIN_PAIRS = 50
MIN_CLASS = 5
SET_PARTS = ("reuse", "anchor_repeat", "pair_repeat")
PRIMARY = {
    "strongest-yours": "precision",
    "strongest-general": "kept_auc",
    "story-yours": "rated_auc",
    "story-general": "unfit_located",
}

Pick = dict[str, int] | None
Results = dict[str, Any]
Part = tuple[str, float, float]


@dataclass(frozen=True)
class Measure:
    units: tuple[str, ...]
    fn: Callable[[Pick], float | None]
    parts: tuple[Part, ...] = ()
    of: str = "photos"
    pools: int = 0


def read_report(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    text = gzip.decompress(raw) if path.suffix == ".gz" else raw
    return dict(json.loads(text))


def write_report(path: Path, report: dict[str, Any]) -> None:
    text = (json.dumps(report, default=float) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text, mtime=0) if path.suffix == ".gz" else text)


def times(pick: Pick, unit: str) -> float:
    return 1.0 if pick is None else float(pick.get(unit, 0))


def spread(pick: Pick, units: list[str]) -> float:
    if pick is None or not units:
        return 1.0
    return sum(pick.get(u, 0) for u in units) / len(units)


def graded(cell: str) -> bool:
    return not cell.startswith("whole")


def judged_cells(res: Results) -> set[str]:
    out = set()
    for cell, pools in res.items():
        rated = sum(v.get("rated", 0) for p in pools for v in p["places"].values())
        if graded(cell) and rated >= MIN_JUDGED:
            out.add(cell)
    return out


def ratio(parts: Sequence[Part]) -> Callable[[Pick], float | None]:
    def fn(pick: Pick) -> float | None:
        top = sum(times(pick, u) * a for u, a, _ in parts)
        bottom = sum(times(pick, u) * b for u, _, b in parts)
        return top / bottom if bottom else None

    return fn


def mean_of(fns: list[Callable[[Pick], float | None]]) -> Callable[[Pick], float | None]:
    def fn(pick: Pick) -> float | None:
        vals = [v for f in fns if (v := f(pick)) is not None]
        return float(np.mean(vals)) if vals else None

    return fn


def within_units(parts: Iterable[Part]) -> tuple[str, ...]:
    return tuple(sorted({unit for unit, _, bottom in parts if bottom}))


def pooled(parts: Sequence[Part], of: str) -> Measure:
    return Measure(within_units(parts), ratio(parts), tuple(parts), of)


def by_place_mean(parts: Sequence[Part], of: str) -> Measure:
    means = [([unit], top / bottom) for unit, top, bottom in parts if bottom]
    return Measure(within_units(parts), weighted(means), tuple(parts), of)


def over_pools(parts: list[tuple[list[str], float]]) -> Measure:
    units = tuple(sorted({u for places, _ in parts for u in places}))
    return Measure(units, weighted(parts), pools=len(parts))


def weighted(parts: list[tuple[list[str], float]]) -> Callable[[Pick], float | None]:
    def fn(pick: Pick) -> float | None:
        total = sum(spread(pick, units) for units, _ in parts)
        if not total:
            return None
        return sum(spread(pick, units) * v for units, v in parts) / total

    return fn


def lift(pool: dict[str, Any]) -> float | None:
    if not pool["picks"] or not pool["kept_base"]:
        return None
    return float((pool["kept_picks"] / pool["picks"]) / pool["kept_base"])


def strongest_measures(res: Results, cells: set[str]) -> dict[str, Measure]:
    out: dict[str, Measure] = {}
    judged: list[Part] = []
    for cell in sorted(cells):
        parts = [
            (place, v.get("liked", 0.0), v.get("rated", 0.0))
            for p in res.get(cell, [])
            for place, v in p["places"].items()
        ]
        out[f"precision:{cell}"] = pooled(parts, "photos")
        judged += parts
    out["precision"] = Measure(
        within_units(judged),
        mean_of([out[f"precision:{cell}"].fn for cell in sorted(cells)]),
        tuple(judged),
    )
    shown = [
        (place, v.get("rated", 0.0), v.get("rated_in_pool", 0.0))
        for cell, pools in res.items()
        if graded(cell)
        for p in pools
        for place, v in p["places"].items()
    ]
    out["rated_shown"] = pooled(shown, "photos")
    lifts = {}
    for cell, pools in sorted(res.items()):
        lifted = [(sorted(p["places"]), v) for p in pools if (v := lift(p)) is not None]
        if graded(cell) and lifted:
            lifts[cell] = over_pools(lifted)
            out[f"kept_lift:{cell}"] = lifts[cell]
    out["kept_lift"] = mean_over_cells(list(lifts.values()))
    laion = []
    for cell, pools in sorted(res.items()):
        ranked = [
            (sorted(p["places"]), float(v)) for p in pools if (v := p.get("laion_pct")) is not None
        ]
        if graded(cell) and ranked:
            laion.append(over_pools(ranked))
    out["laion_pct"] = mean_over_cells(laion)
    out["low_priority_share"] = over_pools(
        [
            (sorted(p["places"]), p["low_priority_picks"] / p["picks"])
            for pools in res.values()
            for p in pools
            if p.get("low_priority_pool") and p["picks"]
        ]
    )
    kept: dict[str, Part] = {}
    within: dict[str, Part] = {}
    kinds: dict[str, dict[str, Part]] = collections.defaultdict(dict)
    for cell, pools in sorted(res.items()):
        if not cell.startswith("place@"):
            continue
        for p in pools:
            unit = p["unit"]
            if "kept_auc" in p and unit not in kept and p["kept_auc"][1] >= MIN_PAIRS:
                kept[unit] = (unit, *p["kept_auc"])
            for kind, (concordant, pairs) in p["auc"].items():
                kinds[kind].setdefault(unit, (unit, concordant, pairs))
            if "all" in p["auc"] and min(p.get("classes", (0, 0))) >= MIN_CLASS:
                within.setdefault(unit, (unit, *p["auc"]["all"]))
    out["kept_auc"] = by_place_mean([kept[u] for u in sorted(kept)], "pairs")
    out["auc_within"] = by_place_mean([within[u] for u in sorted(within)], "pairs")
    for kind, got in kinds.items():
        out[f"auc_{kind}"] = pooled([got[u] for u in sorted(got)], "pairs")
    out["repeat_excess"] = over_pools(
        [
            (sorted(p["places"]), p["repeat"] - p["repeat_random"])
            for pools in res.values()
            for p in pools
        ]
    )
    return out


def mean_over_cells(cells: list[Measure]) -> Measure:
    return Measure(
        tuple(sorted({u for m in cells for u in m.units})),
        mean_of([m.fn for m in cells]),
        pools=sum(m.pools for m in cells),
    )


def set_key(s: dict[str, Any]) -> str:
    return f"{s['pool']}|{s['unit']}"


def together(groups: Sequence[Sequence[str]]) -> list[str]:
    """Each group's cluster: groups that share a place, directly or through others, are one."""
    root: dict[str, str] = {}

    def find(place: str) -> str:
        while root.setdefault(place, place) != place:
            place = root[place]
        return place

    for group in groups:
        for place in group[1:]:
            first, second = sorted((find(group[0]), find(place)))
            root[second] = first
    return [find(group[0]) for group in groups]


def story_measures(res: Results) -> dict[str, Measure]:
    sessions = [res["sessions"][s] for s in sorted(res["sessions"])]
    sets = [s for s in res["sets"] if s["result"] and s["random"]]
    done = res["finished"]
    if any("places" not in x for x in (*sessions, *sets)) or (
        done and "finished_places" not in res
    ):
        raise SystemExit(
            "this report does not say which places its stories are at: run the harness again"
        )
    at = together([v["places"] for v in sessions])
    out = {
        name: pooled([(u, v[top], v[n]) for u, v in zip(at, sessions, strict=True)], of)
        for name, top, n, of in (
            ("rated_auc", "concordant", "pairs", "pairs"),
            ("unfit_located", "unfit_hits", "unfit_n", "stories"),
        )
    }

    def excess(names: tuple[str, ...]) -> Measure:
        return over_pools(
            [
                (s["places"], float(np.mean([s["result"][n] - s["random"][n] for n in names])))
                for s in sets
            ]
        )

    out["set_repetition"] = excess(SET_PARTS)
    out["within"] = excess(("within",))
    out["siglip"] = excess(("siglip",))
    out["low_priority_share"] = over_pools(
        [
            (s["places"], s["low_priority_photos"] / (3 * len(s["stories"])))
            for s in sets
            if s.get("low_priority_pool") and s["stories"]
        ]
    )
    out["filled"] = over_pools([(s["places"], min(1.0, len(s["stories"]) / s["k"])) for s in sets])
    where = together(res["finished_places"]) if done else []
    stories: dict[str, list[float]] = collections.defaultdict(list)
    for unit, beats in zip(where, done, strict=True):
        stories[unit].append(float(beats))
    out["finished_beats_swaps"] = by_place_mean(
        [(unit, sum(beats), float(len(beats))) for unit, beats in sorted(stories.items())],
        "stories",
    )
    return out


def measures(track: str, res: Results, cells: set[str] | None = None) -> dict[str, Measure]:
    if track.startswith("strongest"):
        return strongest_measures(res, judged_cells(res) if cells is None else cells)
    return story_measures(res)


def jackknife(units: tuple[str, ...], fn: Callable[[Pick], float | None]) -> float | None:
    n = len(units)
    if n < 2:
        return None
    whole = dict.fromkeys(units, 1)
    left_out = [fn({**whole, unit: 0}) for unit in units]
    vals = np.array([np.nan if v is None else v for v in left_out])
    if np.isnan(vals).any():
        return None
    return float(np.sqrt((n - 1) / n * np.square(vals - vals.mean()).sum()))


def around(point: float, se: float, units: int, share: float) -> list[float]:
    reach = float(stats.t.ppf((1 + share) / 2, units - 1)) * se
    return [point - reach, point + reach]


def describe(units: tuple[str, ...], fn: Callable[[Pick], float | None]) -> dict[str, Any]:
    point = fn(None)
    se = jackknife(units, fn)
    if point is None or se is None:
        return {"point": point, "units": len(units)}
    return {
        "point": point,
        "interval_90": around(point, se, len(units), 0.90),
        "interval_99": around(point, se, len(units), 0.99),
        "se": se,
        "units": len(units),
    }


def counted(m: Measure) -> dict[str, Any]:
    if m.pools:
        return {"pools": m.pools}
    tops: dict[str, float] = collections.defaultdict(float)
    bottoms: dict[str, float] = collections.defaultdict(float)
    for unit, top, bottom in m.parts:
        tops[unit] += top
        bottoms[unit] += bottom
    each = [tops[u] / n for u, n in bottoms.items() if n]
    if not each:
        return {}
    total = sum(bottoms.values())
    return {
        "pooled": sum(tops.values()) / total,
        "place_mean": float(np.mean(each)),
        m.of: round(total),
    }


def speed(track: str, res: Results) -> float:
    if track.startswith("strongest"):
        return max((p["seconds"] for pools in res.values() for p in pools), default=0.0)
    return max((s["seconds"] for s in res["sets"]), default=0.0)


def overlap(track: str, a: Results, b: Results) -> float | None:
    shares = []
    if track.startswith("strongest"):
        for cell, pools in a.items():
            theirs = {p["unit"]: p for p in b.get(cell, [])}
            for p in pools:
                q = theirs.get(p["unit"])
                if q is not None and p["pick_rows"]:
                    both = set(p["pick_rows"]) & set(q["pick_rows"])
                    shares.append(len(both) / len(p["pick_rows"]))
    else:
        theirs = {(set_key(s), s["k"]): s for s in b["sets"]}
        for s in a["sets"]:
            q = theirs.get((set_key(s), s["k"]))
            mine = {i for story in s["stories"] for i in story}
            if q is not None and mine:
                other = {i for story in q["stories"] for i in story}
                shares.append(len(mine & other) / len(mine))
    return float(np.mean(shares)) if shares else None


def summary(report: dict[str, Any], name: str) -> dict[str, Any]:
    res = report["results"][name]
    out = {
        k: {**describe(m.units, m.fn), **counted(m)}
        for k, m in measures(report["track"], res).items()
    }
    out["seconds"] = {"point": speed(report["track"], res)}
    return out


def paired(report: dict[str, Any], champion: str, candidate: str) -> dict[str, Any]:
    track = report["track"]
    a, b = report["results"][champion], report["results"][candidate]
    cells = judged_cells(a) & judged_cells(b) if track.startswith("strongest") else None
    ma, mb = measures(track, a, cells), measures(track, b, cells)
    out: dict[str, Any] = {}
    for key in sorted(set(ma) & set(mb)):
        fa, fb = ma[key].fn, mb[key].fn

        def diff(
            pick: Pick,
            fa: Callable[[Pick], float | None] = fa,
            fb: Callable[[Pick], float | None] = fb,
        ) -> float | None:
            x, y = fa(pick), fb(pick)
            return None if x is None or y is None else y - x

        got = describe(tuple(sorted(set(ma[key].units) | set(mb[key].units))), diff)
        out[key] = {
            "difference": got.pop("point"),
            "champion": fa(None),
            "candidate": fb(None),
            **got,
        }
    out["seconds"] = {"champion": speed(track, a), "candidate": speed(track, b)}
    out["overlap"] = overlap(track, a, b)
    return out


def two_stage(report: dict[str, Any], champion: str, candidate: str) -> dict[str, list[float]]:
    """A 90% interval for the paired difference that draws places, then the rated photos
    within each drawn place: precision's over the photos either list picked."""
    dev = report.get("dev")
    if report["tier"] != "dev" or not dev or not report["track"].startswith("strongest"):
        return {}
    arms = [report["results"][champion], report["results"][candidate]]
    cells = sorted(judged_cells(arms[0]) & judged_cells(arms[1]))
    rated = {
        place: {k: n for n, k in enumerate(v["keys"]) if v["liked"][n] is not None}
        for place, v in dev["photos"].items()
    }
    liked = {
        place: np.array([v["liked"][n] for n in rated[place].values()], dtype=bool)
        for place, v in dev["photos"].items()
    }
    spot = {p: {k: i for i, k in enumerate(keys)} for p, keys in rated.items()}
    place_of = {k: p for p, keys in rated.items() for k in keys}
    picked = [
        [
            [k for pool in arm[cell] for k in pool.get("pick_keys", ()) if k in place_of]
            for cell in cells
        ]
        for arm in arms
    ]
    at = [[collections.defaultdict[str, list[int]](list) for _ in cells] for _ in arms]
    union: dict[str, set[int]] = collections.defaultdict(set)
    for arm, lists in zip(at, picked, strict=True):
        for rows, keys in zip(arm, lists, strict=True):
            for k in keys:
                rows[place_of[k]].append(spot[place_of[k]][k])
                union[place_of[k]].add(spot[place_of[k]][k])
    scores = [
        {
            p: np.array([dev["scores"][name][p][n] for n in rated[p].values()], dtype=float)
            for p in rated
        }
        for name in (champion, candidate)
    ]
    enough = [
        p
        for p in sorted(rated)
        if min(liked[p].sum(), (~liked[p]).sum()) >= MIN_CLASS
        and all(np.isfinite(s[p]).all() for s in scores)
    ]
    rng = np.random.default_rng(SEED)

    def precision() -> float | None:
        totals = np.zeros((2, len(cells), 2))
        for p in rng.choice(sorted(union), size=len(union)):
            mine = sorted(union[p])
            weight = np.zeros(len(liked[p]))
            np.add.at(weight, rng.choice(mine, size=len(mine)), 1.0)
            for a, arm in enumerate(at):
                for c, rows in enumerate(arm):
                    w = weight[rows[p]] if p in rows else np.zeros(0)
                    totals[a, c] += (w @ liked[p][rows[p]] if len(w) else 0.0, w.sum())
        ok = (totals[:, :, 1] > 0).all(axis=0)
        if not ok.any():
            return None
        share = totals[:, ok, 0] / totals[:, ok, 1]
        return float(share[1].mean() - share[0].mean())

    def auc_within() -> float | None:
        moves = []
        for p in rng.choice(enough, size=len(enough)):
            rows = rng.integers(0, len(liked[p]), len(liked[p]))
            good = liked[p][rows]
            if good.any() and not good.all():
                was, now = (above(s[p][rows][good], s[p][rows][~good]) for s in scores)
                moves.append(now - was)
        return float(np.mean(moves)) if moves else None

    out = {}
    for name, draw, units in (("precision", precision, union), ("auc_within", auc_within, enough)):
        vals = [v for _ in range(DRAWS if units else 0) if (v := draw()) is not None]
        if vals:
            out[name] = [float(np.quantile(vals, 0.05)), float(np.quantile(vals, 0.95))]
    return out


def above(pos: np.ndarray, neg: np.ndarray) -> float:
    less = pos[:, None] > neg[None, :]
    return float((less + 0.5 * (pos[:, None] == neg[None, :])).mean())


def ladder(report: dict[str, Any]) -> list[dict[str, Any]]:
    champion = report["champion"]
    rungs: dict[float, list[dict[str, Any]]] = collections.defaultdict(list)
    for name, info in report["configs"].items():
        if info.get("null"):
            rungs[float(info["null"]["sigma"])].append(paired(report, champion, name))
    out = []
    for sigma, runs in sorted(rungs.items()):
        rung: dict[str, Any] = {"sd": {}, "sd_centred": {}, "se": {}, "units": {}}
        for key in runs[0]:
            if key in ("seconds", "overlap") or any(key not in r for r in runs):
                continue
            moved = [r[key]["difference"] for r in runs if r[key].get("difference") is not None]
            errors = [r[key]["se"] for r in runs if "se" in r[key]]
            if not moved or not errors:
                continue
            away = float(np.sqrt(np.mean(np.square(moved))))
            rung["se"][key] = float(np.mean(errors))
            rung["sd"][key] = max(away, rung["se"][key])
            rung["units"][key] = min(r[key]["units"] for r in runs)
            if len(moved) > 1:
                rung["sd_centred"][key] = float(np.std(moved, ddof=1))
        out.append(
            {
                "sigma": sigma,
                "nulls": len(runs),
                "overlap": float(np.mean([r["overlap"] for r in runs])),
                **rung,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report")
    parser.add_argument("--candidate")
    parser.add_argument("--ladder", action="store_true")
    parser.add_argument("--cells", action="store_true")
    args = parser.parse_args()
    report = read_report(Path(args.report))
    champion = report["champion"]
    out: dict[str, Any] = {"track": report["track"], "tier": report["tier"], "report": args.report}
    out["champion"] = {champion: summary(report, champion)}
    if args.candidate:
        out["paired"] = paired(report, champion, args.candidate)
        for key, interval in two_stage(report, champion, args.candidate).items():
            out["paired"][key]["two_stage_90"] = interval
    if args.ladder:
        out["ladder"] = ladder(report)
    if not args.cells:
        for block in (out["champion"][champion], out.get("paired", {})):
            for key in [k for k in block if ":" in k]:
                del block[key]
    sys.stdout.write(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
