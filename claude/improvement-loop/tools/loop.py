from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import configs
import guard
import ledger
import lock
import margins
import receipts
import reviews
import verdict
from guard import REAL_HOME, REPO, STATE, Refused, git

sys.path.insert(0, str(REPO / "scripts"))
import public_check

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

HOMES = STATE / "homes"
CURRENT = STATE / "home"
LOGS = STATE / "logs"
SCREENS = guard.LOOP / "proposals" / "screens"
REPORTS = guard.LOOP / "reports"
TOOLS = "claude/improvement-loop/tools/"
BATCH_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
ROOM_MEASURE = "set_repetition"
FINISHED = "finished_beats_swaps"


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def stamp() -> str:
    return now().strftime("%Y%m%d-%H%M%S")


def fingerprint(home: Path) -> dict[str, object]:
    out: dict[str, object] = {}
    for name in ("ratings", "labels"):
        digest = hashlib.sha256()
        count = 0
        for f in sorted((home / name).rglob("*")):
            if f.is_file():
                digest.update(f.relative_to(home).as_posix().encode())
                digest.update(hashlib.sha256(f.read_bytes()).digest())
                count += 1
        out[name] = {"files": count, "sha256": digest.hexdigest()}
    return out


def current_home() -> Path:
    if not CURRENT.exists():
        raise Refused("no copy of the home yet: run `loop home`")
    return CURRENT.resolve()


def snapshot_meta(home: Path) -> dict[str, object]:
    meta = home.parent / f"{home.name}.json"
    return dict(json.loads(meta.read_text())) if meta.exists() else {}


def make_copy() -> Path:
    if not REAL_HOME.is_dir():
        raise Refused(f"no calico home at {REAL_HOME}")
    HOMES.mkdir(parents=True, exist_ok=True)
    (STATE / ".metadata_never_index").touch()
    target = HOMES / stamp()
    say(f"cloning {REAL_HOME} -> {target} (APFS clone, no extra disk)")
    subprocess.run(["cp", "-cR", str(REAL_HOME), str(target)], check=True)
    meta = {
        "taken_at": now().isoformat(timespec="seconds"),
        "source": str(REAL_HOME),
        **fingerprint(target),
    }
    (HOMES / f"{target.name}.json").write_text(json.dumps(meta, indent=1) + "\n")
    if CURRENT.is_symlink():
        CURRENT.unlink()
    CURRENT.symlink_to(target.relative_to(STATE))
    return target


def cache_of(home: Path) -> Path:
    return STATE / "cache" / home.name


def write_profile(home: Path, mode: str = "dev") -> Path:
    tiers = guard.tier_rules(mode, home, cache_of(home))
    rules = guard.Rules(
        deny=(*guard.collection_roots(home), REAL_HOME, *tiers.deny),
        read_only=tiers.read_only,
        readable=tiers.readable,
        deny_files=tiers.deny_files,
    )
    text = guard.sandbox_profile(rules)
    path = STATE / f"sandbox-{mode}.sb"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return path


WATCHED = ("src/", "claude/improvement-loop/tools/", "claude/improvement-loop/tracks/")


def uncommitted() -> list[str]:
    return sorted(f for f in changed_files() if f.startswith(WATCHED))


def refuse_uncommitted(why: str) -> None:
    changed = uncommitted()
    if changed:
        raise Refused(f"commit first: {why}, and these differ from it: {changed}")


def staged() -> list[str]:
    names = git("diff", "--cached", "--name-only").split("\n")
    if guard.has_private():
        names += guard.private_git("diff", "--cached", "--name-only").split("\n")
    return [name for name in names if name]


def refuse_uncommittable() -> None:
    """Refuses what `commit` would refuse whatever files it was given."""
    guard.require_branch()
    guard.commit_message("Loop: a check")
    waiting = staged()
    if waiting:
        raise Refused(
            f"already staged: {waiting}; the loop stages only its own files. "
            "Unstage them (`git restore --staged`, in the repository that holds them) first"
        )


def trees() -> dict[str, str]:
    return {folder: git("rev-parse", f"HEAD:{folder.rstrip('/')}").strip() for folder in WATCHED}


def tools_sha256() -> str:
    digest = hashlib.sha256()
    tools = guard.LOOP / "tools"
    for f in sorted(p for kind in ("py", "toml", "json") for p in tools.glob(f"*.{kind}")):
        digest.update(f.name.encode())
        digest.update(hashlib.sha256(f.read_bytes()).digest())
    return digest.hexdigest()


def sandbox_env(home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("LOOP_SPLITS", None)
    env.pop("LOOP_CACHE", None)
    env.update(
        LOOP_HEAD=git("rev-parse", "HEAD").strip(),
        LOOP_DIRTY=" ".join(uncommitted()),
        LOOP_TOOLS_SHA256=tools_sha256(),
        LOOP_MEASURES=lock.now(),
        CALICO_HOME=str(home),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LOOP_SNAPSHOT=home.name,
        LOOP_REPO=str(REPO),
        PYTHONPATH=str(guard.LOOP / "tools"),
    )
    return env


def run_sandboxed(
    argv: list[str], extra_env: dict[str, str] | None = None, *, mode: str = "dev"
) -> int:
    home = current_home()
    profile = write_profile(home, mode)
    env = sandbox_env(home)
    if extra_env:
        env.update(extra_env)
    command = ["sandbox-exec", "-f", str(profile), "uv", "run", "--no-sync", *argv]
    return subprocess.run(command, cwd=REPO, env=env, check=False).returncode


def src_tree(commit: str) -> str:
    return git("rev-parse", f"{commit}:src").strip()


def refuse_as_champion(track: str, config: str, options_sha256: str) -> None:
    if options_sha256 == configs.champion_sha256(track):
        raise Refused(f"{config} does exactly as the champion does")


def refuse_reference(track: str, config: str, options_sha256: str) -> None:
    for row in ledger.references(track):
        path = guard.REPO / row["path"]
        now_ = configs.options_sha256(path) if path.exists() else ""
        if options_sha256 in (row["options_sha256"], now_):
            raise Refused(
                f"{config} is the reference of {track}'s fixed margins: its look would show the "
                "margins, so it is never a candidate"
            )


def pins(track: str, config: str) -> dict[str, Any]:
    """What a registration will be judged by, as it stands now."""
    candidate = configs.options_sha256(guard.track_config(track, config))
    champion = configs.champion_sha256(track)
    refuse_as_champion(track, config, candidate)
    refuse_reference(track, config, candidate)
    return {
        "candidate": {"path": config, "options_sha256": candidate},
        "champion": champion,
        "ladders": {tier: ledger.ladder_sha256(track, tier) for tier in TIERS_WITH_A_LADDER},
        "rules": lock.rules_now(track),
        "measures": lock.now(),
    }


TIERS_WITH_A_LADDER = ("dev", "validation")


def refuse_unready(
    track: str, *, attempt: dict[str, Any] | None = None, overlap: float | None = None
) -> None:
    """Refuses what a verdict could not decide, before a registration or a look is spent."""
    outdated = margins.outdated(track)
    problems = [outdated] if outdated else []
    ladders = {
        tier: ledger.pinned_ladder(attempt, tier) if attempt else ledger.ladder(track, tier)
        for tier in TIERS_WITH_A_LADDER
    }
    every_fixed = {fixed.measure for fixed in verdict.RULES[track].fixed}
    for tier, rungs in ladders.items():
        null = f"`loop null {track}{'' if tier == 'validation' else f' --tier {tier}'}`"
        if rungs and ledger.ladder_measures(track, tier) != lock.now():
            problems.append(f"{tier}'s null ladder was made with other measures: run {null}")
        elif rungs and ledger.ladder_champion(track, tier) != configs.champion_sha256(track):
            problems.append(f"{tier}'s null ladder is of another champion: run {null}")
        else:
            problems += verdict.ready(
                track,
                rungs,
                tier=tier,
                held=every_fixed if outdated else margins.held(track, tier),
                overlap=overlap,
                dev=ladders["dev"],
                champion=None if attempt or not rungs else champion_cells(track, tier),
            )
            if rungs and ledger.ladder_src(track, tier) != src_tree("HEAD"):
                say(
                    f"note: src/ has changed since {tier}'s null ladder was made. If the champion "
                    f"behaves otherwise now, run {null}"
                )
    if problems:
        raise Refused(f"no verdict could be given on {track}: " + "; ".join(problems))


def same_pair(look: dict[str, Any], track: str, pinned: dict[str, Any]) -> bool:
    import summarize

    registered = ledger.registration(look["attempt"])
    wanted = (pinned["candidate"]["options_sha256"], pinned["champion"])
    pinned_then = registered.get("candidate", {}).get("options_sha256"), registered.get("champion")
    if pinned_then == wanted:
        return True
    report = summarize.read_report(REPO / look["report"])
    sources = {name: str(c["sha"]) for name, c in report["configs"].items()}
    champion = sources.pop(report["champion"])
    files = [guard.REPO / c for c in look["configs"]]
    then = {configs.options_sha256_then(f, s) for f in files for s in sources.values()} - {None}
    if then and wanted[0] not in then:
        return False
    before = configs.options_sha256_then(configs.champion(track), champion)
    if before is not None and before != wanted[1]:
        return False
    if not then or before is None:
        raise Refused(
            f"{look['attempt']}'s look may have been of this candidate, but the config it read "
            f"cannot be found ({look['configs']} or the champion's): ask the owner to restore it"
        )
    return True


def refuse_looked_at(track: str, pinned: dict[str, Any]) -> None:
    for row in ledger.validation_looks(track):
        if same_pair(row, track, pinned):
            raise Refused(
                f"this candidate had its look against this champion as {row['attempt']}, whatever "
                "came of it. A config with other options is a new candidate"
            )


def refuse_undecided(track: str, attempt: str) -> None:
    for other in ledger.open_attempts(track):
        if other != attempt and ledger.has_looked(other):
            raise Refused(
                f"{other} has had its look and has no verdict, and a pass would move the champion "
                f"under {attempt}: run `loop decide {other}` first"
            )


def refuse_failed_on_dev(attempt: str, reading: dict[str, Any]) -> None:
    failed = [c["measure"] for c in reading["checks"] if c["check"] == "fixed" and not c["ok"]]
    if failed:
        raise Refused(
            f"{attempt} fell past its fixed guard on dev ({', '.join(failed)}), so it gets no "
            "look: close it as 'fail' with `loop record`"
        )


def refuse_open(track: str, what: str) -> None:
    open_ = ledger.open_attempts(track)
    if open_:
        raise Refused(f"{what} may not change while {open_} are open: close them first")


def refuse_moved(row: dict[str, Any]) -> None:
    """Refuses an attempt whose measures, champion or rules are not as it was registered."""
    track = row["track"]
    if "champion" not in row:
        raise Refused(f"{row['id']} pins nothing: close it and register it again")
    if ledger.void_of(row["id"]) is not None:
        raise Refused(f"the owner voided {row['id']}: close it as 'fail' with `loop record`")
    lock.refuse_stale(
        registered=row["measures"],
        ladder=ledger.ladder_measures(track),
        current=lock.now(),
        track=track,
        tier="validation",
        go_on=go_on(row["id"]),
    )
    lock.refuse_other_rules(row["rules"], track, go_on(row["id"]))
    if row["champion"] != configs.champion_sha256(track):
        raise Refused(
            f"{track}'s champion changed since {row['id']} was registered: {go_on(row['id'])}"
        )


def go_on(attempt: str) -> str:
    if ledger.has_looked(attempt):
        return (
            "its look is spent, so put back what changed and run `loop decide`, or the owner "
            f"voids it in {ledger.VOIDS.name}"
        )
    return "close it with `loop record` and register it again"


def refuse_unpinned(track: str, attempt: str, given: list[str]) -> dict[str, Any]:
    row = ledger.registration(attempt)
    refuse_moved(row)
    if len(given) != 1:
        raise Refused(f"a look takes exactly one --config, not {len(given)}")
    if (
        configs.options_sha256(guard.track_config(track, given[0]))
        != row["candidate"]["options_sha256"]
    ):
        raise Refused(f"{given[0]} is not the candidate {attempt} was registered with")
    refuse_reference(track, given[0], row["candidate"]["options_sha256"])
    refuse_looked_at(track, row)
    refuse_undecided(track, attempt)
    quick = ledger.quick_of(attempt, src_tree("HEAD"))
    if quick is None:
        raise Refused(
            f"{attempt} has no dev reading of the code as it stands: run "
            f"`loop quick REPORT --candidate NAME --attempt {attempt}` first"
        )
    refuse_failed_on_dev(attempt, quick["reading"])
    refuse_unready(track, attempt=row, overlap=quick["overlap"])
    return refuse_untimed(row)


def timing_key(row: dict[str, Any]) -> dict[str, str]:
    harness = (guard.LOOP / "tools" / "harness.py").relative_to(REPO).as_posix()
    return {
        "candidate": row["candidate"]["options_sha256"],
        "champion": row["champion"],
        "src": src_tree("HEAD"),
        "harness": git("rev-parse", f"HEAD:{harness}").strip(),
        "home": current_home().name,
    }


def timing_runs(key: dict[str, str]) -> list[dict[str, Any]]:
    rows = ledger.read(ledger.LOOKS)
    return [
        run for r in rows if r.get("kind") == "time" and r.get("key") == key for run in r["runs"]
    ]


def refuse_untimed(row: dict[str, Any]) -> dict[str, Any]:
    """The timing that lets an attempt look: of this candidate and code, within the limit."""
    runs = timing_runs(timing_key(row))
    if not runs:
        raise Refused(
            f"{row['id']} is not timed for the code as it stands: run `loop time {row['id']}`"
        )
    reading = timed(runs)
    if not reading["ok"]:
        slow = (
            f"{row['id']} is too slow ({reading['candidate']:.2f} s at its slowest pool against "
            f"the champion's {reading['champion']:.2f} s)"
        )
        if len(runs) < verdict.TIMING_GOES * verdict.TIMING_RUNS:
            raise Refused(f"{slow}: run `loop time {row['id']}` again; that reading is final")
        raise Refused(f"{slow}: it gets no look; close it as 'fail' with `loop record`")
    return reading


def timed(runs: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        return verdict.timed(runs)
    except verdict.NoBarError as exc:
        raise Refused(str(exc)) from None


def run_harness(
    track: str, tier: str, given: list[Path], out: Path, *, nulls: str = "", seeds: int = 0
) -> None:
    argv = ["python", str(guard.LOOP / "tools" / "harness.py"), track, "--tier", tier]
    for config in given:
        argv += ["--config", str(config)]
    if nulls:
        argv += ["--nulls", nulls, "--null-seeds", str(seeds)]
    argv += ["--out", str(out)]
    code = run_sandboxed(argv, mode=guard.look_mode(tier))
    if code != 0 or not out.exists():
        raise Refused(f"the {tier} evaluation failed (exit {code}); no look was logged")


def look(
    track: str,
    tier: str,
    attempt: str | None,
    given: list[str],
    *,
    final: bool = False,
    nulls: str = "",
    seeds: int = verdict.MIN_NULLS,
) -> Path:
    refuse_uncommittable()
    bad = ledger.verify_splits()
    if bad:
        raise Refused(f"the frozen splits changed ({bad}); no look until they are restored")
    refuse_uncommitted("a look is tied to a commit")
    kind = "null" if nulls else "look"
    n = 0 if nulls else ledger.may_look(track, tier, attempt, final=final)
    timing = None
    if not nulls and tier == "validation" and attempt:
        receipts.refuse_look(attempt)
        timing = refuse_unpinned(track, attempt, given)
    epoch = int(ledger.bars()[track].get("validation_epoch", 1))
    name = "nulls" if nulls else f"look{n}"
    out = guard.LOOP / "reports" / track / tier / f"{stamp()}-{name}.json.gz"
    files = [guard.track_config(track, c) for c in given]
    run_harness(track, tier, files, out, nulls=nulls, seeds=seeds)
    ledger.log_look(
        {
            "track": track,
            "tier": tier,
            "kind": kind,
            "epoch": epoch,
            "n": n,
            "attempt": attempt,
            "final": final,
            "configs": given,
            "head": head(),
            "report": rel(out),
            "report_sha256": file_sha256(out),
            **({"timing": timing} if timing else {}),
        }
    )
    return out


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmd_look(args: argparse.Namespace) -> int:
    out = look(args.track, "validation", args.attempt, args.config)
    answers = changed_in([rel(receipts.DECISIONS)])
    commit(
        [rel(out), rel(ledger.LOOKS), *answers],
        f"Loop: {args.track} validation look for {args.attempt}",
    )
    say(rel(out))
    return 0


def cmd_locked(args: argparse.Namespace) -> int:
    out = look(args.track, "locked", None, args.config, final=args.final)
    commit([rel(out), rel(ledger.LOOKS)], f"Loop: {args.track} locked look")
    say(rel(out))
    return 0


def cmd_null(args: argparse.Namespace) -> int:
    import summarize

    refuse_open(args.track, "the null ladders")
    name = ledger.ladder_name(args.tier)
    out = look(args.track, args.tier, None, [], nulls=args.sigmas, seeds=args.seeds)
    rungs = summarize.ladder(summarize.read_report(out))
    reason = f"nulls of the champion on {args.tier}: {rel(out)}"
    for part, value in (
        ("", rungs),
        ("_measures", lock.now()),
        ("_champion", configs.champion_sha256(args.track)),
        ("_src", src_tree("HEAD")),
    ):
        ledger.bar({"track": args.track, "name": name + part, "value": value, "reason": reason})
    commit(
        [rel(out), rel(ledger.LOOKS), rel(ledger.BARS)],
        f"Loop: {args.track} {args.tier} null ladder ({args.sigmas})",
    )
    say(json.dumps(rungs, indent=1))
    held = {fixed.measure for fixed in verdict.RULES[args.track].fixed}
    problems = verdict.ready(
        args.track, rungs, tier=args.tier, held=held, champion=champion_cells(args.track, args.tier)
    )
    if problems:
        say("no verdict can be given by this ladder: " + "; ".join(problems))
    return 0


def dev_report(path: Path, name: str) -> dict[str, Any]:
    import summarize

    report = summarize.read_report(path)
    if report["tier"] != "dev":
        raise Refused(f"{path.name} is a {report['tier']} report; `loop quick` reads dev's")
    if name not in report["configs"] or name == report["champion"]:
        raise Refused(f"{name} is not a candidate in {path.name}")
    if report["quick"]:
        raise Refused(
            f"{path.name} leaves out a pool that the null ladder holds: run the harness again "
            "without --quick"
        )
    if report.get("measures") != lock.now():
        raise Refused(f"{path.name} was made with other measures: run the harness again")
    champion = report["configs"][report["champion"]]["options_sha256"]
    if champion != configs.champion_sha256(report["track"]):
        raise Refused(f"the champion has changed since {path.name}: run the harness again")
    return report


def reading_for(report: dict[str, Any], candidate: str, attempt: str) -> dict[str, Any]:
    """The registration a dev reading is logged for, if it may be."""
    row = ledger.registration(attempt)
    if attempt not in ledger.open_attempts(report["track"]):
        raise Refused(f"{attempt} is not an open attempt of {report['track']}")
    refuse_moved(row)
    if candidate != row["candidate"]["options_sha256"]:
        raise Refused(f"the report's config is not the candidate {attempt} was registered with")
    if report["dirty"]:
        raise Refused(f"the report was made from uncommitted files: {report['dirty']}")
    src = src_tree("HEAD")
    if src_tree(report["head"]) != src:
        raise Refused(
            "the report was made by other code than a look would run (src/ differs): run the "
            "harness again"
        )
    logged = ledger.quick_of(attempt, src)
    if logged:
        raise Refused(
            f"{attempt} has its dev reading, logged {logged['at']} for {logged['attempt']}: "
            "the first reading binds"
        )
    return row


def refuse_registered(track: str, candidate: str) -> None:
    for attempt in ledger.open_attempts(track):
        pinned = ledger.registration(attempt).get("candidate", {})
        if pinned.get("options_sha256") == candidate:
            raise Refused(f"this candidate is registered: read it with `--attempt {attempt}`")


def cmd_quick(args: argparse.Namespace) -> int:
    """A dev report read as a look would be, against dev's own ladder. Logs nothing but an
    attempt's first reading."""
    import summarize

    path = (REPO / args.report).resolve()
    report = dev_report(path, args.candidate)
    track, champion = report["track"], report["champion"]
    candidate = report["configs"][args.candidate]["options_sha256"]
    if args.attempt:
        row = reading_for(report, candidate, args.attempt)
        folder = REPO / "claude" / "improvement-loop" / "reports" / track / "dev"
        if path.parent != folder:
            raise Refused(f"an attempt's dev report is kept in {rel(folder)}, not at {path}")
        rungs, lines = ledger.pinned_ladder(row, "dev"), row.get("guard_lines")
    else:
        refuse_registered(track, candidate)
        lock.refuse_stale(
            registered=None,
            ladder=ledger.ladder_measures(track, "dev"),
            current=lock.now(),
            track=track,
            tier="dev",
        )
        if ledger.ladder_champion(track, "dev") != configs.champion_sha256(track):
            raise Refused(
                f"{track}'s dev null ladder is of another champion: run "
                f"`loop null {track} --tier dev` first"
            )
        rungs, lines = ledger.ladder(track, "dev"), None
    paired = summarize.paired(report, champion, args.candidate)
    try:
        found = margins.decide(track, paired, rungs, tier="dev", lines=lines)
    except (verdict.OutsideLadderError, verdict.NoMarginError) as exc:
        raise Refused(str(exc)) from None
    except verdict.NoBarError as exc:
        raise Refused(f"{exc} (for dev: `loop null {track} --tier dev`)") from None
    two_stage = summarize.two_stage(report, champion, args.candidate)
    shown = {"candidate": args.candidate, "tier": "dev", **found, "two_stage_90": two_stage}
    say(json.dumps(shown, indent=1))
    if not args.attempt:
        say("read on dev: nothing logged; a verdict comes from `loop look` and `loop decide`")
        return 0
    with unwritten_if_refused(ledger.LOOKS):
        ledger.log_look(
            {
                "track": track,
                "tier": "dev",
                "kind": "quick",
                "attempt": args.attempt,
                "candidate": args.candidate,
                "head": head(),
                "src": src_tree("HEAD"),
                "report": rel(path),
                "report_sha256": file_sha256(path),
                "overlap": found["overlap"],
                "reading": found,
            }
        )
        commit(
            [*changed_in([rel(path)]), rel(ledger.LOOKS)],
            f"Loop: {args.attempt} dev reading",
        )
    say(f"logged as {args.attempt}'s dev reading, which binds")
    return 0


def looked_report(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
    """An attempt's look, its report and the candidate in it."""
    import summarize

    seen = ledger.look_of(row["id"])
    path = REPO / seen["report"]
    if file_sha256(path) != seen["report_sha256"]:
        raise Refused(f"{seen['report']} is not the report the look wrote")
    report = summarize.read_report(path)
    candidates = [n for n in report["configs"] if n != report["champion"]]
    if len(candidates) != 1:
        raise Refused(f"the look holds {candidates}; a verdict is on one candidate")
    held = report["configs"][candidates[0]]["options_sha256"]
    if held != row["candidate"]["options_sha256"]:
        raise Refused(f"the look's report is not of the candidate {row['id']} was registered with")
    return seen, report, candidates[0]


def cmd_decide(args: argparse.Namespace) -> int:
    import summarize

    row = ledger.registration(args.attempt)
    track = row["track"]
    refuse_uncommitted("a verdict is tied to a commit's rules")
    refuse_moved(row)
    seen, report, candidate = looked_report(row)
    quick = ledger.quick_of(args.attempt, src_tree(seen["head"]))
    if quick is None:
        raise Refused(f"{args.attempt} has no dev reading logged of the code its look ran")
    paired = summarize.paired(report, report["champion"], candidate)
    try:
        found = margins.decide(
            track,
            paired,
            ledger.pinned_ladder(row, "validation"),
            tier="validation",
            lines=row.get("guard_lines"),
        )
    except verdict.NoBarError as exc:
        raise Refused(str(exc)) from None
    reports = ledger.reports_to_commit(
        {"quick_result": args.quick_result}, changed=changed_files(), root=REPO
    )
    with (
        unwritten_if_refused(ledger.LEDGER, undo=margins.undo()),
        unwritten_if_refused(ledger.MARGINS),
    ):
        entry = ledger.record(
            {
                "id": args.attempt,
                "quick_result": args.quick_result,
                "built": True,
                "validation": {
                    "report": seen["report"],
                    "head": report["head"],
                    "tools_sha256": report["tools_sha256"],
                    "champion": report["champion"],
                    "candidate": candidate,
                    "overlap": found["overlap"],
                    "rungs": found["rungs"],
                    "dev_reading": {k: quick[k] for k in ("attempt", "report", "report_sha256")},
                    "timing": seen.get("timing"),
                },
                "guardrails": {"checks": found["checks"], "flags": found["flags"]},
                "decision": found["decision"],
                "reason": args.reason,
            },
            head=head(),
            registered_in=registered_in(args.attempt),
            decided=True,
        )
        lowered = None
        if found["decision"] == "pass":
            lowered = margins.lower(track, args.attempt, found, quick["reading"])
        books = [rel(ledger.LEDGER), *([rel(ledger.MARGINS)] if lowered else [])]
        commit([*books, *reports], f"Loop: {entry['id']} {entry['decision']}")
    say(json.dumps(found, indent=1, ensure_ascii=False))
    if lowered:
        say(f"{track}'s fixed margins changed: {margins.SAVE} before its next verdict")
    return 0


def null_speed(track: str) -> float:
    """The champion's speed in the newest dev null run."""
    import summarize

    report = null_report(track, "dev")
    return float(summarize.speed(track, report["results"][report["champion"]]))


def null_report(track: str, tier: str) -> dict[str, Any]:
    import summarize

    rows = [
        r
        for r in ledger.read(ledger.LOOKS)
        if r.get("kind") == "null" and r["track"] == track and r["tier"] == tier
    ]
    if not rows:
        raise Refused(f"{track} has no {tier} null run: run `loop null {track} --tier {tier}`")
    return summarize.read_report(REPO / rows[-1]["report"])


def champion_cells(track: str, tier: str) -> dict[str, float] | None:
    """The champion's value in each cell its averaged measure is judged by."""
    import summarize

    cells = verdict.RULES[track].averaged
    if cells is None:
        return None
    report = null_report(track, tier)
    found = summarize.summary(report, report["champion"])
    prefix = f"{cells.measure}:"
    return {
        k: float(v["point"])
        for k, v in found.items()
        if k.startswith(prefix) and v.get("point") is not None
    }


def pool_seconds(track: str, results: dict[str, Any]) -> dict[str, float]:
    if track.startswith("strongest"):
        return {
            f"{cell}|{p['unit']}": float(p["seconds"]) for cell, ps in results.items() for p in ps
        }
    return {f"{s['pool']}|{s['unit']}|{s['k']}": float(s["seconds"]) for s in results["sets"]}


def cmd_time(args: argparse.Namespace) -> int:
    """Times an attempt's candidate against the champion on dev, before its look."""
    import summarize

    refuse_uncommittable()
    row = ledger.registration(args.attempt)
    track = row["track"]
    if args.attempt not in ledger.open_attempts(track):
        raise Refused(f"{args.attempt} is not open")
    refuse_moved(row)
    refuse_uncommitted("a timing is tied to a commit's code")
    quick = ledger.quick_of(args.attempt, src_tree("HEAD"))
    if quick is None:
        raise Refused(
            f"{args.attempt} has no dev reading of the code as it stands: run "
            f"`loop quick REPORT --candidate NAME --attempt {args.attempt}` first"
        )
    refuse_looked_at(track, row)
    refuse_failed_on_dev(args.attempt, quick["reading"])
    refuse_unready(track, attempt=row, overlap=quick["overlap"])
    key = timing_key(row)
    before = timing_runs(key)
    if len(before) >= verdict.TIMING_GOES * verdict.TIMING_RUNS:
        raise Refused(f"{args.attempt}'s timing is final: {timed(before)}")
    if before:
        reading = timed(before)
        slow = reading["champion"] > verdict.CHAMPION_SLOW * null_speed(track)
        if reading["ok"] and not slow:
            raise Refused(f"{args.attempt} is timed within the limit: {reading}")
    config = guard.track_config(track, row["candidate"]["path"])
    runs = []
    for n in range(verdict.TIMING_RUNS):
        out = STATE / "cache" / "timing" / f"{stamp()}-{n}.json.gz"
        try:
            run_harness(track, "dev", [config], out)
            report = summarize.read_report(out)
        finally:
            out.unlink(missing_ok=True)
        names = {
            info["options_sha256"]: name
            for name, info in report["configs"].items()
            if name != report["champion"]
        }
        if key["candidate"] not in names:
            raise Refused(f"the timing run did not hold {args.attempt}'s candidate")
        runs.append(
            {
                side: pool_seconds(track, report["results"][name])
                for side, name in (
                    ("champion", report["champion"]),
                    ("candidate", names[key["candidate"]]),
                )
            }
        )
    reading = timed([*before, *runs])
    with unwritten_if_refused(ledger.LOOKS):
        ledger.log_look(
            {
                "track": track,
                "tier": "dev",
                "kind": "time",
                "attempt": args.attempt,
                "key": key,
                "runs": runs,
                "reading": reading,
            }
        )
        commit([rel(ledger.LOOKS)], f"Loop: {args.attempt} timed")
    say(json.dumps(reading, indent=1))
    return 0


def repo_path(path: str) -> str:
    return (guard.REPO / path).resolve().relative_to(guard.REPO.resolve()).as_posix()


def screen_of(path: str) -> dict[str, Any]:
    named = repo_path(path)
    config = guard.REPO / named
    if not config.is_file():
        raise Refused(f"{path}: no such config")
    held = tomllib.loads(config.read_text())
    track = str(held.get("track", ""))
    if track not in guard.TRACKS:
        raise Refused(f"{path} names no track of the loop")
    guard.track_config(track, named)
    if not held.get("name"):
        raise Refused(f"{path} has no name: the report keys each config by its name")
    return {
        "track": track,
        "config": named,
        "name": str(held["name"]),
        "options_sha256": configs.options_sha256(config),
    }


def screened_in(sha: str) -> str | None:
    for row in ledger.read(ledger.LOOKS):
        if row.get("kind") == "screen" and row.get("options_sha256") == sha:
            return str(row["batch"])
    return None


def read_on_dev(track: str, own: str) -> dict[str, str]:
    """Every config's options in today's dev reports of this champion and measures, but
    this batch's own, with the report that holds it."""
    import summarize

    folder = REPORTS / track / "dev"
    champion, measures = configs.champion_sha256(track), lock.now()
    found: dict[str, str] = {}
    for path in sorted(folder.glob("*.json.gz")) if folder.is_dir() else []:
        if path.name.endswith(f"-screen-{own}.json.gz"):
            continue
        report = summarize.read_report(path)
        held, first = report.get("configs", {}), report.get("champion")
        if report.get("measures") != measures:
            continue
        if held.get(first, {}).get("options_sha256") != champion:
            continue
        for name, config in held.items():
            if name != first and config.get("options_sha256"):
                found.setdefault(str(config["options_sha256"]), rel(path))
    return found


def refuse_unscreenable(screen: dict[str, Any], batch: str, on_dev: dict[str, str]) -> None:
    track, path, sha = screen["track"], screen["config"], screen["options_sha256"]
    pinned = pins(track, path)
    refuse_registered(track, sha)
    refuse_looked_at(track, pinned)
    other = screened_in(sha)
    if other and other != batch:
        raise Refused(f"{path} was screened in {other}: a config is screened once")
    if sha in on_dev:
        raise Refused(
            f"{path} was already read on dev ({on_dev[sha]}): a screen is registered before "
            "it is read"
        )


def champion_name(track: str) -> str:
    return str(tomllib.loads(configs.champion(track).read_text())["name"])


def refuse_names(given: list[dict[str, Any]]) -> None:
    seen: set[tuple[str, str]] = set()
    for screen in given:
        track, name = screen["track"], screen["name"]
        if name == champion_name(track):
            raise Refused(f"{screen['config']} has the champion's name ({name})")
        if (track, name) in seen:
            raise Refused(f"{track} would screen the name {name} twice")
        seen.add((track, name))


def refuse_batch(name: str, given: list[dict[str, Any]], rooms: set[str]) -> None:
    if len({s["options_sha256"] for s in given}) != len(given):
        raise Refused("a config is named twice, or two do the same")
    extra = rooms - {s["config"] for s in given}
    if extra:
        raise Refused(f"{sorted(extra)} is not one of the screens")
    refuse_names(given)
    tracks = sorted({s["track"] for s in given})
    for track in tracks:
        on_dev = read_on_dev(track, name)
        for screen in (s for s in given if s["track"] == track):
            refuse_unscreenable(screen, name, on_dev)
        refuse_unready(track)


def batch_record(
    name: str, plan: str, given: list[dict[str, Any]], rooms: set[str]
) -> dict[str, Any]:
    tracks = sorted({s["track"] for s in given})
    return {
        "name": name,
        "plan": plan,
        "src": src_tree("HEAD"),
        "tools": trees()[TOOLS],
        "measures": lock.now(),
        "tracks": {
            track: {
                "champion": configs.champion_sha256(track),
                "dev_ladder": ledger.ladder_sha256(track, "dev"),
                "rules": lock.rules_now(track),
                "screens": [
                    {**{k: s[k] for k in ("config", "name", "options_sha256")},
                     "room": s["config"] in rooms}
                    for s in given
                    if s["track"] == track
                ],
            }
            for track in tracks
        },
    }  # fmt: skip


def refuse_batch_name(name: str) -> None:
    if not BATCH_NAME.fullmatch(name):
        raise Refused(f"{name!r}: a batch's name is lower-case letters, digits and hyphens")


def cmd_batch(args: argparse.Namespace) -> int:
    """Writes and commits a batch of screens: their registration, before any is read."""
    refuse_uncommittable()
    refuse_uncommitted("a batch pins the code as committed")
    refuse_batch_name(args.name)
    path = SCREENS / f"{args.name}.json"
    if path.exists():
        raise Refused(f"{rel(path)} already exists: a batch is written once")
    if not (REPO / args.plan).is_file():
        raise Refused(f"{args.plan}: no such plan")
    given = [screen_of(c) for c in args.screen]
    rooms = {repo_path(r) for r in args.room}
    refuse_batch(args.name, given, rooms)
    SCREENS.mkdir(parents=True, exist_ok=True)
    with unwritten_if_refused(path, undo=lambda: path.unlink(missing_ok=True)):
        path.write_text(
            json.dumps(batch_record(args.name, args.plan, given, rooms), indent=1) + "\n"
        )
        commit([rel(path)], f"Loop: screens {args.name} registered")
    say(f"registered {rel(path)}: run it with `loop screen {args.name}`")
    return 0


def batch_of(name: str) -> dict[str, Any]:
    refuse_batch_name(name)
    path = SCREENS / f"{name}.json"
    if not path.is_file():
        raise Refused(f"no batch {name!r} in {rel(SCREENS)}: write it with `loop batch`")
    if changed_in([rel(path)]):
        raise Refused(f"{rel(path)} differs from its commit: a batch runs as committed")
    found: dict[str, Any] = json.loads(path.read_text())
    if found.get("name") != name:
        raise Refused(f"{rel(path)} names itself {found.get('name')}: a batch runs as its own")
    return found


def refuse_moved_since(batch: dict[str, Any]) -> None:
    now_ = {"src": src_tree("HEAD"), "tools": trees()[TOOLS], "measures": lock.now()}
    moved = [k for k, v in now_.items() if batch[k] != v]
    for track, held in batch["tracks"].items():
        for part, value in (
            ("champion", configs.champion_sha256(track)),
            ("dev ladder", ledger.ladder_sha256(track, "dev")),
            ("rules", lock.rules_now(track)),
        ):
            if held[part.replace(" ", "_")] != value:
                moved.append(f"{track}'s {part}")
        for screen in held["screens"]:
            now_of = screen_of(screen["config"])
            if (now_of["options_sha256"], now_of["name"]) != (
                screen["options_sha256"],
                screen["name"],
            ):
                moved.append(screen["config"])
    if moved:
        raise Refused(f"changed since the batch was written: {moved}; write a new batch")


def unmeasured(track: str, paired: dict[str, Any]) -> list[str]:
    rule = verdict.RULES[track]
    read = {n for n, _ in rule.flags} | {f.measure for f in rule.fixed}
    return [FINISHED] if FINISHED in read and verdict.moved(paired, FINISHED, 1) is None else []


def screen_reading(track: str, path: Path, name: str) -> dict[str, Any]:
    import summarize

    report = dev_report(path, name)
    paired = summarize.paired(report, report["champion"], name)
    try:
        found = dict(margins.decide(track, paired, ledger.ladder(track, "dev"), tier="dev"))
    except verdict.OutsideLadderError as exc:
        return {"unread": str(exc)}
    except verdict.NoBarError as exc:
        raise Refused(f"{name} cannot be read ({exc}): no screen was logged") from None
    lacking = unmeasured(track, paired)
    return {**found, "unmeasured": lacking} if lacking else found


def best_ratio(found: dict[str, Any]) -> float:
    return max(
        float(c["gain"]) / float(c["bar"]) if float(c["bar"]) > 0 else math.inf
        for c in found["checks"]
        if c["check"] == "gain" and c["ok"]
    )


def repetition(found: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (c for c in found["checks"] if c["check"] == "gain" and c["measure"] == ROOM_MEASURE),
        None,
    )


def is_room(found: dict[str, Any]) -> bool:
    rep = repetition(found)
    guards = [c for c in found["checks"] if c["check"] != "gain"]
    return (
        found["decision"] == "partial"
        and rep is not None
        and float(rep["gain"]) >= float(rep["bar"]) / 2
        and float(rep["low_90"]) > 0
        and all(c["ok"] for c in guards)
    )


def refutes(found: dict[str, Any]) -> bool:
    rep = repetition(found)
    return rep is not None and float(rep["gain"]) <= -float(rep["bar"])


def finished_held(found: dict[str, Any]) -> bool:
    flagged = any(f.get("measure") == FINISHED for f in found.get("flags", []))
    return not flagged and FINISHED not in found.get("unmeasured", [])


def screen_outcome(seen: list[dict[str, Any]]) -> dict[str, Any]:
    read = sorted((s for s in seen if s["reading"] is not None), key=lambda s: str(s["screen"]))
    passed = [s for s in read if s["reading"]["decision"] == "pass"]
    cleared = [s for s in passed if finished_held(s["reading"])]
    rooms = [s for s in read if s["room"]]
    refuted = [s["screen"] for s in rooms if refutes(s["reading"])]
    found = {
        "refuted": refuted,
        "flagged": [s["screen"] for s in passed if not finished_held(s["reading"])],
    }
    if cleared:
        best = min(cleared, key=lambda s: (-best_ratio(s["reading"]), str(s["screen"])))
        return {"outcome": "winner", "screen": best["screen"], **found}
    if refuted:
        return {"outcome": "refuted", "screen": refuted[0], **found}
    room = next((s["screen"] for s in rooms if is_room(s["reading"])), None)
    return {"outcome": "room" if room else "stop", "screen": room, **found}


def refuse_unrunnable(name: str, batch: dict[str, Any]) -> None:
    if any(r.get("batch") == name for r in ledger.read(ledger.LOOKS)):
        raise Refused(f"{name} already ran: a batch is read once")
    refuse_moved_since(batch)
    for track, held in batch["tracks"].items():
        on_dev = read_on_dev(track, name)
        for screen in held["screens"]:
            refuse_unscreenable({"track": track, **screen}, name, on_dev)
        refuse_unready(track)
    check = ["python", str(guard.LOOP / "tools" / "screen_check.py")]
    if run_sandboxed(check, mode=guard.look_mode("dev")) != 0:
        raise Refused("the pre-check found the catalogue lacking (above): no screen ran")


def screen_track(name: str, track: str, held: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    out = REPORTS / track / "dev" / f"{stamp()}-screen-{name}.json.gz"
    run_harness(track, "dev", [guard.REPO / s["config"] for s in held["screens"]], out)
    common = {"track": track, "tier": "dev", "batch": name}
    made = {"head": head(), "src": src_tree("HEAD"), "report": rel(out)}
    rows, seen = [], []
    for screen in held["screens"]:
        found = screen_reading(track, out, screen["name"])
        reading = None if "unread" in found else found
        seen.append({"screen": screen["name"], "room": screen["room"], "reading": reading})
        rows.append(
            {**common, "kind": "screen", "screen": screen["name"], "config": screen["config"],
             "options_sha256": screen["options_sha256"], **made,
             "report_sha256": file_sha256(out), "reading": found}
        )  # fmt: skip
    rows.append(
        {**common, "kind": "screen_outcome", "pre_check": "passed",
         "outcome": screen_outcome(seen)}
    )  # fmt: skip
    return rel(out), rows


def cmd_screen(args: argparse.Namespace) -> int:
    """Runs a committed batch of screens on dev, once, and logs every reading."""
    refuse_uncommittable()
    refuse_uncommitted("a screen is tied to a commit")
    batch = batch_of(args.name)
    refuse_unrunnable(args.name, batch)
    reports: list[str] = []
    rows: list[dict[str, Any]] = []
    for track, held in batch["tracks"].items():
        report, made = screen_track(args.name, track, held)
        reports.append(report)
        rows += made
    with unwritten_if_refused(ledger.LOOKS):
        for row in rows:
            ledger.log_look(row)
        commit([*reports, rel(ledger.LOOKS)], f"Loop: screens {args.name} read on dev")
    shown = ("track", "kind", "screen", "reading", "outcome")
    for row in rows:
        say(json.dumps({k: row[k] for k in shown if k in row}))
    return 0


def cmd_reference(args: argparse.Namespace) -> int:
    refuse_uncommitted("a reference is tied to a commit's code and configs")
    config = guard.track_config(args.track, args.config)
    refuse_as_champion(args.track, args.config, configs.options_sha256(config))
    with unwritten_if_refused(ledger.MARGINS):
        entry = margins.refer(
            {
                "track": args.track,
                "reference": {
                    "path": args.config,
                    "options_sha256": configs.options_sha256(config),
                },
                "champion": configs.champion_sha256(args.track),
                "measures": lock.now(),
                "trees": trees(),
                "reason": args.reason,
            }
        )
        commit([rel(ledger.MARGINS)], f"Loop: {args.track} margins' reference")
    say(json.dumps(entry, indent=1, ensure_ascii=False))
    return 0


def on_both_tiers(
    track: str, given: list[Path], label: str
) -> tuple[Path, dict[str, str], dict[str, dict[str, Any]]]:
    """Runs past configs on dev and validation. Validation's report is never kept."""
    import summarize

    name = f"{stamp()}-{label}.json.gz"
    kept = guard.LOOP / "reports" / track / "dev" / name
    unkept = STATE / "cache" / "margins" / name
    files = {"dev": kept, "validation": unkept}
    try:
        for tier, out in files.items():
            run_harness(track, tier, given, out)
        hashes = {tier: file_sha256(path) for tier, path in files.items()}
        reports = {tier: summarize.read_report(path) for tier, path in files.items()}
    finally:
        unkept.unlink(missing_ok=True)
    return kept, hashes, reports


def cmd_carry(args: argparse.Namespace) -> int:
    """Takes a track's fixed margins over a change of measures."""
    refuse_uncommittable()
    track = args.track
    refuse_open(track, "the fixed margins")
    bad = ledger.verify_splits()
    if bad:
        raise Refused(f"the frozen splits changed ({bad}); no run until they are restored")
    refuse_uncommitted("the margins are tied to a commit")
    pair = margins.to_carry(track)
    home, measured_on = current_home().name, margins.last(track, "snapshot")
    if home != measured_on and not args.another_home:
        raise Refused(
            f"{track}'s margins were last measured on the copy {measured_on}, and this is {home}: "
            "what its photos and ratings changed would be taken off the margins too, for good. "
            "If that is meant, add --another-home"
        )
    always_run = configs.champion_sha256(track)
    given = [configs.with_options(track, c) for c in (pair.past, pair.then) if c != always_run]
    kept, hashes, reports = on_both_tiers(track, given, "carry")
    with unwritten_if_refused(ledger.MARGINS, undo=margins.undo()):
        margins.carry(track, reports, hashes, trees=trees(), reason=args.reason)
        commit(
            [rel(kept), rel(ledger.MARGINS)],
            f"Loop: {track} margins carried to the measures as they are",
        )
    say(f"{track}'s fixed margins are carried: {margins.SAVE} before anything reads them")
    return 0


def cmd_margins(args: argparse.Namespace) -> int:
    """Measures a track's fixed margins, once."""
    refuse_uncommittable()
    track = args.track
    reference = margins.reference(track)
    refuse_open(track, "the fixed margins")
    bad = ledger.verify_splits()
    if bad:
        raise Refused(f"the frozen splits changed ({bad}); no run until they are restored")
    refuse_uncommitted("the margins are tied to a commit")
    if (reference["trees"], reference["measures"]) != (trees(), lock.now()):
        raise Refused(
            "the code, the configs or the measures changed since the reference was made: run "
            f"`loop reference {track}` again"
        )
    config = guard.track_config(track, reference["reference"]["path"])
    kept, hashes, reports = on_both_tiers(track, [config], "margins")
    with unwritten_if_refused(ledger.MARGINS, undo=margins.undo()):
        margins.write(track, reports, hashes, trees=trees())
        commit([rel(kept), rel(ledger.MARGINS)], f"Loop: {track} margins written")
    say(f"{track}'s fixed margins are written: {margins.SAVE} before anything reads them")
    return 0


def cmd_bars(args: argparse.Namespace) -> int:
    rows = json.loads(Path(args.file).read_text())
    if not isinstance(rows, list) or not rows:
        raise Refused(f"{args.file}: expected a list of {{track, name, value}}")
    for row in rows:
        ledger.refuse_by_hand(str(row.get("name")))
    for track in sorted({str(row.get("track")) for row in rows}):
        refuse_open(track, "its bars")
    with unwritten_if_refused(ledger.BARS):
        for row in rows:
            ledger.bar({**row, "reason": args.reason})
        commit([rel(ledger.BARS)], f"Loop: {len(rows)} bars")
    return 0


def sandbox_denies(path: Path, mode: str = "dev") -> bool:
    home = current_home()
    profile = write_profile(home, mode)
    reader = "/bin/cat" if path.is_file() else "/bin/ls"
    done = subprocess.run(
        ["sandbox-exec", "-f", str(profile), reader, str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode != 0 and "Operation not permitted" in done.stderr


def cmd_home(args: argparse.Namespace) -> int:
    if args.refresh or not CURRENT.exists():
        make_copy()
    home = current_home()
    say(f"copy: {home}")
    say(json.dumps(snapshot_meta(home), indent=1))
    return 0


def cmd_calico(args: argparse.Namespace) -> int:
    return run_sandboxed(["calico", *guard.calico_args(args.rest)])


def cmd_py(args: argparse.Namespace) -> int:
    script = guard.loop_script(args.script)
    mode = guard.script_mode(script, args.rest)
    return run_sandboxed(["python", str(script), *args.rest], mode=mode)


def cmd_calibrate(_: argparse.Namespace) -> int:
    script, mode = guard.FIXED["calibrate"]
    out = guard.LOOP / "phase2" / "reports" / "calibrate_repeats_by_tier.json"
    return run_sandboxed(["python", str(guard.LOOP / script), str(out)], mode=mode)


def cmd_baseline(_: argparse.Namespace) -> int:
    path = STATE / "owner-entries.json"
    if path.exists():
        raise Refused(f"{path} already records the owner's entries; it is never rewritten")
    entries = sorted(line[3:] for line in git("status", "--porcelain=v1").splitlines())
    STATE.mkdir(exist_ok=True)
    path.write_text(json.dumps(entries, indent=1) + "\n")
    say(f"recorded {len(entries)} owner entries")
    return 0


def porcelain(out: str) -> set[str]:
    files: set[str] = set()
    parts = out.split("\0")
    i = 0
    while i < len(parts):
        entry = parts[i]
        if len(entry) > 3:
            files.add(entry[3:])
            if entry[0] in "RC":
                i += 1
        i += 1
    return files


def sealed() -> tuple[str, ...]:
    try:
        return public_check.sealed_paths(REPO)
    except public_check.SealedListError as error:
        raise Refused(str(error)) from error


def refuse_sealed(paths: Iterable[str], shut: tuple[str, ...]) -> None:
    found = sorted(p for p in paths if public_check.is_sealed(p, shut))
    if found:
        raise Refused(
            f"{found} are sealed: the loop never commits them; the owner keeps them in the "
            "sealed store with `make sealed-save`"
        )


def changed_files() -> set[str]:
    shut = sealed()
    files = porcelain(git("status", "--porcelain=v1", "-uall", "-z"))
    if guard.has_private():
        out = guard.private_git(
            "status", "--porcelain=v1", "-uall", "--ignored=traditional", "-z", "--",
            *guard.PRIVATE_SCOPE,
        )  # fmt: skip
        theirs = sorted(f for f in porcelain(out) if not any(j in f for j in guard.JUNK))
        files |= guard.ignored(theirs)
    return {f for f in files if not public_check.is_sealed(f, shut)}


def changed_in(paths: list[str]) -> list[str]:
    changed = changed_files()
    return [p for p in paths if any(c == p or c.startswith(p + "/") for c in changed)]


def split_private(paths: list[str]) -> tuple[list[str], list[str]]:
    private = guard.ignored(paths)
    if private and not guard.has_private():
        raise Refused(
            f"{sorted(private)} are private material, and this checkout has no "
            f"{guard.PRIVATE_GIT.name} to keep them in"
        )
    return [p for p in paths if p not in private], sorted(private)


def run_checks(scope: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"check-{stamp()}.log"
    say(f"checks for a '{scope}' change (log: {log.relative_to(REPO)})")
    with log.open("w") as handle:
        for command in guard.CHECKS[scope]:
            handle.write(f"$ {' '.join(command)}\n")
            handle.flush()
            done = subprocess.run(
                command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, check=False
            )
            if done.returncode != 0:
                break
    if done.returncode != 0:
        say("\n".join(log.read_text().splitlines()[-40:]))
        raise Refused(f"checks failed; nothing committed (full log {log.relative_to(REPO)})")


def refuse_private_names(message: str) -> None:
    problems = public_check.name_problems("the commit message", message)
    if problems:
        raise Refused(problems[0])


def messages(message: str, note: str) -> tuple[str, str]:
    note = note.strip()
    return message, f"{message.rstrip()}\n\n{note}" if note else message


def commit(
    paths: list[str], message: str, *, push_after: bool = True, private_note: str = ""
) -> str:
    refuse_uncommittable()
    if not (STATE / "owner-entries.json").exists():
        raise Refused("record the owner's entries first: `loop baseline` on a clean start")
    named = guard.check_commit_paths(paths, guard.owner_entries())
    shut = sealed()
    refuse_sealed(named.paths, shut)
    changed = changed_files()
    chosen = sorted(
        f for f in changed if any(f == p or f.startswith(p.rstrip("/") + "/") for p in named.paths)
    )
    missing = [p for p in named.paths if not any(c == p or c.startswith(p + "/") for c in chosen)]
    if missing:
        raise Refused(f"no change to commit in {missing}")
    refuse_sealed(chosen, shut)
    plan = guard.check_commit_paths(chosen, guard.owner_entries())
    open_ = [a for track in guard.TRACKS for a in ledger.open_attempts(track)]
    after = lock.with_files("HEAD", chosen)
    if open_:
        lock.refuse_change(lock.at("HEAD"), after, open_)
    lock.refuse_rules_change(chosen, open_)
    lock.refuse_data_change(chosen, open_)
    on_record = configs.OPTION_DEFAULTS.relative_to(REPO).as_posix()
    if on_record in chosen:
        before_ = git("show", f"HEAD:{on_record}", check=False)
        configs.refuse_rewritten(before_, configs.OPTION_DEFAULTS.read_text())
        configs.refuse_misrecorded(before_, configs.OPTION_DEFAULTS.read_text())
    public, private = split_private(chosen)
    if public:
        refuse_private_names(message)
    public_message, private_message = messages(message, private_note)
    before = digests(chosen)
    run_checks(plan.scope)
    if digests(chosen) != before:
        raise Refused("files changed while the checks ran; nothing committed, run it again")
    heads = [
        commit_in(p, text, private=is_private)
        for p, text, is_private in (
            (public, public_message, False),
            (private, private_message, True),
        )
        if p
    ]
    if push_after:
        if public:
            push()
        if private:
            push_private()
    return heads[0]


def commit_in(paths: list[str], message: str, *, private: bool) -> str:
    run = guard.private_git if private else git
    prefix = guard.private_args() if private else []
    text = guard.commit_message(message)
    if run("diff", "--cached", "--name-only").strip():
        raise Refused("something is already staged; the loop stages only its own files")
    run("add", *(["--force"] if private else []), "--", *paths)
    staged = sorted(
        s for s in run("diff", "--cached", "--name-only", "--no-renames").split("\n") if s
    )
    if staged != sorted(paths):
        run("restore", "--staged", "--", *staged)
        raise Refused(f"staged {staged} but meant {paths}; unstaged again")
    done = subprocess.run(
        ["git", *prefix, "commit", "-F", "-"],
        cwd=REPO,
        input=text,
        text=True,
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        run("restore", "--staged", "--", *paths)
        raise Refused(
            f"git commit failed, unstaged again: {done.stderr.strip() or done.stdout.strip()}"
        )
    head = run("rev-parse", "--short", "HEAD").strip()
    say(f"committed {head}{' (private)' if private else ''}: {len(paths)} file(s)")
    return head


def digests(paths: list[str]) -> dict[str, str]:
    return {
        p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() if (REPO / p).exists() else ""
        for p in paths
    }


def cmd_commit(args: argparse.Namespace) -> int:
    commit(args.paths, args.message, push_after=not args.no_push, private_note=args.private_note)
    return 0


def repo_head(path: Path) -> str:
    public, _ = split_private([rel(path)])
    run = git if public else guard.private_git
    return run("rev-parse", "HEAD").strip()


@contextlib.contextmanager
def unwritten_if_refused(path: Path, *, undo: Callable[[], None] = lambda: None) -> Iterator[None]:
    size = path.stat().st_size if path.exists() else 0
    before = repo_head(path)
    try:
        yield
    except BaseException:
        if repo_head(path) == before:
            if path.exists():
                with path.open("r+b") as handle:
                    handle.truncate(size)
            undo()
        raise


def head() -> str:
    return git("rev-parse", "--short", "HEAD").strip()


def read_json(path: str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise Refused(f"{path}: expected one JSON object")
    return data


def cmd_review_prompt(args: argparse.Namespace) -> int:
    refuse_uncommitted("a review is of a commit's code and configs")
    line = receipts.write_prompt(Path(args.file).read_bytes(), trees())
    say(
        f"Launch {reviews.CRITIC} with exactly the last line below as its prompt (no model, no "
        "name), then `loop register` with --review and its agent id. Run this again before any "
        "other launch, even after one that failed: each prompt lists the launches before it."
    )
    say(line)
    return 0


def acknowledgements(given: list[str]) -> dict[str, str]:
    bad = [g for g in given if "=" not in g]
    if bad:
        raise Refused(f"{bad}: give --acknowledge as AGENT=WHAT it was")
    return {agent.strip(): what.strip() for agent, _, what in (g.partition("=") for g in given)}


def cmd_register(args: argparse.Namespace) -> int:
    refuse_uncommitted("a review is of a commit's code and configs")
    raw = Path(args.file).read_bytes()
    review = receipts.refuse_registration(
        raw,
        args.review,
        trees=trees(),
        acknowledge=acknowledgements(args.acknowledge),
        changes=args.changes,
    )
    row = receipts.attempt(raw)
    refuse_unready(row["track"])
    pinned = pins(row["track"], row["candidate"])
    refuse_looked_at(row["track"], pinned)
    with unwritten_if_refused(ledger.REGISTRATIONS):
        entry = ledger.register(row, review=review, pins=pinned, head=head())
        record = changed_in(receipts.files(entry))
        commit([rel(ledger.REGISTRATIONS), *record], f"Loop: register {entry['id']}")
    say(json.dumps(entry, indent=1, ensure_ascii=False))
    return 0


def registered_in(attempt: str) -> str:
    for run in (git, guard.private_git) if guard.has_private() else (git,):
        out = run(
            "log", "--format=%h", "-S", f'"id": "{attempt}"', "--", rel(ledger.REGISTRATIONS)
        )  # fmt: skip
        found = out.split()
        if found:
            return found[-1]
    raise Refused(f"{attempt}: its registration was never committed")


def cmd_record(args: argparse.Namespace) -> int:
    row = read_json(args.file)
    reports = ledger.reports_to_commit(row, changed=changed_files(), root=REPO)
    with unwritten_if_refused(ledger.LEDGER):
        entry = ledger.record(row, head=head(), registered_in=registered_in(str(row.get("id"))))
        answers = changed_in([rel(receipts.DECISIONS)])
        commit([rel(ledger.LEDGER), *reports, *answers], f"Loop: {entry['id']} {entry['decision']}")
    say(json.dumps(entry, indent=1, ensure_ascii=False))
    return 0


def cmd_bar(args: argparse.Namespace) -> int:
    ledger.refuse_by_hand(args.name)
    refuse_open(args.track, "its bars")
    value: Any = json.loads(args.value) if args.value[:1] in "[{0123456789-.tfn" else args.value
    with unwritten_if_refused(ledger.BARS):
        entry = ledger.bar(
            {"track": args.track, "name": args.name, "value": value, "reason": args.reason}
        )
        commit([rel(ledger.BARS)], f"Loop: {args.track} bar {args.name} = {args.value}")
    say(json.dumps(entry, ensure_ascii=False))
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    bad = ledger.verify_splits()
    say(f"splits: {'intact' if not bad else 'CHANGED: ' + ', '.join(bad)}")
    rows = ledger.read(ledger.LEDGER)
    drifted = {t: d for t in guard.TRACKS if (d := ledger.shipped_drift(t))}
    for track, names in drifted.items():
        say(f"{track}: champion.toml and src/calico/tracks/{track}.toml differ on {names}")
    for track in guard.TRACKS:
        used, limit = ledger.budget(track)
        mine = [r for r in rows if r["track"] == track]
        open_ = ledger.open_attempts(track)
        rungs = [(r["sigma"], round(r["overlap"], 2)) for r in ledger.ladder(track)]
        dev = [(r["sigma"], round(r["overlap"], 2)) for r in ledger.ladder(track, "dev")]
        say(
            f"{track}: {len(mine)} attempts ({sum(r['decision'] == 'pass' for r in mine)} passed), "
            f"validation looks {used}/{limit}, accepted since locked "
            f"{ledger.accepted_since_locked(track)}, open {open_}, "
            f"null rungs (sigma, overlap) {rungs or 'none: run loop null'}, "
            f"dev rungs {dev or 'none: run loop null --tier dev'}"
        )
    return 1 if bad or drifted else 0


def rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def push() -> None:
    guard.require_branch()
    target = f"HEAD:refs/heads/{guard.WORK_BRANCH}"
    done = subprocess.run(
        ["git", "push", "--set-upstream", guard.REMOTE, target],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise Refused(f"push failed (nothing forced): {done.stderr.strip()}")
    say(f"pushed to {guard.REMOTE}/{guard.WORK_BRANCH}")


def push_private() -> None:
    target = f"HEAD:refs/heads/{guard.PRIVATE_BRANCH}"
    done = subprocess.run(
        ["git", *guard.private_args(), "push", guard.PRIVATE_REMOTE, target],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise Refused(f"private push failed (nothing forced): {done.stderr.strip()}")
    say(f"pushed to {guard.PRIVATE_REMOTE}/{guard.PRIVATE_BRANCH}")


def cmd_push(_: argparse.Namespace) -> int:
    push()
    return 0


def cmd_doctor(_: argparse.Namespace) -> int:
    problems = 0

    def line(ok: bool, text: str) -> None:
        nonlocal problems
        problems += not ok
        say(f"{'ok ' if ok else 'BAD'} {text}")

    branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
    line(branch == guard.WORK_BRANCH, f"branch {branch}")
    line((STATE / "owner-entries.json").exists(), "owner entries recorded")
    line(not git("diff", "--cached", "--name-only").strip(), "nothing staged")
    if CURRENT.exists():
        home = current_home()
        meta = snapshot_meta(home)
        line(True, f"copy {home.name}, taken {meta.get('taken_at')}")
        for root in guard.collection_roots(home):
            line(sandbox_denies(root), f"sandbox refuses {root}")
        line(sandbox_denies(REAL_HOME), f"sandbox refuses the real home {REAL_HOME}")
        splits = guard.LOOP / "splits"
        journal = sorted((home / "ratings").glob("*.jsonl"))[:1]
        sealed = (guard.SEALED_GIT, *(REPO / p for p in guard.sealed_paths()))
        for hidden in dict.fromkeys((*journal, splits / "validation", splits / "locked", *sealed)):
            if hidden.exists():
                line(sandbox_denies(hidden), f"a script cannot read {hidden.relative_to(REPO)}")
        ratings = splits / "validation" / guard.TRAINING_FILE
        if ratings.exists():
            line(
                not sandbox_denies(ratings, "train"),
                "the harness on dev reads validation's photo ratings to fit Yours",
            )
            line(
                sandbox_denies(splits / "validation" / "story-yours.json", "train"),
                "and no other validation label",
            )
    else:
        line(False, "no copy of the home: run `loop home`")
    ahead = git("rev-list", "--count", f"{guard.REMOTE}/{guard.WORK_BRANCH}..HEAD", check=False)
    line(True, f"commits not pushed: {ahead.strip() or 'branch not on the remote yet'}")
    return 1 if problems else 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="loop")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor").set_defaults(func=cmd_doctor)
    h = sub.add_parser("home")
    h.add_argument("--refresh", action="store_true")
    h.set_defaults(func=cmd_home)
    sub.add_parser("baseline").set_defaults(func=cmd_baseline)
    sub.add_parser("calibrate").set_defaults(func=cmd_calibrate)
    c = sub.add_parser("calico")
    c.add_argument("rest", nargs=argparse.REMAINDER)
    c.set_defaults(func=cmd_calico)
    s = sub.add_parser("py")
    s.add_argument("script")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s.set_defaults(func=cmd_py)
    m = sub.add_parser("commit")
    m.add_argument("-m", "--message", required=True)
    m.add_argument("--private-note", default="")
    m.add_argument("--no-push", action="store_true")
    m.add_argument("paths", nargs="+")
    m.set_defaults(func=cmd_commit)
    rp = sub.add_parser("review-prompt")
    rp.add_argument("file")
    rp.set_defaults(func=cmd_review_prompt)
    r = sub.add_parser("register")
    r.add_argument("file")
    r.add_argument("--review", required=True, help="the reviewer's agent id")
    r.add_argument("--acknowledge", action="append", default=[], metavar="AGENT=WHAT")
    r.add_argument("--changes", default="")
    r.set_defaults(func=cmd_register)
    d = sub.add_parser("record")
    d.add_argument("file")
    d.set_defaults(func=cmd_record)
    b = sub.add_parser("bar")
    b.add_argument("track", choices=guard.TRACKS)
    b.add_argument("name")
    b.add_argument("value")
    b.add_argument("--reason", required=True)
    b.set_defaults(func=cmd_bar)
    sub.add_parser("status").set_defaults(func=cmd_status)
    lk = sub.add_parser("look")
    lk.add_argument("track", choices=guard.TRACKS)
    lk.add_argument("--attempt", required=True)
    lk.add_argument("--config", action="append", required=True)
    lk.set_defaults(func=cmd_look)
    nl = sub.add_parser("null")
    nl.add_argument("track", choices=guard.TRACKS)
    nl.add_argument("--sigmas", default=",".join(f"{s:g}" for s in verdict.SIGMAS))
    nl.add_argument("--seeds", type=int, default=verdict.MIN_NULLS)
    nl.add_argument("--tier", choices=sorted(ledger.LADDERS), default="validation")
    nl.set_defaults(func=cmd_null)
    qk = sub.add_parser("quick")
    qk.add_argument("report")
    qk.add_argument("--candidate", required=True)
    qk.add_argument("--attempt", default="", help="logs the reading for this attempt, once")
    qk.set_defaults(func=cmd_quick)
    tm = sub.add_parser("time")
    tm.add_argument("attempt")
    tm.set_defaults(func=cmd_time)
    bt = sub.add_parser("batch")
    bt.add_argument("name")
    bt.add_argument("--plan", required=True)
    bt.add_argument("--screen", action="append", required=True)
    bt.add_argument("--room", action="append", default=[])
    bt.set_defaults(func=cmd_batch)
    sc = sub.add_parser("screen")
    sc.add_argument("name")
    sc.set_defaults(func=cmd_screen)
    rf = sub.add_parser("reference")
    rf.add_argument("track", choices=guard.TRACKS)
    rf.add_argument("--config", required=True)
    rf.add_argument("--reason", required=True)
    rf.set_defaults(func=cmd_reference)
    mg = sub.add_parser("margins")
    mg.add_argument("track", choices=guard.TRACKS)
    mg.set_defaults(func=cmd_margins)
    cy = sub.add_parser("carry")
    cy.add_argument("track", choices=guard.TRACKS)
    cy.add_argument("--reason", required=True)
    cy.add_argument("--another-home", action="store_true")
    cy.set_defaults(func=cmd_carry)
    de = sub.add_parser("decide")
    de.add_argument("attempt")
    de.add_argument("--quick-result", required=True)
    de.add_argument("--reason", required=True)
    de.set_defaults(func=cmd_decide)
    bs = sub.add_parser("bars")
    bs.add_argument("file")
    bs.add_argument("--reason", required=True)
    bs.set_defaults(func=cmd_bars)
    lo = sub.add_parser("locked")
    lo.add_argument("track", choices=guard.TRACKS)
    lo.add_argument("--config", action="append", default=[])
    lo.add_argument("--final", action="store_true")
    lo.set_defaults(func=cmd_locked)
    sub.add_parser("push").set_defaults(func=cmd_push)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return int(args.func(args))
    except PermissionError as e:
        raise guard.Refused(
            f"cannot open {e.filename}: this shell's own sandbox hides it. "
            "Run `loop` outside that sandbox; the loop applies its own to every script."
        ) from e


if __name__ == "__main__":
    raise SystemExit(main())
