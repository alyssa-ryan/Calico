"""Nothing private reaches the public repository: the rules the git hooks apply
(``scripts/public_check.py``), and the same rules over this tree, so a clone whose hooks
were never switched on is caught by CI."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("public_check", ROOT / "scripts" / "public_check.py")
assert _spec
assert _spec.loader
check = importlib.util.module_from_spec(_spec)
sys.modules["public_check"] = check
_spec.loader.exec_module(check)


@pytest.mark.parametrize(
    "path",
    [
        ".private/denylist.txt",
        ".claude/settings.json",
        "docs/roadmap.md",
        "GLOSSARY.md",
        "curation_data/feedback.csv",
        "deploy/deploy.py",
        "tests/private/test_x.py",
        "claude/improvement-loop/RUNBOOK.md",
        "claude/improvement-loop/splits/dev/legacy.json",
        "claude/improvement-loop/reports/x/dev/r.json",
        "claude/improvement-loop/ledger/ledger.jsonl",
        "claude/improvement-loop/ledger/bars.jsonl",
        "claude/improvement-loop/ledger/registrations.jsonl",
        "claude/improvement-loop/phase1/sameness.py",
        "claude/improvement-loop/reviews/story-notes.txt",
        ".github/workflows/nightly.yml",
        ".github/workflows/other.yaml",
        "out/2026-11-20-report.json",
        "scratch/notes.txt",
        "ratings.csv",
        "photos/IMG_0001.JPG",
        "frontend/src/assets/cat.webp",
        "catalog.sqlite",
        "vectors.npy",
        "taste.pkl",
        ".env",
    ],
)
def test_private_paths_and_data_files_are_refused(path: str) -> None:
    assert check.path_problems(path)


@pytest.mark.parametrize(
    "path",
    [
        "docs/architecture.md",
        ".github/workflows/ci.yml",
        "frontend/src/assets/header-960.webp",
        "claude/improvement-loop/tools/loop.py",
        "src/calico/engine.py",
    ],
)
def test_public_paths_pass(path: str) -> None:
    assert check.path_problems(path) == []


def test_a_file_over_a_megabyte_is_refused() -> None:
    assert check.content_problems("src/big.py", b"x" * 1_000_001, None)
    assert check.content_problems("src/ok.py", b"x" * 1000, None) == []


@pytest.mark.parametrize(
    "text",
    [
        "root = '/Vol" + "umes/My Photos/2021'",
        "home = '/Us" + "ers/jane/Library'",
        "home = '/ho" + "me/jane/calico'",
        "key = '" + "0123456789abcdef" * 2 + "'",
        "mail me at someone@" + "gmail.com",
    ],
)
def test_real_paths_content_keys_and_personal_emails_are_refused(text: str) -> None:
    assert check.content_problems("src/x.py", text.encode(), None)


@pytest.mark.parametrize(
    "text",
    [
        'calico index "/Volumes/Archive/Photos"',
        "home = '/Users/me/home'",
        "Co-Authored-By: Claude <noreply@anthropic.com>",
        "id+name@users.noreply.github.com",
        "sha256 = '" + "a" * 64 + "'",
        "uses: actions/checkout@" + "b" * 40,
    ],
)
def test_invented_paths_hashes_and_noreply_addresses_pass(text: str) -> None:
    assert check.content_problems("src/x.py", text.encode(), None) == []


def test_a_key_in_a_lockfile_is_not_a_content_key() -> None:
    assert check.content_problems("uv.lock", b"hash = '" + b"c" * 32 + b"'", None) == []


def test_a_deny_list_word_is_refused_as_a_whole_word_in_any_case() -> None:
    deny = check.deny_pattern(["Old Quarry", "Tilden"])
    assert check.content_problems("src/x.py", b"photos at old quarry", deny)
    assert check.content_problems("src/x.py", b"TILDEN, 2019", deny)
    assert check.content_problems("src/x.py", b"Tildenville", deny) == []


def test_the_message_names_the_rule_but_never_echoes_a_deny_list_word() -> None:
    deny = check.deny_pattern(["Tilden"])
    (problem,) = check.content_problems("src/x.py", b"at Tilden\n", deny)
    assert "Tilden" not in problem
    assert "src/x.py:1" in problem


@pytest.mark.parametrize(
    ("message", "names"),
    [
        ("Apply D48", ["D48"]),
        ("Loop: x (owner, decision 0022)", ["0022"]),
        ("Loop: x (decisions 0021 and 0022)", ["0021", "0022"]),
        ("Loop: as docs/decisions/0022-strongest-general.md says", ["0022-strongest-general"]),
        ("Loop: x (owner, D36; R6 reversed)", ["D36", "R6"]),
        ("Loop: M10 and L4 in one patch", ["L4", "M10"]),
        ("Loop: x. Review: reviews/strongest-general-l2-verdict.md", ["reviews/"]),
        ("Loop: see GLOSSARY.md", ["GLOSSARY.md"]),
        ("Loop: the report claude/improvement-loop/reports/a/dev/r.json.gz", ["reports/"]),
        ("Tidy docs/roadmap.md", ["docs/roadmap.md"]),
    ],
)
def test_a_commit_message_naming_private_material_is_found(message: str, names: list[str]) -> None:
    found = check.private_names(message)
    for name in names:
        assert any(name in f for f in found), (name, found)


@pytest.mark.parametrize(
    "message",
    [
        "Tighten Story-Yours's gain bar",
        "Loop: strongest-yours-003 fail",
        "Loop: register story-yours-007",
        "Loop: story-yours validation null ladder (0.1,0.3,0.5,1.0)",
        "Loop: y-q0 and sy-sw25 at sigma 0.3, overlap 0.857, on 2026-11-21",
        "Loop: tracks/strongest-yours/q0.toml, tools/verdict.py and its tests",
        "CLAUDE.md, README.md and docs/architecture.md follow the change",
        "Ignore scratch/ and out/ in every clone",
        "Merge remote-tracking branch 'origin/main' into feat/improvement-loop",
        "Merge branch 'docs/claude-md-ratings' into main",
        "Merge pull request #23 from someone/docs/claude-md-ratings-and-fanouts",
        "Loop: commit 0a9a4d8 and https://github.com/x/y",
        "x\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
    ],
)
def test_a_commit_message_naming_only_public_things_passes(message: str) -> None:
    assert check.private_names(message) == []


def test_git_comments_and_the_diff_below_the_scissors_are_read_too() -> None:
    commented = "Tighten Story-Yours's gain bar\n\n# Apply " + "D" + "48\n"
    assert check.private_names(commented)
    below = (
        "Tighten it\n# ------------------------ >8 ------------------------\n+ see " + "W" + "5\n"
    )
    assert check.private_names(below)


def test_the_commit_message_hook_refuses_private_names_and_says_how(tmp_path: Path) -> None:
    edited = tmp_path / "COMMIT_EDITMSG"
    edited.write_text("Apply D48\n")
    (problem,) = [p for p in check.message(str(edited)) if "D48" in p]
    assert "public terms" in problem
    assert "--private-note" in problem
    edited.write_text("Tighten Story-Yours's gain bar\n")
    assert check.message(str(edited)) == []


def test_this_tree_holds_nothing_private() -> None:
    files = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    problems = [
        p
        for name in files
        if name and (ROOT / name).is_file()
        for p in check.path_problems(name)
        + check.content_problems(name, (ROOT / name).read_bytes(), None)
    ]
    assert problems == []


@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        (".github/workflows/nightly.yml", True),
        (".github/workflows/other.yaml", True),
        (".github/workflows/ci.yml", False),
    ],
)
def test_every_workflow_but_ci_is_ignored_here(path: str, ignored: bool) -> None:
    found = subprocess.run(  # noqa: S603
        ["git", "check-ignore", "--no-index", "-q", path],  # noqa: S607
        cwd=ROOT,
        check=False,
    )
    assert (found.returncode == 0) is ignored


def test_scratch_and_out_are_ignored_by_every_clone_not_only_this_one() -> None:
    rules = (ROOT / ".gitignore").read_text().splitlines()
    assert {"scratch/", "out/"} <= set(rules)


def test_the_hooks_are_what_make_setup_switches_on() -> None:
    makefile = (ROOT / "Makefile").read_text()
    assert re.search(r"git config core\.hooksPath scripts/git-hooks", makefile)
    for hook in ("pre-commit", "commit-msg", "pre-push"):
        assert (ROOT / "scripts" / "git-hooks" / hook).stat().st_mode & 0o111, hook


def _git(repo: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@users.noreply.github.com"]
    who += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    done = subprocess.run(  # noqa: S603
        ["git", *who, *args],  # noqa: S607
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _signed(name: str) -> str:
    return "Signed-off-by: " + name + " <" + name + "@" + "vendor.test>"


def test_a_new_branch_is_checked_for_what_it_adds_not_for_what_is_already_public(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already\n\n" + _signed("bot"))
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    _git(repo, "switch", "-q", "-c", "work")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new and clean")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    assert check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin") == []
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new\n\n" + _signed("me"))
    found = check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin")
    assert len(found) == 1
    assert "no-reply" in found[0]


@pytest.mark.parametrize("other", ["fork", "origin/private"])
def test_a_commit_already_on_another_remote_is_still_checked_for_this_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other: str
) -> None:
    public, fork, repo = tmp_path / "public.git", tmp_path / "fork.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(public))
    _git(tmp_path, "init", "-q", "--bare", str(fork))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already")
    _git(repo, "remote", "add", "origin", str(public))
    _git(repo, "config", f"remote.{other}.url", str(fork))
    _git(repo, "config", f"remote.{other}.fetch", f"+refs/heads/*:refs/remotes/{other}/*")
    _git(repo, "push", "-q", "origin", "main")
    _git(repo, "switch", "-q", "-c", "work")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "only elsewhere\n\n" + _signed("me"))
    _git(repo, "push", "-q", other, "work")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    head = _git(repo, "rev-parse", "HEAD")
    assert check.push(head, check.ZERO, other) == []
    found = check.push(head, check.ZERO, "origin")
    assert len(found) == 1
    assert "no-reply" in found[0]


def test_an_existing_branch_is_not_checked_again_for_commits_the_remote_already_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    _git(repo, "switch", "-q", "-c", "work")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "work")
    _git(repo, "push", "-q", "origin", "work")
    pushed = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "main")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already\n\n" + _signed("bot"))
    _git(repo, "push", "-q", "origin", "main")
    _git(repo, "switch", "-q", "work")
    _git(repo, "merge", "-q", "--no-edit", "main")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    assert check.push(_git(repo, "rev-parse", "HEAD"), pushed, "origin") == []
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new\n\n" + _signed("me"))
    found = check.push(_git(repo, "rev-parse", "HEAD"), pushed, "origin")
    assert len(found) == 1
    assert "no-reply" in found[0]


def test_a_local_copy_of_a_branch_the_remote_does_not_hold_is_not_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    _git(repo, "switch", "-q", "-c", "work")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "unpublished\n\n" + _signed("me"))
    _git(repo, "update-ref", "refs/remotes/origin/work", "HEAD")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    found = check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin")
    assert len(found) == 1
    assert "no-reply" in found[0]


def test_the_push_hook_checks_against_the_url_it_pushes_to() -> None:
    hook = (ROOT / "scripts" / "git-hooks" / "pre-push").read_text()
    assert 'push "$local_sha" "$remote_sha" "$url" "$remote_ref"' in hook


def test_when_the_remote_cannot_be_reached_every_commit_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already\n\n" + _signed("bot"))
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    remote.rename(tmp_path / "moved.git")
    _git(repo, "switch", "-q", "-c", "work")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new and clean")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    found = check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin")
    assert len(found) == 1
    assert "no-reply" in found[0]
    assert "could not ask the remote" in capsys.readouterr().err


def test_a_remote_that_does_not_answer_in_time_counts_as_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already\n\n" + _signed("bot"))
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    real_run = subprocess.run

    def slow_remote(args: list[str], **kwargs: object) -> object:
        if args[1] == "ls-remote":
            raise subprocess.TimeoutExpired(args, check.LS_REMOTE_SECONDS)
        return real_run(args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(check.subprocess, "run", slow_remote)
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    found = check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin")
    assert len(found) == 1
    assert "no answer" in capsys.readouterr().err


def test_when_the_remote_cannot_be_reached_the_old_tip_git_reported_still_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already\n\n" + _signed("bot"))
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    pushed = _git(repo, "rev-parse", "HEAD")
    remote.rename(tmp_path / "moved.git")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new and clean")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    assert check.push(_git(repo, "rev-parse", "HEAD"), pushed, "origin") == []
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new\n\n" + _signed("me"))
    found = check.push(_git(repo, "rev-parse", "HEAD"), pushed, "origin")
    assert len(found) == 1
    assert "no-reply" in found[0]


def test_commits_the_remote_holds_that_this_clone_never_fetched_are_skipped_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, repo, other = tmp_path / "remote.git", tmp_path / "repo", tmp_path / "other"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    _git(tmp_path, "clone", "-q", "-b", "main", str(remote), str(other))
    _git(other, "commit", "-q", "--allow-empty", "-m", "elsewhere")
    _git(other, "push", "-q", "origin", "main")
    _git(repo, "switch", "-q", "-c", "work")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new\n\n" + _signed("me"))
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    found = check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin")
    assert len(found) == 1
    assert "no-reply" in found[0]


@pytest.mark.parametrize("destination", ["fetched by a remote", "a bare url", "only pushed to"])
def test_a_refusal_behind_a_tip_this_clone_never_fetched_says_how_to_fetch_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    destination: str,
) -> None:
    remote, repo, other = tmp_path / "remote.git", tmp_path / "repo", tmp_path / "other"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already\n\n" + _signed("bot"))
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    _git(tmp_path, "clone", "-q", "-b", "main", str(remote), str(other))
    _git(other, "commit", "-q", "--allow-empty", "-m", "elsewhere")
    _git(other, "push", "-q", "origin", "main")
    _git(repo, "switch", "-q", "-c", "work")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new and clean")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    url = str(remote)
    if destination == "a bare url":
        _git(repo, "remote", "remove", "origin")
    if destination == "only pushed to":
        _git(tmp_path, "init", "-q", "--bare", str(tmp_path / "mirror.git"))
        _git(repo, "remote", "set-url", "origin", str(tmp_path / "mirror.git"))
        _git(repo, "remote", "set-url", "--push", "origin", url)
    assert len(check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, url)) == 1
    told = capsys.readouterr().err
    assert "fetch every branch of the repository you are pushing to" in told
    assert url not in told
    if destination == "fetched by a remote":
        _git(repo, "fetch", "-q", "origin")
    else:
        _git(repo, "remote", "add", "destination", url)
        _git(repo, "fetch", "-q", "destination")
    assert check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, url) == []
    assert capsys.readouterr().err == ""


def test_an_error_from_the_remote_that_is_not_utf8_still_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already\n\n" + _signed("bot"))
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    pushed = _git(repo, "rev-parse", "HEAD")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new and clean")
    real_run = subprocess.run

    def garbled_remote(args: list[str], **kwargs: object) -> object:
        if args[1] == "ls-remote":
            return subprocess.CompletedProcess(args, 128, b"", b"fatal: \xff\n")
        return real_run(args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(check.subprocess, "run", garbled_remote)
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    assert check.push(_git(repo, "rev-parse", "HEAD"), pushed, "origin") == []
    assert "could not ask the remote" in capsys.readouterr().err


def test_a_branch_name_that_is_not_utf8_does_not_stop_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already\n\n" + _signed("bot"))
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    tip = _git(repo, "rev-parse", "HEAD").encode()
    (remote / "packed-refs").write_bytes(tip + b" refs/heads/raw-\xff\n")
    _git(repo, "switch", "-q", "-c", "work")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "new and clean")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    assert check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin") == []


@pytest.mark.parametrize("new_branch", [True, False])
def test_a_private_file_added_and_then_deleted_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, new_branch: bool
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "public already")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "-c", "work")
    (repo / "out").mkdir()
    (repo / "out" / "notes.txt").write_text("private\n")
    _git(repo, "add", "out/notes.txt")
    _git(repo, "commit", "-q", "-m", "add")
    _git(repo, "rm", "-q", "out/notes.txt")
    _git(repo, "commit", "-q", "-m", "delete")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    found = check.push(
        _git(repo, "rev-parse", "HEAD"), check.ZERO if new_branch else base, "origin"
    )
    assert len(found) == 1
    assert found[0].startswith("out/notes.txt")


def test_a_private_file_a_merge_adds_on_its_own_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    _git(repo, "switch", "-q", "-c", "side")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "side")
    _git(repo, "switch", "-q", "main")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "main")
    _git(repo, "merge", "-q", "--no-commit", "side")
    (repo / ".env").write_text("SECRET=1\n")
    _git(repo, "add", ".env")
    _git(repo, "commit", "-q", "-m", "merge")
    _git(repo, "rm", "-q", ".env")
    _git(repo, "commit", "-q", "-m", "delete")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    found = check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin")
    assert len(found) == 1
    assert found[0].startswith(".env")


def test_a_private_file_that_replaces_a_symlink_and_is_then_deleted_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "notes.txt").symlink_to("README.md")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-q", "-m", "a link")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    _git(repo, "switch", "-q", "-c", "work")
    (repo / "notes.txt").unlink()
    (repo / "notes.txt").write_text("mail someone@" + "gmail.com\n")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-q", "-m", "a file")
    _git(repo, "rm", "-q", "notes.txt")
    _git(repo, "commit", "-q", "-m", "gone")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    found = check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin")
    assert len(found) == 1
    assert "email" in found[0]


@pytest.fixture
def no_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check, "ALLOW", tmp_path / "no-allow.txt")


def _id(*parts: str) -> str:
    return "".join(parts)


@pytest.mark.usefixtures("no_allowlist")
@pytest.mark.parametrize(
    "text",
    [
        _id("Apply D", " 48"),
        _id("Apply D", "-48"),
        _id("as deci", "sion 12 says"),
        _id("item", " 3 of the plan"),
        _id("audit A1", "0-4"),
        _id("audit B", "-8"),
        _id("audit R", "-05"),
        _id("record 00", "22"),
        _id("W5", ".3 below"),
        _id("2026-11-22-post", "-audit"),
    ],
)
def test_more_forms_of_a_private_name_are_found(text: str) -> None:
    assert check.private_names(text), text


@pytest.mark.usefixtures("no_allowlist")
@pytest.mark.parametrize(
    "text",
    [
        "H264 video",
        "A4 paper",
        "an S3 bucket",
        "port 0800",
        "ruff S311, E402, T201 and PLR2004",
        "Z95 = 1.96 and the best F1",
        "ViT-L/14, UTF-8 and SHA-256",
        "on 2026-11-21 at sigma 0.3",
        "y-q0 and sy-sw25",
        "Add CHANGELOG.md and CONTRIBUTING.md",
        "Read .private/denylist.txt and .claude/settings.json",
        "ViT-B-16 and ViT-L-14",
        "D0 = datetime(2023, 3, 1) at L0",
        "dates 0000:00:00 and 0001:01:01, set 20991231-000000-0000",
    ],
)
def test_public_words_that_look_like_names_pass(text: str) -> None:
    assert check.private_names(text) == [], text


def test_an_allowed_phrase_passes_and_only_that_phrase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allow = tmp_path / "allow.txt"
    monkeypatch.setattr(check, "ALLOW", allow)
    phrase = _id("L", "2 distance")
    assert check.private_names(f"use the {phrase}")
    allow.write_text(f"# phrases\n{phrase}\n")
    assert check.private_names(f"use the {phrase}") == []
    assert check.private_names(_id("the L", "2 plan item"))


@pytest.mark.usefixtures("no_allowlist")
@pytest.mark.parametrize(
    "text",
    [_id("see ./do", "cs/audits/x.md"), _id("see do", "cs\\decisions\\x.md")],
)
def test_dotted_and_backslashed_private_paths_are_found(text: str) -> None:
    assert check.private_names(text), text


def test_a_loop_doc_is_private_where_it_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "ALLOW", tmp_path / "none.txt")
    name = _id("RUN", "BOOK.md")
    assert check.private_names(f"see {name}") == []
    (tmp_path / check.LOOP_DIR).mkdir(parents=True)
    (tmp_path / check.LOOP_DIR / name).write_text("x")
    assert check.private_names(f"see {name}")


def test_a_path_that_cannot_be_looked_at_counts_as_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(check, "ROOT", tmp_path)
    shut = tmp_path / "shut"
    shut.mkdir()
    shut.chmod(0)
    try:
        assert check.private_path("shut/inside.txt")
    finally:
        shut.chmod(0o755)


def test_a_home_path_in_the_owners_layout_is_refused() -> None:
    assert check.content_problems("src/x.py", b"cd " + b"~/Co" + b"de/Archive/x", None)
    assert check.content_problems("ci.yml", b"path: ~/.cache/torch", None) == []


@pytest.mark.usefixtures("no_allowlist")
@pytest.mark.parametrize(
    ("title", "found"),
    [
        (_id("Merge branch 'D", "49-gain' into main"), True),
        (_id("Merge pull request #30 from someone/W", "5-lock"), True),
        ("Merge pull request #23 from someone/docs/claude-md-ratings-and-fanouts", False),
        ("Merge branch 'docs/claude-md-ratings' into main", False),
    ],
)
def test_a_merge_title_is_read_as_branch_names(title: str, *, found: bool) -> None:
    assert bool(check.private_names(title)) is found


def test_staged_files_are_checked_for_private_names_in_the_lines_they_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    old = _id("# as D", "12 says\n")
    (repo / "x.py").write_text(old)
    _git(repo, "add", "x.py")
    _git(repo, "commit", "-q", "-m", "start")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    monkeypatch.setattr(check, "ALLOW", tmp_path / "none.txt")
    (repo / "x.py").write_text(old + "x = 1\n")
    _git(repo, "add", "x.py")
    assert check.staged() == []
    (repo / "x.py").write_text(old + _id("x = 1  # as W", "5 says\n"))
    _git(repo, "add", "x.py")
    (problem,) = check.staged()
    assert "x.py" in problem
    assert _id("W", "5") in problem


def test_the_files_that_list_private_paths_are_not_name_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    monkeypatch.setattr(check, "ALLOW", tmp_path / "none.txt")
    (repo / ".gitignore").write_text(_id("do", "cs/*\n"))
    _git(repo, "add", ".gitignore")
    assert check.staged() == []
    assert ".gitignore" in check.RULE_FILES


def test_a_push_is_checked_for_private_names_in_messages_and_the_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "DENYLIST", tmp_path / "none.txt")
    monkeypatch.setattr(check, "ALLOW", tmp_path / "none.txt")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "Tighten the gain bar")
    head = _git(repo, "rev-parse", "HEAD")
    assert check.push(head, check.ZERO, "origin", "refs/heads/work") == []
    (problem,) = check.push(head, check.ZERO, "origin", _id("refs/heads/D", "48-work"))
    assert "branch" in problem
    _git(repo, "commit", "-q", "--allow-empty", "-m", _id("Apply D", "48"))
    (problem,) = check.push(_git(repo, "rev-parse", "HEAD"), check.ZERO, "origin", "refs/heads/w")
    assert "commit" in problem


def test_a_pull_request_is_checked_for_private_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "Tighten the gain bar")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "ALLOW", tmp_path / "none.txt")
    head = _git(repo, "rev-parse", "HEAD")
    clean = {"title": "Tighten the gain bar", "body": "What changed.", "branch": "feat/bar"}
    assert check.pull_request(base, head, **clean) == []
    for field in clean:
        (problem,) = check.pull_request(base, head, **{**clean, field: _id("as D", "48")})
        assert field in problem
    _git(repo, "commit", "-q", "--allow-empty", "-m", _id("Apply D", "48"))
    (problem,) = check.pull_request(base, _git(repo, "rev-parse", "HEAD"), **clean)
    assert "commit" in problem


def test_a_pull_request_passes_over_the_commits_published_as_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "commit", "-q", "--allow-empty", "-m", _id("Apply D", "48"))
    old = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(check, "ROOT", repo)
    monkeypatch.setattr(check, "ALLOW", tmp_path / "none.txt")
    clean = {"title": "t", "body": "b", "branch": "feat/x"}
    assert check.pull_request(base, old, **clean)
    monkeypatch.setattr(check, "PUBLISHED_AS_IS", frozenset({old}))
    assert check.pull_request(base, old, **clean) == []


def test_only_the_two_commits_the_owner_left_alone_are_published_as_they_are() -> None:
    assert len(check.PUBLISHED_AS_IS) == 2
    assert all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in check.PUBLISHED_AS_IS)


def test_a_deny_list_phrase_wrapped_across_lines_is_refused() -> None:
    deny = check.deny_pattern(["Old Quarry"])
    (problem,) = check.content_problems("src/x.py", b"x = 1\n# photos at Old\n# Quarry\n", deny)
    assert "src/x.py:2" in problem
    assert "Quarry" not in problem
    assert check.content_problems("docs/a.md", b"at the Old\n> Quarry", deny)
    assert check.content_problems("src/x.py", b"Old\n\nx = 1\nQuarry", deny) == []
