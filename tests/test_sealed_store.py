"""The sealed store beside the overlay, and the scripts and hooks that keep the two apart."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("public_check", ROOT / "scripts" / "public_check.py")
assert _spec is not None
assert _spec.loader is not None
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

SEALED = "data/sealed\ndata/one.txt\n"
CONTENT = "CONTENT-NEVER-PRINTED"


def git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    done = subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


class Checkout:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.repo = tmp / "calico"
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        shim = 'while [ "$1" != python ]; do shift; done\nshift\n'
        uv = write(bin_dir / "uv", f'#!/bin/sh\n{shim}exec "{sys.executable}" "$@"\n')
        uv.chmod(uv.stat().st_mode | stat.S_IXUSR)
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@users.noreply.github.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@users.noreply.github.com",
        }
        scripts = self.repo / "scripts"
        shutil.copytree(ROOT / "scripts" / "git-hooks", scripts / "git-hooks")
        for name in ("private.sh", "sealed.sh", "public_check.py"):
            shutil.copy2(ROOT / "scripts" / name, scripts / name)
        self.git("init", "-q", "-b", "main", str(self.repo))
        write(self.repo / ".gitignore", ".private/\n.private.git/\n.sealed.git/\ndata/\n")
        self.overlay_remote = tmp / "Calico-private.git"
        self.sealed_remote = tmp / "Calico-sealed.git"
        for remote in (self.overlay_remote, self.sealed_remote):
            self.git("init", "-q", "--bare", "-b", "main", str(remote))
        overlay = self.repo / ".private.git"
        self.git("init", "-q", "--bare", "-b", "main", str(overlay))
        for key, value in (
            ("core.bare", "false"),
            ("core.worktree", str(self.repo)),
            ("status.showUntrackedFiles", "no"),
            ("core.hooksPath", "scripts/git-hooks"),
        ):
            self.git(f"--git-dir={overlay}", "config", key, value)
        self.git(
            f"--git-dir={overlay}", "remote", "add", "calico-private", str(self.overlay_remote)
        )
        write(self.repo / ".private" / "paths.txt", ".private/\ndata/\n")
        write(self.repo / ".private" / "sealed-paths.txt", SEALED)
        write(self.repo / "data" / "open.txt", "open\n")
        write(self.repo / "data" / "one.txt", f"{CONTENT}\n")
        write(self.repo / "data" / "sealed" / "x.json", f'"{CONTENT}"\n')

    def git(self, *args: str) -> str:
        return git(self.tmp, *args, env=self.env)

    def overlay(self, *args: str) -> str:
        return git(self.repo, "--git-dir=.private.git", "--work-tree=.", *args, env=self.env)

    def sealed(self, *args: str) -> str:
        return git(self.repo, "--git-dir=.sealed.git", "--work-tree=.", *args, env=self.env)

    def run(
        self, *args: str, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            list(args),
            cwd=self.repo,
            env=env or self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def script(self, name: str, *args: str) -> subprocess.CompletedProcess[str]:
        return self.run("sh", f"scripts/{name}", *args)

    def init_sealed(self) -> None:
        done = self.script("sealed.sh", "init", str(self.sealed_remote))
        assert done.returncode == 0, done.stderr

    def hook(self, name: str, git_dir: str, *args: str) -> subprocess.CompletedProcess[str]:
        env = {**self.env, "GIT_DIR": str(self.repo / git_dir)}
        return self.run("sh", f"scripts/git-hooks/{name}", *args, env=env)


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    return Checkout(tmp_path)


def remote_files(remote: Path) -> list[str]:
    return git(remote, "ls-tree", "-r", "--name-only", "main").split()


@pytest.mark.parametrize(
    ("text", "paths"),
    [
        ("a/b\n", ("a/b",)),
        ("a/b/\n\n# a note\nc.txt\n", ("a/b", "c.txt")),
        (".private/x-y_z.json\n", (".private/x-y_z.json",)),
    ],
)
def test_the_sealed_list_is_plain_paths(text: str, paths: tuple[str, ...]) -> None:
    assert check.parse_sealed(text) == paths


@pytest.mark.parametrize("line", ["a/*", ":(glob)a/**", "/abs/path", "a/../b", "a b", "./a", " a"])
def test_a_line_that_is_not_a_plain_path_is_refused(line: str) -> None:
    with pytest.raises(check.SealedListError, match="plain"):
        check.parse_sealed(f"ok/path\n{line}\n")


def test_without_an_overlay_nothing_is_sealed(tmp_path: Path) -> None:
    write(tmp_path / ".private" / "sealed-paths.txt", SEALED)
    assert check.sealed_paths(tmp_path) == ()


@pytest.mark.parametrize("listed", [None, "", "# only a note\n\n"])
def test_with_an_overlay_a_missing_or_empty_list_is_refused_and_says_how(
    tmp_path: Path, listed: str | None
) -> None:
    (tmp_path / ".private.git").mkdir()
    if listed is not None:
        write(tmp_path / ".private" / "sealed-paths.txt", listed)
    with pytest.raises(check.SealedListError, match=r"restore it from the overlay"):
        check.sealed_paths(tmp_path)


def test_with_an_overlay_the_list_is_read(tmp_path: Path) -> None:
    (tmp_path / ".private.git").mkdir()
    write(tmp_path / ".private" / "sealed-paths.txt", SEALED)
    assert check.sealed_paths(tmp_path) == ("data/sealed", "data/one.txt")


@pytest.mark.parametrize(
    ("path", "sealed"),
    [
        ("data/sealed", True),
        ("data/sealed/", True),
        ("data/sealed/deep/x.json", True),
        ("data/one.txt", True),
        ("data/sealedx/x.json", False),
        ("data/one.txt.bak", False),
        ("data", False),
    ],
)
def test_a_path_is_sealed_at_or_under_a_listed_path(path: str, sealed: bool) -> None:
    assert check.is_sealed(path, ("data/sealed", "data/one.txt")) is sealed


def test_the_shell_and_python_read_the_list_alike(checkout: Checkout) -> None:
    write(checkout.repo / ".private" / "sealed-paths.txt", "a/b/\n\n# a note\nc.txt\n")
    done = checkout.script("sealed.sh", "paths")
    assert done.returncode == 0, done.stderr
    assert tuple(done.stdout.split()) == check.parse_sealed("a/b/\n\n# a note\nc.txt\n")


@pytest.mark.parametrize("listed", [None, "", "a/*\n"])
@pytest.mark.parametrize("script", ["private.sh", "sealed.sh"])
def test_the_scripts_refuse_without_a_good_list(
    checkout: Checkout, listed: str | None, script: str
) -> None:
    path = checkout.repo / ".private" / "sealed-paths.txt"
    path.unlink()
    if listed is not None:
        write(path, listed)
    done = checkout.script(script, "status")
    assert done.returncode != 0
    assert "sealed-paths.txt" in done.stderr


def test_the_overlay_status_and_save_leave_sealed_paths_out(checkout: Checkout) -> None:
    status = checkout.script("private.sh", "status")
    assert status.returncode == 0, status.stderr
    assert "data/open.txt" in status.stdout
    assert "data/sealed" not in status.stdout
    assert "data/one.txt" not in status.stdout
    saved = checkout.script("private.sh", "save")
    assert saved.returncode == 0, saved.stderr
    assert remote_files(checkout.overlay_remote) == [
        ".private/paths.txt",
        ".private/sealed-paths.txt",
        "data/open.txt",
    ]


def test_the_overlay_keeps_every_file_beside_sealed_folders_deep_in_ignored_ones(
    checkout: Checkout,
) -> None:
    write(checkout.repo / ".private" / "paths.txt", ".private/\ndata/deep/er/\ndata/open.txt\n")
    write(
        checkout.repo / ".private" / "sealed-paths.txt", "data/deep/er/sealed\ndata/deep/er/one\n"
    )
    for name in ("kept.txt", "sealed/s.txt", "one/s.txt", "sealedx/kept.txt", "two/kept.txt"):
        write(checkout.repo / "data" / "deep" / "er" / name, "x\n")
    saved = checkout.script("private.sh", "save")
    assert saved.returncode == 0, saved.stderr
    assert remote_files(checkout.overlay_remote) == [
        ".private/paths.txt",
        ".private/sealed-paths.txt",
        "data/deep/er/kept.txt",
        "data/deep/er/sealedx/kept.txt",
        "data/deep/er/two/kept.txt",
        "data/open.txt",
    ]
    assert checkout.script("private.sh", "status").stdout == ""


def test_the_overlay_save_refuses_a_sealed_path_staged_by_hand(checkout: Checkout) -> None:
    checkout.overlay("add", "--force", "data/sealed/x.json")
    saved = checkout.script("private.sh", "save")
    assert saved.returncode != 0
    assert "data/sealed/x.json" in saved.stderr
    assert "make sealed-save" in saved.stderr
    assert CONTENT not in saved.stdout + saved.stderr
    assert checkout.git("--git-dir", str(checkout.overlay_remote), "branch", "--list") == ""


def test_the_overlays_commit_hook_refuses_a_sealed_path(checkout: Checkout) -> None:
    checkout.overlay("add", "--force", "data/open.txt", "data/one.txt")
    with pytest.raises(subprocess.CalledProcessError) as refused:
        checkout.overlay("commit", "-q", "-m", "x")
    assert "data/one.txt" in refused.value.stderr
    checkout.overlay("rm", "-q", "--cached", "data/one.txt")
    checkout.overlay("commit", "-q", "-m", "x")
    assert checkout.overlay("ls-files").split() == ["data/open.txt"]


def commit_a_sealed_path_without_hooks(checkout: Checkout) -> None:
    checkout.overlay("add", "--force", "data/open.txt", "data/one.txt")
    git(
        checkout.repo,
        "-c",
        "core.hooksPath=/dev/null",
        "--git-dir=.private.git",
        "--work-tree=.",
        "commit",
        "-q",
        "-m",
        "old",
        env=checkout.env,
    )
    write(checkout.repo / "data" / "open.txt", "changed\n")


def test_the_overlay_save_refuses_while_its_index_holds_a_sealed_path(checkout: Checkout) -> None:
    commit_a_sealed_path_without_hooks(checkout)
    saved = checkout.script("private.sh", "save")
    assert saved.returncode != 0
    assert "data/one.txt" in saved.stderr
    assert "rm -q --cached" in saved.stderr
    assert CONTENT not in saved.stdout + saved.stderr
    assert checkout.git("--git-dir", str(checkout.overlay_remote), "branch", "--list") == ""


def test_the_overlays_commit_hook_refuses_while_its_index_holds_a_sealed_path(
    checkout: Checkout,
) -> None:
    commit_a_sealed_path_without_hooks(checkout)
    checkout.overlay("add", "--force", "data/open.txt")
    with pytest.raises(subprocess.CalledProcessError) as refused:
        checkout.overlay("commit", "-q", "-m", "x")
    assert "data/one.txt" in refused.value.stderr
    assert "rm -q --cached" in refused.value.stderr
    checkout.overlay("rm", "-q", "--cached", "data/one.txt")
    checkout.overlay("commit", "-q", "-m", "x")
    assert checkout.overlay("ls-files").split() == ["data/open.txt"]
    saved = checkout.script("private.sh", "save")
    assert saved.returncode == 0, saved.stderr
    assert "data/one.txt" not in remote_files(checkout.overlay_remote)


def test_the_sealed_store_saves_only_sealed_paths_then_verifies(checkout: Checkout) -> None:
    checkout.init_sealed()
    saved = checkout.script("sealed.sh", "save")
    assert saved.returncode == 0, saved.stderr
    assert "verify: OK" in saved.stdout
    assert remote_files(checkout.sealed_remote) == ["data/one.txt", "data/sealed/x.json"]
    assert CONTENT not in saved.stdout + saved.stderr
    again = checkout.script("sealed.sh", "save")
    assert again.returncode == 0, again.stderr
    assert "Nothing new" in again.stdout


def test_the_sealed_store_shows_new_and_changed_files_by_name(checkout: Checkout) -> None:
    checkout.init_sealed()
    assert checkout.script("sealed.sh", "save").returncode == 0
    write(checkout.repo / "data" / "sealed" / "new.json", "{}\n")
    write(checkout.repo / "data" / "one.txt", "changed\n")
    status = checkout.script("sealed.sh", "status")
    assert status.returncode == 0, status.stderr
    assert "data/sealed/new.json" in status.stdout
    assert "data/one.txt" in status.stdout
    assert "open.txt" not in status.stdout


def test_one_sealed_folder_deep_in_an_ignored_one_is_shown_and_saved_without_junk(
    checkout: Checkout,
) -> None:
    write(checkout.repo / ".private" / "sealed-paths.txt", "data/deep/er\n")
    write(checkout.repo / "data" / "deep" / "er" / "kept.json", "{}\n")
    write(checkout.repo / "data" / "deep" / "er" / ".DS_Store", "junk\n")
    write(checkout.repo / "data" / "deep" / "er" / "__pycache__" / "x.pyc", "junk\n")
    checkout.init_sealed()
    status = checkout.script("sealed.sh", "status")
    assert status.stdout.split() == ["??", "data/deep/er/kept.json"]
    saved = checkout.script("sealed.sh", "save")
    assert saved.returncode == 0, saved.stdout + saved.stderr
    assert remote_files(checkout.sealed_remote) == ["data/deep/er/kept.json"]
    (checkout.repo / "data" / "deep" / "er" / "kept.json").unlink()
    write(checkout.repo / "data" / "deep" / "er" / "new.json", "[]\n")
    saved = checkout.script("sealed.sh", "save")
    assert saved.returncode == 0, saved.stdout + saved.stderr
    assert remote_files(checkout.sealed_remote) == ["data/deep/er/new.json"]


def test_verify_fails_on_a_file_unlike_the_remote_and_prints_no_contents(
    checkout: Checkout,
) -> None:
    checkout.init_sealed()
    assert checkout.script("sealed.sh", "save").returncode == 0
    write(checkout.repo / "data" / "one.txt", f"{CONTENT} changed\n")
    done = checkout.script("sealed.sh", "verify")
    assert done.returncode != 0
    assert "FAILED data/one.txt" in done.stdout
    assert "verify: FAILED" in done.stdout
    assert CONTENT not in done.stdout + done.stderr


def test_verify_fails_on_a_sealed_file_missing_here(checkout: Checkout) -> None:
    checkout.init_sealed()
    assert checkout.script("sealed.sh", "save").returncode == 0
    (checkout.repo / "data" / "one.txt").unlink()
    done = checkout.script("sealed.sh", "verify")
    assert done.returncode != 0
    assert "FAILED data/one.txt" in done.stdout


def test_verify_checks_the_frozen_sums_against_the_remotes_copy(checkout: Checkout) -> None:
    write(checkout.repo / ".private" / "sealed-paths.txt", "data/splits/validation\n")
    split = write(checkout.repo / "data" / "splits" / "validation" / "a.json", "[1]\n")
    digest = hashlib.sha256(split.read_bytes()).hexdigest()
    sums = write(checkout.repo / "data" / "splits" / "SHA256SUMS", f"{digest}  validation/a.json\n")
    checkout.init_sealed()
    saved = checkout.script("sealed.sh", "save")
    assert saved.returncode == 0, saved.stdout + saved.stderr
    assert "OK data/splits/validation/a.json matches SHA256SUMS" in saved.stdout
    sums.write_text(f"{'0' * 64}  validation/a.json\n")
    done = checkout.script("sealed.sh", "verify")
    assert done.returncode != 0
    assert "FAILED data/splits/validation/a.json" in done.stdout


def test_a_sealed_save_refuses_anything_staged_that_is_not_sealed(checkout: Checkout) -> None:
    checkout.init_sealed()
    checkout.sealed("add", "--force", "data/open.txt")
    done = checkout.script("sealed.sh", "save")
    assert done.returncode != 0
    assert "data/open.txt" in done.stderr
    assert checkout.git("--git-dir", str(checkout.sealed_remote), "branch", "--list") == ""


def test_the_sealed_stores_commit_hook_refuses_a_path_not_on_the_list(checkout: Checkout) -> None:
    checkout.init_sealed()
    checkout.sealed("add", "--force", "data/open.txt", "data/one.txt")
    with pytest.raises(subprocess.CalledProcessError) as refused:
        checkout.sealed("commit", "-q", "-m", "x")
    assert "data/open.txt" in refused.value.stderr


def test_init_sets_the_store_up_beside_the_overlay(checkout: Checkout) -> None:
    git(checkout.repo, "--git-dir=.private.git", "config", "user.name", "owner", env=checkout.env)
    checkout.init_sealed()
    config = git(checkout.repo, "--git-dir=.sealed.git", "config", "--list", env=checkout.env)
    assert f"core.worktree={checkout.repo}" in config
    assert "core.bare=false" in config
    assert "status.showuntrackedfiles=no" in config
    assert "core.hookspath=scripts/git-hooks" in config
    assert f"remote.calico-sealed.url={checkout.sealed_remote}" in config
    assert "user.name=owner" in config


def test_init_refuses_a_second_store_and_a_remote_not_named_sealed(checkout: Checkout) -> None:
    wrong = checkout.script("sealed.sh", "init", str(checkout.overlay_remote))
    assert wrong.returncode != 0
    assert "-sealed" in wrong.stderr
    assert not (checkout.repo / ".sealed.git").exists()
    checkout.init_sealed()
    again = checkout.script("sealed.sh", "init", str(checkout.sealed_remote))
    assert again.returncode != 0
    assert "exists" in again.stderr


@pytest.mark.parametrize("command", ["save", "verify", "backup"])
def test_without_a_store_the_owners_commands_say_how_to_make_one(
    checkout: Checkout, command: str
) -> None:
    done = checkout.script("sealed.sh", command, str(checkout.tmp))
    assert done.returncode != 0
    assert "sealed.sh init" in done.stderr


def test_a_backup_is_a_bundle_that_verifies(checkout: Checkout) -> None:
    checkout.init_sealed()
    assert checkout.script("sealed.sh", "save").returncode == 0
    drive = checkout.tmp / "drive"
    drive.mkdir()
    done = checkout.script("sealed.sh", "backup", str(drive))
    assert done.returncode == 0, done.stderr
    (bundle,) = drive.glob("calico-sealed-*.bundle")
    assert re.search(r"SHA-256: [0-9a-f]{64}", done.stdout)
    checkout.sealed("bundle", "verify", "-q", str(bundle))
    clone = checkout.tmp / "restored"
    checkout.git("clone", "-q", str(bundle), str(clone))
    assert sorted(git(clone, "ls-files").split()) == ["data/one.txt", "data/sealed/x.json"]


def test_a_backup_never_overwrites_one_already_there(checkout: Checkout) -> None:
    checkout.init_sealed()
    assert checkout.script("sealed.sh", "save").returncode == 0
    drive = checkout.tmp / "drive"
    drive.mkdir()
    assert checkout.script("sealed.sh", "backup", str(drive)).returncode == 0
    (bundle,) = drive.glob("*.bundle")
    before = bundle.read_bytes()
    second = checkout.script("sealed.sh", "backup", str(drive))
    if second.returncode == 0:
        assert len(list(drive.glob("*.bundle"))) == 2
    else:
        assert "exists" in second.stderr
    assert bundle.read_bytes() == before


@pytest.mark.parametrize(
    ("git_dir", "url", "allowed"),
    [
        (".sealed.git", "https://example.invalid/o/Calico-sealed.git", True),
        (".sealed.git", "https://example.invalid/o/Calico-sealed", True),
        (".sealed.git", "https://example.invalid/o/Calico-sealed/", True),
        (".sealed.git", "https://example.invalid/o/Calico-private.git", False),
        (".sealed.git", "https://example.invalid/o/Calico.git", False),
        (".private.git", "https://example.invalid/o/Calico-sealed.git", False),
        (".private.git", "https://example.invalid/o/Calico-private.git", True),
        (".git", "https://example.invalid/o/Calico-sealed.git", False),
        (".git", "https://example.invalid/o/Calico-private.git", False),
    ],
)
def test_each_store_pushes_only_to_its_own_kind_of_remote(
    checkout: Checkout, git_dir: str, url: str, allowed: bool
) -> None:
    if git_dir == ".sealed.git":
        checkout.init_sealed()
    done = checkout.hook("pre-push", git_dir, "origin", url)
    assert (done.returncode == 0) is allowed, done.stderr
    if not allowed:
        assert "refused" in done.stderr


@pytest.mark.parametrize("git_dir", [".private.git", ".sealed.git"])
def test_neither_store_runs_the_public_message_check(checkout: Checkout, git_dir: str) -> None:
    if git_dir == ".sealed.git":
        checkout.init_sealed()
    message = write(checkout.tmp / "MSG", "Apply D48 to the location ledger\n")
    done = checkout.hook("commit-msg", git_dir, str(message))
    assert done.returncode == 0, done.stderr


def test_the_crossing_check_without_a_list_refuses_the_sealed_store(tmp_path: Path) -> None:
    store = tmp_path / ".sealed.git"
    git(tmp_path, "init", "-q", "--bare", str(store))
    problems = check.crossing("sealed", str(store), tmp_path)
    assert problems == []
    (tmp_path / ".private.git").mkdir()
    problems = check.crossing("sealed", str(store), tmp_path)
    assert len(problems) == 1
    assert "restore it from the overlay" in problems[0]


def test_the_sealed_store_is_private_to_the_public_repository() -> None:
    assert ".sealed.git/" in (ROOT / ".gitignore").read_text().splitlines()
    assert check.path_problems(".sealed.git/config")


def test_make_offers_the_sealed_stores_commands() -> None:
    makefile = (ROOT / "Makefile").read_text()
    for target, command in (
        ("sealed-status", "status"),
        ("sealed-save", "save"),
        ("sealed-verify", "verify"),
        ("sealed-backup", 'backup "$(DIR)"'),
    ):
        assert re.search(
            rf"^{target}:.*\n\t@scripts/sealed\.sh {re.escape(command)}$", makefile, re.MULTILINE
        )
    assert "git --git-dir=.sealed.git config core.hooksPath scripts/git-hooks" in makefile
    assert (ROOT / "scripts" / "sealed.sh").stat().st_mode & 0o111
