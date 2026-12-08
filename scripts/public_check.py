"""What may enter the public repository, checked by its git hooks and by CI.

    public_check.py staged             the files a commit is about to record
    public_check.py message FILE       a commit message
    public_check.py push LOCAL REMOTE URL
                                       a push to URL: the tree it sends, and the message and
                                       emails of every commit that neither a branch at URL nor
                                       REMOTE (the branch's tip there, as git reported it) holds

Refuses private paths, photos and data files, files over 1 MB, real volume and home
paths, content keys, emails that are not no-reply addresses and, when the private material
is present, any word of ``.private/denylist.txt`` (which this file never names).
"""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENYLIST = ROOT / ".private" / "denylist.txt"
MAX_BYTES = 1_000_000
ZERO = "0" * 40
LS_REMOTE_SECONDS = 60

PRIVATE = (
    ".private/*",
    ".private.git/*",
    ".claude/*",
    ".vscode/*",
    "docs/*",
    "GLOSSARY.md",
    "curation_data/*",
    "deploy/*",
    "tests/private/*",
    "claude/improvement-loop/*.md",
    "claude/improvement-loop/proposals/*",
    "claude/improvement-loop/splits/*",
    "claude/improvement-loop/reports/*",
    "claude/improvement-loop/ledger/*",
    "claude/improvement-loop/phase*",
    "claude/improvement-loop/reviews/*",
    ".github/workflows/*",
    ".loop/*",
    "out/*",
    ".env",
    ".env.*",
)
PUBLIC = (
    "docs/architecture.md",
    ".github/workflows/ci.yml",
    "claude/improvement-loop/ledger/bars.jsonl",
    "claude/improvement-loop/ledger/registrations.jsonl",
)
DATA = re.compile(
    r"\.(jpe?g|png|webp|heic|heif|gif|tiff?|bmp|dng|cr[23]|nef|arw|orf|rw2|raf|mp4|mov|m4v"
    r"|avi|mkv|3gp|sqlite3?|db|npz|npy|pt|pth|pkl|pickle|csv|tsv|jsonl)$",
    re.IGNORECASE,
)
BANNERS = frozenset(
    f"frontend/src/assets/{name}.webp"
    for name in ("header-960", "header-1942", "footer-960", "footer-1944")
)
LOCKFILES = frozenset({"uv.lock", "frontend/package-lock.json"})

INVENTED_VOLUMES = "Archive|Backup|Spare|Photos|Travel|No|A|Drive|Disk|External"
INVENTED_USERS = "me|someone|you|user|name|runner|catalog"
REAL_PATH = re.compile(
    rf"/Volumes/(?!(?:{INVENTED_VOLUMES})\b)[A-Z]"
    rf"|/Users/(?!(?:{INVENTED_USERS})\b)[a-z]"
    rf"|/home/(?!(?:{INVENTED_USERS})\b)[a-z]"
)
CONTENT_KEY = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{32}(?![0-9a-fA-F])")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
NO_REPLY = re.compile(r"noreply|@example\.(?:com|org|net|invalid)$", re.IGNORECASE)


def path_problems(path: str) -> list[str]:
    if path in PUBLIC or path in BANNERS:
        return []
    for pattern in PRIVATE:
        if fnmatch.fnmatchcase(path, pattern) or path == pattern.rstrip("/*"):
            return [f"{path}: private material ({pattern}) never goes in the public repository"]
    if DATA.search(path):
        return [f"{path}: photos and data files never go in the public repository"]
    return []


def deny_pattern(words: list[str]) -> re.Pattern[str] | None:
    words = [w.strip() for w in words if w.strip() and not w.startswith("#")]
    if not words:
        return None
    alternatives = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)


def load_deny() -> re.Pattern[str] | None:
    if not DENYLIST.exists():
        return None
    return deny_pattern(DENYLIST.read_text(encoding="utf-8").splitlines())


def text_problems(where: str, text: str, deny: re.Pattern[str] | None, *, keys: bool) -> list[str]:
    found: list[str] = []
    for n, line in enumerate(text.splitlines(), 1):
        at = f"{where}:{n}"
        if REAL_PATH.search(line):
            found.append(f"{at}: a real volume or home path (use <archive volume> or <home>)")
        if keys and CONTENT_KEY.search(line):
            found.append(f"{at}: a 32-hex string, which may be a photo's content key")
        if any(not NO_REPLY.search(m.group()) for m in EMAIL.finditer(line)):
            found.append(f"{at}: an email address that is not a no-reply address")
        if deny is not None and deny.search(line):
            found.append(f"{at}: a word on the private deny list")
    return found


def content_problems(path: str, data: bytes, deny: re.Pattern[str] | None) -> list[str]:
    if len(data) > MAX_BYTES:
        return [f"{path}: {len(data):,} bytes, over the 1 MB limit"]
    if path in BANNERS or b"\0" in data[:8000]:
        return []
    text = data.decode("utf-8", errors="replace")
    return text_problems(path, text, deny, keys=path not in LOCKFILES)


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout  # noqa: S603, S607


def staged() -> list[str]:
    deny = load_deny()
    names = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode()
    problems: list[str] = []
    for name in filter(None, names.split("\0")):
        problems += path_problems(name)
        problems += content_problems(name, git("show", f":{name}"), deny)
    return problems


def message(path: str) -> list[str]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return text_problems("commit message", text, load_deny(), keys=True)


def remote_heads(target: str) -> tuple[list[str], str]:
    try:
        listed = subprocess.run(  # noqa: S603
            ["git", "ls-remote", "--heads", target],  # noqa: S607
            cwd=ROOT,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=LS_REMOTE_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return [], f"no answer in {LS_REMOTE_SECONDS} s"
    if listed.returncode != 0:
        why = listed.stderr.decode(errors="replace").strip().splitlines()
        return [], why[-1] if why else f"git ls-remote exited with {listed.returncode}"
    return [line.split()[0].decode() for line in listed.stdout.splitlines() if line.strip()], ""


def published(target: str, remote: str) -> tuple[list[str], bool]:
    tips, failure = remote_heads(target)
    if failure:
        sys.stderr.write(
            f"note: could not ask the remote which commits it already holds ({failure}), so "
            "every commit not on the branch being updated is checked. Check the network and "
            "your access to the remote, then push again.\n"
        )
    if remote != ZERO:
        tips.append(remote)
    held = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objectname) %(objecttype)"],  # noqa: S607
        cwd=ROOT,
        input="".join(f"{tip}\n" for tip in tips).encode(),
        capture_output=True,
        check=True,
    ).stdout.decode()
    found = [line.split()[0] for line in held.splitlines() if line.endswith(" commit")]
    return found, len(found) < len(tips)


def fetch_command(target: str) -> str:
    for name in git("remote").decode().split():
        urls = git("remote", "get-url", "--all", name) + git(
            "remote", "get-url", "--push", "--all", name
        )
        if target in urls.decode().splitlines():
            return f"git fetch {shlex.quote(name)}"
    return f"git remote add <name> {shlex.quote(target)}, then git fetch <name>"


def files(rev: str, *, changed: bool) -> list[str]:
    listing: tuple[str, ...] = ("ls-tree", "-r")
    if changed:
        listing = ("diff-tree", "-r", "-c", "--root", "--no-commit-id", "--diff-filter=ACMRT")
    return list(filter(None, git(*listing, "-z", "--name-only", rev).decode().split("\0")))


def push(local: str, remote: str, target: str) -> list[str]:
    deny = load_deny()
    held, unfetched = published(target, remote)
    outgoing = git("rev-list", local, "--not", *held).decode().split()
    problems: list[str] = []
    for sha in outgoing:
        short = sha[:7]
        info = git("show", "-s", "--format=%ae%n%ce%n%B", sha).decode()
        author, committer, body = info.split("\n", 2)
        problems += [
            f"commit {short}: {email!r} is not a no-reply address"
            for email in sorted({author, committer})
            if not NO_REPLY.search(email)
        ]
        problems += text_problems(f"commit {short} message", body, deny, keys=True)
    sent = [(local, files(local, changed=False))]
    sent += [(sha, files(sha, changed=True)) for sha in outgoing]
    for rev, names in sent:
        for name in names:
            problems += path_problems(name)
            problems += content_problems(name, git("show", f"{rev}:{name}"), deny)
    if problems and unfetched:
        sys.stderr.write(
            "note: the remote holds commits this clone has not fetched, so some commits it "
            f"already holds may have been checked again. Run {fetch_command(target)}, then push "
            "again.\n"
        )
    return list(dict.fromkeys(problems))


def main(argv: list[str]) -> int:
    if argv[:1] == ["staged"]:
        problems = staged()
    elif argv[:1] == ["message"] and len(argv) == 2:
        problems = message(argv[1])
    elif argv[:1] == ["push"] and len(argv) == 4:
        problems = push(argv[1], argv[2], argv[3])
    else:
        sys.stderr.write(__doc__ or "")
        return 2
    for problem in problems:
        sys.stderr.write(f"refused: {problem}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
