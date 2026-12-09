"""What may enter the public repository, checked by its git hooks and by CI.

    public_check.py staged             the files a commit is about to record
    public_check.py message FILE       a commit message
    public_check.py push LOCAL REMOTE URL [REF]
                                       a push to URL: the tree it sends, the branch name REF, and
                                       the message and emails of every commit that neither a
                                       branch at URL nor REMOTE (the branch's tip there, as git
                                       reported it) holds
    public_check.py pull-request BASE HEAD
                                       a pull request: its title, body and branch (PR_TITLE,
                                       PR_BODY, PR_BRANCH) and the messages of BASE..HEAD
    public_check.py crossing private|sealed GIT_DIR
                                       a commit to the overlay or the sealed store: the overlay
                                       takes no sealed path and the sealed store takes nothing else

Refuses private paths, photos and data files, files over 1 MB, real volume and home
paths, content keys, emails that are not no-reply addresses and, when the private material
is present, any word of ``.private/denylist.txt`` (which this file never names). Messages,
branch names, pull requests and the lines a commit adds are also refused when they name a
private record or path, except for the exact phrases of ``.private/allow-names.txt``.
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENYLIST = ROOT / ".private" / "denylist.txt"
ALLOW = ROOT / ".private" / "allow-names.txt"
SEALED_LIST = Path(".private") / "sealed-paths.txt"
OVERLAY = ".private.git"
MAX_BYTES = 1_000_000
ZERO = "0" * 40
LS_REMOTE_SECONDS = 60

PRIVATE = (
    ".private/*",
    ".private.git/*",
    ".sealed.git/*",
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
    "scratch/*",
    ".env",
    ".env.*",
)
PUBLIC = (
    "docs/architecture.md",
    ".github/workflows/ci.yml",
)
TOOLING = (
    ".private/*",
    ".private.git/*",
    ".sealed.git/*",
    ".claude/*",
    ".vscode/*",
    ".github/workflows/*",
    ".loop/*",
    "scratch/*",
    ".env",
    ".env.*",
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
PUBLISHED_AS_IS = frozenset(
    {
        "ec1705e6fd7ab542a4bd17873fef5ccae1c7b8d5",
        "559a5b4fcfdc79fb7f5241f720de254b9a168b18",
    }
)
RULE_FILES = frozenset(
    {
        ".gitignore",
        "CLAUDE.md",
        "scripts/public_check.py",
        "tests/test_public_tree.py",
        "tests/test_improvement_loop.py",
        "tests/test_sealed_store.py",
    }
)

INVENTED_VOLUMES = "Archive|Backup|Spare|Photos|Travel|No|A|Drive|Disk|External"
INVENTED_USERS = "me|someone|you|user|name|runner|catalog"
REAL_PATH = re.compile(
    rf"/Volumes/(?!(?:{INVENTED_VOLUMES})\b)[A-Z]"
    rf"|/Users/(?!(?:{INVENTED_USERS})\b)[a-z]"
    rf"|/home/(?!(?:{INVENTED_USERS})\b)[a-z]"
    r"|~/(?:Code|Calico|Desktop|Documents|Downloads)\b"
)
LOOP_DIR = "claude/improvement-loop"
PRIVATE_ID = re.compile(
    r"(?<![\w.-])(?:"
    r"\d{4}-\d{2}-\d{2}-[a-z][\w-]*"
    r"|\d{4}-[a-z][\w-]*"
    r"|00\d{2}(?!:)"
    r"|[DLMRW](?:[ -]?[1-9]\d?|-\d{2})"
    r"|A\d{2}-\d{1,2}"
    r"|(?:B|BR|DC|DT|ER|EV|HO|ME|SG|SY)-\d{1,2}"
    r")(?!\w)"
)
NUMBERED = re.compile(r"\b(?:decisions?|items?)\s+\d{1,3}\b", re.IGNORECASE)
PATH_LIKE = re.compile(r"[\w.-]*(?:/[\w.-]+)+/?|[\w.-]+\.(?:md|jsonl?|gz|txt|csv|tsv)\b")
MERGE_TITLE = re.compile(r"Merge (?:branch|remote-tracking branch|pull request) ")
MERGE_FROM = re.compile(r"\bfrom [\w-]+/")
MESSAGE_FIX = (
    'Write what changed in public terms ("Tighten Story-Yours\'s gain bar"), not why in '
    'private terms ("Apply" and a decision\'s ID); say why in the overlay '
    "(`loop commit --private-note`)"
)
FILE_FIX = (
    "Reword the added lines so they cite no private record; a phrase that is public may go "
    "on the allowed-names list in the private material"
)
CONTENT_KEY = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{32}(?![0-9a-fA-F])")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
NO_REPLY = re.compile(r"noreply|@example\.(?:com|org|net|invalid)$", re.IGNORECASE)
WORD_GAP = r"(?:[ \t]+|[ \t]*\n[ \t]*(?:#+|//|\*|>)?[ \t]*)"
PLAIN_PATH = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*/?")


class SealedListError(Exception):
    pass


def parse_sealed(text: str) -> tuple[str, ...]:
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    bad = [
        line
        for line in lines
        if not PLAIN_PATH.fullmatch(line) or {".", ".."} & set(line.rstrip("/").split("/"))
    ]
    if bad:
        raise SealedListError(
            f"{SEALED_LIST}: every line must be a plain relative path (no '*', ':(', spaces, "
            f"'.' or '..'), not {bad}; correct it before going on"
        )
    return tuple(line.rstrip("/") for line in lines)


def found(path: Path) -> bool | None:
    """Whether ``path`` exists, or None where it cannot be looked at."""
    try:
        path.stat()
    except FileNotFoundError:
        return False
    except OSError:
        return None
    return True


def has_overlay(root: Path) -> bool:
    return found(root / OVERLAY) is not False


def sealed_paths(root: Path = ROOT) -> tuple[str, ...]:
    if not has_overlay(root):
        return ()
    try:
        paths = parse_sealed((root / SEALED_LIST).read_text(encoding="utf-8"))
    except FileNotFoundError:
        paths = ()
    if not paths:
        raise SealedListError(
            f"{SEALED_LIST} is missing or lists no path, and this checkout has the private "
            "overlay: restore it from the overlay (`make private-status` shows it) before going on"
        )
    return paths


def is_sealed(path: str, sealed: tuple[str, ...]) -> bool:
    path = path.rstrip("/")
    return any(path == s or path.startswith(f"{s}/") for s in sealed)


def path_problems(path: str) -> list[str]:
    if path in PUBLIC or path in BANNERS:
        return []
    for pattern in PRIVATE:
        if fnmatch.fnmatchcase(path, pattern) or path == pattern.rstrip("/*"):
            return [f"{path}: private material ({pattern}) never goes in the public repository"]
    if DATA.search(path):
        return [f"{path}: photos and data files never go in the public repository"]
    return []


def private_file(path: str) -> bool:
    if path in PUBLIC or path in BANNERS:
        return False
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in PRIVATE)


def private_path(token: str) -> bool:
    while token.startswith("./"):
        token = token[2:]
    token = token.rstrip("./")
    if (
        not token
        or token.startswith("/")
        or "//" in token
        or ".." in token
        or any(fnmatch.fnmatchcase(token, p) or token == p.rstrip("/*") for p in TOOLING)
    ):
        return False
    if private_file(token):
        return True
    here = found(ROOT / token)
    if here is not False:
        return here is None
    inside = f"{LOOP_DIR}/{token}"
    there = True if "/" in token else found(ROOT / inside)
    return there is None or (there is True and private_file(inside))


def load_allow() -> list[str]:
    if not ALLOW.exists():
        return []
    lines = ALLOW.read_text(encoding="utf-8").splitlines()
    return sorted({w.strip() for w in lines if w.strip() and not w.startswith("#")}, key=len)[::-1]


def allowed_out(text: str) -> str:
    for phrase in load_allow():
        text = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", text)
    return text


def ids(text: str) -> set[str]:
    return {m.group() for m in PRIVATE_ID.finditer(text)} | {
        m.group() for m in NUMBERED.finditer(text)
    }


def private_names(text: str) -> list[str]:
    lines = allowed_out(text.replace("\\", "/")).splitlines()
    title = lines[0] if lines and MERGE_TITLE.match(lines[0]) else None
    body = "\n".join(lines[1:] if title is not None else lines)
    found = ids(body) | {t for t in PATH_LIKE.findall(body) if private_path(t)}
    if title is not None:
        found |= ids(MERGE_FROM.sub(" ", title))
    return sorted(found)


def name_problems(where: str, text: str, fix: str = MESSAGE_FIX) -> list[str]:
    names = private_names(text)
    if not names:
        return []
    return [f"{where}: it names private material ({', '.join(names)}). {fix}"]


def branch_problems(where: str, name: str, deny: re.Pattern[str] | None) -> list[str]:
    found = sorted(ids(allowed_out(name)))
    problems = [f"{where}: it names private material ({', '.join(found)})"] if found else []
    if deny is not None and deny.search(name):
        problems.append(f"{where}: a word on the private deny list")
    return problems


def deny_pattern(words: list[str]) -> re.Pattern[str] | None:
    words = [w.strip() for w in words if w.strip() and not w.startswith("#")]
    if not words:
        return None
    alternatives = "|".join(
        WORD_GAP.join(re.escape(part) for part in w.split())
        for w in sorted(words, key=len, reverse=True)
    )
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
    if deny is not None:
        found += [
            f"{where}:{text.count(chr(10), 0, m.start()) + 1}: a word on the private deny list"
            for m in deny.finditer(text)
            if "\n" in m.group()
        ]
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


def added_lines(name: str) -> str:
    diff = git("diff", "--cached", "-U0", "--no-color", "--no-ext-diff", "--", name)
    lines = diff.decode("utf-8", errors="replace").splitlines()
    return "\n".join(line[1:] for line in lines if line[:1] == "+" and line[:3] != "+++")


def staged() -> list[str]:
    deny = load_deny()
    names = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode()
    problems: list[str] = []
    for name in filter(None, names.split("\0")):
        data = git("show", f":{name}")
        problems += path_problems(name)
        problems += content_problems(name, data, deny)
        if name not in BANNERS | RULE_FILES and b"\0" not in data[:8000]:
            problems += name_problems(f"{name}, its added lines", added_lines(name), FILE_FIX)
    return problems


def message(path: str) -> list[str]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return text_problems("commit message", text, load_deny(), keys=True) + name_problems(
        "commit message", text
    )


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


def files(rev: str, *, changed: bool) -> list[str]:
    listing: tuple[str, ...] = ("ls-tree", "-r")
    if changed:
        listing = ("diff-tree", "-r", "-c", "--root", "--no-commit-id", "--diff-filter=ACMRT")
    return list(filter(None, git(*listing, "-z", "--name-only", rev).decode().split("\0")))


def push(local: str, remote: str, target: str, ref: str = "") -> list[str]:
    deny = load_deny()
    held, unfetched = published(target, remote)
    outgoing = git("rev-list", local, "--not", *held).decode().split()
    problems = branch_problems("the branch name", ref.removeprefix("refs/heads/"), deny)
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
        problems += name_problems(f"commit {short} message", body)
    sent = [(local, files(local, changed=False))]
    sent += [(sha, files(sha, changed=True)) for sha in outgoing]
    for rev, names in sent:
        for name in names:
            problems += path_problems(name)
            problems += content_problems(name, git("show", f"{rev}:{name}"), deny)
    if problems and unfetched:
        sys.stderr.write(
            "note: the remote holds commits this clone has not fetched, so some commits it "
            "already holds may have been checked again: fetch every branch of the repository "
            "you are pushing to, then push again.\n"
        )
    return list(dict.fromkeys(problems))


def pull_request(base: str, head: str, *, title: str, body: str, branch: str) -> list[str]:
    problems = name_problems("the pull request's title", title)
    problems += name_problems("the pull request's body", body)
    problems += branch_problems("the pull request's branch", branch, None)
    for sha in git("rev-list", f"{base}..{head}").decode().split():
        if sha in PUBLISHED_AS_IS:
            continue
        message = git("show", "-s", "--format=%B", sha).decode()
        problems += name_problems(f"commit {sha[:7]} message", message)
    return problems


def crossing(store: str, git_dir: str, root: Path = ROOT) -> list[str]:
    try:
        sealed = sealed_paths(root)
    except SealedListError as error:
        return [str(error)]
    listed = subprocess.run(  # noqa: S603
        ["git", f"--git-dir={git_dir}", "ls-files", "-z"],  # noqa: S607
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout.decode()
    names = [name for name in listed.split("\0") if name]
    if store == "private":
        return [
            f"{name}: sealed, so it is kept only in the sealed store (`make sealed-save`); "
            f"take it out of this index with `git --git-dir={OVERLAY} rm -q --cached -- {name}`"
            for name in names
            if is_sealed(name, sealed)
        ]
    return [
        f"{name}: not on {SEALED_LIST}, and the sealed store holds only what it lists; "
        f"take it out with `git --git-dir=.sealed.git rm -q --cached -- {name}`"
        for name in names
        if not is_sealed(name, sealed)
    ]


def main(argv: list[str]) -> int:
    if argv[:1] == ["staged"]:
        problems = staged()
    elif argv[:1] == ["message"] and len(argv) == 2:
        problems = message(argv[1])
    elif argv[:1] == ["push"] and len(argv) in (4, 5):
        problems = push(*argv[1:])
    elif argv[:1] == ["pull-request"] and len(argv) == 3:
        problems = pull_request(
            argv[1],
            argv[2],
            title=os.environ.get("PR_TITLE", ""),
            body=os.environ.get("PR_BODY", ""),
            branch=os.environ.get("PR_BRANCH", ""),
        )
    elif argv[:1] == ["crossing"] and len(argv) == 3 and argv[1] in ("private", "sealed"):
        problems = crossing(argv[1], argv[2])
    else:
        sys.stderr.write(__doc__ or "")
        return 2
    for problem in problems:
        sys.stderr.write(f"refused: {problem}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
