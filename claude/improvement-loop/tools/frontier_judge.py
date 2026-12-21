"""Ask a frontier model to judge three-photo stories, through the Message Batches API.

``rehearse`` makes items from a ``calico sandbox`` folder only; ``send`` submits them once;
``collect`` saves the raw results; ``check`` reads every answer against its form and adds up the
tokens and their cost. ``send`` and ``collect`` need the Anthropic SDK:
``uv run --with anthropic python claude/improvement-loop/tools/frontier_judge.py send DIR``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import random
import shutil
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

from PIL import Image, ImageOps

from calico.errors import InvalidRequestError
from calico.sandbox import MARKER
from calico.settings import CONFIG_FILENAME

MODEL = "claude-fable-5-2"
EFFORT = "high"
EDGE = 1024
QUALITY = 85
MAX_TOKENS = 16000
MAX_REQUESTS = 50
RUNS = 2
REASON_CHARACTERS = 300
PRICES = {"claude-fable-5-2": (8.0, 40.0)}
PLACES = ("left", "middle", "right")
LETTERS = "ABCDEFGHIJ"
MEDIA_TYPE = "image/jpeg"
SANDBOX_MARK = "Made by calico sandbox"
REHEARSAL_STORIES = 10
REHEARSAL_COMPLETIONS = 2

SYSTEM = (
    "You judge photo triptychs: three photographs shown side by side, left to right, as one "
    "piece. A triptych works when the three belong together and read as a sequence: they share "
    "a place, light or subject; each adds something the others do not; together they say more "
    "than any one alone. It does not work when a photo repeats another, breaks the set's mood or "
    "subject, or is weak beside the others."
)
STORY_ASK = (
    "Score how well these three work together as a triptych, 0 (not at all) to 100 (fully). "
    "If exactly one or two photos do not belong, name them. Keep the reason under 300 "
    "characters."
)
COMPLETE_ASK = (
    "The {place} photo of this triptych is missing. Rank all {n} candidates by how well each "
    "would complete it, best first, using every letter once. Keep the reason under 300 "
    "characters."
)
PLACE_LABEL = "{place}:"
MISSING_LABEL = "{place}: (missing)"
CANDIDATES_LABEL = "Candidates for the {place}:"
LETTER_LABEL = "{letter}:"
STORY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "integer"},
        "unfit": {"type": "array", "items": {"type": "string", "enum": list(PLACES)}},
        "reason": {"type": "string"},
    },
    "required": ["score", "unfit", "reason"],
    "additionalProperties": False,
}

Block = dict[str, Any]
ImageOf = Callable[[str], Block]


def complete_schema(n: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "ranking": {"type": "array", "items": {"type": "string", "enum": list(LETTERS[:n])}},
            "reason": {"type": "string"},
        },
        "required": ["ranking", "reason"],
        "additionalProperties": False,
    }


def image_block(data: str) -> Block:
    return {"type": "image", "source": {"type": "base64", "media_type": MEDIA_TYPE, "data": data}}


def text_block(text: str) -> Block:
    return {"type": "text", "text": text}


def story_content(story: dict[str, Any], image: ImageOf) -> list[Block]:
    blocks: list[Block] = []
    for place, photo in zip(PLACES, story["photos"], strict=True):
        blocks += [text_block(PLACE_LABEL.format(place=place.capitalize())), image(photo)]
    return [*blocks, text_block(STORY_ASK)]


def completion_content(item: dict[str, Any], image: ImageOf) -> list[Block]:
    candidates = item["candidates"]
    if len(candidates) > len(LETTERS):
        raise InvalidRequestError(
            f"A completion takes at most {len(LETTERS)} candidates; {item['id']} holds "
            f"{len(candidates)}: export it again."
        )
    blocks: list[Block] = []
    for place, photo in zip(PLACES, item["fixed"], strict=True):
        if photo is None:
            blocks.append(text_block(MISSING_LABEL.format(place=place.capitalize())))
        else:
            blocks += [text_block(PLACE_LABEL.format(place=place.capitalize())), image(photo)]
    missing = PLACES[item["slot"]]
    blocks.append(text_block(CANDIDATES_LABEL.format(place=missing)))
    for letter, photo in zip(LETTERS, candidates, strict=False):
        blocks += [text_block(LETTER_LABEL.format(letter=letter)), image(photo)]
    return [*blocks, text_block(COMPLETE_ASK.format(place=missing, n=len(candidates)))]


def params(content: list[Block], schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
        "messages": [{"role": "user", "content": content}],
    }


def prompt_sha256() -> str:
    story = {"id": "s", "photos": ["1", "2", "3"]}
    completion = {"id": "c", "slot": 1, "fixed": ["1", None, "2"], "candidates": list(LETTERS)}
    canonical = {
        "edge": EDGE,
        "quality": QUALITY,
        "runs": RUNS,
        "story": params(story_content(story, image_block), STORY_SCHEMA),
        "completion": params(
            completion_content(completion, image_block), complete_schema(len(LETTERS))
        ),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def thumbnail(src: Path, dst: Path, edge: int) -> None:
    with Image.open(src) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((edge, edge))
    clean = Image.new("RGB", image.size)
    clean.paste(image)
    clean.save(dst, "JPEG", quality=QUALITY)


def fresh(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise InvalidRequestError(f"{out} is already used: give a new, empty folder.")


def sandbox_photos(sandbox: Path) -> list[str]:
    mark = sandbox / MARKER
    marked = mark.is_file() and mark.read_text(encoding="utf-8").startswith(SANDBOX_MARK)
    if not marked or not (sandbox / "home" / CONFIG_FILENAME).is_file():
        raise InvalidRequestError(
            f"{sandbox} is not a calico sandbox: a rehearsal reads only the synthetic photos of "
            "one. Make it with `uv run calico sandbox DIR`."
        )
    archive = sandbox / "archive"
    links = [p for p in [archive, *archive.rglob("*")] if p.is_symlink()]
    if links or not archive.resolve().is_relative_to(sandbox.resolve()):
        raise InvalidRequestError(
            f"{sandbox}'s archive holds a link ({links[0] if links else archive}): a rehearsal "
            "reads only the sandbox's own synthetic photos."
        )
    return sorted(
        p.relative_to(archive).as_posix()
        for p in archive.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg"}
    )


def rehearsal_items(photos: list[str], seed: int) -> tuple[dict[str, str], dict[str, Any]]:
    rng = random.Random(seed)  # noqa: S311
    names: dict[str, str] = {}
    while len(names) < len(photos):
        names.setdefault(f"{rng.getrandbits(48):012x}", photos[len(names)])
    image_of = {source: image for image, source in names.items()}
    stories = [
        {"id": f"s{n:02d}", "photos": [image_of[p] for p in rng.sample(photos, 3)]}
        for n in range(REHEARSAL_STORIES)
    ]
    completions = []
    for n in range(REHEARSAL_COMPLETIONS):
        picked = [image_of[p] for p in rng.sample(photos, 12)]
        slot = rng.randrange(3)
        fixed: list[str | None] = [picked[0], picked[1]]
        fixed.insert(slot, None)
        candidates = picked[2:]
        rng.shuffle(candidates)
        completions.append(
            {
                "id": f"c{n:02d}",
                "slot": slot,
                "fixed": fixed,
                "candidates": candidates,
                "truth": picked[2],
            }
        )
    return names, {"stories": stories, "completions": completions}


def rehearse(sandbox: Path, out: Path, seed: int) -> None:
    photos = sandbox_photos(sandbox)
    fresh(out)
    if len(photos) < 12:
        raise InvalidRequestError(f"{sandbox} holds {len(photos)} photos; a rehearsal needs 12.")
    partial = out.parent / f".{out.name}.partial"
    if partial.exists():
        raise InvalidRequestError(f"{partial} is left from an export that failed: remove it.")
    names, items = rehearsal_items(photos, seed)
    try:
        (partial / "images").mkdir(parents=True)
        digests = {}
        for image, source in sorted(names.items()):
            path = partial / "images" / f"{image}.jpg"
            thumbnail(sandbox / "archive" / source, path, EDGE)
            digests[image] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = {"prompt": prompt_sha256(), "model": MODEL, "seed": seed, "images": digests}
        (partial / "manifest.json").write_text(json.dumps({**manifest, **items}, indent=1) + "\n")
        (partial / "sources.json").write_text(json.dumps(dict(sorted(names.items())), indent=1))
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if out.exists():
        out.rmdir()
    partial.rename(out)


def read_manifest(folder: Path) -> dict[str, Any]:
    path = folder / "manifest.json"
    if not path.is_file():
        raise InvalidRequestError(f"{folder} has no manifest.json: run `rehearse` first.")
    try:
        m = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise InvalidRequestError(f"{path} cannot be read ({exc}): export again.") from exc
    keys = {"prompt", "model", "images", "stories", "completions"}
    if not isinstance(m, dict) or not keys <= set(m):
        raise InvalidRequestError(f"{path} lacks {sorted(keys)}: export again.")
    return m


def exported_images(folder: Path, m: dict[str, Any]) -> dict[str, str]:
    data = {}
    for image, digest in m["images"].items():
        path = folder / "images" / f"{image}.jpg"
        if not path.is_file():
            raise InvalidRequestError(f"{path} is missing: export again.")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise InvalidRequestError(f"{path} changed since the export: export again.")
        data[image] = base64.standard_b64encode(raw).decode()
    return data


def requests(folder: Path) -> list[dict[str, Any]]:
    m = read_manifest(folder)
    data = exported_images(folder, m)

    def image(name: str) -> Block:
        if name not in data:
            raise InvalidRequestError(f"{folder}'s manifest names {name}, not exported.")
        return image_block(data[name])

    out = []
    for story in m["stories"]:
        p = params(story_content(story, image), STORY_SCHEMA)
        out += [{"custom_id": f"{story['id']}-r{r}", "params": p} for r in range(1, RUNS + 1)]
    for item in m["completions"]:
        p = params(completion_content(item, image), complete_schema(len(item["candidates"])))
        out += [{"custom_id": f"{item['id']}-r{r}", "params": p} for r in range(1, RUNS + 1)]
    return out


class Batches(Protocol):
    def create(self, *, requests: list[dict[str, Any]]) -> Any: ...

    def retrieve(self, batch_id: str) -> Any: ...

    def results(self, batch_id: str) -> Iterable[Any]: ...


def anthropic_batches() -> Batches:
    sdk: Any = importlib.import_module("anthropic")
    batches: Batches = sdk.Anthropic(max_retries=0).messages.batches
    return batches


def send(folder: Path, batches: Batches, max_requests: int = MAX_REQUESTS) -> str:
    m = read_manifest(folder)
    if (folder / "batch.json").exists():
        raise InvalidRequestError(f"{folder} was already sent: its batch is in batch.json.")
    sending = folder / "sending.json"
    if sending.exists():
        raise InvalidRequestError(
            f"A send of {folder} started and did not finish. Look for its batch on the Claude "
            f"Console's Batches page before removing {sending} and sending again."
        )
    if m["prompt"] != prompt_sha256() or m["model"] != MODEL:
        raise InvalidRequestError(
            f"{folder} was exported with another prompt or model: export it again."
        )
    reqs = requests(folder)
    if len(reqs) > max_requests:
        raise InvalidRequestError(
            f"{folder} holds {len(reqs)} requests, more than {max_requests}: "
            "raise --max-requests to send them."
        )
    sending.write_text(json.dumps({"requests": len(reqs), "prompt": m["prompt"]}) + "\n")
    batch = batches.create(requests=reqs)
    record = {"id": str(batch.id), "requests": len(reqs), "prompt": m["prompt"], "model": MODEL}
    (folder / "batch.json").write_text(json.dumps(record, indent=1) + "\n")
    sending.unlink()
    return str(batch.id)


def read_batch(folder: Path) -> dict[str, Any]:
    path = folder / "batch.json"
    if not path.is_file():
        raise InvalidRequestError(f"{folder} has no batch.json: run `send` first.")
    return dict(json.loads(path.read_text()))


def collect(folder: Path, batches: Batches) -> str:
    batch_id = read_batch(folder)["id"]
    status = str(batches.retrieve(batch_id).processing_status)
    if status != "ended":
        return status
    lines = [json.dumps(r.model_dump(mode="json")) for r in batches.results(batch_id)]
    (folder / "results.jsonl").write_text("".join(f"{line}\n" for line in lines))
    return status


def story_ok(answer: Any) -> bool:
    if not isinstance(answer, dict) or set(answer) != {"score", "unfit", "reason"}:
        return False
    score, unfit = answer["score"], answer["unfit"]
    return (
        type(score) is int
        and 0 <= score <= 100
        and isinstance(unfit, list)
        and all(isinstance(u, str) for u in unfit)
        and len(unfit) <= 2
        and len(set(unfit)) == len(unfit)
        and set(unfit) <= set(PLACES)
        and isinstance(answer["reason"], str)
    )


def completion_ok(answer: Any, n: int) -> bool:
    if not isinstance(answer, dict) or set(answer) != {"ranking", "reason"}:
        return False
    ranking = answer["ranking"]
    return (
        isinstance(ranking, list)
        and all(isinstance(r, str) for r in ranking)
        and sorted(ranking) == list(LETTERS[:n])
        and isinstance(answer["reason"], str)
    )


def answer_of(msg: dict[str, Any]) -> Any:
    text = next((b["text"] for b in msg["content"] if b.get("type") == "text"), "")
    try:
        return json.loads(text)
    except ValueError:
        return None


def check(folder: Path) -> dict[str, Any]:
    path = folder / "results.jsonl"
    if not path.is_file():
        raise InvalidRequestError(f"{folder} has no results.jsonl: run `collect` first.")
    m = read_manifest(folder)
    batch = read_batch(folder)
    if not batch["prompt"] == m["prompt"] == prompt_sha256() or not (
        batch["model"] == m["model"] == MODEL
    ):
        raise InvalidRequestError(
            f"{folder}'s results were asked with another prompt or model than this tool's."
        )
    price_in, price_out = PRICES[MODEL]
    sizes = {c["id"]: len(c["candidates"]) for c in m["completions"]}
    expected = [r["custom_id"] for r in requests(folder)]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    seen: list[str] = []
    duplicates: set[str] = set()
    counts = dict.fromkeys(
        ["valid", "invalid", "refused", "truncated", "errored", "expired", "canceled"], 0
    )
    counts |= {"other_model": 0, "long_reasons": 0}
    kinds: dict[str, dict[str, int]] = {}
    problems: list[dict[str, str]] = []
    tokens_in = tokens_out = 0
    for row in rows:
        cid = row["custom_id"]
        if cid in seen:
            duplicates.add(cid)
            continue
        seen.append(cid)
        if cid not in expected:
            continue
        item = cid.rsplit("-", 1)[0]
        kind = "completion" if item in sizes else "story"
        tally = kinds.setdefault(
            kind, {"requests": 0, "input_tokens": 0, "output_tokens": 0, "valid": 0}
        )
        tally["requests"] += 1
        result = row["result"]
        if result["type"] != "succeeded":
            why = result["type"] if result["type"] in ("expired", "canceled") else "errored"
            counts[why] += 1
            problems.append({"custom_id": cid, "why": why})
            continue
        msg = result["message"]
        usage = msg["usage"]
        tokens_in += usage["input_tokens"]
        tokens_out += usage["output_tokens"]
        tally["input_tokens"] += usage["input_tokens"]
        tally["output_tokens"] += usage["output_tokens"]
        if msg.get("model") != m["model"]:
            counts["other_model"] += 1
            problems.append({"custom_id": cid, "why": f"model {msg.get('model')}"})
            continue
        stop = msg["stop_reason"]
        if stop in ("refusal", "max_tokens"):
            counts["refused" if stop == "refusal" else "truncated"] += 1
            problems.append({"custom_id": cid, "why": stop})
            continue
        answer = answer_of(msg)
        ok = completion_ok(answer, sizes[item]) if kind == "completion" else story_ok(answer)
        if not ok:
            counts["invalid"] += 1
            problems.append({"custom_id": cid, "why": "invalid"})
            continue
        counts["valid"] += 1
        tally["valid"] += 1
        counts["long_reasons"] += len(answer["reason"]) > REASON_CHARACTERS
    cost = (tokens_in * price_in + tokens_out * price_out) / 1e6
    report = {
        "model": m["model"],
        "prompt": m["prompt"],
        "batch": batch["id"],
        "requests": len(expected),
        **counts,
        "missing": [c for c in expected if c not in seen],
        "unexpected": sorted(c for c in seen if c not in expected),
        "duplicates": sorted(duplicates),
        "problems": problems,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost_list": cost,
        "cost_if_half_price": cost / 2,
        "kinds": kinds,
    }
    (folder / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="frontier_judge", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rehearse", help="items from a calico sandbox's synthetic photos")
    r.add_argument("sandbox", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("send", help="submit the folder's requests as one batch")
    s.add_argument("folder", type=Path)
    s.add_argument("--max-requests", type=int, default=MAX_REQUESTS)
    c = sub.add_parser("collect", help="save the batch's results once it has ended")
    c.add_argument("folder", type=Path)
    k = sub.add_parser("check", help="read every answer and add up its cost")
    k.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "rehearse":
            rehearse(args.sandbox, args.out, args.seed)
            n = len(requests(args.out))
            sys.stdout.write(f"frontier_judge: {n} requests written to {args.out}\n")
        elif args.command == "send":
            batch_id = send(args.folder, anthropic_batches(), args.max_requests)
            sys.stdout.write(f"frontier_judge: sent batch {batch_id}; run `collect` later\n")
        elif args.command == "collect":
            status = collect(args.folder, anthropic_batches())
            sys.stdout.write(f"frontier_judge: batch {status}\n")
            return 0 if status == "ended" else 2
        else:
            sys.stdout.write(json.dumps(check(args.folder), indent=1) + "\n")
    except InvalidRequestError as exc:
        sys.stderr.write(f"frontier_judge: refused: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
