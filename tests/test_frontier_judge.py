from __future__ import annotations

import base64
import importlib
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from calico.errors import InvalidRequestError
from calico.sandbox import MARKER, build_sandbox
from tests import factories as f

TOOLS = Path(__file__).resolve().parents[1] / "claude" / "improvement-loop" / "tools"
sys.path.insert(0, str(TOOLS))

import frontier_judge as fj  # noqa: E402


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    build_sandbox(tmp_path / "sb")
    return tmp_path / "sb"


@pytest.fixture
def export(sandbox: Path, tmp_path: Path) -> Path:
    out = tmp_path / "export"
    fj.rehearse(sandbox, out, seed=7)
    return out


def manifest(folder: Path) -> dict[str, Any]:
    return dict(json.loads((folder / "manifest.json").read_text()))


def test_a_thumbnail_fits_the_edge_and_carries_no_metadata(tmp_path: Path) -> None:
    src = f.save_jpeg(
        f.scene(3, (2000, 1000)),
        tmp_path / "a.jpg",
        captured_at=datetime(2020, 1, 1, 12),
        camera=("Make", "Model"),
    )
    dst = tmp_path / "t.jpg"
    fj.thumbnail(src, dst, 1024)
    with Image.open(dst) as im:
        assert im.size == (1024, 512)
        assert not im.getexif()
        assert "exif" not in im.info
        assert "icc_profile" not in im.info


def test_a_thumbnail_is_never_enlarged(tmp_path: Path) -> None:
    src = f.save_jpeg(f.scene(3, (800, 600)), tmp_path / "a.jpg")
    fj.thumbnail(src, tmp_path / "t.jpg", 1024)
    with Image.open(tmp_path / "t.jpg") as im:
        assert im.size == (800, 600)


def test_rehearse_reads_only_a_calico_sandbox(tmp_path: Path) -> None:
    for i in range(15):
        f.save_jpeg(f.scene(i, (80, 60)), tmp_path / "photos" / "Place - 2020" / f"{i}.jpg")
    with pytest.raises(InvalidRequestError, match="calico sandbox"):
        fj.rehearse(tmp_path / "photos", tmp_path / "out", seed=1)
    assert not (tmp_path / "out").exists()


def test_rehearse_refuses_a_folder_that_only_carries_the_mark(tmp_path: Path) -> None:
    root = tmp_path / "real"
    for i in range(15):
        f.save_jpeg(f.scene(i, (80, 60)), root / "archive" / "Place - 2020" / f"{i}.jpg")
    (root / MARKER).write_text("Made by calico sandbox; calico sandbox --force may replace it.\n")
    with pytest.raises(InvalidRequestError, match="calico sandbox"):
        fj.rehearse(root, tmp_path / "out", seed=1)
    assert not (tmp_path / "out").exists()


def test_rehearse_refuses_a_mark_it_did_not_write(sandbox: Path, tmp_path: Path) -> None:
    (sandbox / MARKER).write_text("mine\n")
    with pytest.raises(InvalidRequestError, match="calico sandbox"):
        fj.rehearse(sandbox, tmp_path / "out", seed=1)


def test_rehearse_refuses_a_linked_photo(sandbox: Path, tmp_path: Path) -> None:
    outside = f.save_jpeg(f.scene(99, (80, 60)), tmp_path / "elsewhere" / "real.jpg")
    (sandbox / "archive" / "Harbor - June 2022" / "link.jpg").symlink_to(outside)
    with pytest.raises(InvalidRequestError, match="link"):
        fj.rehearse(sandbox, tmp_path / "out", seed=1)
    assert not (tmp_path / "out").exists()


def test_rehearse_refuses_a_linked_archive(sandbox: Path, tmp_path: Path) -> None:
    (sandbox / "archive").rename(tmp_path / "moved")
    (sandbox / "archive").symlink_to(tmp_path / "moved")
    with pytest.raises(InvalidRequestError, match="link"):
        fj.rehearse(sandbox, tmp_path / "out", seed=1)


def test_rehearse_writes_stories_and_completions_under_opaque_names(export: Path) -> None:
    m = manifest(export)
    assert len(m["stories"]) == 10
    assert len(m["completions"]) == 2
    assert m["prompt"] == fj.prompt_sha256()
    assert m["model"] == fj.MODEL
    assert "sources" not in m
    ids = set(m["images"])
    assert all(re.fullmatch(r"[0-9a-f]{12}", i) for i in ids)
    for i in ids:
        assert (export / "images" / f"{i}.jpg").is_file()
    for s in m["stories"]:
        assert len(s["photos"]) == 3
        assert len(set(s["photos"])) == 3
        assert set(s["photos"]) <= ids
    for c in m["completions"]:
        assert c["slot"] in (0, 1, 2)
        assert c["fixed"][c["slot"]] is None
        assert len(c["candidates"]) == 10
        assert c["truth"] in c["candidates"]
        used = [p for p in c["fixed"] if p] + c["candidates"]
        assert len(used) == len(set(used)) == 12


def test_rehearse_is_seeded(sandbox: Path, tmp_path: Path) -> None:
    fj.rehearse(sandbox, tmp_path / "a", seed=3)
    fj.rehearse(sandbox, tmp_path / "b", seed=3)
    fj.rehearse(sandbox, tmp_path / "c", seed=4)
    assert manifest(tmp_path / "a") == manifest(tmp_path / "b")
    assert manifest(tmp_path / "a")["stories"] != manifest(tmp_path / "c")["stories"]


def test_rehearse_refuses_a_folder_already_used(sandbox: Path, export: Path) -> None:
    before = manifest(export)
    with pytest.raises(InvalidRequestError, match="already"):
        fj.rehearse(sandbox, export, seed=8)
    assert manifest(export) == before


def test_requests_refuse_an_image_changed_since_the_export(export: Path) -> None:
    first = next(iter(manifest(export)["images"]))
    f.save_jpeg(f.scene(50, (80, 60)), export / "images" / f"{first}.jpg")
    with pytest.raises(InvalidRequestError, match="changed"):
        fj.requests(export)


def test_requests_refuse_a_missing_image(export: Path) -> None:
    (export / "images" / f"{next(iter(manifest(export)['images']))}.jpg").unlink()
    with pytest.raises(InvalidRequestError, match="export"):
        fj.requests(export)


def test_requests_refuse_more_candidates_than_letters(export: Path) -> None:
    m = manifest(export)
    c = m["completions"][0]
    spare = next(i for i in m["images"] if i not in c["candidates"] and i not in c["fixed"])
    c["candidates"].append(spare)
    (export / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(InvalidRequestError, match="10 candidates"):
        fj.requests(export)


def test_a_damaged_manifest_is_refused(export: Path) -> None:
    (export / "manifest.json").write_text("{")
    with pytest.raises(InvalidRequestError, match="manifest"):
        fj.requests(export)


def images_of(params: dict[str, Any]) -> list[bytes]:
    blocks = params["messages"][0]["content"]
    return [base64.b64decode(b["source"]["data"]) for b in blocks if b["type"] == "image"]


def texts_of(params: dict[str, Any]) -> str:
    blocks = params["messages"][0]["content"]
    return " ".join([params["system"], *(b["text"] for b in blocks if b["type"] == "text")])


def test_each_item_is_asked_twice_in_the_frozen_form(export: Path) -> None:
    m = manifest(export)
    reqs = fj.requests(export)
    ids = [r["custom_id"] for r in reqs]
    assert len(ids) == len(set(ids)) == 2 * (len(m["stories"]) + len(m["completions"]))
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", i) for i in ids)
    for r in reqs:
        p = r["params"]
        assert p["model"] == fj.MODEL
        assert p["output_config"]["effort"] == fj.EFFORT
        assert p["output_config"]["format"]["type"] == "json_schema"
        assert "fallbacks" not in p
        assert "thinking" not in p
        assert "temperature" not in p
        assert p["system"] == fj.SYSTEM


def test_a_story_shows_its_three_photos_left_to_right(export: Path) -> None:
    m = manifest(export)
    story = m["stories"][0]
    (req,) = [r for r in fj.requests(export) if r["custom_id"] == f"{story['id']}-r1"]
    shown = images_of(req["params"])
    assert shown == [(export / "images" / f"{p}.jpg").read_bytes() for p in story["photos"]]
    assert req["params"]["output_config"]["format"]["schema"] == fj.STORY_SCHEMA


def test_a_completion_shows_two_fixed_photos_and_ten_lettered_candidates(export: Path) -> None:
    c = manifest(export)["completions"][0]
    (req,) = [r for r in fj.requests(export) if r["custom_id"] == f"{c['id']}-r1"]
    shown = images_of(req["params"])
    fixed = [(export / "images" / f"{p}.jpg").read_bytes() for p in c["fixed"] if p]
    cands = [(export / "images" / f"{p}.jpg").read_bytes() for p in c["candidates"]]
    assert shown == fixed + cands
    schema = req["params"]["output_config"]["format"]["schema"]
    assert schema["properties"]["ranking"]["items"]["enum"] == list("ABCDEFGHIJ")


def test_no_request_names_a_file_folder_or_place(export: Path) -> None:
    sources = json.loads((export / "sources.json").read_text()).values()
    words = {w for s in sources for w in re.split(r"[/ .\-]+", s) if len(w) > 3}
    for r in fj.requests(export):
        text = texts_of(r["params"])
        assert not any(w in text for w in words), text


@dataclass
class FakeBatches:
    status: str = "ended"
    sent: list[list[dict[str, Any]]] = field(default_factory=list)
    back: list[dict[str, Any]] = field(default_factory=list)

    def create(self, *, requests: list[dict[str, Any]]) -> Any:
        self.sent.append(requests)
        return SimpleNamespace(id="msgbatch_1", processing_status="in_progress")

    def retrieve(self, batch_id: str) -> Any:
        assert batch_id == "msgbatch_1"
        return SimpleNamespace(id=batch_id, processing_status=self.status)

    def results(self, batch_id: str) -> list[Any]:
        return [SimpleNamespace(model_dump=lambda mode, r=r: r) for r in self.back]


def test_send_submits_one_batch_and_records_it(export: Path) -> None:
    batches = FakeBatches()
    assert fj.send(export, batches) == "msgbatch_1"
    (sent,) = batches.sent
    assert sent == fj.requests(export)
    record = json.loads((export / "batch.json").read_text())
    assert record == {
        "id": "msgbatch_1",
        "requests": len(sent),
        "prompt": fj.prompt_sha256(),
        "model": fj.MODEL,
    }


def test_send_goes_once(export: Path) -> None:
    batches = FakeBatches()
    fj.send(export, batches)
    with pytest.raises(InvalidRequestError, match="already sent"):
        fj.send(export, batches)
    assert len(batches.sent) == 1


def test_send_refuses_an_export_of_another_prompt(export: Path) -> None:
    m = manifest(export)
    (export / "manifest.json").write_text(json.dumps({**m, "prompt": "0" * 64}))
    batches = FakeBatches()
    with pytest.raises(InvalidRequestError, match="prompt"):
        fj.send(export, batches)
    assert not batches.sent
    assert not (export / "batch.json").exists()


def test_send_refuses_more_requests_than_allowed(export: Path) -> None:
    batches = FakeBatches()
    with pytest.raises(InvalidRequestError, match="--max-requests"):
        fj.send(export, batches, max_requests=5)
    assert not batches.sent


@dataclass
class Breaking(FakeBatches):
    def create(self, *, requests: list[dict[str, Any]]) -> Any:
        self.sent.append(requests)
        raise TimeoutError


def test_a_send_that_did_not_finish_is_not_sent_again(export: Path) -> None:
    batches = Breaking()
    with pytest.raises(TimeoutError):
        fj.send(export, batches)
    assert not (export / "batch.json").exists()
    with pytest.raises(InvalidRequestError, match="Console"):
        fj.send(export, batches)
    assert len(batches.sent) == 1


def test_the_client_never_retries_a_send(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[dict[str, Any]] = []

    def anthropic(**kwargs: Any) -> Any:
        made.append(kwargs)
        return SimpleNamespace(messages=SimpleNamespace(batches="b"))

    monkeypatch.setattr(importlib, "import_module", lambda _: SimpleNamespace(Anthropic=anthropic))
    batches: object = fj.anthropic_batches()
    assert batches == "b"
    assert made == [{"max_retries": 0}]


def test_collect_waits_for_the_batch_to_end(export: Path) -> None:
    batches = FakeBatches(status="in_progress")
    fj.send(export, batches)
    assert fj.collect(export, batches) == "in_progress"
    assert not (export / "results.jsonl").exists()


def test_collect_needs_a_sent_batch(export: Path) -> None:
    with pytest.raises(InvalidRequestError, match="send"):
        fj.collect(export, FakeBatches())


def message(
    custom_id: str,
    answer: Any,
    stop: str = "end_turn",
    tokens: tuple[int, int] = (1000, 500),
    model: str = fj.MODEL,
) -> dict[str, Any]:
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return {
        "custom_id": custom_id,
        "result": {
            "type": "succeeded",
            "message": {
                "model": model,
                "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
                "stop_reason": stop,
                "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]},
            },
        },
    }


def good(custom_id: str, export: Path) -> dict[str, Any]:
    if custom_id.startswith("c"):
        return message(custom_id, {"ranking": list("JIHGFEDCBA"), "reason": "r"})
    return message(custom_id, {"score": 40, "unfit": ["left"], "reason": "r"})


def collected(export: Path, back: list[dict[str, Any]]) -> None:
    batches = FakeBatches(back=back)
    fj.send(export, batches)
    assert fj.collect(export, batches) == "ended"


def test_check_counts_every_answer_and_its_cost(export: Path) -> None:
    ids = [r["custom_id"] for r in fj.requests(export)]
    collected(export, [good(i, export) for i in ids])
    report = fj.check(export)
    n = len(ids)
    assert report["requests"] == report["valid"] == n
    assert report["refused"] == report["errored"] == report["invalid"] == 0
    assert report["missing"] == report["unexpected"] == []
    assert report["input_tokens"] == 1000 * n
    assert report["output_tokens"] == 500 * n
    list_price = n * (1000 * 8.0 + 500 * 40.0) / 1e6
    assert report["cost_list"] == pytest.approx(list_price)
    assert report["kinds"]["story"]["requests"] == 20
    assert report["kinds"]["completion"]["requests"] == 4
    assert json.loads((export / "report.json").read_text()) == report


def problem_ids(report: dict[str, Any]) -> list[str]:
    return [p["custom_id"] for p in report["problems"]]


@pytest.mark.parametrize(
    "answer",
    [
        "not json",
        {"score": 101, "unfit": [], "reason": "r"},
        {"score": -1, "unfit": [], "reason": "r"},
        {"score": True, "unfit": [], "reason": "r"},
        {"score": 50.5, "unfit": [], "reason": "r"},
        {"score": 50, "unfit": ["left", "middle", "right"], "reason": "r"},
        {"score": 50, "unfit": ["left", "left"], "reason": "r"},
        {"score": 50, "unfit": ["top"], "reason": "r"},
        {"score": 50, "unfit": [["left"]], "reason": "r"},
        {"score": 50, "unfit": [{}], "reason": "r"},
        {"score": 50, "unfit": []},
        {"score": 50, "unfit": [], "reason": 3},
        [50],
    ],
)
def test_check_finds_a_story_answer_out_of_form(export: Path, answer: Any) -> None:
    ids = [r["custom_id"] for r in fj.requests(export)]
    back = [good(i, export) for i in ids]
    back[0] = message(ids[0], answer)
    collected(export, back)
    report = fj.check(export)
    assert report["invalid"] == 1
    assert report["valid"] == len(ids) - 1
    assert report["problems"] == [{"custom_id": ids[0], "why": "invalid"}]


@pytest.mark.parametrize(
    "ranking",
    [
        list("ABCDEFGHI"),
        list("ABCDEFGHIA"),
        list("ABCDEFGHIJK"),
        list("ABCDEFGHIZ"),
        [1, *"ABCDEFGHI"],
        [{}, *"ABCDEFGHI"],
        "ABCDEFGHIJ",
    ],
)
def test_check_finds_a_ranking_that_is_not_every_letter_once(export: Path, ranking: Any) -> None:
    ids = [r["custom_id"] for r in fj.requests(export)]
    back = [good(i, export) for i in ids]
    k = next(n for n, i in enumerate(ids) if i.startswith("c"))
    back[k] = message(ids[k], {"ranking": ranking, "reason": "r"})
    collected(export, back)
    assert problem_ids(fj.check(export)) == [ids[k]]


def test_check_counts_refusals_truncations_errors_and_gaps(export: Path) -> None:
    ids = [r["custom_id"] for r in fj.requests(export)]
    back = [good(i, export) for i in ids[5:]]
    back.append(message(ids[0], "", stop="refusal", tokens=(900, 10)))
    back.append(message(ids[1], '{"score": 4', stop="max_tokens"))
    back.append(
        {
            "custom_id": ids[2],
            "result": {"type": "errored", "error": {"error": {"type": "api_error"}}},
        }
    )
    back.append({"custom_id": ids[3], "result": {"type": "expired"}})
    back.append(good("s99-r1", export))
    collected(export, back)
    report = fj.check(export)
    assert report["refused"] == 1
    assert report["truncated"] == 1
    assert report["errored"] == 1
    assert report["expired"] == 1
    assert report["missing"] == [ids[4]]
    assert report["unexpected"] == ["s99-r1"]
    assert report["input_tokens"] == 1000 * (len(ids) - 5) + 900 + 1000
    assert sorted(report["problems"], key=lambda p: p["custom_id"]) == [
        {"custom_id": ids[0], "why": "refusal"},
        {"custom_id": ids[1], "why": "max_tokens"},
        {"custom_id": ids[2], "why": "errored"},
        {"custom_id": ids[3], "why": "expired"},
    ]


def test_check_counts_an_answer_from_another_model_apart(export: Path) -> None:
    ids = [r["custom_id"] for r in fj.requests(export)]
    back = [good(i, export) for i in ids]
    back[0] = message(ids[0], {"score": 40, "unfit": [], "reason": "r"}, model="claude-opus-5")
    collected(export, back)
    report = fj.check(export)
    assert report["other_model"] == 1
    assert report["valid"] == len(ids) - 1
    assert report["problems"] == [{"custom_id": ids[0], "why": "model claude-opus-5"}]


def test_check_counts_a_repeated_result_once(export: Path) -> None:
    ids = [r["custom_id"] for r in fj.requests(export)]
    back = [good(i, export) for i in ids]
    back.append(good(ids[0], export))
    collected(export, back)
    report = fj.check(export)
    assert report["valid"] == len(ids)
    assert report["duplicates"] == [ids[0]]
    assert report["input_tokens"] == 1000 * len(ids)


def test_check_counts_long_reasons(export: Path) -> None:
    ids = [r["custom_id"] for r in fj.requests(export)]
    back = [good(i, export) for i in ids]
    back[0] = message(ids[0], {"score": 40, "unfit": [], "reason": "x" * 301})
    collected(export, back)
    report = fj.check(export)
    assert report["valid"] == len(ids)
    assert report["long_reasons"] == 1


def test_check_refuses_results_of_another_prompt(
    export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    collected(export, [good(r["custom_id"], export) for r in fj.requests(export)])
    monkeypatch.setattr(fj, "STORY_ASK", fj.STORY_ASK + " ")
    with pytest.raises(InvalidRequestError, match="prompt"):
        fj.check(export)


def test_check_needs_collected_results(export: Path) -> None:
    with pytest.raises(InvalidRequestError, match="collect"):
        fj.check(export)


def test_the_cli_runs_a_rehearsal_export(sandbox: Path, tmp_path: Path) -> None:
    out = tmp_path / "cli"
    assert fj.main(["rehearse", str(sandbox), str(out), "--seed", "2"]) == 0
    assert manifest(out)["seed"] == 2


def test_the_cli_sends_collects_and_checks(export: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    batches = FakeBatches(status="in_progress")
    monkeypatch.setattr(fj, "anthropic_batches", lambda: batches)
    assert fj.main(["send", str(export)]) == 0
    assert fj.main(["collect", str(export)]) == 2
    batches.status = "ended"
    batches.back = [good(r["custom_id"], export) for r in fj.requests(export)]
    assert fj.main(["collect", str(export)]) == 0
    assert fj.main(["check", str(export)]) == 0
    assert fj.main(["send", str(export)]) == 1


def test_the_cli_refuses_too_many_requests(export: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    batches = FakeBatches()
    monkeypatch.setattr(fj, "anthropic_batches", lambda: batches)
    assert fj.main(["send", str(export), "--max-requests", "3"]) == 1
    assert not batches.sent


def test_the_prompt_hash_covers_what_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    before = fj.prompt_sha256()
    for name, value in [
        ("STORY_ASK", fj.STORY_ASK + " "),
        ("EDGE", 512),
        ("CANDIDATES_LABEL", "Choices for the {place}:"),
        ("MISSING_LABEL", "{place}: (empty)"),
        ("PLACE_LABEL", "{place} photo:"),
        ("LETTER_LABEL", "({letter})"),
        ("MEDIA_TYPE", "image/png"),
    ]:
        with monkeypatch.context() as m:
            m.setattr(fj, name, value)
            assert fj.prompt_sha256() != before, name
