"""Conversation fields, limits and continuity between parts."""

import pytest
from mcp.server.fastmcp.exceptions import ToolError

READ = "read_conversation"


@pytest.mark.parametrize(
    "params",
    [
        {},
        *[{"task_id": v} for v in ("", "a" * 65, "../private", "a\n", "\u00e9", 1)],
        {"task_id": "id", "from_turn": -1},
        {"task_id": "id", "max_turns": 0},
        {"task_id": "id", "max_turns": 201},
        {"task_id": "id", "max_turns": 1.5},
        {"task_id": "id", "from_turn": True},
        {"task_id": "id", "max_turns": "12"},
    ],
)
def test_invalid(params, backend) -> None:
    with pytest.raises(ToolError, match=r"^\[INVALID_PARAMS\]") as caught:
        backend.call(READ, **params)
    assert "private" not in str(caught.value)
    assert not backend.requests


def test_first_part(backend) -> None:
    backend.responses.append(
        {
            "status": "completed",
            "turns_total": 3,
            "turns": [{"speaker": 1, "start": 0, "text": "Hi"}, {"speaker": 1, "text": "All"}],
            "next_offset": 42,
            "summary": "Greetings",
            "summary_source": "edited",
            "speakers": [{"number": 1, "talk_seconds": 2.5, "turns": 2}],
            "agreements": [{"text": "Meet again", "speaker": 1}, {"text": "Send notes"}],
            "key_points": ["Hi"],
        }
    )
    result = backend.call(READ, task_id="demo_4-2")
    backend.check("/conversations/demo_4-2", offset=0, limit=200)
    assert result == {
        "task_id": "demo_4-2",
        "status": "completed",
        "title": None,
        "recorded_at": None,
        "added_at": None,
        "language": None,
        "duration_seconds": None,
        "turns_total": 3,
        "from_turn": 0,
        "warnings": [],
        "turns": [
            {"index": 0, "speaker": 1, "text": "Hi", "start_seconds": 0},
            {"index": 1, "speaker": 1, "text": "All", "start_seconds": 0, "continues": True},
        ],
        "next_from_turn": 2,
        "summary": "Greetings",
        "key_points": ["Hi"],
        "summary_source": "edited",
        "speakers": [{"speaker": 1, "talk_seconds": 2.5, "turns": 2}],
        "agreements": ["Meet again (Speaker 1)", "Send notes"],
    }


@pytest.mark.parametrize("status", ["queued", "processing", "failed", "cancelled"])
def test_empty(status, backend) -> None:
    backend.responses.append({"status": status, "next_offset": 3, "turns": None, "warnings": None})
    result = backend.call(READ, task_id="id")
    assert result["status"] == status and result["hint"]
    assert result["summary"] is result["next_from_turn"] is None
    assert result["turns_total"] == 0
    assert result["speakers"] == result["key_points"] == result["warnings"] == result["turns"] == []
    assert "summary_source" not in result and "agreements" not in result


@pytest.mark.parametrize("start,limit,offset", [(3, 3, 0), (80, 50, 30)])
def test_recover_time(backend, start, limit, offset) -> None:
    backend.responses.extend(
        [
            {"turns_offset": start, "turns": [{"speaker": 2, "text": "more"}], "summary": "first"},
            {
                "turns_offset": offset,
                "turns": [{"speaker": 2, "start": 5}] + [{"speaker": 2}] * (limit - 1),
            },
        ]
    )
    result = backend.call(READ, task_id="id", from_turn=start, max_turns=1)
    backend.check("/conversations/id", offset=start, limit=1)
    backend.check("/conversations/id", 1, offset=offset, limit=limit)
    assert result["turns"] == [
        {"index": start, "speaker": 2, "text": "more", "start_seconds": 5, "continues": True}
    ]
    assert result["next_from_turn"] is None
    assert not {"summary", "summary_source", "agreements", "key_points", "speakers"} & result.keys()


def test_no_cross_speaker_recovery(backend) -> None:
    backend.responses.extend(
        [
            {"turns_offset": 2, "turns": [{"speaker": 1}]},
            {"turns": [{"speaker": 1, "start": 5}, {"speaker": 2}]},
        ]
    )
    result = backend.call(READ, task_id="id", from_turn=2)
    assert result["turns"] == [{"index": 2, "speaker": 1, "text": "", "start_seconds": None}]


def test_budget(backend) -> None:
    turns = [{"text": "x" * 2900}] * 20
    backend.responses.extend([{"turns": turns}, {"turns": turns, "summary": "a" * 3000}])
    assert backend.call(READ, task_id="id")["next_from_turn"] == 16
    assert backend.call(READ, task_id="id")["next_from_turn"] == 15


@pytest.mark.parametrize("source", ["model", "phrases"])
def test_metadata_and_shared_points_budget(source, backend) -> None:
    fields = {
        "status": "completed",
        "title": "Quartz review",
        "recorded_at": "2026-04-04T20:00:00Z",
        "added_at": "2026-04-05T20:00:00Z",
        "language": "en",
        "duration_seconds": 2.5,
        "warnings": ["no_speaker_split"],
        "summary_source": source,
    }
    backend.responses.append(
        {
            **fields,
            "key_points": ["a" * 1500, "b" * 1499, "ccc"],
            "turns": [{"start": 0, "speaker": None, "text": "Hi"}],
        }
    )
    result = backend.call(READ, task_id="x" * 64)
    assert fields.items() <= result.items()
    assert result["key_points"] == ["a" * 1500, "[2 key points omitted]"]
    assert result["turns"] == [{"index": 0, "speaker": None, "start_seconds": 0, "text": "Hi"}]


def test_extras_are_cut_and_leave_room_for_turns(backend) -> None:
    long = "One sentence. " * 400
    backend.responses.append(
        {
            "turns": [{"text": "hello"}, {"text": "world"}],
            "summary": long,
            "key_points": [long, "two", "three"],
            "agreements": [{"text": long}] * 11,
        }
    )
    result = backend.call(READ, task_id="id")
    assert [turn["text"] for turn in result["turns"]] == ["hello", "world"]
    assert result["next_from_turn"] is None
    assert len(result["summary"]) <= 3000 and "cut" in result["summary"]
    *agreements, omitted = result["agreements"]
    assert agreements and all(len(value) <= 3000 and "cut" in value for value in agreements)
    assert sum(map(len, agreements)) <= 6000
    assert omitted == f"[{11 - len(agreements)} agreements omitted]"
    assert sum(map(len, result["key_points"])) <= 3000
    assert "2" in result["key_points"][-1] and "omitted" in result["key_points"][-1]
