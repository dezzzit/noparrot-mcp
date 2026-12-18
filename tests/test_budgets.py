"""A hostile or broken backend cannot flood the caller, hang a call or widen access."""

import asyncio
import json
import time

import anyio
import httpx
import pytest
from conftest import reply_text
from mcp.server.fastmcp.exceptions import ToolError

from noparrot_mcp import shaping
from noparrot_mcp.server import create_server

READ = "read_conversation"
RECENT = "list_recent_transcriptions"
UNAVAILABLE = r"^\[BACKEND_UNAVAILABLE\]"
HUGE = "word " * 1000  # 5,000 characters: far over every field limit, under the body limit


def _size(value: object) -> int:
    """Bytes of the reply text the model reads."""
    return len(shaping.encode(value).encode("utf-8"))


def _call(server, name: str, **arguments) -> dict:
    return json.loads(reply_text(asyncio.run(server.call_tool(name, arguments))))


def test_history_fields_are_bounded(backend) -> None:
    row = {
        "task_id": "t" * 5000,
        "display_name": HUGE,
        "topic": HUGE,
        "text_preview": HUGE,
        "language": HUGE,
        "created_at": HUGE,
        "duration": 10**400,
        "match": {"text": HUGE, "start_seconds": 10**400},
    }
    backend.responses.append({"total": 10**400, "items": [row] * 200})
    result = backend.call("search_archive", query="term", limit=200)
    assert 0 < len(result["items"]) < 200
    assert _size(result) <= shaping.RESULTS_LIMIT
    item = result["items"][0]
    assert item["task_id"] is None and item["duration"] is None
    assert len(item["text_preview"]) <= 500 and len(item["match"]["text"]) <= 500
    assert all(len(item[name]) <= 200 for name in ("display_name", "topic", "language"))
    assert len(item["created_at"]) <= 40
    assert item["match"]["start_seconds"] is None
    assert result["total"] == len(result["items"])


def test_stats_labels_are_bounded(backend) -> None:
    rows = [{"topic": HUGE + str(n), "language": HUGE, "created_at": HUGE} for n in range(20)]
    backend.responses.append({"total": 20, "items": rows})
    result = backend.call("get_archive_stats")
    assert _size(result) <= 4000


def test_conversation_part_is_bounded(backend) -> None:
    backend.responses.append(
        {
            "status": "completed",
            "title": HUGE,
            "recorded_at": HUGE,
            "added_at": HUGE,
            "language": HUGE,
            "duration_seconds": 10**400,
            "turns_total": 10**400,
            "warnings": [HUGE] * 100,
            "summary": HUGE,
            "key_points": [HUGE] * 100,
            "agreements": [{"text": "We agreed. " * 300, "speaker": 1}] * 200,
            "speakers": [{"number": n, "talk_seconds": 1.5, "turns": 3} for n in range(5000)],
            "turns": [{"start": 0, "speaker": 1, "text": HUGE}] * 200,
            "next_offset": 200,
        }
    )
    result = backend.call(READ, task_id="id")
    assert _size(result) <= shaping.PART_LIMIT
    assert result["turns"] and all(len(turn["text"]) <= 5000 for turn in result["turns"])
    assert result["next_from_turn"] == len(result["turns"])
    assert len(result["warnings"]) <= 10 and len(result["speakers"]) <= 50
    assert len(result["agreements"]) <= 51 and "omitted" in result["agreements"][-1]
    assert result["duration_seconds"] is None and result["turns_total"] == 0


def test_ordinary_turns_and_agreements_are_untouched(backend) -> None:
    turn = "A full turn. " * 300
    agreements = [{"text": f"Agreement {n}", "speaker": 2} for n in range(12)]
    backend.responses.append(
        {
            "title": "Q: review of the 1/2 year",
            "warnings": ["no_speaker_split"],
            "agreements": agreements,
            "turns": [{"start": 1.5, "speaker": 1, "text": turn}],
        }
    )
    result = backend.call(READ, task_id="id")
    assert result["title"] == "Q: review of the 1/2 year"
    assert result["turns"][0]["text"] == turn
    assert result["agreements"] == [f"Agreement {n} (Speaker 2)" for n in range(12)]
    assert result["warnings"] == ["no_speaker_split"]


@pytest.mark.parametrize(
    "title",
    [
        r"C:\Users\name\call.mp4",
        "c:/users/name/call.mp4",
        "/home/name/call.mp4",
        r"\\server\share\call.mp4",
        "~/calls/call.mp4",
        "file:///calls/call.mp4",
        "calls/2026/call.mp4",
        r"calls\call.mp4",
        "alice/call.mp4",
        "./call.mp4",
        "../calls/call.wav",
    ],
)
def test_paths_are_never_titles(backend, title) -> None:
    backend.responses.append({"title": title, "turns": []})
    assert backend.call(READ, task_id="id")["title"] is None
    backend.responses.append({"items": [{"task_id": "id", "display_name": title}]})
    assert backend.call(RECENT)["items"][0]["display_name"] is None


def test_oversized_body_is_refused(backend) -> None:
    body = b'{"items": [' + b'"filler",' * 1_200_000 + b'"end"]}'
    backend.responses.append(httpx.Response(200, content=body))
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        backend.call(RECENT)
    assert "too large" in str(caught.value)


def test_deeply_nested_body_is_refused(backend) -> None:
    backend.responses.append(httpx.Response(200, content=b"[" * 200_000))
    with pytest.raises(ToolError, match=UNAVAILABLE):
        backend.call(RECENT)


def test_slow_backend_is_cut_off(set_env) -> None:
    set_env(NOPARROT_TIMEOUT_SECONDS="1")

    async def slow(request: httpx.Request) -> httpx.Response:
        await anyio.sleep(30)
        return httpx.Response(200, json={})

    server = create_server(transport=httpx.MockTransport(slow))
    started = time.monotonic()
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        asyncio.run(server.call_tool(RECENT, {}))
    assert time.monotonic() - started < 10
    assert "in time" in str(caught.value)


@pytest.mark.parametrize("name", ["TW_LOCAL_API_TOKEN", "TW_DESKTOP_TOKEN"])
def test_same_machine_tokens_never_leave_the_machine(backend, monkeypatch, set_env, name) -> None:
    monkeypatch.delenv("NOPARROT_API_TOKEN")
    set_env(
        **{name: "s" * 32},
        NOPARROT_API_URL="https://archive.example.invalid",
        NOPARROT_ALLOW_REMOTE="1",
    )
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        backend.call(RECENT)
    assert backend.requests == []
    assert "NOPARROT_API_TOKEN" in str(caught.value) and "s" * 32 not in str(caught.value)


def test_same_machine_token_still_works_on_loopback(backend, monkeypatch, set_env) -> None:
    monkeypatch.delenv("NOPARROT_API_TOKEN")
    set_env(TW_LOCAL_API_TOKEN="s" * 32)
    backend.responses.append({"items": []})
    assert backend.call(RECENT) == {"total": 0, "items": []}
    assert backend.requests[0].headers["authorization"] == "Bearer " + "s" * 32


def test_account_token_goes_to_an_allowed_remote_host(backend, set_env) -> None:
    set_env(
        TW_LOCAL_API_TOKEN="s" * 32,
        NOPARROT_API_URL="https://archive.example.invalid",
        NOPARROT_ALLOW_REMOTE="1",
    )
    backend.responses.append({"items": []})
    backend.call(RECENT)
    assert backend.requests[0].headers["authorization"] == "Bearer test-token"


def test_tools_are_declared_read_only() -> None:
    tools = asyncio.run(create_server().list_tools())
    assert len(tools) == 4
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.readOnlyHint is True
        assert tool.annotations.destructiveHint is False
        assert tool.annotations.idempotentHint is True
        assert tool.annotations.openWorldHint is False


def test_starts_without_a_token_and_says_what_to_set(monkeypatch) -> None:
    monkeypatch.delenv("NOPARROT_API_TOKEN")
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={})

    server = create_server(transport=httpx.MockTransport(handler))
    assert len(asyncio.run(server.list_tools())) == 4
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        asyncio.run(server.call_tool(RECENT, {}))
    assert "Set NOPARROT_API_TOKEN" in str(caught.value)
    assert calls == []


@pytest.mark.parametrize(
    "title",
    [
        "Weekly sync 12/03/2026",
        "Q1/Q2 plan",
        "Notes on file: budget",
        "Q: review of the 1/2 year",
        r"AC\DC review",
        "Version 2.5 and/or 3.0",
    ],
)
def test_ordinary_titles_survive(backend, title) -> None:
    backend.responses.append({"title": title, "turns": []})
    assert backend.call(READ, task_id="id")["title"] == title
    backend.responses.append({"items": [{"task_id": "id", "display_name": title}]})
    assert backend.call(RECENT)["items"][0]["display_name"] == title


def test_item_flood_is_cut_to_the_requested_limit(backend) -> None:
    backend.responses.append({"total": 5, "items": [{}] * 500_000})
    result = backend.call(RECENT, limit=3)
    assert len(result["items"]) == 3 and "note" not in result


def _row(words: int) -> dict:
    return {
        "task_id": "id",
        "display_name": "Call with the client",
        "topic": "Sales",
        "text_preview": "word " * words,
        "language": "en",
        "created_at": "2026-11-12T10:00:00",
        "duration": 80.0,
        "match": {"text": "word " * words, "start_seconds": 1.5},
    }


def test_ordinary_full_page_is_whole(backend) -> None:
    backend.responses.append({"total": 900, "items": [_row(10)] * 200})
    result = backend.call("search_archive", query="word", limit=200)
    assert len(result["items"]) == 200 and "note" not in result


def test_long_pages_are_cut_to_fit_one_reply(backend) -> None:
    backend.responses.append({"total": 900, "items": [_row(99)] * 200})
    result = backend.call("search_archive", query="word", limit=200)
    assert _size(result) <= shaping.RESULTS_LIMIT
    assert 0 < len(result["items"]) < 200
    assert result["total"] == 900
    assert str(len(result["items"])) in result["note"] and "limit" in result["note"]


def test_key_point_flood_is_cut(backend) -> None:
    points = [""] * 400_000 + ["  "] * 1000 + ["x"] * 400_000
    backend.responses.append({"key_points": points, "turns": [{"text": "hello"}]})
    result = backend.call(READ, task_id="id")
    assert len(result["key_points"]) <= 51
    assert all(point.strip() for point in result["key_points"])
    assert result["key_points"][-1] == "[399950 key points omitted]"
    assert _size(result) <= shaping.PART_LIMIT


def test_many_short_key_points_are_capped(backend) -> None:
    backend.responses.append({"key_points": [f"Point {n}" for n in range(60)], "turns": []})
    result = backend.call(READ, task_id="id")
    assert result["key_points"][:50] == [f"Point {n}" for n in range(50)]
    assert result["key_points"][50:] == ["[10 key points omitted]"]


def test_broken_turn_entries_keep_their_place(backend) -> None:
    backend.responses.append({"turns": [{"text": "a"}, "junk", None, {"text": "d"}]})
    result = backend.call(READ, task_id="id")
    assert [(t["index"], t["text"]) for t in result["turns"]] == [
        (0, "a"),
        (1, ""),
        (2, ""),
        (3, "d"),
    ]
    assert result["next_from_turn"] is None


def test_turn_flood_is_cut_to_the_requested_count(backend) -> None:
    backend.responses.append({"turns": [{"text": "x"}] * 300_000})
    result = backend.call(READ, task_id="id", max_turns=5)
    assert len(result["turns"]) == 5 and result["next_from_turn"] == 5


def test_paging_walk_neither_skips_nor_repeats() -> None:
    texts = [f"Turn {n}. " + "word " * 80 for n in range(500)]

    def handler(request: httpx.Request) -> httpx.Response:
        offset, limit = int(request.url.params["offset"]), int(request.url.params["limit"])
        rows = [
            {"start": float(n), "speaker": n % 2 + 1, "text": texts[n]}
            for n in range(offset, min(500, offset + limit))
        ]
        more = offset + limit if offset + limit < 500 else None
        body = {
            "status": "completed",
            "turns_total": 500,
            "turns_offset": offset,
            "turns": rows,
            "next_offset": more,
        }
        return httpx.Response(200, json=body)

    server = create_server(transport=httpx.MockTransport(handler))
    seen: list[tuple[int, str]] = []
    cursor: int | None = 0
    parts = 0
    while cursor is not None:
        part = _call(server, READ, task_id="id", from_turn=cursor)
        assert _size(part) <= shaping.PART_LIMIT
        seen += [(turn["index"], turn["text"]) for turn in part["turns"]]
        cursor = part["next_from_turn"]
        parts += 1
        assert parts < 50
    assert seen == list(enumerate(texts))
    assert parts >= 3


def test_stats_stop_at_the_overall_time_limit(monkeypatch) -> None:
    monkeypatch.setattr("noparrot_mcp.server.STATS_TIME_LIMIT", 1.0)

    async def handler(request: httpx.Request) -> httpx.Response:
        await anyio.sleep(0.4)
        return httpx.Response(200, json={"total": 5000, "items": [{"duration": 60}] * 200})

    server = create_server(transport=httpx.MockTransport(handler))
    started = time.monotonic()
    result = _call(server, "get_archive_stats")
    assert time.monotonic() - started < 6
    assert result["complete"] is False and 0 < result["counted_transcriptions"] < 5000
    assert "pages read" in result["note"]
    # A result cut by the time limit is not kept for the next call.
    again = _call(server, "get_archive_stats")
    assert again["cached_at"] != result["cached_at"]


def test_stats_fail_when_even_the_first_page_is_too_slow(monkeypatch, set_env) -> None:
    monkeypatch.setattr("noparrot_mcp.server.STATS_TIME_LIMIT", 0.5)
    set_env(NOPARROT_TIMEOUT_SECONDS="30")

    async def handler(request: httpx.Request) -> httpx.Response:
        await anyio.sleep(20)
        return httpx.Response(200, json={})

    server = create_server(transport=httpx.MockTransport(handler))
    started = time.monotonic()
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        asyncio.run(server.call_tool("get_archive_stats", {}))
    assert time.monotonic() - started < 6 and "in time" in str(caught.value)
