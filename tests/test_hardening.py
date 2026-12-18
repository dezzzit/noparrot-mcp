"""Replies fit one model turn, credentials never come back, and paging tells the truth."""

import asyncio
import gzip
import json
import os
import subprocess
import sys
import threading
import time

import anyio
import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from noparrot_mcp import shaping
from noparrot_mcp.server import create_server

READ = "read_conversation"
RECENT = "list_recent_transcriptions"
SEARCH = "search_archive"
STATS = "get_archive_stats"
UNAVAILABLE = r"^\[BACKEND_UNAVAILABLE\]"


def _row(text: str) -> dict:
    return {
        "task_id": "id",
        "display_name": "Call with the client",
        "topic": "Sales",
        "text_preview": text,
        "language": "en",
        "created_at": "2026-11-12T10:00:00",
        "duration": 80.0,
        "match": {"text": text, "start_seconds": 1.5},
    }


# "\u0441\u043b\u043e\u0432\u043e" is a Cyrillic word: two bytes per letter in UTF-8.

# --- what the model receives -------------------------------------------------------------


def test_reply_is_one_compact_text_block(backend) -> None:
    backend.responses.append({"total": 1, "items": [_row("word")]})
    blocks = backend.blocks(RECENT)
    assert not isinstance(blocks, tuple), "one copy of the data, not text plus structured"
    assert len(blocks) == 1
    text = blocks[0].text
    assert json.loads(text)["items"][0]["text_preview"] == "word"
    assert "\n" not in text and '", "' not in text


@pytest.mark.parametrize("word", ["word ", "\u0441\u043b\u043e\u0432\u043e ", 'say "yes"\n'])
def test_search_reply_fits_the_limit_in_real_bytes(backend, word) -> None:
    backend.responses.append({"total": 900, "items": [_row(word * 90)] * 200})
    text = backend.text(SEARCH, query="word", limit=200)
    result = json.loads(text)
    assert len(text.encode("utf-8")) <= shaping.RESULTS_LIMIT
    assert 0 < len(result["items"]) < 200
    assert str(len(result["items"])) in result["note"]


@pytest.mark.parametrize("word", ["word ", "\u0441\u043b\u043e\u0432\u043e ", 'say "yes"\n'])
def test_transcript_part_fits_the_limit_in_real_bytes(backend, word) -> None:
    backend.responses.append(
        {
            "status": "completed",
            "title": "Planning",
            "summary": word * 400,
            "key_points": [word * 20] * 10,
            "agreements": [{"text": word * 20, "speaker": 1}] * 10,
            "speakers": [{"number": 1, "talk_seconds": 900.5, "turns": 100}],
            "turns_total": 200,
            "turns_offset": 0,
            "turns": [{"start": float(n), "speaker": 1, "text": word * 200} for n in range(200)],
            "next_offset": None,
        }
    )
    text = backend.text(READ, task_id="id")
    result = json.loads(text)
    assert len(text.encode("utf-8")) <= shaping.PART_LIMIT
    assert 0 < len(result["turns"]) < 200
    assert result["next_from_turn"] == len(result["turns"])


def test_limits_leave_room_under_a_common_host_ceiling() -> None:
    # Hosts refuse very large tool replies. 64 KB of JSON stays well below 25,000 tokens.
    assert shaping.PART_LIMIT <= shaping.RESULTS_LIMIT <= 64_000


# --- credentials never come back ---------------------------------------------------------


def test_credentials_echoed_by_the_backend_are_removed(backend, set_env) -> None:
    token, key = "account-token-0123456789", "shared-key-0123456789"
    set_env(NOPARROT_API_TOKEN=token, NOPARROT_API_KEY=key)
    leak = f"before {token} middle {key} after"
    history = {
        "total": 1,
        "items": [
            {
                "task_id": "id",
                "display_name": leak,
                "topic": leak,
                "text_preview": "x" * 490 + token,
                "language": key,
                "created_at": token,
                "match": {"text": leak},
            }
        ],
    }
    conversation = {
        "status": "completed",
        "title": leak,
        "summary": "y" * 2990 + token,
        "key_points": [leak],
        "agreements": [{"text": leak, "speaker": 1}],
        "warnings": [leak],
        "turns": [{"start": 0.0, "speaker": 1, "text": leak}],
    }
    backend.responses.extend([history, history, history, conversation])
    output = "".join(
        [
            backend.text(SEARCH, query="term"),
            backend.text(RECENT),
            backend.text(STATS),
            backend.text(READ, task_id="id"),
        ]
    )
    assert token not in output and key not in output
    assert token[:12] not in output, "a cut field must not keep the start of a credential"
    assert "[redacted]" in output


def test_text_that_only_shares_part_of_a_key_is_untouched(backend, set_env) -> None:
    set_env(NOPARROT_API_KEY="2026-plan")
    backend.responses.append({"title": "Plan for 2026", "turns": [{"text": "In 2026 we ship."}]})
    result = backend.call(READ, task_id="id")
    assert result["title"] == "Plan for 2026" and result["turns"][0]["text"] == "In 2026 we ship."


def test_broken_unicode_from_the_backend_cannot_break_the_reply(backend) -> None:
    body = b'{"title": "Plan \\ud800 B", "turns": [{"text": "half \\udc00 pair"}]}'
    backend.responses.append(httpx.Response(200, content=body))
    text = backend.text(READ, task_id="id")
    text.encode("utf-8")
    assert json.loads(text)["title"] == "Plan ? B"


# --- the connection ----------------------------------------------------------------------


def test_localhost_is_reached_as_literal_loopback(backend, set_env) -> None:
    set_env(NOPARROT_API_URL="http://localhost:8000")
    backend.responses.append({})
    backend.call(RECENT)
    request = backend.requests[0]
    assert request.url.host == "127.0.0.1" and request.url.port == 8000
    assert request.headers["host"] == "localhost:8000"
    assert request.extensions["sni_hostname"] == "localhost"


def test_literal_addresses_are_left_alone(backend, set_env) -> None:
    set_env(NOPARROT_API_URL="http://[::1]:8000")
    backend.responses.append({})
    backend.call(RECENT)
    assert backend.requests[0].url.host == "::1"
    assert "sni_hostname" not in backend.requests[0].extensions


def test_compression_is_not_requested_and_not_accepted(backend) -> None:
    backend.responses.append({})
    backend.call(RECENT)
    assert backend.requests[0].headers["accept-encoding"] == "identity"
    packed = _Untouched(gzip.compress(json.dumps({"items": [{"topic": "a"}] * 5000}).encode()))
    backend.responses.append(
        httpx.Response(200, stream=packed, headers={"Content-Encoding": "gzip"})
    )
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        backend.call(RECENT)
    assert "ompress" in str(caught.value)
    assert packed.read == 0 and packed.closed


class _Untouched(httpx.AsyncByteStream):
    """A response body that records whether anyone read it."""

    def __init__(self, body: bytes) -> None:
        self.body, self.read, self.closed = body, 0, False

    async def __aiter__(self):
        self.read += 1
        yield self.body

    async def aclose(self) -> None:
        self.closed = True


# --- titles and paths --------------------------------------------------------------------


@pytest.mark.parametrize(
    "title",
    [
        "recordings/2026/call",
        r"calls\2026\weekly",
        "C:calls.mp4",
        "team/call.backup",
        "My Recordings/2026/team call.m4a",
    ],
)
def test_more_path_shapes_are_never_titles(backend, title) -> None:
    backend.responses.append({"title": title, "turns": []})
    assert backend.call(READ, task_id="id")["title"] is None
    backend.responses.append({"items": [{"task_id": "id", "display_name": title}]})
    assert backend.call(RECENT)["items"][0]["display_name"] is None


@pytest.mark.parametrize(
    "title",
    [
        "File: budget review",
        "Sales / engineering sync 2026.12",
        "Q:A with the team",
        "Roadmap Q1/Q2/Q3 review",
        "Call 12/01/2026",
    ],
)
def test_more_ordinary_titles_survive(backend, title) -> None:
    backend.responses.append({"title": title, "turns": []})
    assert backend.call(READ, task_id="id")["title"] == title
    backend.responses.append({"items": [{"task_id": "id", "display_name": title}]})
    assert backend.call(RECENT)["items"][0]["display_name"] == title


def test_title_check_takes_linear_time(backend) -> None:
    backend.responses.append({"title": "a/" * 12_000 + "b", "turns": []})
    started = time.monotonic()
    result = backend.call(READ, task_id="id")
    assert time.monotonic() - started < 1.0
    assert result["title"] is None


# --- agreements --------------------------------------------------------------------------


def test_agreements_and_their_marker_stay_inside_the_limit(backend) -> None:
    rows = [{"text": "We agreed. " * 400}] * 3
    backend.responses.append({"agreements": rows, "turns": []})
    agreements = backend.call(READ, task_id="id")["agreements"]
    assert sum(map(len, agreements)) <= shaping.AGREEMENTS_LIMIT
    assert "omitted" in agreements[-1]


def test_a_long_agreement_keeps_its_speaker(backend) -> None:
    backend.responses.append({"agreements": [{"text": "We agreed. " * 400, "speaker": 3}]})
    (agreement,) = backend.call(READ, task_id="id")["agreements"]
    assert agreement.endswith("(Speaker 3)") and len(agreement) <= shaping.TEXT_LIMIT


# --- paging ------------------------------------------------------------------------------


def test_a_different_part_than_requested_is_an_error(backend) -> None:
    backend.responses.append(
        {"turns_total": 400, "turns_offset": 0, "turns": [{"text": "a"}], "next_offset": 1}
    )
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        backend.call(READ, task_id="id", from_turn=200)
    assert "different part" in str(caught.value)


def test_paging_continues_when_the_total_says_there_is_more(backend) -> None:
    turns = [{"start": float(n), "speaker": 1, "text": "a"} for n in range(3)]
    backend.responses.append({"turns_total": 10, "turns_offset": 0, "turns": turns})
    result = backend.call(READ, task_id="id")
    assert result["next_from_turn"] == 3


def test_an_empty_part_before_the_end_is_reported(backend) -> None:
    backend.responses.append({"status": "completed", "turns_total": 10, "turns": []})
    result = backend.call(READ, task_id="id", from_turn=4)
    assert result["turns"] == [] and result["next_from_turn"] is None
    assert any("incomplete" in warning for warning in result["warnings"])


def test_the_end_of_a_call_carries_no_warning(backend) -> None:
    turns = [{"start": float(n), "speaker": 1, "text": "a"} for n in range(3)]
    backend.responses.append(
        {"status": "completed", "turns_total": 3, "turns_offset": 0, "turns": turns}
    )
    result = backend.call(READ, task_id="id")
    assert result["next_from_turn"] is None and result["warnings"] == []
    backend.responses.append({"status": "completed", "turns_total": 3, "turns": []})
    result = backend.call(READ, task_id="id", from_turn=3)
    assert result["next_from_turn"] is None and result["warnings"] == []


def test_a_broken_entry_does_not_lend_its_neighbours_a_time(backend) -> None:
    turns = [{"start": 5.0, "speaker": None, "text": "a"}, "junk", {"speaker": None, "text": "c"}]
    backend.responses.append({"turns": turns})
    result = backend.call(READ, task_id="id")["turns"]
    assert [turn["start_seconds"] for turn in result] == [5.0, None, None]
    assert all("continues" not in turn for turn in result)


def test_a_failed_look_back_keeps_the_part_that_was_read(backend) -> None:
    turns = [{"speaker": 1, "text": "later"}, {"start": 90.0, "speaker": 2, "text": "next"}]
    backend.responses.extend(
        [
            {"turns_total": 300, "turns_offset": 200, "turns": turns, "next_offset": 202},
            httpx.Response(503),
        ]
    )
    result = backend.call(READ, task_id="id", from_turn=200, max_turns=2)
    assert [turn["text"] for turn in result["turns"]] == ["later", "next"]
    assert result["turns"][0]["start_seconds"] is None
    assert result["next_from_turn"] == 202


def test_history_ids_follow_the_rule_of_the_read_tool(backend) -> None:
    rows = [{"task_id": "../other"}, {"task_id": "a b"}, {"task_id": "ok_ID-1"}]
    backend.responses.append({"items": rows})
    items = backend.call(RECENT)["items"]
    assert [item["task_id"] for item in items] == [None, None, "ok_ID-1"]


# --- statistics --------------------------------------------------------------------------


def test_a_broken_record_does_not_end_the_count_early(backend) -> None:
    first = [{"duration": 60}] * 199 + ["junk"]
    backend.responses.extend(
        [{"total": 300, "items": first}, {"total": 300, "items": [{"duration": 60}] * 100}]
    )
    result = backend.call(STATS)
    assert len(backend.requests) == 2
    assert result["counted_transcriptions"] == 299
    assert result["complete"] is False and "could not be read" in result["note"]


class _SlowToClose(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.closed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await anyio.sleep(20)
        return httpx.Response(200, json={})

    async def aclose(self) -> None:
        await anyio.sleep(0.05)
        self.closed = True


def test_the_connection_is_closed_after_the_stats_time_limit(monkeypatch, set_env) -> None:
    monkeypatch.setattr("noparrot_mcp.server.STATS_TIME_LIMIT", 0.3)
    set_env(NOPARROT_TIMEOUT_SECONDS="30")
    transport = _SlowToClose()
    server = create_server(transport=transport)
    with pytest.raises(ToolError, match=UNAVAILABLE):
        asyncio.run(server.call_tool(STATS, {}))
    assert transport.closed


# --- fourth review: edge cases -----------------------------------------------------------


@pytest.mark.parametrize("name", ["NOPARROT_API_TOKEN", "NOPARROT_API_KEY"])
def test_credentials_too_short_to_hide_are_refused(backend, set_env, name) -> None:
    set_env(**{name: "abc1234"})
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        backend.call(RECENT)
    assert "at least 8" in str(caught.value) and "abc1234" not in str(caught.value)
    assert backend.requests == []


def test_redaction_sees_the_repaired_text(backend, set_env) -> None:
    set_env(NOPARROT_API_TOKEN="abc?defg-123456")
    body = b'{"title": "abc\\ud800defg-123456", "turns": []}'
    backend.responses.append(httpx.Response(200, content=body))
    assert "defg-123456" not in backend.text(READ, task_id="id")


@pytest.mark.parametrize("char", ["\U0001f600", "\u4e2d", "\x01"])
def test_any_script_fits_the_part_limit(backend, char) -> None:
    long = char * 4000  # over every field limit; control characters take 6 bytes each in JSON
    backend.responses.append(
        {
            "status": "completed",
            "title": long,
            "recorded_at": long,
            "added_at": long,
            "language": long,
            "warnings": [long] * 20,
            "summary": long,
            "key_points": [char * 400] * 60,
            "agreements": [{"text": long, "speaker": 7}] * 60,
            "speakers": [{"number": n, "talk_seconds": 1.5, "turns": 3} for n in range(60)],
            "turns_total": 300,
            "turns": [{"start": float(n), "speaker": 1, "text": long} for n in range(50)],
            "next_offset": 50,
        }
    )
    text = backend.text(READ, task_id="id")
    result = json.loads(text)
    assert len(text.encode("utf-8")) <= shaping.PART_LIMIT
    assert result["turns"] and result["next_from_turn"] == len(result["turns"])


def test_an_empty_part_with_a_cursor_ahead_is_reported(backend) -> None:
    backend.responses.append(
        {"status": "completed", "turns_offset": 0, "turns": [], "next_offset": 1}
    )
    result = backend.call(READ, task_id="id")
    assert result["next_from_turn"] is None
    assert any("incomplete" in warning for warning in result["warnings"])


@pytest.mark.parametrize("returned", ["0", None, 1.0, -1])
def test_an_unreadable_part_position_is_an_error(backend, returned) -> None:
    backend.responses.append(
        {"turns_total": 1, "turns_offset": returned, "turns": [{"text": "a"}], "next_offset": 9}
    )
    with pytest.raises(ToolError, match=UNAVAILABLE):
        backend.call(READ, task_id="id")


def test_a_cursor_past_the_total_does_not_repeat_the_call(backend) -> None:
    backend.responses.append(
        {"turns_total": 1, "turns_offset": 0, "turns": [{"text": "a"}], "next_offset": 99}
    )
    assert backend.call(READ, task_id="id")["next_from_turn"] is None


@pytest.mark.parametrize("title", ["recordings/call", "C:recording", "team/call.longextension"])
def test_short_path_shapes_are_never_titles(backend, title) -> None:
    backend.responses.append({"title": title, "turns": []})
    assert backend.call(READ, task_id="id")["title"] is None


def test_stats_from_a_page_shorter_than_the_total_are_not_complete(backend) -> None:
    backend.responses.append({"total": 300, "items": [{"duration": 60}]})
    result = backend.call(STATS)
    assert result["complete"] is False and result["counted_transcriptions"] == 1
    assert "fewer" in result["note"]


def test_localhost_tries_ipv6_when_ipv4_refuses(set_env) -> None:
    set_env(NOPARROT_API_URL="http://localhost:8000")
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "127.0.0.1":
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"items": []})

    server = create_server(transport=httpx.MockTransport(handler))
    blocks = asyncio.run(server.call_tool(RECENT, {}))
    assert hosts == ["127.0.0.1", "::1"]
    assert json.loads(blocks[0].text) == {"total": 0, "items": []}


def test_a_look_back_from_the_wrong_place_is_ignored(backend) -> None:
    backend.responses.extend(
        [
            {"turns_offset": 2, "turns": [{"speaker": 1, "text": "later"}]},
            {"turns_offset": 12, "turns": [{"start": 9.0, "speaker": 1}, {"speaker": 1}]},
        ]
    )
    (turn,) = backend.call(READ, task_id="id", from_turn=2, max_turns=1)["turns"]
    assert turn["start_seconds"] is None and "continues" not in turn


def test_the_connection_is_closed_when_the_caller_gives_up(set_env) -> None:
    set_env(NOPARROT_TIMEOUT_SECONDS="30")
    transport = _SlowToClose()
    server = create_server(transport=transport)

    async def give_up() -> None:
        with anyio.move_on_after(0.2):
            await server.call_tool(STATS, {})

    asyncio.run(give_up())
    assert transport.closed


def test_a_turn_number_past_any_call_is_refused(backend) -> None:
    with pytest.raises(ToolError, match=r"^\[INVALID_PARAMS\]"):
        backend.call(READ, task_id="id", from_turn=10**4300 - 1)
    assert backend.requests == []


# --- fifth review: edge cases ------------------------------------------------------------


def test_the_redaction_marker_never_rebuilds_a_credential(backend, set_env) -> None:
    set_env(NOPARROT_API_KEY="[redacted]")
    backend.responses.append({"items": [{"task_id": "id", "display_name": "test-token"}]})
    output = backend.text(RECENT)
    assert "test-token" not in output and "[redacted]" not in output


@pytest.mark.parametrize("value", ["12345678", "1.234e+56", "-0000000"])
def test_credentials_that_look_like_numbers_are_refused(backend, set_env, value) -> None:
    set_env(NOPARROT_API_KEY=value)
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        backend.call(RECENT)
    assert "number" in str(caught.value) and value not in str(caught.value)
    assert backend.requests == []


def test_a_later_part_without_its_position_is_an_error(backend) -> None:
    backend.responses.append({"status": "completed", "turns": [{"text": "a"}], "next_offset": 99})
    with pytest.raises(ToolError, match=UNAVAILABLE):
        backend.call(READ, task_id="id", from_turn=1)


def test_a_total_smaller_than_the_part_is_an_error(backend) -> None:
    backend.responses.append(
        {
            "status": "completed",
            "turns_total": 1,
            "turns_offset": 0,
            "turns": [{"start": 0.0, "text": "a"}, {"start": 1.0, "text": "b"}],
        }
    )
    with pytest.raises(ToolError, match=UNAVAILABLE):
        backend.call(READ, task_id="id", max_turns=1)


@pytest.mark.parametrize(
    ("filename", "shown"),
    [
        ("Team A/private", "private"),
        ("C:Team A.wav", "Team A.wav"),
        ("D:\\calls\\Team A\\Acme call.m4a", "Acme call.m4a"),
        ("recordings/call", "call"),
    ],
)
def test_a_file_name_is_shown_without_its_folders(backend, filename, shown) -> None:
    backend.responses.append({"items": [{"task_id": "id", "filename": filename}]})
    assert backend.call(RECENT)["items"][0]["display_name"] == shown


def test_stats_are_not_complete_when_a_later_page_reports_more(backend) -> None:
    backend.responses.extend(
        [
            {"total": 201, "items": [{"duration": 60}] * 200},
            {"total": 300, "items": [{"duration": 60}]},
        ]
    )
    result = backend.call(STATS)
    assert result["complete"] is False and result["counted_transcriptions"] == 201


def test_the_cursor_never_passes_the_limit_of_the_tool(backend) -> None:
    last = shaping.MAX_TURN
    backend.responses.append(
        {
            "status": "completed",
            "turns_total": last + 2,
            "turns_offset": last,
            "turns": [{"start": 0.0, "speaker": 1, "text": "a"}],
            "next_offset": last + 1,
        }
    )
    backend.responses.append({"turns_offset": last - 1, "turns": [{"start": 0.0, "speaker": 2}]})
    result = backend.call(READ, task_id="id", from_turn=last, max_turns=1)
    assert result["next_from_turn"] is None
    assert any("too long" in warning for warning in result["warnings"])


def test_a_broken_byte_on_stdin_does_not_stop_the_server(tmp_path) -> None:
    def message(number: int, method: str, params: dict) -> bytes:
        body = {"jsonrpc": "2.0", "id": number, "method": method, "params": params}
        return json.dumps(body).encode() + b"\n"

    hello = {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    }
    notice = b'{"jsonrpc": "2.0", "method": "notifications/initialized"}\n'
    stdin = message(1, "initialize", hello) + notice + b"\xff\n" + message(2, "tools/list", {})
    env = {key: value for key, value in os.environ.items() if not key.startswith("NOPARROT_")}
    process = subprocess.Popen(
        [sys.executable, "-m", "noparrot_mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        cwd=tmp_path,
    )
    watchdog = threading.Timer(60, process.kill)
    watchdog.start()
    try:
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(stdin)
        process.stdin.flush()
        listed = None
        for line in process.stdout:  # stdin stays open, as a host keeps it
            reply = json.loads(line)
            if reply.get("id") == 2:
                listed = reply
                break
    finally:
        watchdog.cancel()
        process.kill()
        process.wait()
    assert listed is not None and len(listed["result"]["tools"]) == 4
