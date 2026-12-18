"""History shaping, paging and cache behavior."""

import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

STATS = "get_archive_stats"
SEARCH = "search_archive"
RECENT = "list_recent_transcriptions"
PAGE = {
    "total": 201,
    "items": [{"topic": "one", "duration": 30, "created_at": "2026-02-01", "language": "en"}] * 200,
}


def test_search(backend) -> None:
    item = {
        "task_id": "id",
        "display_name": "Review",
        "topic": "Sales",
        "language": "en",
        "created_at": "2026-01-02T00:00:00Z",
        "duration": 80,
        "text_preview": "First words",
        "match": {"text": "Quartz", "start_seconds": 1.2},
    }
    backend.responses.append({"items": [item], "total": 5, "truncated": True})
    result = backend.call(SEARCH, query=" Quartz ", language="en", topic="sale", limit=200)
    backend.check(
        "/user/history", search="Quartz", language="en", topic="sale", limit=200, offset=0
    )
    assert result == {"total": 5, "items": [item]}


@pytest.mark.parametrize("name,params", [(SEARCH, {"query": "  "}), (RECENT, {})])
def test_defaults_and_nulls(name, params, backend) -> None:
    backend.responses.extend(
        [{"items": [{"filename": "demo.mp3"}], "total": None}, {"items": None}]
    )
    result = backend.call(name, **params)
    backend.check("/user/history", limit=20, offset=0)
    assert result == {
        "total": 1,
        "items": [
            {
                "task_id": None,
                "display_name": "demo.mp3",
                "topic": None,
                "text_preview": None,
                "language": None,
                "created_at": None,
                "duration": None,
                "match": None,
            }
        ],
    }
    assert backend.call(name, **params) == {"total": 0, "items": []}


def test_recent(backend) -> None:
    backend.responses.append({"items": [{"match": {"text": "here"}}]})
    result = backend.call(RECENT, limit=100, topic="one")
    backend.check("/user/history", topic="one", limit=100, offset=0)
    assert result["items"][0]["match"] == {"text": "here", "start_seconds": None}


@pytest.mark.parametrize(
    "tool,params",
    [
        (RECENT, {"limit": 101}),
        (RECENT, {"limit": 0}),
        (SEARCH, {}),
        (SEARCH, {"query": "", "limit": 201}),
    ],
)
def test_invalid(tool, params, backend) -> None:
    with pytest.raises(ToolError, match=r"^\[INVALID_PARAMS\]"):
        backend.call(tool, **params)
    assert not backend.requests


def test_stats(backend) -> None:
    backend.responses.extend(
        [PAGE, {"items": [{"duration": None, "created_at": "2026-03-01"}]}, {}]
    )
    result = backend.call(STATS)
    backend.check("/user/history", limit=200, offset=0)
    backend.check("/user/history", 1, limit=200, offset=200)
    assert result == {
        "total_transcriptions": 201,
        "counted_transcriptions": 201,
        "complete": True,
        "total_hours": 1.67,
        "top_topics": [{"topic": "one", "count": 200}, {"topic": "Unknown", "count": 1}],
        "top_languages": [{"language": "en", "count": 200}, {"language": "unknown", "count": 1}],
        "last_activity_at": "2026-03-01",
        "cached_at": 1000,
    }
    backend.now += 29.99
    assert backend.call(STATS) == result
    assert len(backend.requests) == 2
    backend.now = 1030
    fresh = backend.call(STATS)
    assert fresh["total_transcriptions"] == 0
    assert fresh["last_activity_at"] is None
    assert fresh["cached_at"] == 1030
    assert len(backend.requests) == 3


@pytest.mark.parametrize("total", [5000, 5001])
def test_cap(total, backend) -> None:
    backend.responses.extend([{**PAGE, "total": total}] * 25)
    result = backend.call(STATS)
    assert result["counted_transcriptions"] == 5000
    assert result["complete"] is (total == 5000)
    assert ("note" in result) is (total > 5000)
    assert len(backend.requests) == 25
    backend.check("/user/history", 24, limit=200, offset=4800)
    assert backend.call(STATS) == result


@pytest.mark.parametrize("status", [404, 503])
def test_partial_is_not_cached(status, backend) -> None:
    backend.responses.extend([httpx.Response(status), PAGE, httpx.Response(status), {}])
    with pytest.raises(ToolError):
        backend.call(STATS)
    partial = backend.call(STATS)
    assert not partial["complete"] and partial["note"]
    assert partial["counted_transcriptions"] == 200
    assert partial["total_transcriptions"] == 201
    assert backend.call(STATS)["counted_transcriptions"] == 0


def test_changed_counts(backend) -> None:
    items = [{"topic": str(i), "language": str(i)} for i in range(7)]
    backend.responses.append({"items": items, "total": 6})
    result = backend.call(STATS)
    assert result["complete"] and result["note"]
    assert result["total_transcriptions"] == 7
    assert len(result["top_topics"]) == len(result["top_languages"]) == 5


def test_cap_without_total_is_uncertain(backend) -> None:
    backend.responses.extend([{"items": [{}] * 200}] * 25)
    stats = backend.call(STATS)
    assert stats["total_transcriptions"] == 5000
    assert not stats["complete"] and stats["note"]
