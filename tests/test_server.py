"""Public interface, privacy and subprocess checks."""

import asyncio
import json
import os
import subprocess
import sys
import threading

import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from noparrot_mcp import __version__
from noparrot_mcp.server import create_server

NAMES = {"search_archive", "list_recent_transcriptions", "get_archive_stats", "read_conversation"}


def test_registration() -> None:
    tools = asyncio.run(create_server().list_tools())
    assert len(tools) == 4 and {tool.name for tool in tools} == NAMES
    assert all(tool.description for tool in tools)


def test_introduces_itself_with_the_package_version() -> None:
    options = create_server()._mcp_server.create_initialization_options()
    assert (options.server_name, options.server_version) == ("NoParrot", __version__)


def test_no_leaks(backend, caplog) -> None:
    path = r"C:\private\recording.wav"
    private = {
        "initial_prompt": "private",
        "hotwords": ["private"],
        "ollama_preprompt": "private",
        "raw_text": "private",
        "storage_slug": "private",
        "filename": path,
        "uploader_email": "private",
        "downloads": ["private"],
        "progress": "private",
        "error_detail": "Upgrade to SecretPlan",
        "plan": "SecretPlan",
        "model_id": "private",
        "marks": ["private"],
        "origin": "private",
    }
    history = {
        **private,
        "items": [
            {**private, "match": {**private, "text": "safe"}},
            {"display_name": "/private/file", "topic": private},
        ],
    }
    conversation = {
        **private,
        "status": "failed",
        "title": path,
        "summary_source": "private",
        "warnings": [private],
        "speakers": [{**private, "number": 2, "label": "private"}],
        "turns": [{**private, "text": "safe", "speaker": "private"}],
        "agreements": [{**private, "text": "safe"}],
    }
    backend.responses.extend([history, history, history, conversation])
    results = [
        backend.call("search_archive", query="term"),
        backend.call("list_recent_transcriptions"),
        backend.call("get_archive_stats"),
        backend.call("read_conversation", task_id="id"),
    ]
    assert results[-1]["title"] is None
    for status in (401, 403, 404, 409, 422, 500):
        backend.responses.append(httpx.Response(status, json={**private, "detail": [private]}))
        with pytest.raises(ToolError) as caught:
            backend.call("read_conversation", task_id="id")
        results.append(str(caught.value))
    output = json.dumps(results) + caplog.text
    for value in [*private, "SecretPlan", "private", "test-token", "127.0.0.1"]:
        assert value not in output


@pytest.mark.stdio
def test_stdio() -> None:
    with subprocess.Popen(
        [sys.executable, "-m", "noparrot_mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env={**os.environ, "NOPARROT_API_TOKEN": "stdio-test"},
    ) as process:
        timer = threading.Timer(20, process.kill)
        timer.start()
        try:

            def send(method: str, **fields) -> None:
                message = {"jsonrpc": "2.0", "method": method, **fields}
                process.stdin.write(json.dumps(message) + "\n")
                process.stdin.flush()

            send(
                "initialize",
                id=1,
                params={
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            )
            assert "tools" in json.loads(process.stdout.readline())["result"]["capabilities"]
            send("notifications/initialized")
            send("tools/list", id=2)
            tools = json.loads(process.stdout.readline())["result"]["tools"]
            assert {tool["name"] for tool in tools} == NAMES
            send(
                "tools/call",
                id=3,
                params={"name": "read_conversation", "arguments": {"task_id": "../private"}},
            )
            error = json.loads(process.stdout.readline())["result"]
            assert error["isError"] and "private" not in str(error)
            assert "[INVALID_PARAMS]" in str(error)
            send(
                "tools/call",
                id=4,
                params={"name": "search_archive", "arguments": {"query": "private", "limit": 0}},
            )
            error = json.loads(process.stdout.readline())["result"]
            assert error["isError"] and "private" not in str(error)
            assert "[INVALID_PARAMS]" in str(error)
        finally:
            process.kill()
            timer.cancel()


@pytest.mark.stdio
def test_stdio_without_token() -> None:
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("NOPARROT_", "TRANSCRIBEAI_", "TW_"))
    }
    with subprocess.Popen(
        [sys.executable, "-m", "noparrot_mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    ) as process:
        timer = threading.Timer(20, process.kill)
        timer.start()
        try:

            def send(method: str, **fields) -> None:
                message = {"jsonrpc": "2.0", "method": method, **fields}
                process.stdin.write(json.dumps(message) + "\n")
                process.stdin.flush()

            send(
                "initialize",
                id=1,
                params={
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            )
            assert "tools" in json.loads(process.stdout.readline())["result"]["capabilities"]
            send("notifications/initialized")
            send("tools/list", id=2)
            tools = json.loads(process.stdout.readline())["result"]["tools"]
            assert {tool["name"] for tool in tools} == NAMES
            assert all(tool["annotations"]["readOnlyHint"] is True for tool in tools)
            send("tools/call", id=3, params={"name": "get_archive_stats", "arguments": {}})
            error = json.loads(process.stdout.readline())["result"]
            assert error["isError"] and "Set NOPARROT_API_TOKEN" in str(error)
        finally:
            process.kill()
            timer.cancel()
