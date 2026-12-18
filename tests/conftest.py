"""Run registered tools against a recording, in-memory HTTP transport."""

import asyncio
import json
import os
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from noparrot_mcp.server import create_server


def reply_text(blocks: Any) -> str:
    """Take the text of a tool reply, whichever shape the MCP library returns."""
    if isinstance(blocks, tuple):  # (text blocks, structured copy)
        blocks = blocks[0]
    return blocks[0].text


class Backend:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.responses: list[Any] = []
        self.now = 1000.0
        self.server = None

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        if isinstance(value, httpx.Response):
            return value
        return httpx.Response(200, json=value)

    def blocks(self, name: str, **kwargs: Any) -> Any:
        """Return what the server hands to the MCP layer for one tool call."""
        if self.server is None:
            self.server = create_server(
                transport=httpx.MockTransport(self.handle), clock=lambda: self.now
            )
        return asyncio.run(self.server.call_tool(name, kwargs))

    def text(self, name: str, **kwargs: Any) -> str:
        """Return the exact text an MCP host passes to the model."""
        return reply_text(self.blocks(name, **kwargs))

    def call(self, name: str, **kwargs: Any) -> dict:
        return json.loads(self.text(name, **kwargs))

    def check(self, path: str, index: int = 0, **params: Any) -> None:
        request = self.requests[index]
        assert request.method == "GET"
        assert request.url.path == path
        assert request.url.params == httpx.QueryParams(params)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(("NOPARROT_", "TRANSCRIBEAI_", "TW_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("NOPARROT_API_TOKEN", "test-token")


@pytest.fixture
def backend() -> Backend:
    return Backend()


@pytest.fixture
def set_env(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    def apply(**values: str) -> None:
        for name, value in values.items():
            monkeypatch.setenv(name, value)

    return apply
