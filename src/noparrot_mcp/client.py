"""Authenticated, read-only requests to the NoParrot API."""

import json
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager
from typing import Any

import anyio
import httpx

from .config import MIN_SECRET, Config
from .errors import http_error, unavailable

MAX_BODY_BYTES = 8 * 1024 * 1024
REDACTED = "[redacted]"
# Used when a marker next to other text could spell a credential. Its brackets are not
# ASCII and the word between them is shorter than any accepted credential.
HIDDEN = "\u2039hidden\u203a"


class _Credentials(httpx.Auth):
    """Add the token and key to each request, and never show them in a printout.

    They stay out of the client's default headers, whose printout would show the key.
    """

    def __init__(self, token: str, key: str) -> None:
        # A closure, so that neither a printout nor vars() of this object shows the values.
        self._values = lambda: (token, key)

    def __repr__(self) -> str:
        return "<credentials hidden>"

    @property
    def secrets(self) -> tuple[str, ...]:
        """Values long enough to be removed from what the server sends back."""
        return tuple(value for value in self._values() if len(value) >= MIN_SECRET)

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        token, key = self._values()
        request.headers["Authorization"] = f"Bearer {token}"
        if key:
            request.headers["X-API-Key"] = key
        yield request


class _Loopback(httpx.AsyncBaseTransport):
    """Reach the name ``localhost`` at 127.0.0.1 without asking a name resolver.

    A resolver or hosts file can point the name elsewhere, and the token would follow it.
    The request keeps its Host header and, over TLS, the server name ``localhost``.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.extensions["sni_hostname"] = "localhost"
        request.url = request.url.copy_with(host="127.0.0.1")
        try:
            return await self._inner.handle_async_request(request)
        except httpx.ConnectError:
            # Nothing was sent yet. A server may listen on the IPv6 loopback only.
            request.url = request.url.copy_with(host="::1")
            return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def connect(config: Config, transport: httpx.AsyncBaseTransport | None) -> httpx.AsyncClient:
    """Create a client only after validating credentials and the destination."""
    token, key = config.credentials()
    url, remote = config.endpoint()
    if url.host == "localhost":
        transport = _Loopback(transport or httpx.AsyncHTTPTransport(trust_env=False))
    return httpx.AsyncClient(
        base_url=url,
        auth=_Credentials(token, key),
        # Compressed bodies could grow past the size limit while being unpacked.
        headers={"Accept-Encoding": "identity"},
        timeout=config.timeout_seconds(),
        follow_redirects=False,
        trust_env=remote,
        transport=transport,
    )


async def _read(client: httpx.AsyncClient, path: str, params: dict) -> bytes:
    body = bytearray()
    async with client.stream("GET", path, params=params) as response:
        if not response.is_success:
            raise http_error(response.status_code)
        encoding = response.headers.get("content-encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            raise unavailable("Compressed response refused. Check the backend address.")
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > MAX_BODY_BYTES:
                raise unavailable("Response too large. Check the backend address.")
            body += chunk
    return bytes(body)


def _secrets(client: httpx.AsyncClient) -> tuple[str, ...]:
    auth = client.auth
    return auth.secrets if isinstance(auth, _Credentials) else ()


@asynccontextmanager
async def session(
    config: Config, transport: httpx.AsyncBaseTransport | None
) -> AsyncIterator[httpx.AsyncClient]:
    """Open a client and always close it, even when the caller has given up waiting."""
    http = connect(config, transport)
    try:
        yield http
    finally:
        with anyio.CancelScope(shield=True):
            await http.aclose()


def _clean(value: Any, secrets: tuple[str, ...]) -> Any:
    """Remove unpaired surrogates, then our own credentials, from everything the server sent."""
    if isinstance(value, str):
        if not value.isascii():
            value = value.encode("utf-8", "replace").decode("utf-8")
        for secret in secrets:
            if secret in value:
                value = value.replace(secret, REDACTED)
        return HIDDEN if any(secret in value for secret in secrets) else value
    if isinstance(value, list):
        return [_clean(item, secrets) for item in value]
    if isinstance(value, dict):
        return {key: _clean(item, secrets) for key, item in value.items()}
    return value


async def _get(client: httpx.AsyncClient, path: str, params: dict) -> dict[str, Any]:
    """Send one GET with a time limit for the whole exchange and a size limit for the body."""
    try:
        with anyio.fail_after(client.timeout.read):
            body = await _read(client, path, params)
    except TimeoutError:
        raise unavailable("Backend did not answer in time. Check the service and retry.") from None
    except httpx.RequestError:
        raise unavailable("Backend unreachable. Check the service and retry.") from None
    if not body:
        return {}
    try:
        data = _clean(json.loads(body), _secrets(client))
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        raise unavailable("Invalid response. Check the backend address.")
    return data


async def history(
    client: httpx.AsyncClient,
    limit: int,
    offset: int = 0,
    search: str = "",
    topic: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Fetch one page of authenticated archive history."""
    params: dict[str, str | int] = {"limit": limit, "offset": offset}
    for name, value in (("search", search), ("topic", topic), ("language", language)):
        if value:
            params[name] = value
    return await _get(client, "/user/history", params)


async def conversation(client: httpx.AsyncClient, task_id: str, offset: int, limit: int) -> dict:
    """Read a part using a validated URL-safe ID."""
    return await _get(client, f"/conversations/{task_id}", {"offset": offset, "limit": limit})
