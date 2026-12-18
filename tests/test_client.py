"""Check configuration, outgoing requests and public errors."""

import logging

import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from noparrot_mcp.client import connect
from noparrot_mcp.config import Config

RECENT = "list_recent_transcriptions"
UNAVAILABLE = r"^\[BACKEND_UNAVAILABLE\]"


def test_precedence(set_env) -> None:
    set_env(
        NOPARROT_API_URL=" https://one.invalid ",
        TRANSCRIBEAI_API_URL="http://localhost:9000",
        NOPARROT_API_TOKEN=" preferred ",
        TRANSCRIBEAI_API_TOKEN=" legacy ",
        TW_LOCAL_API_TOKEN=" " + "l" * 24 + " ",
        TW_DESKTOP_TOKEN="d" * 24,
        NOPARROT_API_KEY=" first ",
        TRANSCRIBEAI_API_KEY=" second ",
        NOPARROT_ALLOW_REMOTE="no",
        TRANSCRIBEAI_ALLOW_REMOTE_API=" YES ",
    )
    config = Config.from_env()
    assert config.url == "https://one.invalid"
    assert (config.token, config.key, config.allow_remote) == ("preferred", "first", False)
    set_env(
        NOPARROT_API_URL=" ", NOPARROT_API_TOKEN="", NOPARROT_API_KEY="", NOPARROT_ALLOW_REMOTE=""
    )
    config = Config.from_env()
    assert config.url == "http://localhost:9000"
    assert (config.token, config.key, config.allow_remote) == ("legacy", "second", True)
    set_env(TRANSCRIBEAI_API_TOKEN=" ")
    assert Config.from_env().token == "l" * 24
    set_env(TW_LOCAL_API_TOKEN=" " + "l" * 23 + " ")
    assert Config.from_env().token == "d" * 24


@pytest.mark.parametrize(
    "tool,params",
    [
        ("search_archive", {"query": ""}),
        (RECENT, {}),
        ("get_archive_stats", {}),
        ("read_conversation", {"task_id": "id"}),
    ],
)
def test_missing_token(tool, params, backend, set_env) -> None:
    set_env(NOPARROT_API_TOKEN=" ", TW_LOCAL_API_TOKEN="short", TW_DESKTOP_TOKEN="x" * 23)
    with pytest.raises(ToolError, match=UNAVAILABLE + ".*NOPARROT_API_TOKEN"):
        backend.call(tool, **params)
    assert not backend.requests


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.1.2.3", "[::1]"])
def test_loopback(host, backend, set_env, monkeypatch) -> None:
    set_env(NOPARROT_API_URL=f"http://{host}:8000/")
    original = httpx.AsyncClient.__init__

    def check_env(self, **kwargs):
        assert kwargs["trust_env"] is False
        return original(self, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", check_env)
    backend.responses.append({})
    backend.call(RECENT)
    req = backend.requests[0]
    assert req.headers["authorization"] == "Bearer test-token"
    assert "x-api-key" not in req.headers
    assert set(req.extensions["timeout"].values()) == {3}


@pytest.mark.parametrize(
    "url,allow,message",
    [
        ("http://remote.invalid", "1", "HTTPS"),
        ("https://remote.invalid", "", "NOPARROT_ALLOW_REMOTE"),
        ("http://localhost.remote.invalid", "off", "NOPARROT_ALLOW_REMOTE"),
        ("ftp://localhost", "on", "address"),
        ("https://user:private@remote.invalid", "1", "address"),
        ("http://localhost:bad", "", "address"),
    ],
)
def test_refuse_address(url, allow, message, backend, set_env) -> None:
    set_env(NOPARROT_API_URL=url, NOPARROT_ALLOW_REMOTE=allow)
    with pytest.raises(ToolError, match=UNAVAILABLE + ".*" + message) as caught:
        backend.call(RECENT)
    assert url not in str(caught.value)
    assert "private" not in str(caught.value)
    assert not backend.requests


@pytest.mark.parametrize("flag", ["1", "True", " YES ", "on"])
def test_remote(flag, backend, set_env) -> None:
    set_env(
        NOPARROT_API_URL="https://remote.invalid",
        NOPARROT_ALLOW_REMOTE=flag,
        NOPARROT_API_TOKEN=" token-123 ",
        NOPARROT_API_KEY=" key-4567 ",
        NOPARROT_TIMEOUT_SECONDS="4.5",
    )
    backend.responses.append({})
    backend.call(RECENT)
    req = backend.requests[0]
    assert req.url.host == "remote.invalid"
    assert req.headers["authorization"] == "Bearer token-123"
    assert req.headers["x-api-key"] == "key-4567"
    assert set(req.extensions["timeout"].values()) == {4.5}


@pytest.mark.parametrize("value", ["0.9", "61", "bad", "nan"])
def test_invalid_timeout(value, set_env, backend) -> None:
    set_env(NOPARROT_TIMEOUT_SECONDS=value)
    with pytest.raises(ToolError, match=UNAVAILABLE + ".*NOPARROT_TIMEOUT_SECONDS"):
        backend.call(RECENT)
    assert not backend.requests


@pytest.mark.parametrize("header", ["NOPARROT_API_TOKEN", "NOPARROT_API_KEY"])
@pytest.mark.parametrize("bad", ["secret\n", "\tsecret", "sec\x7fret", "secret\u00e9", "\t"])
def test_invalid_header(header, bad, backend, set_env) -> None:
    set_env(**{header: bad})
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        backend.call(RECENT)
    assert "sec" not in str(caught.value).lower()
    assert not backend.requests


@pytest.mark.parametrize(
    "response,pattern",
    [
        (httpx.ConnectError("private"), UNAVAILABLE + ".*retry"),
        (httpx.ReadTimeout("private"), UNAVAILABLE + ".*retry"),
        (httpx.Response(401), UNAVAILABLE + ".*NOPARROT_API_TOKEN"),
        (httpx.Response(404), r"^\[RESOURCE_NOT_FOUND\].*search"),
        (
            httpx.Response(302, headers={"Location": "https://private.invalid"}),
            UNAVAILABLE + ".*302",
        ),
        (httpx.Response(200, text="private"), UNAVAILABLE + ".*address"),
        (httpx.Response(200, json=["private"]), UNAVAILABLE),
        (RuntimeError("private"), r"^\[INTERNAL_ERROR\].*retry"),
        (ToolError("[unexpected] private"), r"^\[INTERNAL_ERROR\].*retry"),
        *[(httpx.Response(code), UNAVAILABLE + f".*{code}") for code in (403, 409, 422, 500, 503)],
    ],
)
def test_error(response, pattern, backend, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    backend.responses.append(response)
    with pytest.raises(ToolError, match=pattern) as caught:
        backend.call(RECENT)
    assert len(backend.requests) == 1
    assert "private" not in str(caught.value) + caplog.text
    assert "test-token" not in caplog.text


def test_empty_body(backend) -> None:
    backend.responses.append(httpx.Response(204))
    assert backend.call(RECENT) == {"total": 0, "items": []}
    assert str(backend.requests[0].url).startswith("http://127.0.0.1:8000/")


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1.:8000",
        "http://localhost.:8000",
        "http://2130706433:8000",
        "http://127.1:8000",
        "http://0x7f.0.0.1:8000",
        "http://127.0.0.1:80@remote.invalid",
        "http://localhost@remote.invalid",
        "http://localhost:8000?next=remote.invalid",
        "http://localhost:8000#remote.invalid",
        "http://localhost\\@remote.invalid",
        "http://remote.invalid\\.localhost",
        "http://localhost.remote.invalid:8000",
        "http://remote.invalid/localhost",
        "//localhost:8000",
        "localhost:8000",
    ],
)
def test_address_tricks_send_nothing(url, backend, set_env) -> None:
    set_env(NOPARROT_API_URL=url)
    with pytest.raises(ToolError, match=UNAVAILABLE) as caught:
        backend.call(RECENT)
    assert not backend.requests
    assert "test-token" not in str(caught.value) and "remote.invalid" not in str(caught.value)


def test_repr_hides_address_and_secrets(set_env) -> None:
    set_env(
        NOPARROT_API_URL="http://localhost:9999",
        NOPARROT_API_TOKEN="secret-token-value",
        NOPARROT_API_KEY="secret-key-value",
    )
    config = Config.from_env()
    text = repr(config) + str(config)
    assert "secret" not in text and "9999" not in text


def test_objects_that_carry_credentials_do_not_print_them(set_env) -> None:
    set_env(NOPARROT_API_TOKEN="secret-token-value", NOPARROT_API_KEY="secret-key-value")
    http = connect(Config.from_env(), httpx.MockTransport(lambda request: httpx.Response(200)))
    text = repr(http.headers) + repr(http.auth) + str(http.auth) + repr(vars(http.auth))
    assert "secret" not in text
