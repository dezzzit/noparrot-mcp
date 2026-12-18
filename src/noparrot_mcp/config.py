"""Read environment settings and validate them before opening a connection."""

import os
from dataclasses import dataclass, field
from ipaddress import ip_address

import httpx

from .errors import unavailable

MIN_SECRET = 8
NUMBER_CHARS = frozenset("0123456789.eE+-")


def _first(*names: str, minimum: int = 0) -> str:
    for name in names:
        value = os.getenv(name, "").strip(" ")
        if value and len(value.strip()) >= minimum:
            return value
    return ""


@dataclass(frozen=True)
class Config:
    """Immutable settings for one MCP host session."""

    url: str = field(repr=False)
    token: str = field(repr=False)
    key: str = field(repr=False)
    allow_remote: bool
    timeout: str
    same_machine_token: bool = False

    @classmethod
    def from_env(cls) -> "Config":
        """Resolve preferred names before legacy settings."""
        remote = _first("NOPARROT_ALLOW_REMOTE", "TRANSCRIBEAI_ALLOW_REMOTE_API")
        account = _first("NOPARROT_API_TOKEN", "TRANSCRIBEAI_API_TOKEN")
        local = "" if account else _first("TW_LOCAL_API_TOKEN", "TW_DESKTOP_TOKEN", minimum=24)
        return cls(
            url=_first("NOPARROT_API_URL", "TRANSCRIBEAI_API_URL") or "http://127.0.0.1:8000",
            token=account or local,
            key=_first("NOPARROT_API_KEY", "TRANSCRIBEAI_API_KEY"),
            allow_remote=remote.strip().lower() in {"1", "true", "yes", "on"},
            timeout=_first("NOPARROT_TIMEOUT_SECONDS") or "3",
            same_machine_token=bool(local),
        )

    def credentials(self) -> tuple[str, str]:
        """Return the token and the shared key after checking they are printable ASCII."""
        if not self.token:
            raise unavailable(
                "Set NOPARROT_API_TOKEN, or TW_LOCAL_API_TOKEN on the NoParrot machine, "
                "and restart the host."
            )
        for value in (self.token, self.key):
            if any(not 32 <= ord(char) <= 126 for char in value):
                raise unavailable("Token and key must contain only printable ASCII characters.")
            # A shorter value could not be removed from replies without damaging the text.
            if value and len(value) < MIN_SECRET:
                raise unavailable("Token and key must be at least 8 characters long.")
            # A value made only of number characters could come back inside any number.
            if value and set(value) <= NUMBER_CHARS:
                raise unavailable("Token and key must not look like a number.")
        return self.token, self.key

    def timeout_seconds(self) -> float:
        """Enforce the supported range of the time limit for one request."""
        try:
            seconds = float(self.timeout)
        except ValueError:
            seconds = 0
        if not 1 <= seconds <= 60:
            raise unavailable("Set NOPARROT_TIMEOUT_SECONDS to a number from 1 to 60.")
        return seconds

    def endpoint(self) -> tuple[httpx.URL, bool]:
        """Validate the actual HTTPX origin and return whether it is remote."""
        message = "Check the backend address. Use an HTTP or HTTPS base URL."
        try:
            url = httpx.URL(self.url)
        except (httpx.InvalidURL, ValueError):
            raise unavailable(message) from None
        if (
            url.scheme not in ("http", "https")
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
            or "\\" in self.url
        ):
            raise unavailable(message)
        host = url.raw_host.decode("ascii").lower()
        try:
            local = ip_address(host).is_loopback
        except ValueError:
            local = host == "localhost"
        if not local:
            if not self.allow_remote:
                raise unavailable("Remote access requires NOPARROT_ALLOW_REMOTE and HTTPS.")
            if url.scheme != "https":
                raise unavailable("Use HTTPS for remote access.")
            if self.same_machine_token:
                raise unavailable(
                    "The same-machine token is never sent to a remote server. "
                    "Set NOPARROT_API_TOKEN and restart the host."
                )
        return url, not local
