"""Agent-facing errors. Never format backend messages or exception text."""

from mcp.server.fastmcp.exceptions import ToolError


class PublicError(ToolError):
    """A fixed message that can safely be shown to an MCP caller."""


def unavailable(message: str) -> PublicError:
    """Describe a backend or configuration problem."""
    return PublicError(f"[BACKEND_UNAVAILABLE] {message}")


def invalid_params() -> PublicError:
    """Report input errors without reflecting arguments."""
    return PublicError("[INVALID_PARAMS] Check the required arguments, types and allowed ranges.")


def internal_error() -> PublicError:
    """Give a safe fallback for unexpected failures."""
    return PublicError("[INTERNAL_ERROR] An unexpected error occurred. Please retry.")


def http_error(status: int) -> PublicError:
    """Translate a non-success status without inspecting its body."""
    if 300 <= status < 400:
        return unavailable(f"Redirect refused (HTTP {status}). Check the backend address.")
    if status == 401:
        return unavailable(
            "Credentials rejected. Check NOPARROT_API_TOKEN and any required "
            "NOPARROT_API_KEY, then restart the host."
        )
    if status == 404:
        return PublicError(
            "[RESOURCE_NOT_FOUND] Resource missing or inaccessible. "
            "Check the ID using search_archive or list_recent_transcriptions."
        )
    if status >= 500:
        return unavailable(f"Backend could not answer (HTTP {status}). Please retry later.")
    return unavailable(f"Request refused (HTTP {status}). Check the request and your access.")
