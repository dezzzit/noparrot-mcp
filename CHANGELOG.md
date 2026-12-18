# Changelog

## 0.1.0

- Added four read-only MCP tools for search, recent calls, archive statistics
  and paged transcripts. Each tool is marked read-only for MCP hosts.
- Added bearer authentication, optional shared keys and explicit remote HTTPS
  access. Same-machine tokens are never sent to a remote server.
- Added size limits for every result field and for each reply in bytes, a time
  limit for each request and a size limit for each server response. Each reply
  is one compact JSON text.
- The name `localhost` is reached at 127.0.0.1 without a name lookup.
  Compressed responses are refused. A token or shared key echoed by the server
  is replaced with `[redacted]`.
- A transcript part that does not match the requested place, or a call that
  ends before its reported length, is reported instead of read as complete.
  Statistics say when the server returned fewer records than it reported.
- `localhost` falls back to the IPv6 loopback when nothing answers on
  127.0.0.1. Connections are closed even when the caller stops waiting.
- Tokens and shared keys shorter than 8 characters, or made only of number
  characters, are refused.
- A part of a call after the start must state its position, and a reported
  total that ends inside the part is an error. Paging stops with a warning at
  the largest turn number the tool accepts.
- Statistics compare the count with the largest total any page reported.
- File names are shown without folders or a drive.
- Requires MCP 1.27 or later, which survives a broken byte on standard input.
- Added the `noparrot-mcp` command and `python -m noparrot_mcp` entry point.
