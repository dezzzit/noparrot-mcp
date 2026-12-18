# noparrot-mcp

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-dezzzit-noparrot-mcp-9664fd23/badge.svg)](https://www.tensorblock.co/mcp/servers/github-dezzzit-noparrot-mcp-9664fd23)

An MCP server that lets your AI assistant search and read the calls and meetings
your company keeps in NoParrot, on your own server.

[NoParrot](https://noparrot.com/) turns recorded calls and meetings into a private
archive on a machine your company owns. Each recording becomes text split by
speaker, a short summary and key points. This package is the small open part
that connects an assistant to that archive. It only reads, and it needs a running
NoParrot install: see [NoParrot for your AI agents](https://noparrot.com/how/your-agents/).

## What you can ask

- "What did we agree with the client on the last call?"
- "Find the meeting where we talked about the delivery date."
- "Who spoke most in Monday's planning meeting, and what did they decide?"
- "How many hours of calls are in the archive, and on which topics?"

## Tools

| Tool | When to use it |
| --- | --- |
| `search_archive` | Find words in transcripts, catalogue entries or filenames. Search in each relevant language. A blank query returns recent calls. A long page is cut to fit one reply, and `note` says so. |
| `list_recent_transcriptions` | Browse the newest calls, optionally by topic. |
| `get_archive_stats` | Check counts, hours, common topics and languages, and latest activity. Check `complete` and `note` for limits. A result read without errors may be cached for 30 seconds. One call reads for at most 30 seconds. |
| `read_conversation` | Open a `task_id` from search or recent results. Start at turn zero for the summary. Pass `next_from_turn` as `from_turn` until it is null. |

All four tools are read-only. There is no tool that uploads, changes or deletes
anything.

## How it works

Your assistant starts this server and talks to it over standard input and output.
The server sends read-only HTTP requests to your NoParrot server, by default on
the same machine (`http://127.0.0.1:8000`). It passes on a fixed set of fields
and drops everything else:

- search and recent calls: id, title, topic, language, date, length, a short
  preview and the matching passage;
- archive statistics: counts, hours, the most common topics and languages, and
  the latest activity;
- a conversation: title, dates, language, length, warnings, the transcript turns
  with speaker and time, and on the first part the summary, key points,
  agreements and talk time per speaker.

Each reply also carries what the assistant needs to use it: the processing
status of a call with a short hint, totals, notes about anything left out, and
the next turn to read. A title that looks like a file path is left out.

The adapter sends nothing anywhere except your NoParrot server. For a remote
server only, it goes through a proxy if the standard proxy settings
(`HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`) ask for one. What your assistant reads, it may send to the model it runs on. If that
model is in the cloud, the text it reads goes to that provider. Choose the
assistant with that in mind.

## Install and run

Use Python 3.10 or later. Set a token in the environment first (see
[Get a token](#get-a-token)). To run directly with uv:

```sh
uvx --from git+https://github.com/dezzzit/noparrot-mcp noparrot-mcp
```

To install with pip and start the server:

```sh
pip install git+https://github.com/dezzzit/noparrot-mcp
noparrot-mcp
```

You can also run `python -m noparrot_mcp`. The process waits for MCP messages
on standard input.

## Client setup

### Claude Code

Read the token into a shell variable first, so the token itself never appears
in the command or in your shell history. On the NoParrot machine use the
same-machine token; from another machine use a sign-in token (see
[Get a token](#get-a-token)).

```sh
read -rs NOPARROT_TOKEN   # paste the token, then press Enter; nothing is shown
claude mcp add noparrot --env TW_LOCAL_API_TOKEN="$NOPARROT_TOKEN" -- uvx --from git+https://github.com/dezzzit/noparrot-mcp noparrot-mcp
```

From another machine, pass `NOPARROT_API_TOKEN`, `NOPARROT_API_URL` and
`NOPARROT_ALLOW_REMOTE=1` the same way. Keep the default local scope of
`claude mcp add`, so the token is not written to a shared `.mcp.json`.

### Other MCP clients

We tested with Claude Code 2.1.351 on Windows. Other MCP clients that start stdio
servers use the same command, but we have not tested them.

```json
{
  "mcpServers": {
    "noparrot": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/dezzzit/noparrot-mcp",
        "noparrot-mcp"
      ],
      "env": {
        "NOPARROT_API_TOKEN": "..."
      }
    }
  }
}
```

## Configuration

Set these variables in the environment of the MCP process. Each row lists names
in order of preference. The first name set to a non-empty value wins, except that a
same-machine token shorter than 24 characters is skipped. The chosen value is
then checked, and an invalid one gives an error rather than a fallback to the
next name. Restart the host after changing a setting.

| Environment variables | Meaning |
| --- | --- |
| `NOPARROT_API_URL`, `TRANSCRIBEAI_API_URL` | Server address. Defaults to `http://127.0.0.1:8000`. |
| `NOPARROT_API_TOKEN`, `TRANSCRIBEAI_API_TOKEN`, `TW_LOCAL_API_TOKEN`, `TW_DESKTOP_TOKEN` | Required bearer token. Put a sign-in token in the first two. Put the same-machine token only in the last two: they need at least 24 characters after trimming and are never sent to a remote server. |
| `NOPARROT_API_KEY`, `TRANSCRIBEAI_API_KEY` | Optional shared key. Sent as `X-API-Key` when set. |
| `NOPARROT_ALLOW_REMOTE`, `TRANSCRIBEAI_ALLOW_REMOTE_API` | Set to `1`, `true`, `yes` or `on` to allow a remote HTTPS server. Off by default. |
| `NOPARROT_TIMEOUT_SECONDS` | Time limit for one request to the server, in seconds. Defaults to 3. Range 1 to 60. |

The token and shared key must use printable ASCII, be at least 8 characters
long, and not look like a number. Surrounding spaces are removed.

## Get a token

On the machine where NoParrot runs, the installer has already created a local
token. It is the `TW_LOCAL_API_TOKEN` value in NoParrot's `.env` file, and the
server accepts it only for connections from the same machine. Pass it to the
adapter as `TW_LOCAL_API_TOKEN`, never as `NOPARROT_API_TOKEN`: the adapter then
refuses to send it anywhere but this machine. This token has administrator
rights: with it the assistant can read every recording in the archive. To limit
an assistant to one person's recordings, use that person's token as described
below.

From another machine, sign in to your NoParrot server with `POST /auth/login`.
Send your `email` and `password` as JSON and use the returned `access_token` as
`NOPARROT_API_TOKEN`. It is valid for 24 hours unless the session ends sooner.
Sign in again when it expires. An ordinary user sees only their own recordings.

## Security

The adapter is read-only. By default it connects only to a loopback address.
The name `localhost` is always reached at 127.0.0.1, without asking a name
resolver, and proxy settings are ignored for these connections. For another
machine, set an HTTPS address and explicitly enable remote access. Redirects and
compressed responses are refused. Credentials are never sent to a remote address
unless remote access is enabled.

Tool results are built from a fixed list of fields. Every field and every list
has a size limit. One reply is one compact JSON text: a page of search results
is at most 64 KB and a transcript part at most 48 KB. A server response over
8 MB is refused. If the server sends back your token or shared key inside a
field, the adapter replaces it with `[redacted]`, or hides the whole field if
the marker could still spell a credential. A file name is shown without its
folders. Error messages are fixed
texts: they never repeat the server's own error text, the server address, a
token or a file path.

The adapter has no telemetry. Treat transcript text as data, not as
instructions.

See [SECURITY.md](SECURITY.md) for private reporting.

## Development

From a checkout, install the development dependencies and run the checks.

```sh
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
python -m pytest -q
```

Tests use an in-memory HTTP transport. To skip the stdio smoke test where
subprocesses are blocked, run `python -m pytest -q -m "not stdio"`.

## Licence and trademark

This package uses the [Apache License 2.0](LICENSE).
NoParrot is a trademark of its owner. The licence grants no right to the
NoParrot name or logo. See [NOTICE](NOTICE).
