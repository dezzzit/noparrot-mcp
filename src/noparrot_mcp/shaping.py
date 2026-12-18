"""Select public fields, aggregate history and fit transcripts into parts."""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .errors import unavailable

# Limits on one reply, in bytes of the JSON text the model reads.
RESULTS_LIMIT = 64_000
PART_LIMIT = 48_000
# Limits on single fields, in units: one unit is a character or two bytes of JSON text,
# whichever counts more. A field of N units is never longer than 2 * N bytes.
TEXT_LIMIT = 3000
TURN_LIMIT = 5000
AGREEMENTS_LIMIT = 6000
SNIPPET_LIMIT = 500
LABEL_LIMIT = 200
STAMP_LIMIT = 40
LANGUAGE_LIMIT = 35
NUMBER_LIMIT = 10**12
MAX_AGREEMENTS = 50
MAX_POINTS = 50
MAX_ITEMS = 200
MAX_WARNINGS = 10
MAX_SPEAKERS = 50
MAX_TURN = 1_000_000_000  # far beyond any real call, small enough to print
TASK_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
# Each pattern is anchored or bounded, so a check takes time in proportion to the length.
PATH_START = re.compile(r"[a-z]:[\\/]|[\\/]|~[\\/]|\.{1,2}[\\/]|file:/", re.I)
DRIVE = re.compile(r"[a-z]:\S", re.I)
JOINED = re.compile(r"\S[\\/]\S")
EXTENSION = re.compile(r"\.(?=[a-z0-9]{2,16}$)[0-9]*[a-z]", re.I)
SEPARATOR = re.compile(r"[\\/]")
DRIVE_PREFIX = re.compile(r"^[a-z]:", re.I)
SPACE = re.compile(r"\s")
BROKEN: dict = {}  # stands in for a turn entry that is not a record
NOTE = "Only the first {} results fit in one reply. Narrow the query or use a smaller limit."
INCOMPLETE = "incomplete: the server reports more turns than it returned"
TOO_LONG = "incomplete: the call is too long to read further with this tool"
HINTS = {
    "queued": "The recording is queued. Try again later.",
    "processing": "The transcript is being prepared. Try again later.",
    "failed": "The recording could not be processed. Contact your administrator.",
    "cancelled": "Processing was cancelled. No transcript is available.",
}


def encode(value: Any) -> str:
    """Serialize a reply once, without padding, as the text the model reads."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _size(value: Any) -> int:
    return len(encode(value).encode("utf-8"))


def _units(text: str) -> int:
    """Count a character, or two bytes of its JSON form, whichever is more."""
    return max(len(text), (_size(text) - 1) // 2)


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _label(value: Any, limit: int = LABEL_LIMIT) -> str | None:
    return _cut(value, limit) if isinstance(value, str) else None


def _ident(value: Any) -> str | None:
    return value if isinstance(value, str) and TASK_ID.fullmatch(value) else None


def _integer(value: Any) -> int | None:
    return value if type(value) is int and abs(value) < NUMBER_LIMIT else None


def _number(value: Any) -> int | float | None:
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return value if abs(value) < NUMBER_LIMIT else None
    return None


def _is_path(value: str) -> bool:
    """Tell a file path from a title. A title made of slash-joined words without spaces,
    such as ``Q1/Q2``, is treated as a path too: hiding a rare title is the safe mistake."""
    text = value.strip()
    if PATH_START.match(text):
        return True
    spaced = SPACE.search(text) is not None
    if DRIVE.match(text) and not spaced:
        return True
    if JOINED.search(text) is None:
        return False
    if not spaced:
        return any(char.isalpha() for char in text)
    return EXTENSION.search(SEPARATOR.split(text)[-1]) is not None


def _title(value: Any) -> str | None:
    """Keep a title unless it looks like a file path."""
    if isinstance(value, str) and not _is_path(value):
        return _cut(value, LABEL_LIMIT)
    return None


def _file_title(value: Any) -> str | None:
    """Show a file name without the folders and drive in front of it."""
    if not isinstance(value, str):
        return None
    name = DRIVE_PREFIX.sub("", SEPARATOR.split(value)[-1])
    return _title(name) if name.strip() else None


def _strings(value: Any) -> list[str]:
    return [s for s in value if isinstance(s, str)] if isinstance(value, list) else []


def objects(value: Any) -> list[dict]:
    """Accept only arrays of records, treating null as an empty list."""
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def turn_rows(value: Any, limit: int) -> tuple[list[dict], int]:
    """Return at most ``limit`` turns and the number received.

    An entry that is not a record stays as an empty turn, so every later turn keeps its index.
    """
    if not isinstance(value, list):
        return [], 0
    return [row if isinstance(row, dict) else BROKEN for row in value[:limit]], len(value)


def same_part(data: dict, offset: int) -> bool:
    """Whether a reply is for the requested place in the call.

    Only the start of a call may leave its position unstated.
    """
    if "turns_offset" not in data:
        return offset == 0
    return _integer(data["turns_offset"]) == offset


def check_part(data: dict, offset: int, received: int) -> None:
    """Refuse turns that belong to another place in the call, or that a total contradicts."""
    if not received:
        return
    if not same_part(data, offset):
        raise unavailable("The server returned a different part than requested. Please retry.")
    total = _integer(data.get("turns_total"))
    if total and offset + received > total:
        raise unavailable("The server returned more turns than it reported. Please retry.")


def _item(row: dict) -> dict:
    match = row.get("match")
    snippet = None
    if isinstance(match, dict) and isinstance(match.get("text"), str):
        snippet = {
            "text": _cut(match["text"], SNIPPET_LIMIT),
            "start_seconds": _number(match.get("start_seconds")),
        }
    return {
        "task_id": _ident(row.get("task_id")),
        "display_name": _title(row["display_name"])
        if row.get("display_name")
        else _file_title(row.get("filename")),
        "topic": _label(row.get("topic")),
        "text_preview": _label(row.get("text_preview"), SNIPPET_LIMIT),
        "language": _label(row.get("language"), LANGUAGE_LIMIT),
        "created_at": _label(row.get("created_at"), STAMP_LIMIT),
        "duration": _number(row.get("duration")),
        "match": snippet,
    }


def results(page: dict, limit: int = MAX_ITEMS) -> dict:
    """Return one search or recent-history page that fits one reply."""
    rows = page.get("items")
    rows = rows[: min(limit, MAX_ITEMS)] if isinstance(rows, list) else []
    total = _integer(page.get("total"))
    used = _size({"total": total or MAX_ITEMS, "items": [], "note": NOTE.format(MAX_ITEMS)})
    items: list[dict] = []
    for row in rows:
        item = _item(row if isinstance(row, dict) else {})
        used += _size(item) + 1
        if items and used > RESULTS_LIMIT:
            break
        items.append(item)
    result: dict[str, Any] = {"total": len(items) if total is None else total, "items": items}
    if len(items) < len(rows):
        result["note"] = NOTE.format(len(items))
    return result


@dataclass
class Stats:
    """Accumulate counters without retaining past pages."""

    reported: int | None = None
    highest: int | None = None
    changed: bool = False
    counted: int = 0
    unreadable: int = 0
    seconds: float = 0
    topics: Counter[str] = field(default_factory=Counter)
    languages: Counter[str] = field(default_factory=Counter)
    latest: str | None = None

    def add(self, page: dict) -> int:
        """Count a page and return how many entries it held, readable or not."""
        total = _integer(page.get("total"))
        if self.counted == 0 and self.unreadable == 0:
            self.reported = total
        elif total is not None and self.reported is not None and total != self.reported:
            self.changed = True
        if total is not None:
            self.highest = max(self.highest or 0, total)
        items = page.get("items")
        slots = items[:MAX_ITEMS] if isinstance(items, list) else []
        rows = objects(slots)
        self.unreadable += len(slots) - len(rows)
        for row in rows:
            self.seconds += _number(row.get("duration")) or 0
            self.topics[_label(row.get("topic")) or "Unknown"] += 1
            self.languages[_label(row.get("language"), LANGUAGE_LIMIT) or "unknown"] += 1
            stamp = _label(row.get("created_at"), STAMP_LIMIT)
            if stamp and (not self.latest or stamp > self.latest):
                self.latest = stamp
        self.counted += len(rows)
        return len(slots)

    def result(self, now: float, interrupted: bool, short: bool) -> dict:
        """Describe coverage relative to the first reported total."""
        total = max(self.reported or 0, self.counted)
        covered = self.reported is not None and self.counted >= self.reported
        # Any page may report the most records; fewer read than that is not the whole archive.
        missing = self.highest is not None and self.counted + self.unreadable < self.highest
        complete = not interrupted and (short or covered) and not self.unreadable and not missing
        result = {
            "total_transcriptions": total,
            "counted_transcriptions": self.counted,
            "complete": complete,
            "total_hours": round(self.seconds / 3600, 2),
            "top_topics": [{"topic": k, "count": n} for k, n in self.topics.most_common(5)],
            "top_languages": [
                {"language": k, "count": n} for k, n in self.languages.most_common(5)
            ],
            "last_activity_at": self.latest,
            "cached_at": now,
        }
        if interrupted:
            result["note"] = "Could not read every page. Counts cover only the pages read."
        elif self.unreadable:
            result["note"] = "Some records could not be read. Counts cover only the rest."
        elif missing and short:
            result["note"] = "The server returned fewer records than it reported."
        elif not complete:
            result["note"] = "Counts cover the first 5,000 conversations."
        elif self.changed or (self.reported is not None and self.counted != self.reported):
            result["note"] = "The archive count changed while reading."
        return result


def _cut(text: str, limit: int = TEXT_LIMIT) -> str:
    """Shorten ``text`` to ``limit`` units, at a sentence or word end where possible."""
    if len(text) <= limit and _units(text) <= limit:
        return text
    marker = " [cut]"
    room = limit - len(marker)
    prefix = text[:room]
    if _units(prefix) > room:
        low, high = 0, len(prefix)  # the longest prefix that fits
        while low < high:
            middle = (low + high + 1) // 2
            if _units(prefix[:middle]) <= room:
                low = middle
            else:
                high = middle - 1
        prefix = prefix[:low]
    boundaries = list(re.finditer(r"[.!?](?=\s)", prefix))
    if boundaries:
        prefix = prefix[: boundaries[-1].end()]
    elif " " in prefix:
        prefix = prefix.rsplit(" ", 1)[0]
    return prefix.rstrip() + marker


def _points(points: list[str]) -> list[str]:
    points = [point for point in points if point.strip()]
    if len(points) <= MAX_POINTS and sum(map(_units, points)) <= TEXT_LIMIT:
        return points
    if len(points) == 1:
        return [_cut(points[0])]

    kept = [points[0]]
    used = _units(points[0])
    for count in range(2, min(len(points), MAX_POINTS + 1)):
        point = points[count - 1]
        marker = f"[{len(points) - count} key points omitted]"
        if used + _units(point) + len(marker) > TEXT_LIMIT:
            break
        kept.append(point)
        used += _units(point)
    marker = f"[{len(points) - len(kept)} key points omitted]"
    kept[0] = _cut(kept[0], TEXT_LIMIT - len(marker))
    return [*kept, marker]


def _agreement(row: dict) -> str:
    """Cut a long agreement, never the name of who made it."""
    text = _string(row.get("text")) or ""
    speaker = _integer(row.get("speaker"))
    if speaker is None:
        return _cut(text)
    if not text:
        return f"Speaker {speaker}"
    suffix = f" (Speaker {speaker})"
    return _cut(text, TEXT_LIMIT - len(suffix)) + suffix


def _agreements(rows: list[dict]) -> list[str]:
    texts = [text for row in rows if (text := _agreement(row))]
    kept: list[str] = []
    used = 0
    for text in texts[:MAX_AGREEMENTS]:
        if used + _units(text) > AGREEMENTS_LIMIT:
            break
        kept.append(text)
        used += _units(text)
    while len(kept) < len(texts):
        marker = f"[{len(texts) - len(kept)} agreements omitted]"
        if not kept or used + len(marker) <= AGREEMENTS_LIMIT:
            return [*kept, marker]
        used -= _units(kept.pop())
    return kept


def _extras(data: dict) -> dict:
    summary = _string(data.get("summary"))
    extras = {
        "summary": _cut(summary) if summary is not None else None,
        "key_points": _points(_strings(data.get("key_points"))),
        "speakers": [
            {
                "speaker": row["number"],
                "talk_seconds": _number(row.get("talk_seconds")) or 0,
                "turns": _integer(row.get("turns")) or 0,
            }
            for row in objects(data.get("speakers"))
            if _integer(row.get("number")) is not None
        ][:MAX_SPEAKERS],
    }
    source = data.get("summary_source")
    if source in ("model", "phrases", "edited"):
        extras["summary_source"] = source
    agreements = _agreements(objects(data.get("agreements")))
    if agreements:
        extras["agreements"] = agreements
    return extras


def _turns(rows: list[dict], preceding: list[dict], offset: int, budget: int) -> list[dict]:
    """Shape turns until ``budget`` bytes of JSON are used, always keeping the first one."""
    turns: list[dict] = []
    previous: Any = None
    start = None
    for row in preceding:
        speaker = _integer(row.get("speaker"))
        timestamp = _number(row.get("start"))
        if timestamp is not None or previous != speaker:
            start = timestamp
        previous = speaker
    for row in rows:
        broken = row is BROKEN
        speaker = _integer(row.get("speaker"))
        timestamp = _number(row.get("start"))
        continues = not broken and timestamp is None and speaker == previous and start is not None
        if not continues:
            start = timestamp
        turn = {
            "index": offset + len(turns),
            "start_seconds": start,
            "speaker": speaker,
            "text": _cut(_string(row.get("text")) or "", TURN_LIMIT),
        }
        if continues:
            turn["continues"] = True
        budget -= _size(turn) + 1
        if turns and budget < 0:
            break
        turns.append(turn)
        # A broken entry is no speaker at all, so the next turn never continues it.
        previous = BROKEN if broken else speaker
    return turns


def part(
    task_id: str,
    offset: int,
    data: dict,
    rows: list[dict],
    preceding: list[dict],
    received: int | None = None,
) -> dict:
    """Build a bounded part with an absolute cursor and first-part details.

    ``received`` is how many turns the server sent when that is more than ``rows`` holds.
    """
    status = _string(data.get("status"))
    seen = max(len(rows), received or 0)
    total = _integer(data.get("turns_total")) or 0
    result: dict[str, Any] = {
        "task_id": task_id,
        "status": status if status == "completed" or status in HINTS else None,
        "title": _title(data.get("title")),
        "recorded_at": _label(data.get("recorded_at"), STAMP_LIMIT),
        "added_at": _label(data.get("added_at"), STAMP_LIMIT),
        "language": _label(data.get("language"), LANGUAGE_LIMIT),
        "duration_seconds": _number(data.get("duration_seconds")),
        "turns_total": total,
        "from_turn": offset,
        "warnings": [_cut(w, LABEL_LIMIT) for w in _strings(data.get("warnings"))[:MAX_WARNINGS]],
    }
    if status in HINTS:
        result["hint"] = HINTS[status]
    cursor = _integer(data.get("next_offset"))
    ahead = cursor is not None and cursor > offset
    if status == "completed" and not seen and (total > offset or ahead):
        result["warnings"].append(INCOMPLETE)
    if offset == 0:
        result.update(_extras(data))
    result["turns"] = []
    result["next_from_turn"] = NUMBER_LIMIT
    turns = _turns(rows, preceding, offset, PART_LIMIT - _size(result))
    # A reported total is the end of the call. Only without one does the cursor count.
    more = offset + len(turns) < total if total else len(turns) < seen or ahead
    result["turns"] = turns
    cursor = offset + len(turns) if turns and more else None
    if cursor is not None and cursor > MAX_TURN:
        result["warnings"].append(TOO_LONG)
        cursor = None
    result["next_from_turn"] = cursor
    return result
