"""The scrubbed query log: agents' questions kept for later self-learning (piece 2), never their personal data.

One JSON line per answered question in `{folder}/{YYYY-MM-DD}.jsonl`:
`ts`, `user`, `org`, `session` (keyed HMAC-SHA256 hashes, first 16 hex characters: the same agent hashes
the same way, so learning can group by agent, but the ids cannot be read back), the scrubbed `query`, the
`plan` the planner read (its policy question scrubbed too), `status`, the price `sources` used and the
number of `offers` shown. Files older than RETENTION_DAYS are deleted when the log starts. Without a salt
there is no log at all: unsalted hashes of small integer ids would be trivially reversible.

`scrub` replaces e-mails, phone numbers, passport numbers, PNRs (after the word PNR) and passenger names
(after a title or a `name:`/`pax:` label, and GDS-style SURNAME/FIRSTNAME) with placeholders, and keeps
airport codes, flight numbers, fare bases, prices and dates. It is a pattern list, not a guarantee: a name
typed with no title or label is not recognised.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import threading
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

from prv.normalize.airports import default_resolver

logger = logging.getLogger("prv.api")

RETENTION_DAYS = 90

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PNR = re.compile(r"\b(pnr)(\s*[:#-]?\s*)([A-Za-z0-9]{6})\b", re.IGNORECASE)
_PASSPORT = re.compile(r"\b[A-Z]\d{7}\b", re.IGNORECASE)
_PHONE = re.compile(r"(?<![\w+])\+?\d[\d\s-]{6,}\d(?!\w)")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_GDS_NAME = re.compile(r"\b([A-Za-z]{2,})/([A-Za-z]+)(?:\s+(?:MR|MRS|MS|MISS|MSTR))?\b", re.IGNORECASE)
_GLUED_TITLE = re.compile(r"\b(MR|MRS|MS|MISS|MSTR|DR)\.(?=[A-Za-z])", re.IGNORECASE)
_INITIAL = re.compile(r"^[A-Za-z]\.?$")
_ROUTE = re.compile(r"^[A-Za-z]{3}-[A-Za-z]{3}$")
MAX_NAME_WORDS = 4
_TITLES = {"MR", "MRS", "MS", "MISS", "MSTR", "DR"}
_LABELS = {"name:", "pax:", "passenger:", "traveller:", "traveler:"}
_NAME_WORD = re.compile(r"^[A-Za-z][A-Za-z'-]+$")
_TRAVEL_WORDS = {
    "pnr", "for", "to", "from", "on", "and", "with", "via", "in", "at", "by", "is", "the", "or", "of", "pax",
    "adt", "adult", "adults", "chd", "child", "inf", "infant", "cheapest", "fare", "fares", "ticket", "refund",
    "refundable", "date", "change", "cancel", "canx", "kg", "bag", "bags", "baggage", "under", "below", "max",
    "only", "flight", "flights", "dep", "ret", "return", "oneway", "economy", "business", "premium", "class",
    "before", "after", "please", "need", "book", "booking", "seat", "seats", "direct", "nonstop", "fee", "fees",
    "rules", "rule", "allowed", "price", "budget",
}


def _phone(match: re.Match) -> str:
    text = match.group(0)
    digits = sum(ch.isdigit() for ch in text)
    return "[phone]" if digits >= 8 and not _ISO_DATE.fullmatch(text.strip()) else text


def _gds_name(match: re.Match) -> str:
    resolver = default_resolver()
    if resolver.is_code(match.group(1).upper()) and resolver.is_code(match.group(2).upper()):
        return match.group(0)  # DEL/BOM is a route, not SURNAME/FIRSTNAME
    return "[name]"


def _is_code(token: str) -> bool:
    return len(token) == 3 and token.isalpha() and default_resolver().is_code(token.upper())


def _name_like(token: str, nxt: str | None, first: bool) -> bool:
    """A name word or an initial. A word that is also an airport code (ANU, DEV) counts when it comes first
    or is followed by another name word, so "MS ANU GUPTA" is a name but "Sharma DEL BOM" ends at DEL."""
    if _INITIAL.match(token):
        return True
    if not _NAME_WORD.match(token) or token.lower() in _TRAVEL_WORDS or _ROUTE.match(token):
        return False
    if not _is_code(token):
        return True
    return first or (nxt is not None and bool(_NAME_WORD.match(nxt)) and not _is_code(nxt)
                     and nxt.lower() not in _TRAVEL_WORDS)


def _names(text: str) -> str:
    """Up to MAX_NAME_WORDS name words or initials after a title (replaced with it) or a label (kept)."""
    parts = re.split(r"(\s+)", text)  # words at even indexes, the whitespace between them at odd ones
    out: list[str] = []
    i = 0
    while i < len(parts):
        token = parts[i]
        title = token.rstrip(".").upper() in _TITLES
        label = token.lower() in _LABELS
        if i % 2 == 0 and (title or label):
            j, found = i + 2, 0
            while j < len(parts) and found < MAX_NAME_WORDS and _name_like(
                    parts[j], parts[j + 2] if j + 2 < len(parts) else None, found == 0):
                found, j = found + 1, j + 2
            if found:
                out += [token, parts[i + 1], "[name]"] if label else ["[name]"]
                i = j - 1  # resume at the whitespace after the last name word
                continue
        out.append(token)
        i += 1
    return "".join(out)


def scrub(text: str) -> str:
    text = _EMAIL.sub("[email]", text)
    text = _PNR.sub(lambda m: f"{m.group(1)}{m.group(2)}[pnr]", text)
    text = _PASSPORT.sub("[passport]", text)
    text = _PHONE.sub(_phone, text)
    text = _GDS_NAME.sub(_gds_name, text)
    return _names(_GLUED_TITLE.sub(lambda m: f"{m.group(1)}. ", text))


def _sources(answer: dict) -> list[str]:
    found = {f.get("source") for f in [answer.get("best") or {}, *(answer.get("alternatives") or [])]}
    found |= {d.get("source") for d in ((answer.get("calendar") or {}).get("days") or [])}
    return sorted(s for s in found if s)


class QueryLog:
    def __init__(self, folder: Path, salt: str, clock: Callable[[], datetime]) -> None:
        self.folder, self._salt, self.clock = Path(folder), salt.encode(), clock
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._expire(clock().date())

    @classmethod
    def from_settings(cls, settings) -> QueryLog | None:
        if not settings.query_log_salt or settings.query_log_dir is None:
            return None
        from prv.api.chat import now_ist

        return cls(settings.query_log_dir, settings.query_log_salt, now_ist)

    def _expire(self, today: date) -> None:
        cutoff = today - timedelta(days=RETENTION_DAYS)
        for path in self.folder.glob("*.jsonl"):
            try:
                day = date.fromisoformat(path.stem)
            except ValueError:
                continue  # not one of ours
            if day < cutoff:
                path.unlink()

    def _hash(self, value: object) -> str:
        return hmac.new(self._salt, str(value).encode(), hashlib.sha256).hexdigest()[:16]

    def record(self, agent, session_id: str, query: str, answer: dict) -> None:
        now = self.clock()
        plan = dict(answer["plan"]) if answer.get("plan") else None
        if plan and plan.get("question"):
            plan["question"] = scrub(plan["question"])
        row = {"ts": now.isoformat(timespec="seconds"), "user": self._hash(f"user:{agent.user_id}"),
               "org": self._hash(f"org:{agent.organization_id}"), "session": self._hash(f"session:{session_id}"),
               "query": scrub(query), "plan": plan, "status": answer.get("status"), "sources": _sources(answer),
               "offers": int(bool(answer.get("best"))) + len(answer.get("alternatives") or [])}
        line = json.dumps(row, ensure_ascii=False) + "\n"
        try:
            with self._lock, open(self.folder / f"{now.date().isoformat()}.jsonl", "a", encoding="utf-8") as handle:
                handle.write(line)
        except OSError as error:  # a full or read-only volume: the agent still gets the answer
            logger.warning("query log not written: %s", type(error).__name__)
