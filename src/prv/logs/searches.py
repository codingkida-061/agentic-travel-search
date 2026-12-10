"""Portal search log -> manifest: one row per logged search, with cleaning flags and its trace folder.

The portal writes every flight search to <logs>/searches/<day>.jsonl. Each row is linked to the folder
that holds the suppliers' raw responses for that search,
<logs>/<UTC date of ts>/<flow key>_org<organization_id>-user<user_id>, where the flow key is the row's
flow_id, else its request_id up to the first '.'. Agency and user ids leave this module only as salted
hashes; the salt lives outside the repository (env PRV_ANON_SALT, else %USERPROFILE%/.prv_anon_salt).

The trace folder's name holds the raw organisation and user ids, so its path never goes into the
manifest. The manifest only says `has_trace`; the paths go to a private sidecar
(default data/private/trace_paths.jsonl, one {"search_id", "trace_dir"} line per linked search),
which the replay driver joins on search_id. Only the sidecar may hold raw ids; it stays local.

    uv run python -m prv.logs.searches --logs "C:/Users/ADMIN/Downloads/logs" --out data/interim/manifest.jsonl \\
        [--trace-paths data/private/trace_paths.jsonl]

Cleaning rules. Each is a named drop reason, computed independently over ALL rows, so a row carries
every reason that applies; a row is clean when it carries none.

    R1_debug_client            path is not the portal's batch endpoint, a provider other than None/'oms' is
                               pinned, a 'providers' list is sent, or cabin_class is null
    R2_bare_uuid_after_switch  request_id is a bare UUID (no '.') and ts >= 2026-09-18T11:21:41Z, when the
                               portal had switched to flights-search-batch-<id>.<n> request ids
    R3_far_future              departure_date more than 330 days after the UTC date of ts
    R4_implausible_party       children + infants >= 7
    R5_double_fire             same signature within 15 s of the previous row with that signature
    R6_cache_repeat            same signature within 600 s (the backend cache TTL); includes every R5 row
    R7_hammering               10+ rows with one signature in one UTC day: all but the first

The signature is (organization, user, trip type, origin, destination, departure date, return date,
adults, children, infants, cabin class, pinned provider). R5-R7 look at every logged row in time order,
including rows other rules drop, because those searches still reached the backend.

`organic` is not a drop reason: it is False for every row of a user id that appears under two or more
organization ids (internal staff testing on behalf of agencies).

No file content beyond the search rows is read: trace folders are only listed and stat'ed, and folders
named customers-documents-scan* are never entered.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from fnmatch import fnmatchcase
from pathlib import Path

SEARCH_PATH = "/api/v1/flights/search/batch"
PORTAL_PROVIDERS = (None, "oms")
UUID_SWITCH_AT = datetime(2026, 9, 18, 11, 21, 41, tzinfo=UTC)
FAR_FUTURE_DAYS = 330
PARTY_LIMIT = 7
DOUBLE_FIRE_SECONDS = 15
CACHE_REPEAT_SECONDS = 600
HAMMER_COUNT = 10
RESPONSE_PATTERN = "*SEARCH*_RS*"
RESPONSE_MIN_BYTES = 5 * 1024  # a supplier counts as present with a search response of more than 5 KB

R1, R2, R3, R4, R5, R6, R7 = RULES = (
    "R1_debug_client",
    "R2_bare_uuid_after_switch",
    "R3_far_future",
    "R4_implausible_party",
    "R5_double_fire",
    "R6_cache_repeat",
    "R7_hammering",
)

TRACE_PATHS_FILE = "trace_paths.jsonl"
PRIVATE_DIR_NAME = "private"

SALT_ENV = "PRV_ANON_SALT"
SALT_FILE = ".prv_anon_salt"
ANON_KINDS = ("agency", "user")
REPO_ROOT = Path(__file__).resolve().parents[3]

PRIVATE_FOLDER_PREFIX = "customers-documents-scan"
REQUIRED_FIELDS = (
    "ts", "request_id", "organization_id", "user_id", "trip_type", "origin", "destination", "departure_date",
)
_BARE_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_SAFE_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_SAFE_ID = re.compile(r"[A-Za-z0-9]+")


# --- reading -------------------------------------------------------------------------------------


def parse_ts(value: str) -> datetime:
    """An ISO-8601 timestamp as an aware UTC datetime. Timestamps without an offset are taken as UTC."""
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _row_problem(row: object) -> str | None:
    if not isinstance(row, dict):
        return "not_object"
    for field in REQUIRED_FIELDS:
        if row.get(field) is None:
            return f"missing_field:{field}"
    try:
        parse_ts(row["ts"])
    except (TypeError, ValueError):
        return "bad_ts"
    try:
        date.fromisoformat(row["departure_date"])
    except (TypeError, ValueError):
        return "bad_departure_date"
    if not isinstance(row["request_id"], str):
        return "bad_request_id"
    return None


def load_search_rows(logs_dir: str | Path, skipped: list | None = None) -> list[dict]:
    """Every usable row of <logs_dir>/searches/*.jsonl, in file-name then line order, unchanged.

    Lines that are not JSON objects or lack a parseable ts/departure_date are left out; when `skipped`
    is given, (file name, line number, reason) is appended to it for each. Line content is never kept.
    """
    folder = Path(logs_dir) / "searches"
    if not folder.is_dir():
        return []
    rows: list[dict] = []
    for path in sorted(folder.glob("*.jsonl")):
        if "_RQ" in path.name:
            continue
        with path.open(encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    problem = "invalid_json"
                else:
                    problem = _row_problem(row)
                if problem:
                    if skipped is not None:
                        skipped.append((path.name, line_no, problem))
                    continue
                rows.append(row)
    return rows


# --- ids -------------------------------------------------------------------------------------------


def flow_key(row: dict) -> str:
    """The id the backend names the trace folder after: flow_id, else request_id up to the first '.'."""
    return row.get("flow_id") or str(row.get("request_id") or "").split(".")[0]


def search_id(row: dict) -> str:
    return hashlib.sha1(flow_key(row).encode("utf-8")).hexdigest()[:16]


def salt_path() -> Path:
    home = os.environ.get("USERPROFILE") or str(Path.home())
    return Path(home) / SALT_FILE


def _is_within(path: str | Path, root: str | Path) -> bool:
    inner = os.path.normcase(os.path.realpath(path))
    outer = os.path.normcase(os.path.realpath(root)).rstrip("\\/")
    return inner == outer or inner.startswith(outer + os.sep)


def load_salt() -> str:
    """The anonymisation salt: env PRV_ANON_SALT, else the home-folder salt file (created on first use)."""
    from_env = os.environ.get(SALT_ENV, "").strip()
    if from_env:
        return from_env
    path = salt_path()
    if _is_within(path, REPO_ROOT):
        raise ValueError(f"refusing to keep the anonymisation salt inside the repository; set {SALT_ENV}")
    if path.is_file():
        existing = path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    salt = secrets.token_hex(16)
    path.write_text(salt + "\n", encoding="utf-8")
    return salt


def anonymise(kind: str, value: object, salt: str) -> str:
    """12 hex chars of HMAC-SHA256(salt, '<kind>:<value>'). Same salt, kind and id -> same hash."""
    if kind not in ANON_KINDS:
        raise ValueError(f"unknown id kind {kind!r}")
    if not salt:
        raise ValueError("empty anonymisation salt")
    message = f"{kind}:{value}".encode()
    return hmac.new(salt.encode("utf-8"), message, hashlib.sha256).hexdigest()[:12]


# --- cleaning --------------------------------------------------------------------------------------


def signature(row: dict) -> tuple:
    """What makes two searches identical for R5-R7."""
    return (
        row.get("organization_id"), row.get("user_id"), row.get("trip_type"), row.get("origin"),
        row.get("destination"), row.get("departure_date"), row.get("return_date"), row.get("adult"),
        row.get("children"), row.get("infants"), row.get("cabin_class"), row.get("provider"),
    )


def debug_client_triggers(row: dict) -> list[str]:
    """Which parts of R1 a row trips: path, provider, providers, cabin_class."""
    triggers = []
    if row.get("path") != SEARCH_PATH:
        triggers.append("path")
    if row.get("provider") not in PORTAL_PROVIDERS:
        triggers.append("provider")
    if row.get("providers") is not None:
        triggers.append("providers")
    if row.get("cabin_class") is None:
        triggers.append("cabin_class")
    return triggers


def _is_bare_uuid(request_id: object) -> bool:
    return isinstance(request_id, str) and "." not in request_id and bool(_BARE_UUID.fullmatch(request_id))


def _count(row: dict, field: str) -> int:
    return int(row.get(field) or 0)


def clean_rows(rows: list[dict]) -> list[dict]:
    """Copies of `rows`, in the same order, with `clean`, `drop_reasons` (rule order) and `organic`."""
    out = [dict(row) for row in rows]
    times = [parse_ts(row["ts"]) for row in out]
    reasons: list[set[str]] = [set() for _ in out]

    for i, row in enumerate(out):
        if debug_client_triggers(row):
            reasons[i].add(R1)
        if _is_bare_uuid(row.get("request_id")) and times[i] >= UUID_SWITCH_AT:
            reasons[i].add(R2)
        if (date.fromisoformat(row["departure_date"]) - times[i].date()).days > FAR_FUTURE_DAYS:
            reasons[i].add(R3)
        if _count(row, "children") + _count(row, "infants") >= PARTY_LIMIT:
            reasons[i].add(R4)

    in_time_order = sorted(range(len(out)), key=lambda i: (times[i], i))
    previous: dict[tuple, datetime] = {}
    per_day: dict[tuple, list[int]] = defaultdict(list)
    for i in in_time_order:
        key = signature(out[i])
        if key in previous:
            gap = (times[i] - previous[key]).total_seconds()
            if gap <= DOUBLE_FIRE_SECONDS:
                reasons[i].add(R5)
            if gap <= CACHE_REPEAT_SECONDS:
                reasons[i].add(R6)
        previous[key] = times[i]
        per_day[(key, times[i].date())].append(i)
    for members in per_day.values():
        if len(members) >= HAMMER_COUNT:
            for i in members[1:]:
                reasons[i].add(R7)

    orgs_of_user: dict[str, set[str]] = defaultdict(set)
    for row in out:
        orgs_of_user[str(row["user_id"])].add(str(row["organization_id"]))
    for i, row in enumerate(out):
        row["drop_reasons"] = [rule for rule in RULES if rule in reasons[i]]
        row["clean"] = not row["drop_reasons"]
        row["organic"] = len(orgs_of_user[str(row["user_id"])]) < 2
    return out


def rule_report(cleaned: list[dict]) -> dict:
    """Rows each rule drops on its own, and what each removes when applied in order R1..R7."""
    alone = {rule: sum(rule in row["drop_reasons"] for row in cleaned) for rule in RULES}
    cumulative = []
    remaining = list(cleaned)
    for rule in RULES:
        kept = [row for row in remaining if rule not in row["drop_reasons"]]
        cumulative.append({"rule": rule, "dropped": len(remaining) - len(kept), "remaining": len(kept)})
        remaining = kept
    return {
        "total": len(cleaned),
        "alone": alone,
        "cumulative": cumulative,
        "clean": sum(1 for row in cleaned if row["clean"]),
    }


# --- trace folders ---------------------------------------------------------------------------------


def link_trace(row: dict, logs_dir: str | Path) -> str | None:
    """Absolute path of the row's trace folder, or None when the backend wrote none."""
    key = flow_key(row)
    org, user = str(row.get("organization_id")), str(row.get("user_id"))
    if not (_SAFE_KEY.fullmatch(key) and _SAFE_ID.fullmatch(org) and _SAFE_ID.fullmatch(user)):
        return None
    if key.startswith(PRIVATE_FOLDER_PREFIX):
        return None
    folder = Path(logs_dir) / parse_ts(row["ts"]).date().isoformat() / f"{key}_org{org}-user{user}"
    return os.path.abspath(folder) if folder.is_dir() else None


def _is_search_response(entry: os.DirEntry) -> bool:
    name = entry.name
    return (
        "_RQ" not in name
        and fnmatchcase(name, RESPONSE_PATTERN)
        and entry.is_file(follow_symlinks=False)
        and entry.stat(follow_symlinks=False).st_size > RESPONSE_MIN_BYTES
    )


def suppliers_present(trace_dir: str | Path | None) -> list[str]:
    """Supplier folders in `trace_dir` holding a *SEARCH*_RS* file over 5 KB. Files are stat'ed, not read."""
    if not trace_dir:
        return []
    try:
        with os.scandir(trace_dir) as entries:
            folders = [
                entry for entry in entries
                if entry.is_dir(follow_symlinks=False) and not entry.name.startswith(PRIVATE_FOLDER_PREFIX)
            ]
    except (FileNotFoundError, NotADirectoryError):
        return []
    present = []
    for folder in folders:
        with os.scandir(folder.path) as files:
            if any(_is_search_response(entry) for entry in files):
                present.append(folder.name)
    return sorted(present)


# --- manifest --------------------------------------------------------------------------------------


def manifest_record(row: dict, trace_dir: str | None, suppliers: list[str], salt: str) -> dict:
    """One manifest line for a cleaned row (contract 1, privacy split: `has_trace`, never the path)."""
    return {
        "search_id": search_id(row),
        "has_trace": bool(trace_dir),
        "ts": parse_ts(row["ts"]).isoformat(),
        "agency": anonymise("agency", row["organization_id"], salt),
        "user": anonymise("user", row["user_id"], salt),
        "trip_type": row["trip_type"],
        "origin": row["origin"],
        "destination": row["destination"],
        "departure_date": date.fromisoformat(row["departure_date"]).isoformat(),
        "return_date": row.get("return_date") or None,
        "adult": _count(row, "adult"),
        "children": _count(row, "children"),
        "infants": _count(row, "infants"),
        "cabin_class": row.get("cabin_class"),
        "clean": row["clean"],
        "drop_reasons": list(row["drop_reasons"]),
        "organic": row["organic"],
        "suppliers_present": suppliers,
    }


def default_trace_paths(out_path: str | Path) -> Path:
    """The private sidecar beside the manifest's folder: data/interim/manifest.jsonl -> data/private/."""
    return Path(out_path).parent.parent / PRIVATE_DIR_NAME / TRACE_PATHS_FILE


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(partial, path)


def build_manifest(
    logs_dir: str | Path,
    out_path: str | Path,
    *,
    salt: str | None = None,
    trace_paths_out: str | Path | None = None,
) -> dict:
    """Write the manifest for every search-log row to `out_path` and return a summary (no raw ids).

    Trace folder paths go only to the private sidecar `trace_paths_out`
    (default: `default_trace_paths(out_path)`).
    """
    started = time.perf_counter()
    logs, out = Path(logs_dir), Path(out_path)
    sidecar = Path(trace_paths_out) if trace_paths_out is not None else default_trace_paths(out)
    if _is_within(out, logs):
        raise ValueError("the manifest must not be written inside the logs folder")
    if _is_within(sidecar, logs):
        raise ValueError("the trace-path sidecar must not be written inside the logs folder")
    if os.path.normcase(os.path.abspath(sidecar)) == os.path.normcase(os.path.abspath(out)):
        raise ValueError("the trace-path sidecar must be a separate file from the manifest")
    salt = salt or load_salt()

    skipped: list[tuple[str, int, str]] = []
    rows = clean_rows(load_search_rows(logs, skipped))
    records = []
    trace_paths = []
    for row in rows:
        trace = link_trace(row, logs)
        record = manifest_record(row, trace, suppliers_present(trace), salt)
        records.append(record)
        if trace:
            trace_paths.append({"search_id": record["search_id"], "trace_dir": trace})

    _write_jsonl(sidecar, trace_paths)
    _write_jsonl(out, records)

    clean = [record for record in records if record["clean"]]
    return {
        "rows": len(records),
        "malformed_lines": len(skipped),
        "malformed": [list(item) for item in skipped[:20]],
        "rules": rule_report(rows),
        "r1_triggers": dict(Counter(t for row in rows for t in debug_client_triggers(row)).most_common()),
        "clean": len(clean),
        "organic_clean": sum(1 for record in clean if record["organic"]),
        "non_organic_rows": sum(1 for record in records if not record["organic"]),
        "linked": sum(1 for record in records if record["has_trace"]),
        "linked_clean": sum(1 for record in clean if record["has_trace"]),
        "trace_paths_written": len(trace_paths),
        "with_response": sum(1 for record in records if record["suppliers_present"]),
        "clean_with_response": sum(1 for record in clean if record["suppliers_present"]),
        "suppliers_present": _supplier_counts(records),
        "suppliers_present_clean": _supplier_counts(clean),
        "duplicate_search_ids": len(records) - len({record["search_id"] for record in records}),
        "out": str(out),
        "seconds": round(time.perf_counter() - started, 2),
    }


def _supplier_counts(records: list[dict]) -> dict[str, int]:
    return dict(Counter(s for record in records for s in record["suppliers_present"]).most_common())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the search manifest from the portal search logs.")
    parser.add_argument("--logs", required=True, type=Path, help="folder holding searches/ and the day folders")
    parser.add_argument("--out", required=True, type=Path, help="manifest .jsonl to write")
    parser.add_argument(
        "--trace-paths", type=Path, default=None,
        help="private sidecar of {search_id, trace_dir} (default: <out>/../../private/trace_paths.jsonl)",
    )
    args = parser.parse_args(argv)
    print(json.dumps(build_manifest(args.logs, args.out, trace_paths_out=args.trace_paths), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
