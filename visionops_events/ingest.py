"""Import a finished V10 session without running inference or blocking capture."""

import json
from collections import Counter
from pathlib import Path

from .models import parser
from .storage import append


def latest(root=Path("outputs")):
    # The presence of a summary signals that the writer closed the session.
    return max(root.glob("ops_*/summary.json"), default=None)


def read_session(path):
    path = Path(path)
    if path.is_dir():
        path = path / "summary.json"
    if path.suffix == ".jsonl":
        records = []
        with path.open(encoding="utf-8-sig") as file:
            for number, line in enumerate(file, 1):
                event = parser.validate_json(line)
                if not event.utc:
                    raise ValueError(f"Missing UTC in line {number}")
                records.append(event)
        if len({(e.camera, e.session, e.model) for e in records}) > 1:
            raise ValueError("Expected one camera, session and model per V10 log")
        return records

    summary = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(summary, dict) or summary.get("version") != "V10":
        raise ValueError("Expected a V10 summary or events.jsonl")
    if not isinstance(summary.get("events"), list):
        raise ValueError("Missing V10 events list")
    records = [parser.validate_python(row) for row in summary["events"]]
    if dict(Counter(e.kind for e in records)) != summary.get("events_by_kind") or any(
        e.session != summary.get("session") or e.model != summary.get("model") or e.camera != 0
        for e in records
    ):
        raise ValueError("Summary disagrees with its events")
    log = path.with_name("events.jsonl")
    if log.is_file():
        dated = read_session(log)
        if len(dated) != len(records) or any(
            a.model_copy(update={"utc": b.utc}) != b or (a.utc and a.utc != b.utc)
            for a, b in zip(records, dated, strict=True)
        ):
            raise ValueError("Summary disagrees with events.jsonl. Check the session folder.")
        return dated
    return records


def import_file(db, path):
    records = read_session(path)
    counts = {"inserted": 0, "duplicate": 0, "timestamp_added": 0}
    with db.begin() as conn:
        for row in records:
            _, status = append(conn, row)
            counts[status] += 1
    return {
        **counts,
        "rows": len(records),
        "input_without_utc": sum(e.utc is None for e in records),
    }
