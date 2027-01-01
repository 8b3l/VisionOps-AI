"""Summaries only. Never serve raw detections, files or video over the API."""

import json
from pathlib import Path

PHASES = ("LEFT", "RIGHT", "EMPTY", "CENTER")
METRICS = (
    "samples",
    "single_frames",
    "empty_frames",
    "missed",
    "false_presence",
    "extra",
    "overlapping_extra",
    "exact_count",
)


def latest_check(root=Path("outputs")):
    path = max(root.glob("audit101_*/audit.json"), default=None)
    if not path:
        return {"status": "pending"}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if raw["version"] != "10.1":
            raise ValueError
        phases = {k: raw["phase_samples"][k] for k in PHASES}
        if any(type(value) is not int or value < 0 for value in phases.values()):
            raise ValueError
        n = sum(phases.values())
        counts = {}
        for name in ("tracked", "ppe", "coco"):
            if name == "coco" and name not in raw["counts"]:
                continue
            counts[name] = {}
            for setting in (
                "conf_0.50",
                "conf_0.60",
                "conf_0.70",
                "conf_0.80",
                "conf_0.50_extra_nms_0.45",
            ):
                row = raw["counts"][name][setting]
                if any(type(row[k]) is not int or not 0 <= row[k] <= n for k in METRICS):
                    raise ValueError
                if (
                    row["samples"] != n
                    or row["empty_frames"] != phases["EMPTY"]
                    or row["single_frames"] + row["empty_frames"] != n
                    or sum(row[k] for k in ("missed", "false_presence", "extra", "exact_count"))
                    != n
                    or row["overlapping_extra"] > row["extra"]
                ):
                    raise ValueError
                counts[name][setting] = {k: row[k] for k in METRICS}
    except (ValueError, TypeError, KeyError, OSError):
        return {"status": "invalid"}
    return {
        "status": "available" if all(phases.values()) else "incomplete",
        "phases": phases,
        "counts": counts,
    }
