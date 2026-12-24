"""Time-based visits. Call update even on frames without tracks."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json


@dataclass
class Visit:
    start: float
    last: float
    alerted: bool = False


class ZoneMonitor:
    def __init__(self, rect, threshold=3.0, grace=0.5, padding=10):
        self.rect = rect
        self.threshold = threshold
        self.grace = grace
        self.padding = padding
        self.visits = {}

    def contains(self, point, pad=0):
        x, y = point
        left, top, right, bottom = self.rect
        return left-pad <= x <= right+pad and top-pad <= y <= bottom+pad

    def update(self, centers, now):
        events = []
        visible = {}

        def emit(kind, key, seconds):
            events.append(dict(kind=kind, track_id=key, dwell_s=round(seconds, 3)))

        for key, visit in list(self.visits.items()):
            if now - visit.last > self.grace:
                emit("LOST", key, visit.last - visit.start)
                del self.visits[key]

        for key, point in centers.items():
            if key is None:
                continue
            visit = self.visits.get(key)
            if visit is None:
                if not self.contains(point):
                    continue
                visit = self.visits[key] = Visit(now, now)
                emit("ENTER", key, 0)
            elif not self.contains(point, self.padding):
                emit("EXIT", key, now - visit.start)
                del self.visits[key]
                continue

            visit.last = now
            duration = now - visit.start
            if duration >= self.threshold and not visit.alerted:
                visit.alerted = True
                emit("ALERT", key, duration)
            visible[key] = dict(dwell_s=round(duration, 3), alerted=visit.alerted)
        return visible, events


def append_event(path, frame_id, event):
    row = dict(event, frame_id=frame_id, utc=datetime.now(timezone.utc).isoformat())
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
    print(row)
