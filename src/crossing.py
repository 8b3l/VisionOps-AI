"""Directional crossing counter. One update per frame, even when empty."""
from .detection_results import frame_report


def tracked_report(result, frame_id):
    report = frame_report(result, frame_id)
    ids = result.boxes.id if result.boxes is not None else None
    rows = report["detections"]
    labels = ids.cpu().tolist() if ids is not None else [None] * len(rows)
    for row, label in zip(rows, labels, strict=True):
        row["track_id"] = int(label) if label is not None else None
        x1, y1, x2, y2 = row["xyxy"]
        row["center"] = [(x1 + x2) / 2, (y1 + y2) / 2]
    return report


class CrossingCounter:
    def __init__(self, line, margin=16, max_missing=5):
        self.line = line
        self.margin = margin
        self.max_missing = max_missing
        self.reset()

    def reset(self):
        self.frame = 0
        self.memory = {}
        self.totals = {"L2R": 0, "R2L": 0}

    def update(self, positions):
        self.frame += 1
        self.memory = {
            key: state for key, state in self.memory.items()
            if self.frame - state[1] - 1 <= self.max_missing
        }
        events = []
        for key, x in positions.items():
            if key is None:
                continue
            previous, _ = self.memory.get(key, (0, 0))
            # Keep the last confirmed side while inside the neutral strip.
            side = previous
            if x < self.line - self.margin:
                side = -1
            elif x > self.line + self.margin:
                side = 1
            if previous and previous != side:
                direction = "L2R" if side == 1 else "R2L"
                self.totals[direction] += 1
                events.append({"track_id": key, "direction": direction})
            self.memory[key] = (side, self.frame)
        return events
