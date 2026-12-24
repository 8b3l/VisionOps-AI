"""Convert one YOLO detection result into plain Python data."""
from collections import Counter
import json
from pathlib import Path


def iou(a, b):
    """Intersection over union for two xyxy boxes in the same frame."""
    def area(box):
        x1, y1, x2, y2 = box
        return max(0, x2 - x1) * max(0, y2 - y1)

    intersection = area((max(a[0], b[0]), max(a[1], b[1]),
                         min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


def demo_nms(candidates, threshold=0.45):
    """For practice only. YOLO11 predict already performs NMS."""
    kept = []
    for item in sorted(candidates, key=lambda d: d["confidence"], reverse=True):
        duplicate = any(
            item["class_id"] == other["class_id"]
            and iou(item["xyxy"], other["xyxy"]) > threshold
            for other in kept
        )
        if not duplicate:
            kept.append(item)
    return kept


def frame_report(result, frame_id):
    height, width = result.orig_shape
    detections = []
    boxes = result.boxes
    if boxes is not None:
        for coords, score, label in zip(
            boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(),
            boxes.cls.cpu().tolist(), strict=True
        ):
            class_id = int(label)
            detections.append({
                "class_id": class_id,
                "class_name": result.names[class_id],
                "confidence": float(score),
                "xyxy": coords,
            })
    return {
        "frame_id": frame_id,
        "width": int(width),
        "height": int(height),
        "count": len(detections),
        "counts": dict(Counter(d["class_name"] for d in detections)),
        "detections": detections,
    }


def save_report(report, folder="outputs"):
    from datetime import datetime
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / datetime.now().strftime("frame_%Y%m%d_%H%M%S_%f.json")
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    return path
