"""Run with python -m src.yolo_zones from the project root."""
import time
from pathlib import Path
from datetime import datetime
from .zones import ZoneMonitor, append_event
import cv2
from ultralytics import YOLO
from .camera import VideoCaptureEngine
from .display import read_key, should_exit, draw_text
from .metrics import PerformanceMonitor
from .crossing import tracked_report, CrossingCounter
from .detection_results import save_report


def main():
    model = YOLO("yolo11n.pt")
    monitor = PerformanceMonitor()
    counter = None
    frame_id = 0
    folder = Path("outputs")
    folder.mkdir(exist_ok=True)
    log = folder / datetime.now().strftime("zones_%Y%m%d_%H%M%S_%f.jsonl")
    print("Events will be logged to", log)
    alerts = 0
    camera = VideoCaptureEngine(source=0)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Cannot read camera frame")
            frame_id += 1
            h, w = frame.shape[:2]
            if counter is None:
                counter = CrossingCounter(w // 2, margin=round(w * 0.025))
                rect = (round(w * .55), round(h * .2), round(w * .95), round(h * .9))
                zone = ZoneMonitor(rect, threshold=3.0, grace=0.5, padding=10)
            start = time.perf_counter()
            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                device="cpu", imgsz=320, conf=0.10, iou=0.45, verbose=False
            )[0]
            track_ms = (time.perf_counter() - start) * 1000
            report = tracked_report(result, frame_id)
            positions = {row["track_id"]: row["center"][0]
                         for row in report["detections"] if row["track_id"] is not None}
            centers = {r["track_id"]: r["center"] for r in report["detections"]
                       if r["track_id"] is not None}
            inside, changes = zone.update(centers, start)
            for event in counter.update(positions):
                append_event(log, frame_id, dict(event, kind="CROSS"))
            for event in changes:
                append_event(log, frame_id, event)
                if event["kind"] == "ALERT":
                    alerts += 1
            view = result.plot()
            active = any(v["alerted"] for v in inside.values())
            color = (0, 0, 255) if active else (255, 200, 0)
            cv2.rectangle(view, rect[:2], rect[2:], color, 3)
            for key, info in inside.items():
                x, y = map(round, centers[key])
                label = "ALERT" if info["alerted"] else "IN"
                text = f"{label} #{key} {info['dwell_s']:.1f}s"
                cv2.putText(view, text, (max(0, min(x-50, w-180)), y-12),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
            for offset in (-counter.margin, 0, counter.margin):
                x = counter.line + offset
                cv2.line(view, (x, 0), (x, h-1), (0, 210, 255), 1 if offset else 2)
            for row in report["detections"]:
                if row["track_id"] is not None:
                    cv2.circle(view, tuple(map(round, row["center"])), 6, (255, 0, 255), -1)
            totals = counter.totals
            fps = monitor.update_fps()
            draw_text(view, f"Tracks {len(positions)} | L2R {totals['L2R']} | R2L {totals['R2L']}", (10, 30))
            draw_text(view, f"FPS {fps:.1f} | track {track_ms:.1f} ms", (10, 60))
            draw_text(view, f"Inside {len(inside)} | Alerts {alerts}", (10, 90))
            cv2.imshow("VisionOps | Zones | J save | R reset session | Esc exit", view)
            key = read_key()
            if should_exit(key):
                break
            if key in (ord("r"), ord("R")):
                counter.reset()
                zone.visits.clear()
                alerts = 0
                append_event(log, frame_id, {"kind": "RESET"})
            elif key in (ord("j"), ord("J")):
                report.update(crossings=totals, zone_tracks=inside, alerts=alerts,
                              zone_rect=rect, log=str(log), active_tracks=len(positions),
                              line_x=counter.line, margin=counter.margin, track_ms=track_ms,
                              inference_ms=float(result.speed["inference"]), fps=fps)
                print("Saved", save_report(report))
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
