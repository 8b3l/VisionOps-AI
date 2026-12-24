"""Run with python -m src.yolo_track from the project root."""
import time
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
    events = []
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
            start = time.perf_counter()
            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                device="cpu", imgsz=320, conf=0.10, iou=0.45, verbose=False
            )[0]
            track_ms = (time.perf_counter() - start) * 1000
            report = tracked_report(result, frame_id)
            positions = {row["track_id"]: row["center"][0]
                         for row in report["detections"] if row["track_id"] is not None}
            for event in counter.update(positions):
                events.append(dict(event, frame_id=frame_id))
                print(events[-1])
            view = result.plot()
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
            cv2.imshow("VisionOps | ByteTrack | J save | R reset counts | Esc exit", view)
            key = read_key()
            if should_exit(key):
                break
            if key in (ord("r"), ord("R")):
                counter.reset()
                events.clear()
            elif key in (ord("j"), ord("J")):
                report.update(crossings=totals, events=events, active_tracks=len(positions),
                              line_x=counter.line, margin=counter.margin, track_ms=track_ms,
                              inference_ms=float(result.speed["inference"]), fps=fps)
                print("Saved", save_report(report))
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
