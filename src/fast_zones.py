"""Run with python -m src.fast_zones from the project root."""
import time
from pathlib import Path
from datetime import datetime
from .zones import ZoneMonitor, append_event
import cv2
import argparse
import json
from threading import Thread
from .perf_lab import Latest, capture, stats
from .camera import VideoCaptureEngine
from .display import read_key, should_exit, draw_text
from .metrics import PerformanceMonitor
from .crossing import tracked_report, CrossingCounter
from .detection_results import save_report


def weights(explicit=None, root=Path("outputs")):
    if explicit:
        path = Path(explicit)
    else:
        paths = sorted(root.glob("perf_*/yolo11n.onnx"))
        if not paths:
            raise FileNotFoundError("Run python -m src.perf_lab compare first")
        path = paths[-1]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def latency(values):
    row = stats(values)
    del row["fps"]
    return row


def run(model, mode, seconds, folder):
    threaded = mode == "latest"
    slot = Latest()
    worker = Thread(target=slot.run, daemon=True)
    from collections import deque
    ages, tracks = deque(maxlen=10000), deque(maxlen=10000)
    measured = 0
    begin = None
    cancelled = False
    skipped_start = 0
    warmup = 30
    monitor = PerformanceMonitor()
    counter = None
    frame_id = 0
    log = folder / (mode + ".jsonl")
    print("Events will be logged to", log)
    alerts = 0
    if threaded:
        worker.start()
    else:
        camera = VideoCaptureEngine(source=0)
    try:
        while True:
            if frame_id == warmup:
                begin = time.perf_counter()
                skipped_start = slot.dropped
            if threaded:
                frame, received = slot.get()
            else:
                frame, received = capture(camera), time.perf_counter()
            frame_id += 1
            h, w = frame.shape[:2]
            if counter is None:
                counter = CrossingCounter(w // 2, margin=round(w * 0.025))
                rect = (round(w * .55), round(h * .2), round(w * .95), round(h * .9))
                zone = ZoneMonitor(rect, threshold=3.0, grace=0.5, padding=10)
            start = time.perf_counter()
            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                device="cpu", imgsz=320, rect=False, conf=0.10, iou=0.45, verbose=False
            )[0]
            track_ms = (time.perf_counter() - start) * 1000
            report = tracked_report(result, frame_id)
            positions = {row["track_id"]: row["center"][0]
                         for row in report["detections"] if row["track_id"] is not None}
            centers = {r["track_id"]: r["center"] for r in report["detections"]
                       if r["track_id"] is not None}
            inside, changes = zone.update(centers, received)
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
            stamp = "warmup" if begin is None else f"{time.perf_counter()-begin:.1f}s"
            draw_text(view, f"{mode} | {stamp}", (10, 120))
            if begin is not None:
                measured += 1
                ages.append((time.perf_counter() - received) * 1000)
                tracks.append(track_ms)
            cv2.imshow("VisionOps | Esc stops experiment", view)
            key = read_key()
            end = time.perf_counter()
            if should_exit(key):
                cancelled = True
                break
            if begin is not None and seconds and end - begin >= seconds:
                break
            if seconds:
                continue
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
        if threaded:
            slot.stop = True
            worker.join(timeout=4)
        else:
            camera.release()
        cv2.destroyAllWindows()
    if not ages:
        return {"cancelled": True, "frames": 0}
    return dict(cancelled=cancelled, frames=measured, fps=round(measured/(end-begin), 2),
                skipped=slot.dropped-skipped_start, track_ms=latency(tracks),
                read_to_plot_ms=latency(ages), alerts=alerts, crossings=counter.totals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["compare", "serial", "latest"], nargs="?", default="compare")
    parser.add_argument("--model", help="Local ONNX export or .pt weights")
    args = parser.parse_args()
    path = weights(args.model)
    print("Selected model", path)
    from ultralytics import YOLO
    folder = Path("outputs") / datetime.now().strftime("live_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    file = folder / "live_comparison.json"
    report = dict(model=str(path), warmup_frames=30, results={})
    compare = args.mode == "compare"
    for mode in (["serial", "latest"] if compare else [args.mode]):
        print("Starting", mode)
        row = run(YOLO(str(path), task="detect"), mode, 20 if compare else 0, folder)
        report["results"][mode] = row
        file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(mode, row, "Saved", file)
        if row["cancelled"]:
            break


if __name__ == "__main__":
    main()
