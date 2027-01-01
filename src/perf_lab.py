"""CPU detection benchmark and single-slot camera experiment."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import shutil
import statistics
from threading import Condition, Thread
from time import perf_counter
import cv2
import numpy as np
from .camera import VideoCaptureEngine


def stats(ms):
    return dict(samples=len(ms), mean_ms=round(statistics.mean(ms), 3),
                p50_ms=round(float(np.percentile(ms, 50)), 3),
                p95_ms=round(float(np.percentile(ms, 95)), 3),
                fps=round(1000 / statistics.mean(ms), 2))


def predict(model, frame):
    return model.predict(frame, imgsz=320, rect=False, device="cpu", conf=.50,
                         iou=.45, classes=[0], verbose=False)[0]


def capture(camera):
    ok, frame = camera.read()
    if not ok:
        raise RuntimeError("Camera read failed")
    return frame


def sample_frames(n=40):
    camera = VideoCaptureEngine(0)
    try:
        for _ in range(10):
            capture(camera)
        return [capture(camera).copy() for _ in range(n)]
    finally:
        camera.release()


def measure(model, frames, repeats=3):
    for i in range(10):
        predict(model, frames[i % len(frames)])
    times, counts = [], []
    for _ in range(repeats):
        for frame in frames:
            start = perf_counter()
            result = predict(model, frame)
            times.append((perf_counter() - start) * 1000)
            counts.append(len(result.boxes))
    return {**stats(times), "people_per_call": counts, "times_ms": times}


class Latest:
    """Only the producer owns the camera. A newer frame replaces a pending one."""
    def __init__(self):
        self.cv = Condition()
        self.pending = None
        self.dropped = 0
        self.error = None
        self.stop = False

    def put(self, frame):
        with self.cv:
            if self.pending is not None:
                self.dropped += 1
            self.pending = (frame, perf_counter())
            self.cv.notify()

    def get(self):
        with self.cv:
            if not self.cv.wait_for(lambda: self.pending is not None or self.error, 15):
                raise TimeoutError("Camera stalled")
            if self.error:
                raise self.error
            item, self.pending = self.pending, None
            return item

    def run(self):
        try:
            camera = VideoCaptureEngine(0)
            try:
                while not self.stop:
                    self.put(capture(camera))
            finally:
                camera.release()
        except Exception as exc:
            with self.cv:
                self.error = exc
                self.cv.notify()


def live(model, threaded):
    slot = Latest()
    worker = Thread(target=slot.run, daemon=True)
    if threaded:
        worker.start()
    else:
        camera = VideoCaptureEngine(0)
    try:
        times = []
        while True:
            if threaded:
                frame, received = slot.get()
            else:
                frame, received = capture(camera), perf_counter()
            view = predict(model, frame).plot()
            age = (perf_counter() - received) * 1000
            times.append(perf_counter())
            times = times[-30:]
            fps = (len(times)-1) / max(times[-1]-times[0], 1e-8)
            line = f"FPS {fps:.1f} | read to plot {age:.1f} ms | skipped {slot.dropped}"
            cv2.putText(view, line, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, .58, (0,255,0), 2)
            cv2.imshow("VisionOps - Esc to exit", view)
            if cv2.waitKey(1) & 255 in (27, 81, 113):
                break
    finally:
        if threaded:
            slot.stop = True
            worker.join(timeout=3)
        else:
            camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["baseline", "compare", "serial", "latest"])
    mode = parser.parse_args().mode
    from ultralytics import YOLO, __version__
    weights = Path("yolo11n.pt")
    if not weights.exists():
        raise FileNotFoundError("Put yolo11n.pt in the project root first")
    if mode in ("serial", "latest"):
        live(YOLO(str(weights)), mode == "latest")
        return

    folder = Path("outputs") / datetime.now().strftime("perf_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print("Capturing 40 frames in memory. Stay in view.")
    frames = sample_frames()
    report = dict(ultralytics=__version__, device="cpu", imgsz=320,
                  frame_shape=frames[0].shape, results={})
    formats = ["pt", "onnx", "openvino"] if mode == "compare" else ["pt"]
    reference = None
    for fmt in formats:
        try:
            path = weights
            if fmt != "pt":
                local = folder / weights.name
                shutil.copyfile(weights, local)
                extra = dict(simplify=False, opset=17) if fmt == "onnx" else {}
                path = YOLO(str(local)).export(format=fmt, imgsz=320, device="cpu",
                                               dynamic=False, batch=1, **extra)
            row = measure(YOLO(str(path), task="detect"), frames)
            if reference is None:
                reference = row
            row["count_mismatches_vs_pt"] = sum(a != b for a,b in zip(
                reference["people_per_call"], row["people_per_call"], strict=True))
            print(fmt, {k:v for k,v in row.items() if not isinstance(v,list)})
        except Exception as exc:
            if fmt == "pt":
                raise
            row = {"error": str(exc)}
            print(fmt, row)
        report["results"][fmt] = row
        output = folder / "benchmark.json"
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Saved", output)


if __name__ == "__main__":
    main()
