"""Camera-side process. It has OpenCV/YOLO but needs no web or DB packages.

Only the parent process reads the private pipe. Camera images never go to files.
The server also imports the lightweight scripted demo here without OpenCV.
"""

import argparse
import base64
import json
from pathlib import Path
import sys
from collections import deque
from datetime import UTC, datetime
from threading import Event, Thread
from time import perf_counter, time

PREFIX = b"V12 "
DEMO_SECONDS = 24


def synthetic(t):
    """Known tracks and PPE evidence in a 960 x 540 scene. No trained model."""
    rows = []

    def person(pid, x, top, helmet, vest):
        def box(label, coords, ident):
            rows.append(
                {
                    "class_name": label,
                    "track_id": ident,
                    "confidence": 0.95,
                    "xyxy": coords,
                    "center": [
                        (coords[0] + coords[2]) / 2,
                        (coords[1] + coords[3]) / 2,
                    ],
                }
            )

        box("person", [x - 53, top, x + 53, top + 208], pid)
        if helmet:
            box(helmet, [x - 19, top + 2, x + 19, top + 42], pid + 200)
        if vest:
            box(vest, [x - 38, top + 58, x + 38, top + 124], pid + 300)

    if t < 11:
        x = 215 + min(t / 2.5, 1) * 500 - max(0, min(1, (t - 7) / 3)) * 525
        person(11, x, 136, "no_helmet" if t >= 1 else None, "vest")
    if 5 <= t < 17:
        x = 135 + min(1, (t - 5) / 5) * 467
        person(24, x, 240, "helmet", "no_vest" if t >= 8 else "vest")
    if 15 <= t < 23.5:
        x = 830 - min(1, (t - 15) / 3) * 115 - max(0, min(1, (t - 20) / 3)) * 480
        person(38, x, 106, "helmet", None)
    return rows


def packet(session, rows, now, elapsed, frame, fps, model, width, height, skipped=0):
    people, flags, inside, events = session.update(rows, now)
    tracks = []
    for pid, row in people.items():
        visit = inside.get(pid)
        tracks.append(
            dict(
                id=pid,
                box=[round(float(v), 1) for v in row["xyxy"]],
                **flags[pid],
                dwell=visit["dwell_s"] if visit else None,
                alerted=bool(visit and visit["alerted"]),
            )
        )
    return {
        "frame": frame,
        "elapsed": round(elapsed, 3),
        "fps": round(fps, 1),
        "model": model,
        "width": width,
        "height": height,
        "zone": list(session.zone.rect),
        "line": session.cross.line,
        "tracks": tracks,
        "events": events,
        "skipped": skipped,
        "utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
    }


class DemoSession:
    """Fixed 960x540 scenario. No imports of cv2, numpy or the camera modules.

    All scripted people have confidence 0.95 and at most one missing episode
    per part. The regression test compares every frame to the V10 Session.
    """

    def __init__(self):
        from src.crossing import CrossingCounter
        from src.ppe_rules import AlertGate, associate
        from src.zones import ZoneMonitor

        self.associate = associate
        self.gate = AlertGate()
        self.cross = CrossingCounter(480, margin=24)
        self.zone = ZoneMonitor((528, 108, 912, 486), threshold=3, grace=.5, padding=10)

    def update(self, rows, now):
        flags = self.associate(rows)
        people = {r["track_id"]: r for r in rows if r["class_name"] == "person"}
        centers = {k: v["center"] for k, v in people.items()}
        inside, changes = self.zone.update(centers, now)
        moves = self.cross.update({k: pt[0] for k, pt in centers.items()})
        events = [dict(e, kind="CROSS") for e in moves] + changes
        events.extend(
            dict(e, in_zone=e["track_id"] in inside)
            for e in self.gate.update(flags, now)
        )
        return people, flags, inside, events


def demo(stop, emit, speed=1.0):
    session = DemoSession()
    start = perf_counter()
    for i in range(DEMO_SECONDS * 10 + 1):
        t = i / 10
        if stop.wait(max(0, start + t / speed - perf_counter())):
            break
        emit(packet(session, synthetic(t), t, t, i + 1, 10, "simulation", 960, 540))


def capture_stream(model, name, slot, stop, emit, seconds, preview=True, progress=None):
    import cv2
    from src.ppe_ops import Session, class_ids, tracked_report

    ids = class_ids(model.names)
    recent = deque(maxlen=30)
    frame = 0
    start = None
    warm = 3
    last_preview = -1
    while not stop.is_set():
        image, stamp = slot.get()
        if stop.is_set():
            break
        if progress and warm:
            progress("warmup_" + str(4 - warm))
        result = model.track(
            image,
            device="cpu",
            imgsz=640,
            rect=False,
            conf=0.10,
            iou=0.70,
            classes=ids,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]
        if warm:
            warm -= 1
            continue
        if start is None:
            start = stamp
            height, width = image.shape[:2]
            initial = slot.dropped
            session = Session(width, height)
        if image.shape[:2] != (height, width):
            raise RuntimeError("Camera resolution changed during the session.")
        frame += 1
        elapsed = stamp - start
        recent.append(perf_counter())
        fps = (len(recent) - 1) / max(0.001, recent[-1] - recent[0])
        data = packet(
            session,
            tracked_report(result, frame)["detections"],
            stamp,
            elapsed,
            frame,
            fps,
            name,
            width,
            height,
            slot.dropped - initial,
        )
        # Encode at most ten preview frames a second. Counters use every tracked frame.
        if preview and elapsed - last_preview >= 0.099:
            last_preview = elapsed
            if width > 800:
                image = cv2.resize(
                    image,
                    (800, round(height * 800 / width)),
                    interpolation=cv2.INTER_AREA,
                )
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if ok:
                data["jpeg"] = base64.b64encode(jpeg).decode("ascii")
        emit(data)
        if elapsed >= seconds:
            break


class MissingExport(FileNotFoundError):
    pass


def camera(stop, emit, seconds, preview):
    def progress(stage):
        emit({"stage": stage})

    progress("opencv")
    from src.ppe_ops import Latest, choose_model

    progress("weights")
    try:
        path = choose_model(None)
    except FileNotFoundError as exc:
        raise MissingExport(str(exc)) from exc
    progress("ultralytics")
    from ultralytics import YOLO

    progress("model")
    model = YOLO(str(path), task="detect")
    if stop.is_set():
        return
    progress("camera_0")
    slot = Latest()
    thread = Thread(target=slot.run, daemon=True)
    thread.start()
    try:
        capture_stream(model, path.name, slot, stop, emit, seconds, preview, progress)
    finally:
        slot.stop = True
        thread.join(timeout=3)


def check_lease(path, stop):
    """Exit on a normal stop or if the parent disappears without cleanup."""
    while not stop.is_set():
        try:
            age = time() - path.stat().st_mtime
        except OSError:
            stop.set()
            return
        if abs(age) > 12:
            stop.set()
            return
        stop.wait(0.15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["camera", "demo"])
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--lease", type=Path)
    args = parser.parse_args()
    pipe = sys.stdout.buffer
    sys.stdout = sys.stderr
    stop = Event()

    def emit(data):
        pipe.write(
            PREFIX
            + json.dumps(data, allow_nan=False, separators=(",", ":")).encode("ascii")
            + b"\n"
        )
        pipe.flush()

    if args.lease is not None:
        if not args.lease.is_file():
            return
        Thread(target=check_lease, args=(args.lease, stop), daemon=True).start()
    try:
        if args.mode == "demo":
            demo(stop, emit)
        else:
            camera(stop, emit, args.seconds, not args.no_preview)
    except (KeyboardInterrupt, BrokenPipeError):
        return
    except Exception as exc:
        # Full exception is local to the terminal. The UI uses known error codes.
        code = (
            "weight"
            if isinstance(exc, MissingExport)
            else (
                "deps"
                if isinstance(exc, ImportError)
                else (
                    "camera"
                    if any(k in str(exc).lower() for k in ["camera", "video source"])
                    else "worker"
                )
            )
        )
        emit({"error": code})
        raise
    finally:
        stop.set()


if __name__ == "__main__":
    main()
