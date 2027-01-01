"""Tests for the V10 camera environment. No physical webcam, downloads or YOLO required."""

import base64
from collections import Counter
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from src.ppe_ops import Session
from visionops_live.worker import capture_stream, demo, packet


def test_demo_contract():
    rows = []
    demo(Event(), rows.append, speed=1000)
    assert len(rows) == 241 and all("jpeg" not in p for p in rows)
    events = [e for row in rows for e in row["events"]]
    assert Counter(e["kind"] for e in events) == {
        "ENTER": 3,
        "EXIT": 2,
        "ALERT": 3,
        "CROSS": 4,
        "LOST": 1,
        "PPE_REVIEW": 2,
    }
    assert [e["part"] for e in events if e["kind"] == "PPE_REVIEW"] == [
        "helmet",
        "vest",
    ]
    assert max(len(row["tracks"]) for row in rows) == 2


def test_tracks_filter_and_ambiguity():
    session = Session(640, 480)
    row = {
        "class_name": "person",
        "track_id": 1,
        "confidence": 0.50,
        "center": [320, 230],
        "xyxy": [100, 50, 540, 410],
    }
    candidates = [row, dict(row, track_id=2, confidence=0.49)]
    seen = packet(session, candidates, 1, 0, 1, 0, "test", 640, 480)
    assert len(seen["tracks"]) == 1 and seen["tracks"][0]["helmet"] == "unknown"
    assert not packet(session, [], 2, 1, 2, 1, "test", 640, 480)["tracks"]


@pytest.mark.parametrize("preview", [False, True])
def test_synthetic_capture(preview):
    from unittest.mock import Mock

    clock = iter(i * 0.25 for i in range(40))
    source = SimpleNamespace(
        dropped=0, get=lambda: (np.zeros((480, 640, 3), np.uint8), next(clock))
    )
    model = Mock()
    model.names = {5: "Person", 0: "helmet", 6: "no_helmet", 2: "vest", 11: "no_vest"}

    def tensor(values):
        return SimpleNamespace(cpu=lambda: np.array(values))

    def track(*args, **kwargs):
        x = 100 if model.track.call_count <= 5 else 430
        boxes = SimpleNamespace(
            id=tensor([1]),
            conf=tensor([0.9]),
            cls=tensor([5]),
            xyxy=tensor([[x - 50, 100, x + 50, 340]]),
        )
        return [SimpleNamespace(boxes=boxes, orig_shape=(480, 640), names=model.names)]

    model.track.side_effect = track
    rows = []
    capture_stream(model, "ppe_v3.onnx", source, Event(), rows.append, 4, preview)
    assert model.track.call_count == len(rows) + 3
    assert model.track.call_args.kwargs["classes"] == [5, 0, 6, 2, 11]
    assert [e["kind"] for r in rows for e in r["events"]] == ["CROSS", "ENTER", "ALERT"]
    assert rows[-1]["tracks"][0]["alerted"]
    assert all(("jpeg" in r) == preview for r in rows)
    if preview:
        buf = np.frombuffer(base64.b64decode(rows[0]["jpeg"]), np.uint8)
        assert cv2.imdecode(buf, cv2.IMREAD_COLOR).shape == (480, 640, 3)


def test_every_demo_frame_matches_v10():
    from visionops_live.worker import DemoSession, synthetic

    live, simulated = Session(960, 540), DemoSession()
    for n in range(241):
        t = n / 10
        rows = synthetic(t)
        assert simulated.update(rows, t) == live.update(rows, t), n


def test_camera_stop_when_controller_disappears(tmp_path):
    from visionops_live.worker import check_lease
    import os
    from threading import Thread

    signal = tmp_path / ".camera-active"
    for expired in (True, False):
        signal.touch()
        stop = Event()
        if expired:
            os.utime(signal, (1, 1))
        watcher = Thread(target=check_lease, args=(signal, stop), daemon=True)
        watcher.start()
        if not expired:
            assert not stop.wait(.2)
            signal.unlink()
        assert stop.wait(2)
        watcher.join(timeout=1)
        assert not watcher.is_alive()


def test_camera_progress_and_release(monkeypatch):
    from time import sleep
    import sys
    from pathlib import Path
    from src import ppe_ops
    from visionops_live.worker import camera

    released = Event()
    stop = Event()
    messages = []

    class Capture:
        def __init__(self, source):
            assert source == 0

        def isOpened(self):
            return True

        def read(self):
            sleep(.01)
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            released.set()

    class Detector:
        names = {0: "person", 1: "helmet", 2: "no_helmet", 3: "vest", 4: "no_vest"}

        def track(self, image, **kwargs):
            return [SimpleNamespace(boxes=None, orig_shape=(48, 64), names=self.names)]

    def receive(packet):
        messages.append(packet)
        if packet.get("frame") == 1:
            stop.set()

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(ppe_ops, "choose_model", lambda path: Path("test.onnx"))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda *a, **k: Detector()))
    camera(stop, receive, 60, True)
    assert released.is_set() and messages[-1]["jpeg"]
    assert [p["stage"] for p in messages[:-1]] == [
        "opencv", "weights", "ultralytics", "model", "camera_0",
        "warmup_1", "warmup_2", "warmup_3",
    ]
