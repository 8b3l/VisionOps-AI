import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from src import ppe_audit as a
from visionops_events.diagnostics import latest_check


def box(x=0, score=0.9):
    return dict(xyxy=[x, 0, x + 100, 100], confidence=score, class_id=5)


def test_empty_and_single_counts():
    data = [
        dict(ppe=[box()], expected=0),
        dict(ppe=[], expected=1),
        dict(ppe=[box()], expected=1),
        dict(ppe=[box(), box(300)], expected=1),
    ]
    d = a.evaluate(data, "ppe")
    assert [d[k] for k in ["false_presence", "missed", "extra", "exact_count"]] == [1, 1, 1, 1]
    assert d["overlapping_extra"] == 0


def test_nms_only_for_overlap():
    data = [dict(ppe=[box(), box(10)], expected=1), dict(ppe=[box(), box(120)], expected=1)]
    assert a.evaluate(data, "ppe")["overlapping_extra"] == 1
    assert a.evaluate(data, "ppe", overlap=0.45)["extra"] == 1
    assert len(data[0]["ppe"]) == 2


def test_lost_recall():
    rows = [dict(expected=1, ppe=[box(score=0.55)])]
    assert a.evaluate(rows, "ppe", 0.5)["missed"] == 0
    assert a.evaluate(rows, "ppe", 0.6)["missed"] == 1


def test_filter_without_id():
    r = dict(box(), class_name="Person")
    assert a.people([r], True) == []
    assert len(a.people([r, dict(r, class_name="helmet")])) == 1


def model():
    m = Mock()
    m.names = {0: "helmet", 2: "vest", 5: "Person", 6: "no_helmet", 11: "no_vest"}
    m.predict.return_value = m.track.return_value = [
        SimpleNamespace(boxes=None, orig_shape=(240, 320))
    ]
    return m


def test_same_frames():
    p, g = model(), model()
    g.names = {0: "person"}
    im = np.zeros((240, 320, 3), np.uint8)
    r = a.compare([(im, dict(expected=0, phase="EMPTY", tracked=[]))], p, g)
    assert g.predict.call_args.args[0] is im and p.predict.call_args.args[0] is im
    assert g.predict.call_args.kwargs["classes"] == [0]
    assert p.predict.call_args.kwargs["classes"] == [5, 0, 6, 2, 11]
    assert not r["all_phases_observed"]


def test_capture_and_compare(monkeypatch):
    m = model()
    slot = Mock()
    time = iter(i / 4 for i in range(145))
    slot.get.side_effect = lambda: (np.zeros((240, 320, 3), np.uint8), next(time))
    monkeypatch.setattr(a, "Latest", lambda: slot)
    monkeypatch.setattr(a.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(a.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(a, "read_key", lambda: 255)
    frames = a.capture(m)
    assert slot.stop and not frames[0][0].any()
    r = a.compare(frames, m)
    assert r["phase_samples"] == {"LEFT": 20, "RIGHT": 20, "EMPTY": 24, "CENTER": 20}
    assert "coco" not in r["counts"]
    assert r["counts"]["tracked"]["conf_0.50"]["missed"] == 60


def test_camera_contract_and_no_boxes(tmp_path):
    from src import ppe_audit

    model = SimpleNamespace(
        names={0: "helmet", 2: "vest", 5: "person", 6: "no_helmet", 11: "no_vest"},
        predict=lambda *a, **kw: [SimpleNamespace(boxes=None, orig_shape=(480, 640))],
    )
    frames = [
        (None, dict(expected=expected, phase=label, tracked=[]))
        for _, label, expected in ppe_audit.PLAN
        if expected is not None
    ]
    folder = tmp_path / "audit101_one"
    folder.mkdir()
    path = folder / "audit.json"
    for n, status in [(2, "incomplete"), (4, "available")]:
        raw = ppe_audit.compare(frames[:n], model)
        path.write_text(json.dumps(raw), encoding="utf-8")
        info = latest_check(tmp_path)
        assert info["status"] == status
        assert info["counts"]["ppe"]["conf_0.50"]["missed"] == min(n, 3)
        assert "samples" not in info and "xyxy" not in json.dumps(info)
