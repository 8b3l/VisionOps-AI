from unittest.mock import Mock
from types import SimpleNamespace
import numpy as np
import pytest
from src import fast_zones as f


def test_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        f.weights(root=tmp_path)


def test_select_export(tmp_path):
    for tag in ("perf_01", "perf_02"):
        path = tmp_path / tag / "yolo11n.onnx"
        path.parent.mkdir()
        path.touch()
    assert f.weights(root=tmp_path) == path


def test_ms():
    assert f.latency([1, 2, 3])["p50_ms"] == 2
    assert "fps" not in f.latency([3])


@pytest.mark.parametrize("mode", ["serial", "latest"])
def test_loop(monkeypatch, tmp_path, mode):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cam = Mock()
    cam.read.return_value = True, frame
    monkeypatch.setattr(f, "VideoCaptureEngine", lambda source: cam)
    monkeypatch.setattr(f.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(f.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(f, "read_key", lambda: 255)
    if mode == "latest":
        monkeypatch.setattr(f.Latest, "run", lambda self: None)
        monkeypatch.setattr(f.Latest, "get", lambda self: (frame, f.time.perf_counter()))
    model = Mock()
    model.track.return_value = [SimpleNamespace(orig_shape=(480,640), boxes=None, plot=frame.copy)]
    result = f.run(model, mode, 0.000001, tmp_path)
    assert result["frames"] == 1 and model.track.call_count == 31
    assert model.track.call_args.kwargs["persist"]
    assert result["alerts"] == 0
    if mode == "serial":
        cam.release.assert_called_once()
