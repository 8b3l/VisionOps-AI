from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from src.perf_lab import stats, Latest, measure, capture


def test_percentile():
    assert stats([1, 2, 3, 4, 5])["p95_ms"] == 4.8


def test_throughput():
    assert stats([10, 30])["fps"] == 50


def test_latest():
    slot = Latest()
    for frame in range(5):
        slot.put(frame)
    assert slot.get()[0] == 4
    assert slot.dropped == 4


def test_consumed():
    slot = Latest()
    slot.put(1)
    slot.get()
    slot.put(2)
    assert slot.dropped == 0


def test_error():
    slot = Latest()
    slot.error = RuntimeError("Camera")
    with pytest.raises(RuntimeError):
        slot.get()


def test_bad_frame():
    with pytest.raises(RuntimeError):
        capture(Mock(read=Mock(return_value=(False, None))))


def test_warmup():
    model = Mock()
    model.predict.return_value = [SimpleNamespace(boxes=[1])]
    result = measure(model, [1, 2, 3])
    assert model.predict.call_count == 19
    assert result["samples"] == 9


def test_same_frames():
    model = Mock()
    model.predict.return_value = [SimpleNamespace(boxes=[])]
    measure(model, [3, 4], 2)
    assert [c.args[0] for c in model.predict.call_args_list[-4:]] == [3,4,3,4]
