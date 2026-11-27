
import numpy as np
import pytest

from types import SimpleNamespace

from src import metrics

from src.metrics import (
    get_frame_info,
    calculate_fps,
    calculate_latency,
    PerformanceMonitor
)


def test_get_frame_info():
    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    width, height, channels = get_frame_info(frame)

    assert width == 640
    assert height == 480
    assert channels == 3


def test_calculate_fps():
    result = calculate_fps(60, 2)

    assert result == 30.0


def test_calculate_fps_invalid_time():
    assert calculate_fps(60, 0) == 0.0
    assert calculate_fps(60, -1) == 0.0


def test_calculate_latency():
    result = calculate_latency(10.0, 10.05)

    assert result == pytest.approx(50.0)


def test_monitor_initial_state():
    monitor = PerformanceMonitor()

    assert monitor.frame_count == 0
    assert monitor.fps == 0.0
    assert monitor.latency_ms == 0.0


def test_independent_monitors():
    monitor1 = PerformanceMonitor()
    monitor2 = PerformanceMonitor()

    monitor1.frame_count = 20

    assert monitor1.frame_count == 20
    assert monitor2.frame_count == 0


def test_monitor_update_fps(monkeypatch):
    timestamps = iter([100.0, 100.5, 101.0, 101.5])

    fake_clock = SimpleNamespace(
        perf_counter=lambda: next(timestamps)
    )

    monkeypatch.setattr(metrics, "time", fake_clock)

    monitor = PerformanceMonitor()

    assert monitor.update_fps() == 0.0
    assert monitor.update_fps() == 2.0
    assert monitor.frame_count == 0

    assert monitor.update_fps() == 2.0
    assert monitor.frame_count == 1


def test_monitor_update_latency():
    monitor = PerformanceMonitor()

    result = monitor.update_latency(5.0, 5.1)

    assert result == pytest.approx(100.0)
    assert monitor.latency_ms == pytest.approx(100.0)
