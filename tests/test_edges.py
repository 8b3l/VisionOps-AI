
import numpy as np
import pytest

from src.preprocessing import (
    detect_edges,
    binary_threshold,
    apply_processing_mode
)


def test_canny_empty_image():
    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    result = detect_edges(frame)

    assert result.shape == (100, 100)
    assert np.count_nonzero(result) == 0


def test_canny_detects_rectangle():
    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    frame[25:75, 25:75] = 255

    result = detect_edges(frame)

    assert result.shape == (100, 100)
    assert np.count_nonzero(result) > 0
    assert set(np.unique(result)).issubset({0, 255})


def test_binary_threshold_values():
    gray_values = np.array(
        [[0, 50, 127, 128, 200, 255]],
        dtype=np.uint8
    )

    frame = np.repeat(
        gray_values[:, :, None],
        3,
        axis=2
    )

    result = binary_threshold(
        frame,
        threshold=127
    )

    expected = np.array(
        [[0, 0, 0, 255, 255, 255]],
        dtype=np.uint8
    )

    assert np.array_equal(result, expected)


def test_invalid_thresholds():
    frame = np.zeros(
        (20, 20, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):
        detect_edges(frame, 200, 50)

    with pytest.raises(ValueError):
        binary_threshold(frame, 300)


def test_canny_mode():
    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    frame[25:75, 25:75] = 255

    result = apply_processing_mode(frame, "canny")

    assert np.array_equal(
        result,
        detect_edges(frame)
    )


def test_threshold_mode():
    frame = np.full(
        (100, 100, 3),
        200,
        dtype=np.uint8
    )

    result = apply_processing_mode(
        frame,
        "threshold"
    )

    assert result.shape == (100, 100)
    assert np.all(result == 255)
