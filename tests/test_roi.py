
import numpy as np
import pytest

from src.preprocessing import (
    crop_roi,
    center_roi,
    apply_processing_mode
)


def test_crop_roi_shape():
    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    result = crop_roi(
        frame,
        160, 120, 480, 360
    )

    assert result.shape == (240, 320, 3)


def test_crop_roi_content():
    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    frame[25:75, 25:75] = 255

    result = crop_roi(
        frame,
        25, 25, 75, 75
    )

    assert np.all(result == 255)


def test_roi_is_independent():
    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    result = center_roi(frame)

    result[:] = 255

    assert np.all(frame == 0)


def test_invalid_roi():
    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):
        crop_roi(frame, -10, 20, 80, 80)

    with pytest.raises(ValueError):
        crop_roi(frame, 20, 20, 150, 80)

    with pytest.raises(ValueError):
        crop_roi(frame, 80, 20, 40, 80)


def test_roi_mode():
    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    result = apply_processing_mode(frame, "roi")

    assert result.shape == (240, 320, 3)


def test_small_frame_roi():
    frame = np.zeros(
        (1, 1, 3),
        dtype=np.uint8
    )

    result = center_roi(frame)

    assert result.shape == (1, 1, 3)
