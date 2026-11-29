
import numpy as np
import pytest

from src.preprocessing import (
    resize_frame,
    gaussian_blur,
    apply_processing_mode
)


def test_resize_shape():
    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    result = resize_frame(frame, 320, 240)

    assert result.shape == (240, 320, 3)


def test_invalid_resize_dimensions():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        resize_frame(frame, 0, 10)


def test_blur_constant_image():
    frame = np.full(
        (20, 20, 3),
        100,
        dtype=np.uint8
    )

    result = gaussian_blur(frame)

    assert np.array_equal(result, frame)


def test_blur_reduces_pixel_intensity():
    frame = np.zeros((21, 21), dtype=np.uint8)

    frame[10, 10] = 255

    result = gaussian_blur(frame)

    assert 0 < result[10, 10] < 255
    assert result[10, 11] > 0

    assert frame[10, 10] == 255
    assert frame[10, 11] == 0


def test_resize_mode():
    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    result = apply_processing_mode(frame, "resize")

    assert result.shape == (240, 320, 3)


def test_blur_mode():
    frame = np.zeros((21, 21, 3), dtype=np.uint8)

    frame[10, 10] = [255, 255, 255]

    result = apply_processing_mode(frame, "blur")

    expected = gaussian_blur(frame)

    assert result.shape == frame.shape
    assert np.array_equal(result, expected)
