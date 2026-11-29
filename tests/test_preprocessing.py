
import numpy as np
import pytest

from src.preprocessing import (
    to_grayscale,
    to_rgb,
    to_hsv,
    apply_color_mode
)

from src.display import prepare_display


def test_grayscale_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    gray = to_grayscale(frame)

    assert gray.shape == (480, 640)
    assert gray.ndim == 2


def test_bgr_to_rgb():
    frame = np.array([[[0, 0, 255]]], dtype=np.uint8)

    rgb = to_rgb(frame)

    assert rgb[0, 0].tolist() == [255, 0, 0]


def test_bgr_to_hsv():
    frame = np.array([[[0, 0, 255]]], dtype=np.uint8)

    hsv = to_hsv(frame)

    assert hsv[0, 0].tolist() == [0, 255, 255]


def test_hsv_value():
    frame = np.array([[[50, 100, 200]]], dtype=np.uint8)

    result = apply_color_mode(frame, "hsv_value")

    assert result.shape == (1, 1)
    assert result[0, 0] == 200


def test_display_copy():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    display_frame = prepare_display(frame)
    display_frame[0, 0] = [255, 255, 255]

    assert frame[0, 0].tolist() == [0, 0, 0]


def test_invalid_color_mode():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_color_mode(frame, "invalid")
