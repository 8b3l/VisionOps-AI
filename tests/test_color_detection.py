
import cv2
import numpy as np
import pytest

from src.preprocessing import (
    color_mask,
    apply_morphology
)

from src.object_analysis import analyze_objects


@pytest.mark.parametrize(
    "color, expected",
    [
        ("red", [255, 0, 0]),
        ("green", [0, 255, 0]),
        ("blue", [0, 0, 255])
    ]
)
def test_color_detection(color, expected):

    frame = np.array(
        [[
            [0, 0, 255],
            [0, 255, 0],
            [255, 0, 0]
        ]],
        dtype=np.uint8
    )

    mask = color_mask(frame, color)

    assert mask.shape == (1, 3)
    assert mask[0].tolist() == expected


def test_red_hue_wraparound():

    hsv = np.array(
        [[
            [5, 255, 255],
            [175, 255, 255],
            [60, 255, 255]
        ]],
        dtype=np.uint8
    )

    frame = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )

    mask = color_mask(frame, "red")

    assert mask[0].tolist() == [255, 255, 0]


def test_low_saturation_and_value():

    frame = np.array(
        [[
            [200, 200, 200],
            [0, 0, 30],
            [0, 0, 255]
        ]],
        dtype=np.uint8
    )

    mask = color_mask(frame, "red")

    assert mask[0].tolist() == [0, 0, 255]


def test_invalid_color():

    frame = np.zeros(
        (10, 10, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):
        color_mask(frame, "invalid")


def test_count_red_objects():

    frame = np.zeros(
        (160, 160, 3),
        dtype=np.uint8
    )

    frame[10:50, 10:50] = [0, 0, 255]

    frame[60:100, 60:100] = [0, 0, 255]

    frame[110:150, 110:150] = [255, 0, 0]

    mask = color_mask(frame, "red")

    mask = apply_morphology(
        mask,
        "opening",
        kernel_size=5
    )

    mask = apply_morphology(
        mask,
        "closing",
        kernel_size=5
    )

    objects = analyze_objects(
        mask,
        min_area=500
    )

    assert len(objects) == 2


def test_color_mask_preserves_frame():

    frame = np.full(
        (20, 20, 3),
        (0, 0, 255),
        dtype=np.uint8
    )

    original = frame.copy()

    mask = color_mask(frame, "red")

    assert np.all(mask == 255)
    assert np.array_equal(frame, original)
