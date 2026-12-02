
import numpy as np
import pytest

from src.pipeline import process_frame


@pytest.mark.parametrize(
    "color, bgr",
    [
        ("red", (0, 0, 255)),
        ("green", (0, 255, 0)),
        ("blue", (255, 0, 0))
    ]
)
def test_color_pipeline(color, bgr):

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    frame[20:60, 20:60] = bgr

    mask, objects = process_frame(frame, color)

    assert mask.shape == (100, 100)
    assert len(objects) == 1
    assert objects[0]["bbox"] == (20, 20, 40, 40)


def test_original_pipeline():

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    result, objects = process_frame(frame, "original")

    assert np.array_equal(result, frame)
    assert objects == []


def test_contour_pipeline():

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    frame[20:60, 20:60] = 255

    original = frame.copy()

    mask, objects = process_frame(frame, "contours")

    assert mask.shape == (100, 100)
    assert len(objects) == 1
    assert np.array_equal(frame, original)


def test_invalid_pipeline_mode():

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        process_frame(frame, "invalid")
