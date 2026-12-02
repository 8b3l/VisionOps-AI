
import numpy as np
import pytest

from src.object_analysis import (
    analyze_objects,
    draw_objects
)


def test_empty_mask():

    mask = np.zeros((100, 100), dtype=np.uint8)

    objects = analyze_objects(mask)

    assert len(objects) == 0


def test_rectangle_geometry():

    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[20:60, 30:80] = 255

    objects = analyze_objects(mask)

    assert len(objects) == 1

    obj = objects[0]

    assert obj["bbox"] == (30, 20, 50, 40)
    assert obj["area"] == pytest.approx(1911.0)
    assert obj["perimeter"] == pytest.approx(176.0)
    assert obj["centroid"] == (54, 39)


def test_minimum_area_filter():

    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[20:60, 20:60] = 255
    mask[80:82, 80:82] = 255

    objects = analyze_objects(mask, min_area=500)

    assert len(objects) == 1


def test_external_contours():

    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[20:80, 20:80] = 255
    mask[40:60, 40:60] = 0

    objects = analyze_objects(mask)

    assert len(objects) == 1


def test_multiple_objects():

    mask = np.zeros((150, 150), dtype=np.uint8)

    mask[10:40, 10:40] = 255
    mask[60:90, 60:90] = 255
    mask[110:140, 110:140] = 255

    objects = analyze_objects(mask)

    assert len(objects) == 3


def test_zero_area_centroid():

    mask = np.zeros((20, 20), dtype=np.uint8)

    mask[10, 5:15] = 255

    objects = analyze_objects(mask, min_area=0)

    assert len(objects) == 1
    assert objects[0]["area"] == 0
    assert objects[0]["centroid"] is None


def test_draw_objects_preserves_frame():

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:60, 20:60] = 255

    objects = analyze_objects(mask)

    result = draw_objects(frame, objects)

    assert result.shape == frame.shape
    assert np.all(frame == 0)
    assert np.count_nonzero(result) > 0


def test_invalid_minimum_area():

    mask = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        analyze_objects(mask, min_area=-1)
