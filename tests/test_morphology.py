
import numpy as np
import pytest

from src.preprocessing import (
    apply_morphology,
    apply_processing_mode
)


def test_erosion():
    mask = np.zeros((15, 15), dtype=np.uint8)
    mask[4:11, 4:11] = 255

    result = apply_morphology(mask, "erosion")

    assert np.count_nonzero(mask) == 49
    assert np.count_nonzero(result) == 25


def test_dilation():
    mask = np.zeros((15, 15), dtype=np.uint8)
    mask[4:11, 4:11] = 255

    result = apply_morphology(mask, "dilation")

    assert np.count_nonzero(result) == 81


def test_opening_removes_noise():
    mask = np.zeros((20, 20), dtype=np.uint8)

    mask[5:15, 5:15] = 255
    mask[2, 2] = 255

    result = apply_morphology(mask, "opening")

    assert result[2, 2] == 0
    assert np.count_nonzero(result) == 100


def test_closing_fills_hole():
    mask = np.zeros((20, 20), dtype=np.uint8)

    mask[5:15, 5:15] = 255
    mask[10, 10] = 0

    result = apply_morphology(mask, "closing")

    assert result[10, 10] == 255
    assert np.count_nonzero(result) == 100


def test_invalid_kernel():
    mask = np.zeros((10, 10), dtype=np.uint8)

    for size in (0, -3, 4):
        with pytest.raises(ValueError):
            apply_morphology(
                mask,
                "erosion",
                kernel_size=size
            )


def test_invalid_operation():
    mask = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_morphology(mask, "invalid")


def test_morphology_modes():
    frame = np.zeros((30, 30, 3), dtype=np.uint8)
    frame[10:20, 10:20] = 255

    for mode in (
        "erosion",
        "dilation",
        "opening",
        "closing"
    ):
        result = apply_processing_mode(frame, mode)

        assert result.shape == (30, 30)
        assert set(np.unique(result)).issubset({0, 255})


def test_original_mask_unchanged():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255

    original = mask.copy()

    apply_morphology(mask, "erosion")

    assert np.array_equal(mask, original)
