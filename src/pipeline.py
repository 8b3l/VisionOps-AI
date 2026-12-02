
from .preprocessing import (
    apply_processing_mode,
    binary_threshold,
    apply_morphology,
    color_mask
)

from .object_analysis import analyze_objects


ANALYSIS_MODES = (
    "contours",
    "red",
    "green",
    "blue"
)

PROCESSING_MODES = (
    "original",
    "grayscale",
    "hsv_value",
    "resize",
    "blur",
    "canny",
    "threshold",
    "roi",
    "erosion",
    "dilation",
    "opening",
    "closing",
    *ANALYSIS_MODES
)


def process_frame(frame, mode, min_area=500):

    if mode not in PROCESSING_MODES:
        raise ValueError(f"Unsupported mode: {mode}")

    if mode not in ANALYSIS_MODES:
        processed_frame = apply_processing_mode(
            frame,
            mode
        )

        return processed_frame, []

    if mode == "contours":
        mask = binary_threshold(frame)
    else:
        mask = color_mask(frame, mode)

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
        min_area=min_area
    )

    return mask, objects
