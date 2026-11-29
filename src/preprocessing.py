
import cv2


def to_grayscale(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def to_rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def to_hsv(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def resize_frame(frame, width, height):
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")

    original_height, original_width = frame.shape[:2]

    if width <= original_width and height <= original_height:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR

    return cv2.resize(
        frame,
        (width, height),
        interpolation=interpolation
    )


def gaussian_blur(frame, kernel_size=9):
    return cv2.GaussianBlur(
        frame,
        (kernel_size, kernel_size),
        0
    )


def detect_edges(frame, low_threshold=50, high_threshold=150):

    if not 0 <= low_threshold < high_threshold:
        raise ValueError("Invalid Canny thresholds")

    gray = to_grayscale(frame)

    blurred = gaussian_blur(gray, kernel_size=5)

    edges = cv2.Canny(
        blurred,
        low_threshold,
        high_threshold
    )

    return edges


def binary_threshold(frame, threshold=127):

    if not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255")

    gray = to_grayscale(frame)

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return binary


def apply_color_mode(frame, mode):

    if mode == "original":
        return frame

    elif mode == "grayscale":
        return to_grayscale(frame)

    elif mode == "hsv_value":
        hsv = to_hsv(frame)
        return hsv[:, :, 2]

    else:
        raise ValueError(f"Unsupported color mode: {mode}")



def crop_roi(frame, x1, y1, x2, y2):
    height, width = frame.shape[:2]

    if not (0 <= x1 < x2 <= width):
        raise ValueError("Invalid ROI horizontal coordinates")

    if not (0 <= y1 < y2 <= height):
        raise ValueError("Invalid ROI vertical coordinates")

    return frame[y1:y2, x1:x2].copy()


def center_roi(frame):
    height, width = frame.shape[:2]

    x1 = width // 4
    y1 = height // 4

    x2 = width - x1
    y2 = height - y1

    return crop_roi(frame, x1, y1, x2, y2)




def apply_processing_mode(frame, mode):

    if mode == "resize":
        height, width = frame.shape[:2]

        return resize_frame(
            frame,
            max(1, width // 2),
            max(1, height // 2)
        )

    elif mode == "blur":
        return gaussian_blur(frame)

    elif mode == "canny":
        return detect_edges(frame)

    elif mode == "threshold":
        return binary_threshold(frame)

    elif mode == "roi":
        return center_roi(frame)

    return apply_color_mode(frame, mode)
