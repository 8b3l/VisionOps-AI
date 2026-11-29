
import cv2


def prepare_display(frame):

    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    return frame.copy()


def draw_text(frame, text, position):
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )


def show_frame(frame):
    cv2.imshow("VisionOps AI", frame)


def read_key():
    return cv2.waitKey(1) & 0xFF


def should_exit(key):
    return key in (ord("q"), ord("Q"), 27)
