
import cv2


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


def should_exit():
    key = cv2.waitKey(1) & 0xFF

    return key in (ord("q"), ord("Q"), 27)
