import cv2


class VideoCaptureEngine:

    def __init__(self, source=0):
        self.source = source
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                f"Could not open video source: {self.source}"
            )

    def is_opened(self):
        return self.cap.isOpened()

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()