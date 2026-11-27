
import time


def get_frame_info(frame):
    height, width = frame.shape[:2]
    channels = frame.shape[2]

    return width, height, channels


def calculate_fps(frame_count, elapsed_time):
    if elapsed_time <= 0:
        return 0.0

    return frame_count / elapsed_time


def calculate_latency(start_time, end_time):
    return (end_time - start_time) * 1000


class PerformanceMonitor:

    def __init__(self):
        self.start_time = time.perf_counter()
        self.frame_count = 0
        self.fps = 0.0
        self.latency_ms = 0.0

    def update_fps(self):
        self.frame_count += 1

        current_time = time.perf_counter()
        elapsed_time = current_time - self.start_time

        if elapsed_time >= 1.0:
            self.fps = calculate_fps(
                self.frame_count,
                elapsed_time
            )

            self.frame_count = 0
            self.start_time = current_time

        return self.fps

    def update_latency(self, start_time, end_time):
        self.latency_ms = calculate_latency(
            start_time,
            end_time
        )

        return self.latency_ms
