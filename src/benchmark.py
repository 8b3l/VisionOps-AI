
import time
import numpy as np

from camera import VideoCaptureEngine
from preprocessing import apply_processing_mode


MODES = (
    "original",
    "grayscale",
    "hsv_value",
    "resize",
    "blur",
    "canny",
    "threshold",
    "roi"
)

FRAME_COUNT = 30
WARMUP_ITERATIONS = 10
REPEATS = 5


def capture_frames(count):
    camera = VideoCaptureEngine(source=0)
    frames = []

    try:
        for _ in range(count):
            ret, frame = camera.read()

            if not ret:
                raise RuntimeError(
                    "Could not capture benchmark frame"
                )

            frames.append(frame.copy())

    finally:
        camera.release()

    return frames


def benchmark_mode(mode, frames):
    measurements = []

    # Warm-up
    for i in range(WARMUP_ITERATIONS):
        frame = frames[i % len(frames)]

        apply_processing_mode(frame, mode)

    # Actual measurements
    for _ in range(REPEATS):

        for frame in frames:
            start = time.perf_counter()

            result = apply_processing_mode(frame, mode)

            end = time.perf_counter()

            latency_ms = (end - start) * 1000

            measurements.append(latency_ms)

    values = np.array(measurements)

    return {
        "mode": mode,
        "samples": len(values),
        "mean": np.mean(values),
        "min": np.min(values),
        "max": np.max(values),
        "p50": np.percentile(values, 50),
        "p95": np.percentile(values, 95),
        "p99": np.percentile(values, 99)
    }


def print_report(results):
    print("\nVisionOps AI - Preprocessing Benchmark")
    print("All latency values are in milliseconds\n")

    print(
        f"{'Mode':<14}"
        f"{'Samples':>8}"
        f"{'Mean':>10}"
        f"{'Min':>10}"
        f"{'P50':>10}"
        f"{'P95':>10}"
        f"{'P99':>10}"
        f"{'Max':>10}"
    )

    print("-" * 82)

    for row in results:
        print(
            f"{row['mode']:<14}"
            f"{row['samples']:>8}"
            f"{row['mean']:>10.4f}"
            f"{row['min']:>10.4f}"
            f"{row['p50']:>10.4f}"
            f"{row['p95']:>10.4f}"
            f"{row['p99']:>10.4f}"
            f"{row['max']:>10.4f}"
        )


def main():
    print("Capturing benchmark frames...")

    frames = capture_frames(FRAME_COUNT)

    print(f"Captured {len(frames)} frames")
    print(f"Input shape: {frames[0].shape}")

    results = []

    for mode in MODES:
        print(f"Benchmarking: {mode}")

        result = benchmark_mode(mode, frames)

        results.append(result)

    print_report(results)


if __name__ == "__main__":
    main()
