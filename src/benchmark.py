
import time
import numpy as np

from .camera import VideoCaptureEngine
from .pipeline import process_frame, PROCESSING_MODES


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

    if not frames:
        raise ValueError("No benchmark frames available")

    measurements = []

    # Warm-up
    for i in range(WARMUP_ITERATIONS):

        frame = frames[i % len(frames)]

        process_frame(frame, mode)

    # Actual measurements
    for _ in range(REPEATS):

        for frame in frames:

            start = time.perf_counter()

            result = process_frame(frame, mode)

            end = time.perf_counter()

            latency_ms = (end - start) * 1000

            measurements.append(latency_ms)

            del result

    values = np.array(measurements)

    mean_latency = float(np.mean(values))

    return {
        "mode": mode,
        "samples": len(values),
        "mean": mean_latency,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "std": float(np.std(values)),
        "estimated_fps": (
            1000 / mean_latency if mean_latency > 0
            else 0
        )
    }


def print_report(results):

    print("\nVisionOps AI - Pipeline Benchmark")
    print("All latency values are in milliseconds\n")

    print(
        f"{'Mode':<14}"
        f"{'Samples':>8}"
        f"{'Mean':>10}"
        f"{'P50':>10}"
        f"{'P95':>10}"
        f"{'P99':>10}"
        f"{'Max':>10}"
        f"{'Std':>10}"
    )

    print("-" * 82)

    for row in results:

        print(
            f"{row['mode']:<14}"
            f"{row['samples']:>8}"
            f"{row['mean']:>10.4f}"
            f"{row['p50']:>10.4f}"
            f"{row['p95']:>10.4f}"
            f"{row['p99']:>10.4f}"
            f"{row['max']:>10.4f}"
            f"{row['std']:>10.4f}"
        )

    slowest = max(results, key=lambda row: row["mean"])
    fastest = min(results, key=lambda row: row["mean"])

    print("\nBenchmark Summary")

    print(
        f"Total measurements: "
        f"{sum(row['samples'] for row in results)}"
    )

    print(
        f"Fastest mode: {fastest['mode']} "
        f"({fastest['mean']:.4f} ms)"
    )

    print(
        f"Slowest mode: {slowest['mode']} "
        f"({slowest['mean']:.4f} ms)"
    )

    print("\n30 FPS processing budget: 33.33 ms")
    print("60 FPS processing budget: 16.67 ms")

    print(
        "\nNote: This benchmark excludes camera capture, "
        "drawing, window display and model inference."
    )


def main():

    print("Capturing benchmark frames...")

    frames = capture_frames(FRAME_COUNT)

    print(f"Captured {len(frames)} frames")
    print(f"Input shape: {frames[0].shape}")

    results = []

    for mode in PROCESSING_MODES:

        print(f"Benchmarking: {mode}")

        result = benchmark_mode(mode, frames)

        results.append(result)

    print_report(results)


if __name__ == "__main__":
    main()
