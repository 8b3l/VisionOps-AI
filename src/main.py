
import cv2
import time
import logging

from camera import VideoCaptureEngine
from metrics import get_frame_info, PerformanceMonitor
from preprocessing import apply_processing_mode

from display import (
    prepare_display,
    draw_text,
    show_frame,
    read_key,
    should_exit
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger("VisionOps")


def main():
    camera = None
    mode = "original"

    modes = {
    ord("1"): "original",
    ord("2"): "grayscale",
    ord("3"): "hsv_value",
    ord("4"): "resize",
    ord("5"): "blur",
    ord("6"): "canny",
    ord("7"): "threshold",
    ord("8"): "roi"
    }
 
    try:
        logger.info(
     "Controls: 1=Original, 2=Gray, "
     "3=HSV Value, 4=Resize, 5=Blur, "
     "6=Canny, 7=Threshold, 8=ROI"
     )

        camera = VideoCaptureEngine(source=0)

        logger.info("Camera connected successfully")
        logger.info(
            "Controls: 1=Original, 2=Gray, "
            "3=HSV Value, 4=Resize, 5=Blur, "
            "6=Canny, 7=Threshold"
        )

        monitor = PerformanceMonitor()

        while True:
            ret, frame = camera.read()

            if not ret:
                logger.error("Could not read frame")
                return 1

            processing_start = time.perf_counter()

            width, height, channels = get_frame_info(frame)

            preprocess_start = time.perf_counter()

            processed_frame = apply_processing_mode(
                frame,
                mode
            )

            preprocess_end = time.perf_counter()

            preprocess_ms = (
                preprocess_end - preprocess_start
            ) * 1000

            output_height, output_width = (
                processed_frame.shape[:2]
            )

            output_channels = (
                1 if processed_frame.ndim == 2
                else processed_frame.shape[2]
            )

            display_frame = prepare_display(
                processed_frame
            )

            if (output_width, output_height) != (width, height):
                display_frame = cv2.resize(
                    display_frame,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST
                )

            fps = monitor.update_fps()

            draw_text(
                display_frame,
                f"Input: {width}x{height}",
                (10, 30)
            )

            draw_text(
                display_frame,
                f"Output: {output_width}x{output_height}",
                (10, 60)
            )

            draw_text(
                display_frame,
                f"Channels: {channels} -> {output_channels}",
                (10, 90)
            )

            draw_text(
                display_frame,
                f"FPS: {fps:.2f}",
                (10, 120)
            )

            draw_text(
                display_frame,
                f"Preprocess: {preprocess_ms:.2f} ms",
                (10, 180)
            )

            draw_text(
                display_frame,
                f"Mode: {mode}",
                (10, 210)
            )

            processing_end = time.perf_counter()

            latency = monitor.update_latency(
                processing_start,
                processing_end
            )

            draw_text(
                display_frame,
                f"Latency: {latency:.2f} ms",
                (10, 150)
            )

            show_frame(display_frame)

            key = read_key()

            if should_exit(key):
                logger.info("Exit requested by user")
                break

            if key in modes:
                new_mode = modes[key]

                if new_mode != mode:
                    mode = new_mode

                    logger.info(
                        "Processing mode changed to %s",
                        mode
                    )

        return 0

    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        return 130

    except Exception:
        logger.exception("Application failed")
        return 1

    finally:
        if camera is not None:
            camera.release()
            logger.info("Camera released")

        cv2.destroyAllWindows()

        logger.info("Application stopped")


if __name__ == "__main__":
    raise SystemExit(main())
