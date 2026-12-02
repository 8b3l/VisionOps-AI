
import cv2
import time
import logging

from .camera import VideoCaptureEngine
from .metrics import get_frame_info, PerformanceMonitor
from .pipeline import process_frame, ANALYSIS_MODES
from .object_analysis import draw_objects

from .display import (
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
        ord("8"): "roi",
        ord("9"): "contours",
        ord("e"): "erosion",
        ord("d"): "dilation",
        ord("o"): "opening",
        ord("c"): "closing",
        ord("r"): "red",
        ord("g"): "green",
        ord("b"): "blue"
    }

    try:
        logger.info("Starting VisionOps AI")

        camera = VideoCaptureEngine(source=0)

        logger.info("Camera connected successfully")

        logger.info(
            "Controls: 1-8=Preprocessing, "
            "9=Contours, E=Erosion, D=Dilation, "
            "O=Opening, C=Closing, "
            "R=Red, G=Green, B=Blue"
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

            processed_frame, objects = process_frame(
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

            if mode in ANALYSIS_MODES:
                display_frame = draw_objects(frame, objects)
            else:
                display_frame = prepare_display(processed_frame)

            if (output_width, output_height) != (width, height):

                display_frame = cv2.resize(
                    display_frame,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST
                )

            fps = monitor.update_fps()

            lines = [
                (f"Input: {width}x{height}", 30),
                (f"Output: {output_width}x{output_height}", 60),
                (f"Channels: {channels} -> {output_channels}", 90),
                (f"FPS: {fps:.2f}", 120),
                (f"Pipeline: {preprocess_ms:.2f} ms", 180),
                (f"Mode: {mode}", 210)
            ]

            if mode in ANALYSIS_MODES:
                lines.append(
                    (f"Objects: {len(objects)}", 240)
                )

            for text, y in lines:
                draw_text(display_frame, text, (10, y))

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

            key = ord(chr(key).lower())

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
