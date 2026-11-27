
import cv2
import time
import logging

from camera import VideoCaptureEngine

from metrics import (
    get_frame_info,
    PerformanceMonitor
)

from display import (
    draw_text,
    show_frame,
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

    try:
        logger.info("Starting VisionOps AI")

        camera = VideoCaptureEngine(source=0)

        logger.info("Camera connected successfully")

        monitor = PerformanceMonitor()

        while True:
            ret, frame = camera.read()

            if not ret:
                logger.error("Could not read frame")
                return 1

            processing_start = time.perf_counter()

            width, height, channels = get_frame_info(frame)

            fps = monitor.update_fps()

            draw_text(
                frame,
                f"Resolution: {width}x{height}",
                (10, 30)
            )

            draw_text(
                frame,
                f"Channels: {channels}",
                (10, 60)
            )

            draw_text(
                frame,
                f"FPS: {fps:.2f}",
                (10, 90)
            )

            processing_end = time.perf_counter()

            latency = monitor.update_latency(
                processing_start,
                processing_end
            )

            draw_text(
                frame,
                f"Latency: {latency:.2f} ms",
                (10, 120)
            )

            show_frame(frame)

            if should_exit():
                logger.info("Exit requested by user")
                break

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
