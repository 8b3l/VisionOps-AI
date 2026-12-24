
import cv2
import time
import logging

from ultralytics import YOLO

from .camera import VideoCaptureEngine
from .metrics import PerformanceMonitor
from .display import draw_text, read_key, should_exit


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("VisionOps.YOLO")

MODEL_PATH = "yolo11n.pt"
DEVICE = "cpu"
IMAGE_SIZE = 640
CONFIDENCE = 0.50


def main():

    camera = None

    try:

        logger.info("Loading YOLO model")

        model = YOLO(MODEL_PATH)

        logger.info("Model loaded successfully")

        camera = VideoCaptureEngine(source=0)

        monitor = PerformanceMonitor()

        logger.info("Starting object detection")

        while True:

            ret, frame = camera.read()

            if not ret:
                logger.error("Could not read frame")
                return 1

            prediction_start = time.perf_counter()

            results = model.predict(
                source=frame,
                device=DEVICE,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                verbose=False
            )

            prediction_end = time.perf_counter()

            prediction_ms = (
                prediction_end - prediction_start
            ) * 1000

            result = results[0]

            objects_count = len(result.boxes)

            inference_ms = result.speed["inference"]

            display_frame = result.plot()

            fps = monitor.update_fps()

            lines = [
                ("Model: YOLO11n", 30),
                (f"Device: {DEVICE}", 60),
                (f"FPS: {fps:.2f}", 90),
                (f"Inference: {inference_ms:.2f} ms", 120),
                (f"Prediction: {prediction_ms:.2f} ms", 150),
                (f"Objects: {objects_count}", 180),
                (f"Confidence: {CONFIDENCE:.2f}", 210)
            ]

            for text, y in lines:

                draw_text(
                    display_frame,
                    text,
                    (10, y)
                )

            cv2.imshow(
                "VisionOps AI - YOLO Detection",
                display_frame
            )

            key = read_key()

            if should_exit(key):

                logger.info("Exit requested by user")

                break

        return 0

    except KeyboardInterrupt:

        logger.info("Application interrupted")

        return 130

    except Exception:

        logger.exception("YOLO detection failed")

        return 1

    finally:

        if camera is not None:
            camera.release()

        cv2.destroyAllWindows()

        logger.info("Application stopped")


if __name__ == "__main__":
    raise SystemExit(main())
