"""Run from the project root with python -m src.yolo_live."""
import time
import cv2
from ultralytics import YOLO
from .camera import VideoCaptureEngine
from .metrics import PerformanceMonitor
from .display import draw_text, read_key, should_exit
from .detection_results import frame_report, save_report


def main():
    model = YOLO("yolo11n.pt")
    camera = VideoCaptureEngine(source=0)
    try:
        monitor = PerformanceMonitor()
        frame_id = 0
        people_only = False
        conf = 0.50
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            frame_id += 1
            start = time.perf_counter()
            result = model.predict(
                source=frame, device="cpu", imgsz=320, conf=conf,
                iou=0.45, agnostic_nms=False,
                classes=[0] if people_only else None, verbose=False
            )[0]
            predict_ms = (time.perf_counter() - start) * 1000
            report = frame_report(result, frame_id)
            mode = "person" if people_only else "all"
            report.update(mode=mode, conf_threshold=conf, iou_threshold=0.45,
                          prediction_ms=predict_ms,
                          inference_ms=float(result.speed["inference"]))
            view = result.plot()
            lines = [
                f"{mode} | conf {conf:.2f} | objects {report['count']}",
                f"FPS {monitor.update_fps():.1f} | predict {predict_ms:.1f} ms",
                f"Inference {report['inference_ms']:.1f} ms",
                "  ".join(f"{k} {v}" for k, v in report["counts"].items()) or "No detections",
            ]
            for index, line in enumerate(lines, 1):
                draw_text(view, line, (10, 30 * index))
            cv2.imshow("VisionOps | P person  A all  +/- conf  J JSON  Esc exit", view)
            key = read_key()
            if should_exit(key):
                break
            if key in (ord("p"), ord("P")):
                people_only = True
            elif key in (ord("a"), ord("A")):
                people_only = False
            elif key in (ord("+"), ord("=")):
                conf = min(0.95, round(conf + 0.05, 2))
            elif key == ord("-"):
                conf = max(0.05, round(conf - 0.05, 2))
            elif key in (ord("j"), ord("J")):
                print("Saved", save_report(report))
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
