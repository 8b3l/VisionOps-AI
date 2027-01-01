# YOLO11n CPU detection benchmark

Intel Core Ultra 7 155H, Ultralytics 8.4.251, Python 3.13.1. The same 40 webcam frames at 640 × 480 were processed three times per runtime after ten warm-up calls. Input size 320 × 320, batch 1, person class only, confidence 0.50, NMS IoU 0.45.

| CPU runtime | Mean ms | P50 ms | P95 ms | Predictions/s |
|---|---:|---:|---:|---:|
| PyTorch | 19.130 | 18.591 | 25.041 | 52.27 |
| ONNX Runtime | 8.426 | 8.272 | 9.826 | 118.68 |
| OpenVINO | 11.627 | 11.396 | 14.271 | 86.01 |

ONNX Runtime reduced mean prediction latency by 55.95% versus PyTorch on this sample. All calls returned one person. This comparison measures prediction only. It cannot establish accuracy, tracking quality or live camera throughput.

## Live test

Run `python -m src.fast_zones compare` from the project root after exporting with `python -m src.perf_lab compare`. The default model is the newest matching ONNX export by timestamped directory name. Use `--model yolo11n.pt` for a separate PyTorch comparison.

Repeat the same movements for both 20-second intervals. Each starts after 30 warm-up frames. Tracking and alerts operate during warm-up. Only timing and skipped-frame metrics exclude warm-up. Live tracking uses confidence 0.10. Output goes to `outputs/live_*/live_comparison.json`. Read-to-plot time starts after the camera read and ends before imshow. It excludes camera buffering and physical display latency. Skipped counts only overwritten pending frames. Live scenes may differ.

Use `python -m src.fast_zones latest` or `python -m src.fast_zones serial` for continuous use. Esc exits, J saves a report and R resets counters. Continuous latency summaries use up to the last 10,000 timed frames.
