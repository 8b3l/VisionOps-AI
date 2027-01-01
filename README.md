
# VisionOps AI

An end-to-end computer vision and real-time video analytics
platform focused on AI engineering, model optimization,
deployment, and production-oriented software development.

## Project Status

Under active development — Real-time detection, tracking and CPU benchmarking

## Implemented Features

- Real-time video capture
- Modular software architecture
- Object-oriented video capture engine
- Independent performance monitoring
- FPS and processing latency measurement
- Exception handling and resource cleanup
- Structured console logging
- Color space conversion (BGR, RGB, Grayscale, HSV)
- Image resizing and interpolation
- Gaussian blur and noise reduction
- Canny edge detection
- Binary thresholding
- Region of Interest (ROI) extraction
- Morphological operations: erosion, dilation, opening, and closing
- External contour detection and object analysis (area, perimeter, bounding box, and centroid)
- HSV-based red, green, and blue object detection with per-frame counts
- Shared processing pipeline and automated benchmarks across 16 modes
- YOLO11n person detection and ByteTrack tracking
- Directional crossings, zone dwell alerts and JSONL logs
- CPU benchmarks and a single-slot camera reader
- 99 automated tests

## Technology Stack

- Python 3.13
- OpenCV
- NumPy
- Pytest
- Python Logging
- Git and GitHub

## Project Structure

    visionops-ai/
    ├── src/
    │   ├── __init__.py
    │   ├── camera.py
    │   ├── metrics.py
    │   ├── display.py
    │   ├── preprocessing.py
    │   ├── object_analysis.py
    │   ├── pipeline.py
    │   ├── benchmark.py
    │   ├── detection_results.py, crossing.py, zones.py
    │   ├── yolo_demo.py, yolo_live.py, yolo_track.py, yolo_zones.py
    │   ├── perf_lab.py
    │   └── main.py
    ├── tests/
    │   ├── test_metrics.py
    │   ├── test_preprocessing.py
    │   ├── test_filters.py
    │   ├── test_edges.py
    │   ├── test_roi.py
    │   ├── test_morphology.py
    │   ├── test_object_analysis.py
    │   ├── test_color_detection.py
    │   ├── test_pipeline.py
    │   ├── test_detection_results.py, test_crossing.py
    │   └── test_zones.py, test_perf_lab.py
    ├── requirements-perf.txt
    ├── requirements.txt
    ├── README.md
    └── .gitignore

## Getting Started

Create a virtual environment:

    python -m venv .venv

Activate the virtual environment on Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Run the application:

    python -m src.main

## Keyboard Controls

| Key | Processing Mode |
|---|---|
| 1 | Original |
| 2 | Grayscale |
| 3 | HSV Value |
| 4 | Resize 50% |
| 5 | Gaussian Blur |
| 6 | Canny Edge Detection |
| 7 | Binary Thresholding |
| 8 | Region of Interest |
| 9 | Contour detection |
| E | Erosion |
| D | Dilation |
| O | Opening |
| C | Closing |
| R | Red object detection |
| G | Green object detection |
| B | Blue object detection |
| Q / Esc | Exit application |

## Testing

Run the automated test suite:

    python -m pytest -v

| Test Category | Test Cases |
|---|---:|
| Performance Metrics | 8 |
| Color Conversion and Display | 6 |
| Resize and Gaussian Blur | 6 |
| Edge Detection and Thresholding | 6 |
| Region of Interest | 6 |
| Morphological Operations | 8 |
| Object Analysis | 8 |
| Color Detection | 8 |
| Pipeline Integration | 6 |
| Detection results | 8 |
| Tracking and crossings | 10 |
| Zone events | 11 |
| Performance lab | 8 |
| Total | 99 |

## Performance Benchmark

Run the pipeline benchmark:

    python -m src.benchmark

### Benchmark Methodology

- Processing modes: 16
- Camera frames captured: 30
- Warm-up iterations per mode: 10
- Repetitions: 5
- Measurements per mode: 150
- Total timed measurements: 2,400 (excluding warm-up)

All processing modes use the same captured frames.

### Day 03 Baseline Results

Recorded on November 29, 2026, using eight modes and 1,200 timed measurements at 640 × 480 (BGR, uint8). This is a historical baseline, not a Day 04 benchmark result.

All latency values are in milliseconds.

| Mode | Mean | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|
| Original | 0.0004 | 0.0003 | 0.0004 | 0.0016 | 0.0099 |
| Grayscale | 0.0886 | 0.0832 | 0.1210 | 0.1443 | 0.1659 |
| HSV Value | 0.2155 | 0.2274 | 0.2756 | 0.3856 | 0.4670 |
| Resize | 0.1360 | 0.1218 | 0.2044 | 0.3090 | 0.3401 |
| Gaussian Blur | 0.2298 | 0.2156 | 0.3195 | 0.3743 | 0.4243 |
| Canny | 0.4178 | 0.3694 | 0.8735 | 1.0634 | 1.4687 |
| Threshold | 0.0850 | 0.0853 | 0.1021 | 0.1170 | 0.1756 |
| ROI | 0.0181 | 0.0175 | 0.0214 | 0.0339 | 0.0762 |

### Benchmark Observations

- Canny was the most computationally expensive
  preprocessing mode in this experiment.
- ROI extraction had a low computational cost.
- Original mode returns the input frame without
  performing an image transformation.
- Percentile metrics reveal latency variation
  beyond the average processing time.

### Limitations

These preliminary results were collected during a
single local benchmark experiment.

The benchmark excludes camera acquisition, window
rendering, network communication, and model inference.

Results may vary depending on hardware, system load,
image content, and library configuration.

## Development Progress

### Day 01 — Video Capture Foundations

- Webcam capture
- FPS and latency measurement
- Frame information extraction

### Day 02 — Software Engineering

- Modular architecture
- Object-oriented programming
- VideoCaptureEngine
- PerformanceMonitor
- Exception handling and logging
- Automated unit testing

### Day 03 — Image Processing

- Pixel manipulation and color spaces
- Image resizing
- Gaussian filtering
- Canny edge detection
- Binary thresholding
- ROI extraction
- Statistical performance benchmarking
- Expanded automated test suite

### Day 04 — Classical Computer Vision & Object Analysis

- Added morphology and contour-based object measurement.
- Added color-based detection and counting for red, green, and blue objects.
- Unified frame processing for the live camera and benchmark.
- Expanded automated coverage from 32 to 62 test cases.

Color masks are sensitive to lighting. Touching objects can merge into a single contour, and detections are counted independently in each frame without tracking or semantic classification.


### Day 05 — YOLO and tracking

Place official YOLO11n weights in the project root as `yolo11n.pt`. Use a webcam at index 0 and run one command at a time.

    python -m src.yolo_demo
    python -m src.yolo_live
    python -m src.yolo_track
    python -m src.yolo_zones

Use Esc to close. In zones mode J saves a frame report and R resets session counters. Zone events are logged automatically under outputs/. IDs can change after occlusion. Crossings count events, not unique people.

### Day 06 — CPU performance experiments

With the virtual environment active, run the baseline first. The optional packages are needed for comparison.

    python -m src.perf_lab baseline
    python -m pip install -r requirements-perf.txt
    python -m src.perf_lab compare
    python -m src.perf_lab serial
    python -m src.perf_lab latest

Compare uses 40 webcam frames held in RAM, ten warm-up calls per backend and three measured passes over the same frames. The detector receives square 320 inputs and filters to people with confidence 0.50 and NMS IoU 0.45. Each timed call includes preprocessing, inference and postprocessing. Camera capture, export and drawing are excluded. See outputs/perf_*/benchmark.json for raw times, counts and any backend errors. Count agreement alone cannot establish accuracy. Verify on labeled data before deployment.

Serial and latest use PyTorch. The latest mode overwrites pending frames to limit backlog. Read-to-plot time excludes camera buffering and physical display delay. Open performance-lab.html locally for review questions.

## Roadmap

- Labeled dataset preparation, training and evaluation
- Multi-camera RTSP, API, persistent storage and dashboard
- Deployment and monitoring
