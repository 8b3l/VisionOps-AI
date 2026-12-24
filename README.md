
# VisionOps AI

An end-to-end computer vision and real-time video analytics
platform focused on AI engineering, model optimization,
deployment, and production-oriented software development.

## Project Status

Under active development — Phase 1: Engineering Foundations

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
- 62 automated test cases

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
    │   └── test_pipeline.py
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
| Total | 62 |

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

## Roadmap

- Day 05: Object detection with YOLO
- Object tracking
- Custom dataset preparation
- Model training and evaluation
- ONNX and OpenVINO optimization
- Multi-camera RTSP streaming
- FastAPI backend
- PostgreSQL and Redis integration
- Real-time analytics dashboard
- Docker deployment
- MLOps and performance monitoring


## Day 04 — Classical Computer Vision & Object Analysis

### Implemented Features

- Morphological operations:
  - Erosion
  - Dilation
  - Opening
  - Closing
- External contour detection
- Contour area and perimeter calculation
- Bounding box extraction
- Centroid calculation
- Minimum area filtering
- HSV-based color detection
- Red, green, and blue object detection
- Per-frame object counting
- Shared image processing pipeline
- Python package architecture
- Extended performance benchmarking

### Updated Architecture

    src/
    ├── __init__.py
    ├── camera.py
    ├── metrics.py
    ├── display.py
    ├── preprocessing.py
    ├── object_analysis.py
    ├── pipeline.py
    ├── benchmark.py
    └── main.py

### Running the Application

    python -m src.main

### Additional Keyboard Controls

| Key | Mode |
|---|---|
| 9 | Contour Detection |
| E | Erosion |
| D | Dilation |
| O | Opening |
| C | Closing |
| R | Red Object Detection |
| G | Green Object Detection |
| B | Blue Object Detection |

### Automated Testing

    python -m pytest -q

| Category | Test Cases |
|---|---:|
| Performance Metrics | 8 |
| Color Conversion | 6 |
| Resize and Blur | 6 |
| Edge Detection | 6 |
| Region of Interest | 6 |
| Morphological Operations | 8 |
| Object Analysis | 8 |
| Color Detection | 8 |
| Pipeline Integration | 6 |
| Total | 62 |

### Pipeline Benchmark

    python -m src.benchmark

Benchmark configuration:

- Processing modes: 16
- Captured frames: 30
- Warm-up iterations: 10 per mode
- Repetitions: 5
- Measurements per mode: 150
- Total timed measurements: 2400

Performance metrics:

- Mean latency
- Minimum and maximum latency
- P50, P95, and P99 latency
- Standard deviation

### Current Limitations

- Color detection is sensitive to lighting conditions.
- Connected objects may be detected as a single region.
- Object counting is performed independently per frame.
- Persistent object identities are not implemented.
- Semantic object classification is not implemented.
- Deep learning inference is not implemented yet.

### Next Milestone

Day 05 — Deep Learning & YOLO Object Detection
