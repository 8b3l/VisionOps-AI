
# VisionOps AI

An end-to-end computer vision and real-time video analytics
platform focused on AI engineering, model optimization,
deployment, and production-oriented software development.

## Project Status

Under active development — Phase 1: Engineering Foundations

## Implemented Features

- Real-time webcam video capture
- Frame resolution and color channel extraction
- Window-based FPS measurement
- Per-frame processing latency measurement
- Modular software architecture
- Object-oriented video capture engine
- Independent performance monitoring
- Exception handling and resource cleanup
- Structured console logging
- Automated unit tests for performance metrics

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
    │   ├── camera.py
    │   ├── metrics.py
    │   ├── display.py
    │   └── main.py
    ├── tests/
    │   └── test_metrics.py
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

    python src/main.py

Press Q or Escape to close the application.

## Testing

Run automated unit tests:

    python -m pytest -v

The current test suite covers:

- Frame information extraction
- FPS calculation
- Invalid elapsed time handling
- Latency calculation
- Performance monitor initialization
- Independent object state
- FPS updates using a simulated clock
- Latency updates

## Performance Observations

| Metric | Observed Value |
|---|---|
| Resolution | 640 x 480 |
| Color Channels | 3 (BGR) |
| Frame Rate | Approximately 30 FPS |

These are preliminary local webcam observations,
not formal benchmark results.

Processing latency excludes camera acquisition
and window display operations.

## Development Progress

### Day 01 — Video Capture Foundations

- Webcam capture
- FPS and latency measurement
- Frame information extraction
- Initial GitHub commit

### Day 02 — Software Engineering

- Functions and modular architecture
- Object-oriented programming
- VideoCaptureEngine class
- PerformanceMonitor class
- Exception handling
- Structured logging
- Automated unit tests

## Roadmap

- Image processing and preprocessing
- Object detection with YOLO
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
