# VisionOps AI

An end-to-end computer vision and real-time video analytics platform focused on model development, optimization, deployment, and production-oriented AI engineering.

## Project Status

Under active development — Phase 1: Engineering Foundations

## Implemented Features

- Real-time webcam video capture
- Frame resolution and color channel extraction
- Window-based FPS measurement
- Per-frame processing latency measurement
- Camera connection and frame-reading error handling
- Keyboard-controlled shutdown and resource cleanup

## Technology Stack

- Python 3.13
- OpenCV
- NumPy
- Pytest
- Git and GitHub

## Getting Started

Create a virtual environment:

`python -m venv .venv`

Install dependencies:

`python -m pip install -r requirements.txt`

Run the camera application:

`python src/camera.py`

Press Q or Escape to close the application.

## Initial Performance Observations

| Metric | Observed value |
|---|---|
| Resolution | 640 × 480 |
| Color channels | 3 (BGR) |
| Frame rate | Approximately 30 FPS |

These preliminary observations were collected during local webcam testing and are not formal benchmark results.

## Roadmap

- Modular video processing architecture
- Object detection and tracking
- Custom dataset preparation
- Deep learning model training and evaluation
- ONNX and OpenVINO optimization
- Multi-camera RTSP streaming
- FastAPI backend and database integration
- Real-time analytics dashboard
- Docker deployment
- MLOps and performance monitoring