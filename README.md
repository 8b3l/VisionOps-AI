# VisionOps AI

VisionOps turns a single camera feed into a filterable timeline of **line crossings, zone visits and protective equipment (PPE) reviews**. The Arabic dashboard shows what the tracker sees, how long a person has stayed in a zone and which events need a human decision.

[Run the demo](#run-the-demo) · [Architecture](#architecture) · [Validation](#validation) · [Camera setup](#camera-setup) · [دليل التشغيل بالعربية](V12.md)

![VisionOps simulation with two tracked people, a crossing line, a monitored zone and an event history](docs/dashboard.png)

*Scripted demo, seven seconds in. Track 11 has stayed in the zone long enough to trigger an alert. The green banner reports two events recovered after the browser reconnected.*

## Run the demo

Use Python 3.12 from a fresh checkout. The simulation runs locally without a webcam, model weights or Docker. The first launch needs internet access to install the server packages in `outputs/v12/env`.

**Windows · PowerShell**

```powershell
git clone https://github.com/8b3l/VisionOps-AI.git
cd VisionOps-AI
py -3.12 -m venv .venv
.\Start-V12.cmd
```

**Linux · from the project root**

```bash
python3.12 -m venv .venv
.venv/bin/python -m visionops_live
```

1. Open [the dashboard](http://127.0.0.1:8012/) and select **تجربة المحاكاة** (Run simulation).
2. After two events appear, select **اختبار الانقطاع** (Test disconnect). The browser disconnects for five seconds while the server continues recording events.
3. At 24 seconds, look for **15/15** events matching the API. Click **تنزيل التقرير** (Download report) before starting another session. Stop the server with Ctrl+C.

The demo uses scripted detections and an isolated SQLite database. [A regression test](tests/test_v12_worker.py) compares its output with the camera rules on all 241 scripted frames.

## Architecture

```mermaid
flowchart TD
    A[Camera 0] --> B[Latest frame]
    B --> C[YOLO and ByteTrack]
    C --> D[Crossings, zones and PPE]
    D --> E[Session manager]
    S[Scripted tracks and rules] --> E
    E --> F[(Event store)]
    F --> G[FastAPI]
    E -->|Live state| G
    G -->|WebSocket and HTTP| H[Dashboard]
```

| Decision | How it works | Trade-off |
| --- | --- | --- |
| Keep one pending frame | [The reader](src/perf_lab.py) replaces a waiting frame when a newer one arrives. | Limits backlog. Fast movements can still go unobserved. |
| Separate alerts from judgments | [PPE rules](src/ppe_rules.py) associate a helmet or vest with a tracked person. A missing-equipment signal must persist for two seconds. | Ambiguous evidence stays unresolved. A review request needs human verification. |
| Resume by event ID | [The server](visionops_live/server.py) reads committed events after the last ID received for that session. [The client](visionops_live/web/app.js) deduplicates by ID and compares the result with the API. | Recovers event history. Video from the interruption is unavailable. |

Live sessions use SQLite by default. PostgreSQL is optional through [Docker Compose](compose.v11.yaml). The application stores event metadata and summaries locally. The camera preview stays in memory. See the [session manager](visionops_live/hub.py) and [storage layer](visionops_events/storage.py).

## Validation

| Experiment | Measured result | Scope |
| --- | --- | --- |
| Scripted browser session | 15 of 15 events matched the API. Two events recovered after a five-second interruption, zero duplicate deliveries. | WebSocket recovery and event consistency |
| Windows webcam, ONNX Runtime on CPU | 235 processed frames in 60.126 seconds at **3.89 FPS**. The reader replaced 1,570 pending frames. | One 640 × 480 webcam session with a 640 × 640 model input |
| Same webcam session | 34 events matched the API, including 12 crossings, two zone alerts and seven PPE reviews. | Counts describe the program's output. Detection accuracy requires independent labels. |

[Implementation and validation notes](https://github.com/8b3l/VisionOps-AI/pull/1) · [Earlier CPU benchmarks](CPU-results.md) · [Exploratory PPE evaluation](results/README.md)

A track ID belongs to a session and can change after occlusion. One person can cross repeatedly. The current build runs one source at a time and has not been validated for workplace safety decisions.

**Next experiment**

Compare preview enabled and disabled under matched conditions. Measure tracking time, JPEG encoding time and frame gaps before adding another source.

## Camera setup

Use a trusted local `ppe_v3.pt` checkpoint with classes `person`, `helmet`, `no_helmet`, `vest` and `no_vest`. Weights are excluded from the repository. The public demo works independently.

From the project root on Windows, stop the demo server and run the following in the camera environment. Skip the export step if a compatible export and benchmark already exist.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt onnx onnxruntime
.\.venv\Scripts\python.exe -m src.ppe_bench --model ppe_v3.pt
.\Start-V12.cmd
```

Follow the benchmark prompt to capture sample frames. The [camera session](src/ppe_ops.py) selects the latest compatible pair of `ppe_v3.onnx` and `benchmark.json` under `outputs/ppe_bench_*/`. Choose **تشغيل الكاميرا** (Start camera). The timer starts after three warm-up frames.

## Tests

Use a separate environment for headless OpenCV. Tests use synthetic frames and temporary databases. Run these commands from the project root on Windows.

```powershell
py -3.12 -m venv outputs/test-env
.\outputs\test-env\Scripts\python.exe -m pip install -r requirements-test.txt
.\outputs\test-env\Scripts\python.exe -m pytest -q -rs
```

A local Python 3.12 run passed **193 tests** with SQLite and skipped one PostgreSQL test. Enabling a disposable PostgreSQL 16 database expanded the parameterized suite to **219 passing tests**. [The CI workflow](.github/workflows/tests.yml) runs both backends on pull requests to `main` and pushes to `main`. Neither configuration measures model accuracy.

## Explore the code

- [Camera worker](visionops_live/worker.py) — model loading, CPU tracking, warm-up and preview encoding.
- [Live dashboard](visionops_live/web/) — Arabic interface, interactive event log and JSON export.
- [Event API](visionops_events/api.py) — session history, filters and pagination.
- [Engineering notes](docs/engineering-notes.md) — original OpenCV controls, benchmarks and development milestones.
