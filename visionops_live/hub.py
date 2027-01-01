"""One active source, a bounded preview and a durable, ordered event stream."""

import json
import logging
import os
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, RLock, Thread
from time import monotonic
from uuid import uuid4

from sqlalchemy import URL
from sqlalchemy.exc import SQLAlchemyError
from visionops_events import storage
from visionops_events.models import parser

from .worker import DEMO_SECONDS, PREFIX, demo

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("uvicorn.error")
ACTIVE = {"starting", "live", "stopping"}


def utc_now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def idle():
    return {
        "session": "",
        "source": None,
        "status": "idle",
        "stage": None,
        "frame": 0,
        "elapsed": 0,
        "fps": 0,
        "skipped": 0,
        "tracks": [],
        "peak": 0,
        "counts": {},
        "crossings": {"L2R": 0, "R2L": 0},
        "total": 0,
        "last_id": 0,
        "limit": 0,
        "model": None,
        "preview": False,
        "error": None,
    }


class Run:
    """Single writer. State becomes visible only after all frame events commit."""

    def __init__(self, engine, folder, mode, seconds, preview):
        self.engine = engine
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=False)
        self.lease = self.folder / ".camera-active"
        self.stop = Event()
        self.reason = None
        self.thread = None
        self.lock = RLock()
        self.state = dict(
            idle(),
            session=folder.name,
            source=mode,
            status="starting",
            stage="launch" if mode == "camera" else None,
            started=utc_now(),
            limit=DEMO_SECONDS if mode == "demo" else seconds,
            preview=(mode == "camera" and preview),
        )
        self.viewer = self.updated = monotonic()

    def halt(self, reason="user"):
        with self.lock:
            if self.state["status"] in ACTIVE and not self.stop.is_set():
                self.reason = reason
                self.stop.set()
                self.state = dict(
                    self.state, status="stopping", tracks=[], overlay=None, jpeg=None
                )

    def progress(self, stage):
        with self.lock:
            if self.state["status"] == "starting":
                self.state = dict(self.state, stage=stage)
                LOG.info("V12.2 %s | stage=%s", self.folder.name, stage)

    def publish(self, packet):
        prev = self.state
        if packet["frame"] <= prev["frame"]:
            raise ValueError("Out-of-order source frame")
        events = [
            parser.validate_python(
                dict(
                    row,
                    session=prev["session"],
                    camera=0,
                    model=packet["model"],
                    elapsed_s=packet["elapsed"],
                    frame_id=packet["frame"],
                    utc=packet["utc"],
                )
            )
            for row in packet["events"]
        ]
        counts = Counter(prev["counts"])
        crossings = prev["crossings"].copy()
        last = prev["last_id"]
        if events:
            # The JSONL provides a replayable local log, never camera images or boxes.
            with (self.folder / "events.jsonl").open("a", encoding="utf-8") as out:
                for event in events:
                    out.write(event.model_dump_json() + "\n")
            with self.engine.begin() as conn:
                for event in events:
                    event_id, status = storage.append(conn, event)
                    last = max(last, event_id)
                    if status == "inserted":
                        counts[event.kind] += 1
                        if event.kind == "CROSS":
                            crossings[event.direction] += 1
        keys = (
            "frame",
            "elapsed",
            "fps",
            "skipped",
            "model",
            "width",
            "height",
            "zone",
            "line",
            "utc",
        )
        with self.lock:
            self.updated = monotonic()
            current = self.state
            jpeg = None
            overlay = None
            if current["preview"] and not self.stop.is_set():
                jpeg = packet.get("jpeg", current.get("jpeg"))
                # The preview may be sampled at a lower rate than live counts.
                overlay = (
                    packet["tracks"] if packet.get("jpeg") else current.get("overlay")
                )
            self.state = {
                **current,
                **{k: packet[k] for k in keys},
                "status": "stopping" if self.stop.is_set() else "live",
                "stage": "stream" if current["source"] == "camera" else None,
                "peak": max(current["peak"], len(packet["tracks"])),
                "tracks": [] if self.stop.is_set() else packet["tracks"],
                "jpeg": jpeg,
                "overlay": overlay,
                "counts": dict(counts),
                "crossings": crossings,
                "total": sum(counts.values()),
                "last_id": last,
            }

        if not prev["frame"]:
            LOG.info("V12.2 %s | first frame OK", self.folder.name)

    def snapshot(self):
        with self.lock:
            state = self.state
            if state["status"] == "live" and monotonic() - self.updated > 3:
                return dict(state, status="stalled", jpeg=None, overlay=None, tracks=[])
            return state

    def finish(self, error=None):
        with self.lock:
            status = (
                "error" if error else ("stopped" if self.stop.is_set() else "completed")
            )
            final = dict(
                self.state,
                status=status,
                reason=self.reason,
                error=error,
                ended=utc_now(),
                tracks=[],
                overlay=None,
                jpeg=None,
            )
            duration = final["elapsed"]
            final["mean_fps"] = (
                round(max(0, final["frame"] - 1) / duration, 2) if duration else 0
            )
            try:
                temp = self.folder / "summary.tmp"
                temp.write_text(
                    json.dumps(self.report(final), indent=2, allow_nan=False),
                    encoding="utf-8",
                )
                temp.replace(self.folder / "summary.json")
            except OSError:
                LOG.exception("Could not save V12 summary")
                final.update(status="error", error="disk")
            self.state = final

    @staticmethod
    def report(state):
        return {
            "version": "V12.2",
            "camera": 0,
            "person_threshold": 0.50,
            **{
                k: v
                for k, v in state.items()
                if k not in {"jpeg", "tracks", "overlay", "zone", "line", "preview"}
            },
        }

    def read(self, after, until, limit=100):
        if after >= until:
            return []
        with self.engine.connect() as conn:
            page = storage.page(
                conn, camera=0, session=self.folder.name, after_id=after, limit=limit
            )
        return [v for v in page["items"] if v["id"] <= until]


def monitor(proc, run, done):
    """The reader may be blocked on startup or a stalled source. Never orphan the camera."""
    next_refresh = monotonic() + 1
    while not done.wait(0.2):
        if proc.poll() is not None:
            return
        elapsed = monotonic()
        if elapsed - run.viewer > 25:
            run.halt("no_viewer")
        timeout = 90 if run.state["frame"] == 0 else 20
        if elapsed - run.updated > timeout:
            run.halt("timeout")
        if not run.stop.is_set() and elapsed >= next_refresh:
            try:
                os.utime(run.lease, None)
                next_refresh = elapsed + 1
            except OSError:
                run.halt("lease")
        if run.stop.is_set():
            try:
                run.lease.unlink(missing_ok=True)
            except OSError:
                LOG.warning("Could not remove camera signal")

            if not done.wait(3) and proc.poll() is None:
                proc.terminate()
            return


def run_source(run, python):
    args = [
        python,
        "-u",
        "-m",
        "visionops_live.worker",
        run.state["source"],
        "--seconds",
        str(run.state["limit"]),
    ]
    if not run.state["preview"]:
        args.append("--no-preview")
    error = None
    proc = None
    done = Event()
    try:
        LOG.info("V12.2 %s | starting", run.folder.name)
        if run.state["source"] == "demo":
            # Already on the session thread. No process launch or camera environment.
            demo(run.stop, run.publish)
            return
        env = {**os.environ, "PYTHONUTF8": "1", "YOLO_AUTOINSTALL": "false"}
        for key in (
            "VISIONOPS_DATABASE_URL",
            "VISIONOPS_TEST_DATABASE_URL",
            "PGPASSWORD",
        ):
            env.pop(key, None)
        if run.stop.is_set():
            return
        # The worker polls this file instead of blocking on a console read.
        run.lease.touch(exist_ok=False)
        args.extend(["--lease", str(run.lease)])
        proc = subprocess.Popen(
            args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, env=env
        )
        Thread(target=monitor, args=(proc, run, done), daemon=True).start()
        for line in proc.stdout:
            if not line.startswith(PREFIX):
                continue
            packet = json.loads(line[len(PREFIX) :])
            if "stage" in packet:
                run.progress(packet["stage"])
                continue
            if "error" in packet:
                error = packet["error"]
                break
            run.publish(packet)
        code = proc.wait(timeout=4)
        if run.reason in {"timeout", "lease"}:
            error = "timeout" if run.reason == "timeout" else "disk"
        elif not run.stop.is_set() and (code or not run.state["frame"]):
            error = error or "worker"
    except SQLAlchemyError:
        LOG.exception("Event write failed. The source has been stopped.")
        error = "database"
    except Exception:
        LOG.exception("VisionOps source ended unexpectedly")
        error = "worker"
    finally:
        done.set()
        if proc:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdout.close()
        if run.state["source"] == "camera":
            try:
                run.lease.unlink(missing_ok=True)
            except OSError:
                LOG.warning("Could not clean up camera signal")
        run.finish(error)
        result = run.snapshot()
        LOG.info("V12.2 %s | %s | frames=%s events=%s error=%s stage=%s", run.folder.name,
                 result["status"], result["frame"], result["total"], result["error"], result["stage"])


class Hub:
    def __init__(self, db, root=Path("outputs/v12"), python=None):
        self.db = db
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.sim = storage.open_db(
            URL.create("sqlite", database=str(self.root / "demo.sqlite3"))
        )
        storage.migrate(self.sim)
        self.python = python or os.environ.get(
            "VISIONOPS_CAMERA_PYTHON", sys.executable
        )
        self.lock = RLock()
        self.current = None
        self.closed = False

    def start(self, mode, seconds, preview):
        with self.lock:
            if self.closed or (self.current and self.current.state["status"] in ACTIVE):
                return None
            name = (
                ("demo_" if mode == "demo" else "live_")
                + datetime.now().strftime("%Y%m%d_%H%M%S_")
                + uuid4().hex[:8]
            )
            run = Run(
                self.sim if mode == "demo" else self.db,
                self.root / name,
                mode,
                seconds,
                preview,
            )
            self.current = run
            run.thread = Thread(target=run_source, args=(run, self.python), daemon=True)
            run.thread.start()
            return name

    def stop(self, name):
        with self.lock:
            run = self.current
            if run and run.folder.name == name:
                run.halt()
                return True
            return False

    def close(self):
        with self.lock:
            self.closed = True
            run = self.current
            if run:
                run.halt("shutdown")
        if run and run.thread:
            run.thread.join(timeout=6)
        self.sim.dispose()
