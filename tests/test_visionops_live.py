"""V12 protocol, resume, isolation and control tests. No webcam or permanent test rows."""

import json
import os
import re
from uuid import uuid4

import pytest

sa = pytest.importorskip("sqlalchemy")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402
from visionops_events import ingest, storage  # noqa: E402
from visionops_live import hub  # noqa: E402
from visionops_live.server import create_app  # noqa: E402

ORIGIN = {"Origin": "http://testserver"}


@pytest.fixture
def db(tmp_path):
    return storage.open_db(
        sa.URL.create("sqlite", database=str(tmp_path / "main.sqlite"))
    )


@pytest.fixture
def client(tmp_path, db):
    with TestClient(create_app(db, tmp_path / "data")) as web:
        yield web


def control(web):
    token = re.search(r'name="visionops" content="([^"]+)"', web.get("/").text)[1]
    return {**ORIGIN, "x-visionops": token}


def frame(n, *items):
    return {
        "frame": n,
        "elapsed": n * 0.2,
        "fps": 5,
        "skipped": 0,
        "model": "ppe_v3.onnx",
        "width": 640,
        "height": 480,
        "line": 320,
        "zone": [352, 96, 608, 432],
        "utc": "2026-12-31T15:30:00.120+03:00",
        "events": list(items),
        "tracks": [{"id": 1, "box": [1, 2, 3, 4]}],
        "jpeg": "PRIVATE_PICTURE",
    }


def cross(n=1):
    return {"kind": "CROSS", "direction": "L2R", "track_id": n}


def fake_run(web, name="live_a"):
    h = web.app.state.hub
    h.current = hub.Run(h.db, h.root / name, "camera", 60, True)
    return h.current


def test_existing_endpoints(client):
    assert "المراقبة المباشرة" in client.get("/").text
    assert "مراجعة جلسات الكاميرا" in client.get("/history").text
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/live/health").json()["status"] == "idle"
    assert client.get("/live/log").json()["items"] == []
    assert client.get("/live/report").status_code == 404
    assert client.get("/live/log?limit=999").status_code == 422
    assert client.get("/", headers={"host": "remote.invalid"}).status_code == 400
    assert client.get("/assets12/app.js").status_code == 200
    with client.websocket_connect("/live/ws", headers=ORIGIN.copy()) as ws:
        data = ws.receive_json()
        assert data["state"]["status"] == "idle" and not data["items"]


@pytest.mark.parametrize(
    "path,origin",
    [
        ("/live/ws", "https://example.org"),
        ("/live/ws?after=-1", "http://testserver"),
        ("/live/ws?after=bad", "http://testserver"),
        ("/live/ws", ""),
    ],
)
def test_reject_stream(client, path, origin):
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(path, headers={"Origin": origin}),
    ):
        pass


def test_no_unrequested_camera(client, monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("Invalid request tried to start the worker")

    monkeypatch.setattr(client.app.state.hub, "start", blocked)
    for headers in [
        ORIGIN,
        {**control(client), "Origin": "https://example.org"},
        {**control(client), "origin": "https://example.org"},
        {},
    ]:
        assert (
            client.post(
                "/live/start", headers=headers, json={"mode": "camera"}
            ).status_code
            == 403
        )
    for invalid in [
        {"mode": "file"},
        {"mode": "demo", "path": "hello"},
        {"mode": "camera", "seconds": 0},
        {"mode": "camera", "preview": 1},
    ]:
        assert (
            client.post(
                "/live/start", headers=control(client), json=invalid
            ).status_code
            == 422
        )
    assert client.app.state.hub.current is None


def test_mutual_exclusion_and_stop(client, monkeypatch):
    def stub(run, python):
        run.stop.wait(4)
        run.finish()

    monkeypatch.setattr(hub, "run_source", stub)
    headers = control(client)
    res = client.post("/live/start", headers=headers, json={"mode": "demo"})
    assert res.status_code == 202
    assert (
        client.post("/live/start", headers=headers, json={"mode": "camera"}).status_code
        == 409
    )
    assert (
        client.post("/live/stop", headers=headers, json={"session": "old"}).status_code
        == 409
    )
    assert (
        client.post("/live/stop", headers=headers, json=res.json()).status_code == 200
    )
    client.app.state.hub.current.thread.join(3)
    assert client.get("/live/report").json()["status"] == "stopped"


def test_resume_exactly_once_and_session_reset(client):
    first = fake_run(client)
    first.publish(frame(1, cross()))
    with client.websocket_connect("/live/ws", headers=ORIGIN.copy()) as ws:
        payload = ws.receive_json()
        assert payload["reset"] and len(payload["items"]) == 1
        assert payload["state"]["jpeg"] == "PRIVATE_PICTURE"
        cursor = payload["items"][0]["id"]
    first.publish(frame(2, {"kind": "ENTER", "track_id": 1, "dwell_s": 0}))
    first.publish(frame(3, {"kind": "ALERT", "track_id": 1, "dwell_s": 3}, cross()))
    first.finish()
    with client.websocket_connect(
        f"/live/ws?session=live_a&after={cursor}", headers=ORIGIN.copy()
    ) as ws:
        next_data = ws.receive_json()
        assert not next_data["reset"] and [v["kind"] for v in next_data["items"]] == [
            "ENTER",
            "ALERT",
            "CROSS",
        ]
        assert "jpeg" not in next_data["state"]
        joined = payload["items"] + next_data["items"]
        assert (
            joined
            == client.get("/events?camera=0&session=live_a").json()["items"]
            == client.get("/live/log").json()["items"]
        )
        assert len({e["id"] for e in joined}) == 4
        assert client.get("/live/log?limit=1").json()["next_after"] == cursor
    new = fake_run(client, "live_b")
    new.publish(frame(1, cross(7)))
    with client.websocket_connect(
        f"/live/ws?session=live_a&after={cursor}", headers=ORIGIN.copy()
    ) as ws:
        replay = ws.receive_json()
        assert replay["reset"] and [r["session"] for r in replay["items"]] == ["live_b"]


def test_large_gap(client):
    run = fake_run(client)
    run.publish(frame(1, *(cross(i + 1) for i in range(103))))
    with client.websocket_connect(
        "/live/ws?session=live_a&after=999999", headers=ORIGIN.copy()
    ) as ws:
        first = ws.receive_json()
        second = ws.receive_json()
        assert first["reset"] and not second["reset"]
        assert len(first["items"]) == 100 and len(second["items"]) == 3
        assert (
            first["items"] + second["items"]
            == client.get("/live/log?limit=120").json()["items"]
        )


def test_no_frames_or_tracks_saved_and_replay(client, db):
    run = fake_run(client)
    run.publish(frame(1, cross()))
    with pytest.raises(ValueError):
        run.publish(frame(1, cross()))
    assert "PRIVATE_PICTURE" not in client.get("/live/report").text
    run.finish()
    assert {p.name for p in run.folder.iterdir()} == {"events.jsonl", "summary.json"}
    for file in run.folder.iterdir():
        raw = file.read_text()
        assert "PRIVATE_PICTURE" not in raw and "box" not in raw and "tracks" not in raw
    assert ingest.import_file(db, run.folder / "events.jsonl")["duplicate"] == 1
    assert (
        json.loads((run.folder / "summary.json").read_text())
        == client.get("/live/report").json()
    )
    assert (
        client.get("/events").json()["items"][0]["utc"] == "2026-12-31T12:30:00.120000Z"
    )


def test_demo_separate_from_history(client):
    h = client.app.state.hub
    h.current = hub.Run(h.sim, h.root / "demo_x", "demo", 60, True)
    h.current.publish(frame(1, cross()))
    assert h.current.state["jpeg"] is None
    assert len(client.get("/live/log").json()["items"]) == 1
    assert client.get("/events").json()["items"] == []
    assert client.get("/sessions").json() == []


def test_stale_and_stop_hide_preview(client):
    run = fake_run(client)
    run.publish(frame(1))
    run.updated -= 5
    assert run.snapshot()["status"] == "stalled"
    assert not run.snapshot()["tracks"] and not run.snapshot()["jpeg"]
    run.halt()
    assert not run.state["jpeg"] and not run.state["tracks"]


def test_same_frame_different_parts(client):
    run = fake_run(client)
    review = {"kind": "PPE_REVIEW", "track_id": 4, "seconds": 2.2, "in_zone": True}
    run.publish(frame(1, dict(review, part="helmet"), dict(review, part="vest")))
    assert run.state["counts"] == {"PPE_REVIEW": 2}
    assert run.state["total"] == 2


@pytest.mark.skipif(
    not os.getenv("VISIONOPS_TEST_DATABASE_URL"),
    reason="Optional PostgreSQL integration",
)
def test_postgresql_stream(tmp_path):
    admin = storage.open_db(os.environ["VISIONOPS_TEST_DATABASE_URL"])
    schema = "visionops_live_" + uuid4().hex
    with admin.begin() as conn:
        conn.execute(sa.schema.CreateSchema(schema))
    engine = sa.create_engine(
        admin.url, connect_args={"options": "-csearch_path=" + schema}
    )
    try:
        with TestClient(create_app(engine, tmp_path / "data")) as web:
            run = fake_run(web)
            run.publish(frame(1, cross()))
            run.publish(frame(2, cross(2)))
            cursor = web.get("/events").json()["items"][0]["id"]
            with web.websocket_connect(
                f"/live/ws?session=live_a&after={cursor}", headers=ORIGIN.copy()
            ) as ws:
                assert [r["track_id"] for r in ws.receive_json()["items"]] == [2]
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(sa.schema.DropSchema(schema, cascade=True))
        admin.dispose()


def test_overlay_corresponds_to_last_encoded_image(client):
    run = fake_run(client)
    run.publish(frame(1))
    second = frame(2)
    del second["jpeg"]
    second["tracks"] = []
    run.publish(second)
    state = run.snapshot()
    assert state["tracks"] == [] and state["overlay"] == frame(1)["tracks"]
    assert "overlay" not in client.get("/live/report").json()
    run.finish()
    assert not run.snapshot()["overlay"]


def test_demo_without_camera_interpreter(client):
    from time import monotonic, sleep

    h = client.app.state.hub
    h.python = "missing-camera-python"
    headers = control(client)
    response = client.post("/live/start", headers=headers, json={"mode": "demo"})
    assert response.status_code == 202
    end = monotonic() + 4
    while monotonic() < end and h.current.snapshot()["frame"] < 2:
        sleep(.02)
    state = client.get("/live/health").json()
    assert state["version"] == "V12.2" and state["status"] == "live"
    assert state["frame"] >= 2 and state["source"] == "demo"
    client.post("/live/stop", headers=headers, json=response.json()).raise_for_status()
    h.current.thread.join(timeout=2)
    assert h.current.snapshot()["status"] == "stopped"


def test_demo_error_reaches_dashboard(client, monkeypatch):
    def broken(stop, emit):
        raise ImportError("mock missing rule")

    monkeypatch.setattr(hub, "demo", broken)
    client.post("/live/start", headers=control(client), json={"mode": "demo"}).raise_for_status()
    client.app.state.hub.current.thread.join(timeout=2)
    state = client.get("/live/health").json()
    assert state["status"] == "error" and state["error"] == "worker"


def test_camera_startup_progress_visible(client):
    run = fake_run(client)
    with client.websocket_connect("/live/ws", headers=ORIGIN.copy()) as ws:
        assert ws.receive_json()["state"]["stage"] == "launch"
        run.progress("camera_0")
        assert ws.receive_json()["state"]["stage"] == "camera_0"
        assert client.get("/live/health").json()["stage"] == "camera_0"
        run.progress("warmup_1")
        assert ws.receive_json()["state"]["stage"] == "warmup_1"
        run.publish(frame(1))
        assert ws.receive_json()["state"]["stage"] == "stream"
        run.finish()
        assert client.get("/live/report").json()["stage"] == "stream"


def test_worker_stops_without_stdin(client, monkeypatch):
    import sys
    from time import monotonic, sleep

    real_popen = hub.subprocess.Popen
    def launch(args, **options):
        assert options["stdin"] == hub.subprocess.DEVNULL
        path = args[args.index("--lease") + 1]
        code = (
            "from visionops_live.worker import check_lease; "
            "from pathlib import Path; import sys, threading; "
            """print('V12 {"stage":"opencv"}', flush=True); """
            "check_lease(Path(sys.argv[1]),threading.Event())"
        )
        return real_popen([sys.executable, "-c", code, path], **options)
    monkeypatch.setattr(hub.subprocess, "Popen", launch)
    h = client.app.state.hub
    name = h.start("camera", 60, True)
    run = h.current
    try:
        deadline = monotonic() + 4
        while run.snapshot()["stage"] != "opencv" and monotonic() < deadline:
            sleep(.02)
        assert run.snapshot()["stage"] == "opencv"
    finally:
        h.stop(name)
    run.thread.join(timeout=3)
    assert run.snapshot()["status"] == "stopped" and not run.lease.exists()
