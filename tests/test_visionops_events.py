"""By default use a temporary SQLite file. VISIONOPS_TEST_DATABASE_URL adds PostgreSQL."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

# These dependencies live in the dedicated V11 environment, not the camera venv.
pytest.importorskip("sqlalchemy")
pytest.importorskip("fastapi")
import sqlalchemy as sa  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from visionops_events import api, ingest, storage  # noqa: E402

POSTGRES = os.environ.get("VISIONOPS_TEST_DATABASE_URL")
BACKENDS = ["sqlite"] + (["postgresql"] if POSTGRES else [])


@pytest.fixture(params=BACKENDS)
def db(request, tmp_path):
    if request.param == "sqlite":
        engine = storage.open_db(sa.URL.create("sqlite", database=str(tmp_path / "session.db")))
        yield engine
        engine.dispose()
        return
    # The app only sees a new ephemeral schema. Existing application data stays intact.
    admin = storage.open_db(POSTGRES)
    assert admin.dialect.name == "postgresql"
    schema = "test_visionops_" + uuid4().hex
    with admin.begin() as conn:
        conn.execute(sa.schema.CreateSchema(schema))
    engine = sa.create_engine(admin.url, connect_args={"options": "-csearch_path=" + schema})
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(sa.schema.DropSchema(schema, cascade=True))
        admin.dispose()


@pytest.fixture
def client(db):
    with TestClient(api.create_app(db)) as web:
        yield web


def event(**changes):
    row = dict(
        camera=0,
        session="ops_s1",
        frame_id=144,
        track_id=1,
        model="ppe_v3.onnx",
        kind="ALERT",
        dwell_s=3.024,
        elapsed_s=11.758,
        utc="2026-12-26T04:26:30.123456+03:00",
    )
    return {**row, **changes}


def summary(path, rows):
    data = dict(
        version="V10",
        model="ppe_v3.onnx",
        session="ops_s1",
        events_by_kind={"ALERT": len(rows)} if rows else {},
        events=[{k: v for k, v in r.items() if k != "utc"} for r in rows],
    )
    path.write_text(json.dumps(data), encoding="utf-8-sig")
    return path


def store_log(folder, rows):
    file = folder / "events.jsonl"
    file.write_text("".join(json.dumps(e) + "\n" for e in rows), encoding="utf-8")
    return file


def get(client, **query):
    r = client.get("/events", params=query)
    assert r.status_code == 200, r.text
    return r.json()["items"]


def test_restart_and_clock(db):
    with TestClient(api.create_app(db)) as web:
        assert web.get("/health").json()["database"] == db.dialect.name
        assert web.post("/events", json=event()).status_code == 201
    with TestClient(api.create_app(db)) as web:
        assert get(web)[0]["utc"] == "2026-12-26T01:26:30.123456Z"
        assert web.post("/events", json=event(utc=get(web)[0]["utc"])).status_code == 200
        assert len(get(web)) == 1


def test_retry_and_conflict(client):
    def request(row):
        return client.post("/events", json=row)

    first = request(event())
    assert first.status_code == 201
    assert request(event()).json() == {"id": first.json()["id"], "status": "duplicate"}
    assert request(event(dwell_s=4.20)).status_code == 409
    assert request(event(utc="2026-12-28T00:00:00Z")).status_code == 409
    assert get(client)[0]["dwell_s"] == 3.024


@pytest.mark.parametrize(
    "changes",
    [
        {"frame_id": 0},
        {"track_id": -1},
        {"camera": True},
        {"camera": "0"},
        {"model": "../wrong"},
        {"utc": None},
        {"utc": "2026-12-24T00:00:00"},
        {"direction": "R2L"},
        {"kind": "OTHER"},
        {"elapsed_s": -1},
        {"kind": "ENTER"},
        {"session": ""},
        {"dwell_s": "three"},
    ],
)
def test_invalid(client, changes):
    assert client.post("/events", json=event(**changes)).status_code == 422
    assert not get(client)


def test_parts_crossings_and_camera_isolation(client):
    review = event(kind="PPE_REVIEW", part="vest", seconds=2.05, in_zone=False)
    del review["dwell_s"]
    cross = event(kind="CROSS", direction="R2L")
    del cross["dwell_s"]
    for item in [
        review,
        dict(review, part="helmet"),
        cross,
        event(),
        event(track_id=6),
        event(camera=1),
        event(session="ops_s2"),
    ]:
        assert client.post("/events", json=item).status_code == 201
    assert len(get(client)) == 7
    assert len(get(client, camera=0, session="ops_s1", kind="ALERT")) == 2
    assert len(get(client, track_id=6)) == 1
    assert len(get(client, kind="PPE_REVIEW")) == 2
    assert len(client.get("/sessions").json()) == 3
    for item in [dict(cross, direction="up"), dict(review, part="shoe"), dict(review, in_zone=1)]:
        assert client.post("/events", json=item).status_code == 422


def test_pagination_and_dates(client):
    for i in range(5):
        item = event(frame_id=i + 1, utc=f"2026-12-24T02:00:0{i}Z")
        assert client.post("/events", json=item).status_code == 201
    all_rows = []
    after = 0
    while after is not None:
        r = client.get("/events", params={"limit": 2, "after_id": after}).json()
        all_rows.extend(r["items"])
        after = r["next_after"]
    assert all_rows == get(client)
    assert len(all_rows) == 5
    rows = get(client, start="2026-12-24T05:00:01+03:00", end="2026-12-24T02:00:03Z")
    assert [r["frame_id"] for r in rows] == [2, 3]
    for q in [
        {"limit": 0},
        {"limit": 251},
        {"after_id": -1},
        {"kind": "BAD"},
        {"start": "2026-12-24T01:00:00"},
        {"start": "2026-12-24T01:00:00Z", "end": "2026-12-24T00:00:00Z"},
    ]:
        assert client.get("/events", params=q).status_code == 422


def test_summary_then_original_log(tmp_path, client, db):
    rows = [event(), event(track_id=6)]
    file = summary(tmp_path / "summary.json", rows)
    assert ingest.import_file(db, file)["inserted"] == 2
    assert not get(client, start="2000-01-01T00:00:00Z")
    assert all(e["utc"] is None for e in get(client))
    store_log(tmp_path, rows)
    assert ingest.import_file(db, file)["timestamp_added"] == 2
    assert ingest.import_file(db, file)["duplicate"] == 2
    assert len(get(client, start="2000-01-01T00:00:00Z")) == 2
    assert len(get(client)) == 2


def test_atomic_import_on_conflict(tmp_path, client, db):
    assert client.post("/events", json=event()).status_code == 201
    log = store_log(tmp_path, [event(track_id=6), event(dwell_s=3.5)])
    with pytest.raises(storage.EventConflict):
        ingest.import_file(db, log)
    assert len(get(client)) == 1


def test_corrupt_log_or_summary(tmp_path, client, db):
    path = summary(tmp_path / "summary.json", [event()])
    log = store_log(tmp_path, [event(track_id=6)])
    with pytest.raises(ValueError):
        ingest.import_file(db, path)
    log.write_text("{", encoding="utf8")
    with pytest.raises(ValueError):
        ingest.import_file(db, log)
    log.unlink()
    path.write_text('{"version":"V10","events_by_kind":{"ALERT":1},"events":[]}', encoding="utf8")
    with pytest.raises(ValueError):
        ingest.import_file(db, path)
    assert not get(client)


def test_concurrent_retry(client):
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: client.post("/events", json=event()), range(8)))
    assert [x.status_code for x in results].count(201) == 1
    assert [x.status_code for x in results].count(200) == 7
    assert len(get(client)) == 1


def test_future_schema(db):
    storage.migrate(db)
    with db.begin() as conn:
        conn.execute(storage.versions.insert().values(version=99))
    with pytest.raises(RuntimeError):
        storage.migrate(db)


def test_empty_and_selection(tmp_path, client, db):
    for i in [1, 2, 3]:
        (tmp_path / f"ops_{i}").mkdir()
    summary(tmp_path / "ops_1" / "summary.json", [event()])
    latest = summary(tmp_path / "ops_2" / "summary.json", [])
    assert ingest.latest(tmp_path) == latest
    assert ingest.import_file(db, latest)["rows"] == 0
    assert not get(client)


def test_local_viewer(client):
    result = client.get("/")
    assert result.status_code == 200 and "VisionOps" in result.text
    assert client.get("/diagnostics").json()["status"] in {
        "available",
        "pending",
        "incomplete",
        "invalid",
    }
    assert "/events" in client.get("/openapi.json").json()["paths"]
    assert client.get("/health", headers={"Host": "outside.example"}).status_code == 400


def test_multiple_entries_same_frame_and_track(tmp_path, client, db):
    rows = [event(kind="LOST", dwell_s=0), event(kind="ENTER", dwell_s=0)]
    log = store_log(tmp_path, rows)
    assert ingest.import_file(db, log)["inserted"] == 2
    assert [x["kind"] for x in get(client)] == ["LOST", "ENTER"]
