"""Transactional event log. PostgreSQL for integration, SQLite for an offline run."""

from datetime import UTC
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import make_url

from .models import clock_string


class EventConflict(ValueError):
    """An existing event has different content. Do not overwrite it on a retry."""


meta = sa.MetaData()
versions = sa.Table("visionops_schema", meta, sa.Column("version", sa.Integer, primary_key=True))
# One camera may generate two PPE reviews in the very same frame.
# A non-null key component keeps NULL uniqueness semantics out of retries.
KEY = ("camera", "session", "frame_id", "track_id", "kind", "part_key")
events = sa.Table(
    "visionops_events",
    meta,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("camera", sa.Integer, nullable=False),
    sa.Column("session", sa.String(128), nullable=False),
    sa.Column("model", sa.String(128), nullable=False),
    sa.Column("frame_id", sa.Integer, nullable=False),
    sa.Column("track_id", sa.Integer, nullable=False),
    sa.Column("kind", sa.String(16), nullable=False),
    sa.Column("part_key", sa.String(8), nullable=False),
    sa.Column("elapsed_s", sa.Float(53), nullable=False),
    sa.Column("utc", sa.DateTime(timezone=True)),
    sa.Column("details", sa.JSON, nullable=False),
    sa.UniqueConstraint(*KEY, name="uq_visionops_observation"),
    sa.CheckConstraint("camera >= 0 AND track_id > 0 AND frame_id > 0 AND elapsed_s >= 0"),
    sa.CheckConstraint("kind IN ('CROSS','ENTER','EXIT','LOST','ALERT','PPE_REVIEW')"),
    sa.CheckConstraint(
        "(kind = 'PPE_REVIEW' AND part_key IN ('helmet','vest')) OR "
        "(kind <> 'PPE_REVIEW' AND part_key = '')"
    ),
)
c = events.c
sa.Index("ix_visionops_time", c.camera, c.utc)
sa.Index("ix_visionops_kind", c.kind, c.id)
sa.Index("ix_visionops_session", c.session, c.camera, c.id)
CORE = {"camera", "session", "model", "frame_id", "track_id", "kind", "elapsed_s", "utc"}


def open_db(url=None):
    if url is None:
        path = Path("outputs/v11/events.sqlite3").resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        url = sa.URL.create("sqlite", database=str(path))
    url = make_url(url)
    if url.get_backend_name() == "postgresql":
        url = url.set(drivername="postgresql+psycopg")
        return sa.create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 5})
    if url.get_backend_name() != "sqlite":
        raise ValueError("Expected a PostgreSQL or SQLite URL")
    return sa.create_engine(url, connect_args={"check_same_thread": False, "timeout": 10})


def migrate(db):
    """Applied once per database, including on a cold start with concurrent workers."""
    with db.begin() as conn:
        if conn.dialect.name == "postgresql":
            conn.execute(sa.text("SELECT pg_advisory_xact_lock(117699211)"))
        else:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        versions.create(conn, checkfirst=True)
        version = conn.scalar(sa.select(sa.func.max(versions.c.version))) or 0
        if version > 1:
            raise RuntimeError("Database is newer than this application")
        if version < 1:
            events.create(conn)
            conn.execute(versions.insert().values(version=1))


def as_utc(value):
    if value is None:
        return None
    # SQLite stores normalized, timezone-free values. All writes are UTC.
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def serialize(row):
    result = {k: row[k] for k in CORE}
    result["utc"] = clock_string(as_utc(row["utc"])) if row["utc"] else None
    return dict(result, id=row["id"], **row["details"])


def append(conn, event):
    values = event.model_dump(include=CORE)
    values.update(part_key=getattr(event, "part", ""), details=event.model_dump(exclude=CORE))
    pg = conn.dialect.name == "postgresql"
    insert = pg_insert if pg else sqlite_insert
    stmt = insert(events).values(**values).on_conflict_do_nothing(index_elements=list(KEY))
    new_id = conn.scalar(stmt.returning(c.id))
    if new_id is not None:
        return new_id, "inserted"

    find = sa.select(events).where(*(c[k] == values[k] for k in KEY))
    old = conn.execute(find.with_for_update() if pg else find).mappings().one()
    old_utc = as_utc(old["utc"])
    if any(old[k] != v for k, v in values.items() if k != "utc") or (
        old_utc and event.utc and old_utc != event.utc
    ):
        raise EventConflict(f"Conflicting observation for event {old['id']}")
    if not old_utc and event.utc:
        conn.execute(events.update().where(c.id == old["id"]).values(utc=event.utc))
        return old["id"], "timestamp_added"
    return old["id"], "duplicate"


def page(
    conn,
    *,
    camera=None,
    session=None,
    kind=None,
    track_id=None,
    start=None,
    end=None,
    after_id=0,
    limit=100,
):
    stmt = sa.select(events).where(c.id > after_id)
    for column, value in [
        (c.camera, camera),
        (c.session, session),
        (c.kind, kind),
        (c.track_id, track_id),
    ]:
        if value is not None:
            stmt = stmt.where(column == value)
    # An undated summary cannot match a wall-clock time filter.
    if start is not None:
        stmt = stmt.where(c.utc >= start.astimezone(UTC))
    if end is not None:
        stmt = stmt.where(c.utc < end.astimezone(UTC))
    rows = conn.execute(stmt.order_by(c.id).limit(limit + 1)).mappings().all()
    items = [serialize(row) for row in rows[:limit]]
    return {"items": items, "next_after": items[-1]["id"] if len(rows) > limit else None}


def sessions(conn):
    stmt = (
        sa.select(
            c.camera,
            c.session,
            sa.func.count().label("total"),
            sa.func.count(c.utc).label("dated"),
        )
        .group_by(c.camera, c.session)
        .order_by(sa.func.max(c.id).desc())
        .limit(100)
    )
    return [dict(row) for row in conn.execute(stmt).mappings()]
