"""Local event API. Run with python -m visionops_events from the project root."""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import AwareDatetime
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import storage
from .diagnostics import latest_check
from .models import Event, Kind, Name


def create_app(db, initial=None):
    @asynccontextmanager
    async def lifespan(app):
        storage.migrate(db)
        try:
            yield
        finally:
            db.dispose()

    app = FastAPI(title="VisionOps · Event log", version="11.0", lifespan=lifespan, redoc_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )

    @app.exception_handler(SQLAlchemyError)
    async def unavailable(request: Request, exc: SQLAlchemyError):
        return JSONResponse(status_code=503, content={"detail": "Event storage unavailable"})

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        # No echo of potentially large input or non-finite floats.
        return JSONResponse(
            status_code=422,
            content={"detail": [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]},
        )

    @app.get("/", include_in_schema=False)
    def viewer():
        return FileResponse(
            Path(__file__).with_name("viewer.html"), headers={"Cache-Control": "no-store"}
        )

    @app.get("/diagnostics")
    def diagnostic():
        """A separate 34-second single-person check, independent of the selected V10 session."""
        return latest_check()

    @app.get("/health")
    def health():
        with db.connect() as conn:
            conn.execute(select(storage.c.id).limit(1))
            version = conn.scalar(
                select(storage.versions.c.version)
                .order_by(storage.versions.c.version.desc())
                .limit(1)
            )
        return {"status": "ok", "database": db.dialect.name, "schema": version, "initial": initial}

    @app.post(
        "/events",
        status_code=201,
        responses={
            200: {"description": "Already stored"},
            409: {"description": "Conflicting event"},
        },
    )
    def receive(event: Event, response: Response):
        """Send one dated V10 JSONL record. Replaying the same record is safe."""
        if not event.utc:
            raise HTTPException(422, "UTC is required for live events")
        try:
            with db.begin() as conn:
                event_id, status = storage.append(conn, event)
        except storage.EventConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        if status != "inserted":
            response.status_code = 200
        return {"id": event_id, "status": status}

    @app.get("/events")
    def list_events(
        camera: int | None = Query(None, ge=0, le=2**31 - 1),
        session: Name | None = None,
        kind: Kind | None = None,
        track_id: int | None = Query(None, gt=0, le=2**31 - 1),
        start: AwareDatetime | None = None,
        end: AwareDatetime | None = None,
        after_id: int = Query(0, ge=0, le=2**31 - 1),
        limit: int = Query(100, ge=1, le=250),
    ):
        """Page in insertion order. UTC range [start,end) excludes undated summaries."""

        def utc(value: datetime | None):
            try:
                return value.astimezone(UTC) if value else None
            except OverflowError as exc:
                raise HTTPException(422, "Timestamp outside UTC range") from exc

        start, end = utc(start), utc(end)
        if start and end and start >= end:
            raise HTTPException(422, "start must be earlier than end")
        with db.connect() as conn:
            return storage.page(
                conn,
                camera=camera,
                session=session,
                kind=kind,
                track_id=track_id,
                start=start,
                end=end,
                after_id=after_id,
                limit=limit,
            )

    @app.get("/sessions")
    def list_sessions():
        """Most recent 100 camera sessions by ingestion order."""
        with db.connect() as conn:
            return storage.sessions(conn)

    return app
