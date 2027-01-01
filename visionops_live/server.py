"""FastAPI control plane. One local Uvicorn process owns the live source."""

import argparse
import asyncio
import os
import secrets
import socket
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import Literal
from urllib.request import ProxyHandler, build_opener

import uvicorn
from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from sqlalchemy.exc import SQLAlchemyError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from visionops_events import api, storage
from visionops_events.ingest import import_file, latest

from .hub import Hub, Run, idle

WEB = Path(__file__).with_name("web")


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["camera", "demo"]
    seconds: Literal[60, 300] = 60
    preview: StrictBool = True


class Stop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: str = Field(min_length=1, max_length=80, pattern="^[a-zA-Z0-9_]+$")


def allowed(headers):
    host = headers.get("host", "")
    return host.split(":")[0] in (
        "127.0.0.1",
        "localhost",
        "testserver",
    ) and headers.getlist("origin") == ["http://" + host]


def create_app(db, root=Path("outputs/v12"), python=None):
    storage.migrate(db)
    hub = Hub(db, root, python)
    token = secrets.token_urlsafe(24)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await asyncio.to_thread(hub.close)
            db.dispose()

    app = FastAPI(
        title="VisionOps Live",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.hub = hub
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    app.mount("/assets12", StaticFiles(directory=WEB), name="assets12")

    def guard(request):
        if not allowed(request.headers) or request.headers.get("x-visionops") != token:
            raise HTTPException(
                403, "Reload the local dashboard to control the source."
            )

    @app.get("/")
    @app.get("/live")
    def dashboard(request: Request):
        html = (
            (WEB / "index.html").read_text(encoding="utf-8").replace("{{TOKEN}}", token)
        )
        port = request.url.port or 80
        csp = (
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; "
            "img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            f"connect-src 'self' ws://127.0.0.1:{port} ws://localhost:{port}"
        )
        return HTMLResponse(
            html,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": csp,
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
            },
        )

    @app.get("/history")
    def history():
        return FileResponse(
            Path(api.__file__).with_name("viewer.html"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/live/health")
    def health():
        run = hub.current
        state = run.snapshot() if run else idle()
        return JSONResponse({
            "version": "V12.2",
            "database": db.dialect.name,
            **{k: state[k] for k in ("source", "status", "stage", "frame", "elapsed", "total", "error", "preview")},
        }, headers={"Cache-Control": "no-store"})

    @app.post("/live/start", status_code=202)
    def start(request: Request, payload: Start):
        guard(request)
        name = hub.start(payload.mode, payload.seconds, payload.preview)
        if not name:
            raise HTTPException(409, "A source is already running")
        return {"session": name}

    @app.post("/live/stop")
    def stop(request: Request, payload: Stop):
        guard(request)
        if not hub.stop(payload.session):
            raise HTTPException(409, "Session changed")
        return {"status": "stopping"}

    @app.get("/live/log")
    def log(after_id: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=250)):
        run = hub.current
        state = run.snapshot() if run else idle()
        rows = run.read(after_id, state["last_id"], limit) if run else []
        end = rows[-1]["id"] if rows else after_id
        return {
            "session": state["session"],
            "total": state["total"],
            "items": rows,
            "next_after": end if end < state["last_id"] else None,
        }

    @app.get("/live/report")
    def report():
        run = hub.current
        if not run:
            raise HTTPException(404, "No session")
        return JSONResponse(
            Run.report(run.snapshot()),
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": 'attachment; filename="'
                + run.folder.name
                + '.json"',
            },
        )

    @app.websocket("/live/ws")
    async def stream(ws: WebSocket):
        if not allowed(ws.headers):
            await ws.close(code=1008)
            return
        try:
            after = int(ws.query_params.get("after", "0"))
            if after < 0 or after > 2**31 - 1:
                raise ValueError
        except ValueError:
            await ws.close(code=1008)
            return
        session = ws.query_params.get("session", "")
        await ws.accept()
        last_signature = None
        sent = 0.0
        try:
            while True:
                run = hub.current
                state = run.snapshot() if run else idle()
                reset = state["session"] != session or after > state["last_id"]
                if reset:
                    session = state["session"]
                    after = 0
                signature = (session, state["status"], state["frame"], state["stage"])
                heartbeat = monotonic() - sent >= 1.5
                pending = state["last_id"] > after
                if signature != last_signature or pending or heartbeat:
                    # Only a new frame or session needs the in-memory preview.
                    data = {k: v for k, v in state.items() if k != "jpeg"}
                    if signature != last_signature and state.get("jpeg"):
                        data["jpeg"] = state["jpeg"]
                    rows = (
                        await asyncio.to_thread(run.read, after, state["last_id"])
                        if pending
                        else []
                    )
                    if pending and not rows:
                        await ws.close(code=1011)
                        return
                    await asyncio.wait_for(
                        ws.send_json({"state": data, "items": rows, "reset": reset}),
                        timeout=4,
                    )
                    if run:
                        run.viewer = monotonic()
                    if rows:
                        after = rows[-1]["id"]
                    last_signature = signature
                    sent = monotonic()
                await asyncio.sleep(0.01 if after < state["last_id"] else 0.10)
        except (TimeoutError, WebSocketDisconnect, OSError):
            return
        except SQLAlchemyError:
            await ws.close(code=1011)

    # The V11 endpoints keep their original addresses, validation and pagination.
    app.mount("/", api.create_app(db))
    return app


def open_browser(address):
    client = build_opener(ProxyHandler({}))
    for _ in range(60):
        try:
            with client.open(address + "/live/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(address)
                    return
        except OSError:
            sleep(0.2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    with socket.socket() as check:
        try:
            check.bind(("127.0.0.1", args.port))
        except OSError:
            raise SystemExit(
                f"Port {args.port} is busy. Close V12 or use Start-V12.cmd --port 8022."
            )
    db = storage.open_db(os.environ.get("VISIONOPS_DATABASE_URL"))
    app = create_app(db)
    previous = latest()
    if previous:
        try:
            print("Previous V10 session:", import_file(db, previous), flush=True)
        except (ValueError, OSError, SQLAlchemyError) as exc:
            print(
                "Skipped V10 import. Verify summary.json and events.jsonl.",
                type(exc).__name__,
                flush=True,
            )
    address = f"http://127.0.0.1:{args.port}"
    print(f"VisionOps V12.2 | {address} | {db.dialect.name} | Ctrl+C to stop", flush=True)
    if args.open:
        Thread(target=open_browser, args=(address,), daemon=True).start()
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        proxy_headers=False,
        ws="websockets-sansio",
        ws_per_message_deflate=False,
        ws_max_size=4096,
        timeout_graceful_shutdown=7,
    )


if __name__ == "__main__":
    main()
