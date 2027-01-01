"""Start the local event service or replay a saved V10 session."""

import argparse
import os
import webbrowser
from pathlib import Path
from threading import Thread
from time import sleep
from urllib.request import ProxyHandler, build_opener

import uvicorn
from sqlalchemy.exc import SQLAlchemyError

from .api import create_app
from .ingest import import_file, latest
from .storage import migrate, open_db


def open_when_ready(port):
    address = f"http://127.0.0.1:{port}"
    direct = build_opener(ProxyHandler({}))
    for _ in range(100):
        try:
            with direct.open(address + "/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(address)
                    return
        except OSError:
            pass
        sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", type=Path, help="V10 session directory, summary.json, or events.jsonl"
    )
    parser.add_argument("--import-only", action="store_true", help="Import a session, then exit")
    parser.add_argument(
        "--no-import", action="store_true", help="Do not read the latest V10 session"
    )
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--open", action="store_true", help="Open the local viewer when ready")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a valid port")
    if args.no_import and (args.file or args.import_only):
        parser.error("Cannot combine --no-import with --file or --import-only")
    path = None if args.no_import else args.file or latest()
    if args.import_only and not path:
        parser.error("No V10 session. Use --file to select one.")
    url = os.environ.get("VISIONOPS_DATABASE_URL")
    db = open_db(url)
    print("VisionOps V11 | Database:", db.dialect.name, flush=True)
    result = None
    try:
        migrate(db)
        if path:
            result = import_file(db, path)
            print("Session:", path, result, flush=True)
        elif not args.no_import:
            print("No V10 summary in outputs/ops_*. Start from your project root or use --file.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except SQLAlchemyError:
        parser.error("Database unavailable. Verify VISIONOPS_DATABASE_URL and database access.")
    if args.import_only:
        db.dispose()
        return
    print(f"Open http://127.0.0.1:{args.port}/  |  Ctrl+C to stop", flush=True)
    if args.open:
        Thread(target=open_when_ready, args=(args.port,), daemon=True).start()
    uvicorn.run(
        create_app(db, initial=result),
        host="127.0.0.1",
        port=args.port,
        proxy_headers=False,
        access_log=False,
    )


if __name__ == "__main__":
    main()
