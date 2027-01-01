"""Windows and Linux starter. The original camera environment stays untouched."""

import os
import subprocess
import sys
import venv
from pathlib import Path


def run():
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11+.")
    os.chdir(Path(__file__).resolve().parent)
    env = Path("outputs/v11/env")
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    stamp = env / "events-dependencies.txt"
    req = Path("requirements-events.txt")
    if not python.is_file():
        print("Creating a separate Python environment for V11...", flush=True)
        venv.create(env, with_pip=True)
    if not stamp.is_file() or stamp.read_bytes() != req.read_bytes():
        subprocess.run(
            [str(python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(req)],
            check=True,
        )
        stamp.write_bytes(req.read_bytes())
    args = sys.argv[1:]
    if "--postgres" in args:
        args.remove("--postgres")
        os.environ["VISIONOPS_DATABASE_URL"] = start_postgres()
    if "--test" in args:
        command = [
            "-m",
            "pytest",
            "-q",
            "tests/test_visionops_events.py",
            "tests/test_visionops_diagnostics.py",
        ]
        if os.environ.get("VISIONOPS_DATABASE_URL", "").startswith("postgresql"):
            os.environ["VISIONOPS_TEST_DATABASE_URL"] = os.environ["VISIONOPS_DATABASE_URL"]
    else:
        command = ["-m", "visionops_events", *args]
        if "--import-only" not in args and "--no-browser" not in args:
            command.append("--open")
        if "--no-browser" in command:
            command.remove("--no-browser")
    return subprocess.call([str(python), *command])


def start_postgres():
    """Explicit opt-in to the local Compose database. Credentials stay in outputs/."""
    import secrets
    import shutil

    if not shutil.which("docker"):
        raise SystemExit("Docker Desktop required for --postgres. Omit the flag for SQLite.")
    config = Path("outputs/v11/postgres.env")
    if not config.exists():
        with config.open("x", encoding="ascii") as out:
            out.write("VISIONOPS_PG_PASSWORD=" + secrets.token_hex(24) + "\n")
        config.chmod(0o600)
    password = config.read_text(encoding="ascii").strip().split("=", 1)[1]
    env = dict(os.environ, VISIONOPS_PG_PASSWORD=password)
    subprocess.run(
        ["docker", "compose", "-f", "compose.v11.yaml", "up", "-d", "--wait", "db"],
        env=env,
        check=True,
    )
    print(
        "To stop PostgreSQL later, run docker compose --env-file outputs/v11/postgres.env "
        "-f compose.v11.yaml stop db",
        flush=True,
    )
    return f"postgresql://visionops:{password}@127.0.0.1:55411/visionops"


if __name__ == "__main__":
    raise SystemExit(run())
