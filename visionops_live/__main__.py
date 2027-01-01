"""Launch V12 from the project's camera interpreter, with an isolated server."""

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def server_python():
    env = ROOT / "outputs/v12/env"
    exe = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    stamp = env / "installed-v12.txt"
    deps = [Path("requirements-events.txt"), Path("requirements-v12.txt")]
    spec = b"\n".join(p.read_bytes() for p in deps)
    fresh = not exe.is_file()
    if fresh:
        print(
            "Creating the V12 server environment. Camera packages stay unchanged.",
            flush=True,
        )
        venv.create(env, with_pip=True)
    if fresh or not stamp.is_file() or stamp.read_bytes() != spec:
        subprocess.run(
            [
                str(exe),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-r",
                str(deps[-1]),
            ],
            check=True,
        )
        stamp.write_bytes(spec)
    return exe


def main():
    os.chdir(ROOT)
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11+ from the VisionOps .venv.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test", action="store_true", help="Run tests without opening a camera"
    )
    parser.add_argument(
        "--postgres", action="store_true", help="Use the existing V11 Docker setup"
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8012)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a valid local port.")
    for file in [
        "src/ppe_ops.py",
        "src/ppe_check.py",
        "visionops_events/api.py",
        "visionops_events/viewer.html",
        "requirements-events.txt",
        "requirements-v12.txt",
    ]:
        if not Path(file).is_file():
            parser.error(f"Missing {file}. Copy V12 into your working V11 root.")
    exe = server_python()
    camera = ROOT / (
        ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
    )
    os.environ["VISIONOPS_CAMERA_PYTHON"] = str(
        camera if camera.is_file() else sys.executable
    )
    os.environ["PYTHONUTF8"] = "1"
    if args.postgres:
        from run_v11 import start_postgres

        Path("outputs/v11").mkdir(parents=True, exist_ok=True)
        os.environ["VISIONOPS_DATABASE_URL"] = start_postgres()
    if args.test:
        subprocess.run(
            [
                os.environ["VISIONOPS_CAMERA_PYTHON"],
                "-m",
                "pytest",
                "-q",
                "tests/test_v12_worker.py",
            ],
            check=True,
        )
        if os.environ.get("VISIONOPS_DATABASE_URL", "").startswith("postgresql"):
            os.environ["VISIONOPS_TEST_DATABASE_URL"] = os.environ[
                "VISIONOPS_DATABASE_URL"
            ]
        command = [
            "-m",
            "pytest",
            "-q",
            "tests/test_visionops_events.py",
            "tests/test_visionops_diagnostics.py",
            "tests/test_visionops_live.py",
        ]
    else:
        command = ["-m", "visionops_live.server", "--port", str(args.port)]
        if not args.no_browser:
            command.append("--open")
    with subprocess.Popen([str(exe), *command]) as proc:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            # The console sends Ctrl+C to the server as well. Allow a graceful shutdown.
            try:
                proc.wait(timeout=8)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                proc.terminate()
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
