"""Runs the checks and shows the report on the app's page in Home Assistant."""

import html
import json
import logging
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from checks import CHECKS, SNAPSHOT, forget_network

_LOGGER = logging.getLogger("face_presence")

PORT = 8099
# Home Assistant checks who opens the page and forwards the request from this address
ALLOWED = {"172.30.32.2", "127.0.0.1"}
TIMEOUT = 60
# the first start copies the network into the camera, which is slow
TIMEOUTS = {"camera_network": 300}
SCRIPT = Path(__file__).parent / "checks.py"


def run_check(name: str, script: Path = SCRIPT, timeout: float | None = None) -> dict:
    """The result of one check; a crash or a hang of a camera or Hailo library does not reach the server."""
    with tempfile.TemporaryDirectory() as folder:
        answer = Path(folder) / "answer.json"
        try:
            process = subprocess.run(
                [sys.executable, str(script), name, str(answer)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout or TIMEOUTS.get(name, TIMEOUT),
            )
        except subprocess.TimeoutExpired as error:
            return {"ok": False, "error": "no answer in time", "log": tail(error.stdout)}
        if process.returncode == 0 and answer.exists():
            return {"ok": True} | json.loads(answer.read_text())
        return {"ok": False, "error": f"exit code {process.returncode}", "log": tail(process.stdout)}


def tail(output: bytes | None, lines: int = 25) -> list[str]:
    return (output or b"").decode(errors="replace").splitlines()[-lines:]


class Report:
    def __init__(self) -> None:
        self.results: dict[str, dict] = {}
        self.running = threading.Lock()

    def start(self) -> None:
        if self.running.acquire(blocking=False):
            self.results = {}
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            for name in CHECKS:
                self.results[name] = result = run_check(name)
                _LOGGER.info("%s: %s", name, json.dumps(result))
            forget_network()  # also after a check that was stopped
        except OSError as error:
            _LOGGER.error("the camera may need a restart of the host: %s", error)
        finally:
            self.running.release()


class Page(BaseHTTPRequestHandler):
    report: Report

    def allowed(self) -> bool:
        if self.client_address[0] in ALLOWED:
            return True
        self.send_error(403)
        return False

    def answer(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self.allowed():
            return
        path = self.path.split("?")[0].strip("/")
        if path == "report.json":
            body = {"running": self.report.running.locked(), "results": self.report.results}
            self.answer(json.dumps(body).encode(), "application/json")
        elif path == "snapshot.jpg" and SNAPSHOT.exists():
            self.answer(SNAPSHOT.read_bytes(), "image/jpeg")
        elif path == "":
            self.answer(render(self.report).encode(), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if not self.allowed():
            return
        if self.path.strip("/") != "run":
            self.send_error(404)
            return
        self.report.start()
        self.send_response(303)
        self.send_header("Location", "./")
        self.end_headers()

    def log_message(self, *args) -> None:
        pass


def render(report: Report) -> str:
    running = report.running.locked()
    rows = "".join(
        f"<h2>{'✅' if result['ok'] else '❌'} {html.escape(name)}</h2>"
        f"<pre>{html.escape(json.dumps(result, indent=2, ensure_ascii=False))}</pre>"
        for name, result in list(report.results.items())
    )
    picture = "<img src='snapshot.jpg' alt='camera' style='max-width:100%'>" if SNAPSHOT.exists() else ""
    return (
        "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        + ("<meta http-equiv='refresh' content='3'>" if running else "")
        + "<title>Face Presence</title><body style='font-family:sans-serif;max-width:60rem;margin:auto;padding:1rem'>"
        + "<h1>Face Presence: hardware check</h1>"
        + ("<p>Running…</p>" if running else "<form method='post' action='run'><button>Run again</button></form>")
        + rows
        + picture
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    Page.report = Report()
    Page.report.start()
    ThreadingHTTPServer(("", PORT), Page).serve_forever()
