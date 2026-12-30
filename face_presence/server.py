"""Face Presence: runs the camera process, decides who is there, serves the app's page and the entities."""

import base64
import binascii
import json
import logging
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

import entities
from people import People
from presence import Presence
from vision import Faces

_LOGGER = logging.getLogger("face_presence")

HERE = Path(__file__).parent
DATA = Path("/data")
FRAME = Path("/tmp/frame.jpg")
PORT = 8099
# the Supervisor lets only administrators in and forwards the request from this address
ALLOWED = {"172.30.32.2", "127.0.0.1"}
MAX_BODY = 16 * 1024 * 1024
SILENCE = 30  # seconds without a picture after which the camera process is restarted
PAUSE = 10  # seconds before a restart
CAMERA = [sys.executable, str(HERE / "camera.py")]


class App:
    def __init__(self, data: Path, away_delay: float, camera: list[str] = CAMERA) -> None:
        self.lock = threading.RLock()
        self.off = data / "recognition_off"  # the choice survives a restart
        self.enabled = threading.Event()
        if not self.off.exists():
            self.enabled.set()
        self.people = People(data / "people", Faces())
        self.presence = Presence(away_delay)
        self.entities = entities.Entities(self.switch)
        self.command = camera
        self.process: subprocess.Popen | None = None
        self.heard = 0.0  # when the camera process last said something
        self.sees = False  # the camera works
        self.face: str | None = None  # the last face: good, small, turned
        self.similarity: float | None = None

    def switch(self, on: bool) -> None:
        with self.lock:
            if on:
                self.off.unlink(missing_ok=True)
                self.enabled.set()
            else:
                self.off.touch()
                self.enabled.clear()
                self._forget()
                if self.process:
                    self.process.kill()
            self.publish()

    def _forget(self) -> None:
        self.presence.leave()
        self.face = self.similarity = None
        FRAME.unlink(missing_ok=True)

    def observe(self, seen: dict) -> None:
        """One line of the camera process."""
        with self.lock:
            if not self.enabled.is_set():
                return
            now = self.heard = time.monotonic()
            self.sees = True
            identity = None
            if "face" in seen:
                self.face = seen["face"]
                self.similarity = None
            if "vector" in seen:
                identity, self.similarity = self.people.who(np.array(seen["vector"]))
            self.presence.observe(now, seen["moving"], bool(seen.get("face")), identity)
            self.publish()

    def tick(self) -> None:
        with self.lock:
            now = time.monotonic()
            self.presence.tick(now)
            if self.process and now - self.heard > SILENCE:
                _LOGGER.error("no picture for %d seconds, the camera is restarted", SILENCE)
                self.process.kill()
            self.publish()

    def publish(self) -> None:
        on = self.enabled.is_set()
        self.entities.publish(
            {
                entities.CAMERA: "online" if self.sees or not on else "offline",
                entities.SOMEONE: "ON" if self.presence.someone else "OFF",
                entities.PERSON: self.presence.person,
                entities.RECOGNITION: "ON" if on else "OFF",
            }
        )

    def state(self) -> dict:
        with self.lock:
            return {
                "recognition": self.enabled.is_set(),
                "camera": self.sees,
                "mqtt": self.entities.connected,
                "someone": self.presence.someone,
                "person": self.presence.person,
                "face": self.face,
                "similarity": self.similarity,
                "people": [
                    {"id": key, "name": person.name, "pictures": len(person.vectors)}
                    for key, person in self.people.people.items()
                ],
            }

    def watch(self) -> None:
        """Keep the camera process running while recognition is on."""
        while True:
            self.enabled.wait()
            with self.lock:
                if not self.enabled.is_set():
                    continue
                self.heard = time.monotonic()
                self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, text=True)
            with self.process.stdout as lines:
                for line in lines:
                    self.observe(json.loads(line))
            code = self.process.wait()
            with self.lock:
                self.process = None
                self.sees = False
                self.publish()
            if self.enabled.is_set():
                _LOGGER.error("the camera process ended with code %d, next try in %d seconds", code, PAUSE)
                time.sleep(PAUSE)


class Page(BaseHTTPRequestHandler):
    app: App

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        if self.client_address[0] not in ALLOWED:
            self.send_error(403)
            return False
        self.route = self.path.split("?")[0].strip("/").split("/")
        return True

    def answer(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def answer_json(self, value: dict, status: int = 200) -> None:
        self.answer(json.dumps(value).encode(), "application/json", status)

    def body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self.close_connection = True
            raise ValueError("too_big")
        body = json.loads(self.rfile.read(length))
        if not isinstance(body, dict):
            raise ValueError("bad_request")
        return body

    def do_GET(self) -> None:
        match self.route:
            case [""]:
                self.answer((HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
            case ["state"]:
                self.answer_json(self.app.state())
            case ["frame.jpg"]:
                self.picture(read(FRAME))
            case ["people", key]:
                self.picture(self.app.people.picture(key))
            case _:
                self.send_error(404)

    def picture(self, body: bytes | None) -> None:
        if body:
            self.answer(body, "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        try:
            match self.route:
                case ["people"]:
                    body = self.body()
                    encoded = base64.b64decode(body["picture"], validate=True) if body.get("picture") else read(FRAME)
                    if not encoded:
                        raise ValueError("no_picture")
                    image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
                    with self.app.lock:
                        self.app.people.add(str(body.get("name", "")), image)
                    self.answer_json({})
                case ["recognition"]:
                    self.app.switch(self.body().get("on") is True)
                    self.answer_json({})
                case _:
                    self.send_error(404)
        except (json.JSONDecodeError, UnicodeDecodeError, binascii.Error, cv2.error):
            self.answer_json({"error": "bad_request"}, 400)
        except ValueError as error:
            self.answer_json({"error": str(error)}, 400)

    def do_DELETE(self) -> None:
        match self.route:
            case ["people", key] if key in self.app.people.people:
                with self.app.lock:
                    self.app.people.remove(key)
                self.answer_json({})
            case _:
                self.send_error(404)

    def log_message(self, *args) -> None:
        pass


def read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # how the Supervisor stops the app
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    options = json.loads(read(DATA / "options.json") or "{}")
    app = App(DATA, options.get("away_delay", 30))
    _LOGGER.info("ready: %d people known", len(app.people.people))
    Page.app = app
    app.entities.start()
    threading.Thread(target=app.watch, daemon=True).start()
    threading.Thread(target=ThreadingHTTPServer(("", PORT), Page).serve_forever, daemon=True).start()
    while True:
        app.tick()
        time.sleep(1)


if __name__ == "__main__":
    main()
