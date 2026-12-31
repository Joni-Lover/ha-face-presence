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
from collections.abc import Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

import arcface
import entities
from objects import PERSON
from people import People
from presence import NOBODY, SOMEONE, Everyone, Presence
from vision import Faces

_LOGGER = logging.getLogger("face_presence")

HERE = Path(__file__).parent
DATA = Path("/data")
FRAME = Path("/tmp/frame.jpg")
VIDEO = Path("/tmp/video.jpg")
WATCHED = Path("/tmp/watched")
PORT = 8099
# the Supervisor lets only administrators in and forwards the request from this address
ALLOWED = {"172.30.32.2", "127.0.0.1"}
MAX_BODY = 16 * 1024 * 1024
SILENCE = 30  # seconds without a picture after which the camera process is restarted
PAUSE = 10  # seconds before a restart
OBJECT_GONE = 10  # seconds without an object after which it is gone
CAMERA = [sys.executable, str(HERE / "camera.py"), str(DATA / "people")]


class App:
    def __init__(
        self,
        data: Path,
        away_delay: float,
        camera: list[str] = CAMERA,
        objects: Iterable[str] = (),
        snapshots: bool = False,
    ) -> None:
        self.lock = threading.RLock()
        self.off = data / "recognition_off"  # the choice survives a restart
        self.enabled = threading.Event()
        if not self.off.exists():
            self.enabled.set()
        self.people = People(data / "people", Faces())
        self.presence = Presence(away_delay)
        self.everyone = Everyone(away_delay)
        self.objects = {name: Presence(OBJECT_GONE) for name in objects}  # the chosen ones
        self.entities = entities.Entities(self.switch, self.objects, self.snapshot if snapshots else None)
        self.command = camera
        self.process: subprocess.Popen | None = None
        self.heard = 0.0  # when the camera process last said something
        self.sees = False  # the camera works
        self.face: str | None = None  # the last face: good, small, turned
        self.similarity: float | None = None
        self.visible: list[str] | None = None  # everything Hailo sees, None without Hailo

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

    def snapshot(self) -> bytes | None:
        """The newest picture, None while the camera is off or does not work."""
        with self.lock:
            return read(FRAME) if self.enabled.is_set() and self.sees else None

    def _forget(self) -> None:
        for presence in (self.presence, self.everyone, *self.objects.values()):
            presence.leave()
        self.face = self.similarity = self.visible = None
        FRAME.unlink(missing_ok=True)
        VIDEO.unlink(missing_ok=True)

    def observe(self, seen: dict) -> None:
        """One line of the camera process."""
        with self.lock:
            if not self.enabled.is_set():
                return
            now = self.heard = time.monotonic()
            self.sees = True
            if "face" in seen:
                self.face = seen["face"]
                self.similarity = None
            faces = seen.get("faces", ())
            if faces:
                self.similarity = faces[0][1]
            self.visible = seen.get("objects")
            active = seen["moving"] if self.visible is None else PERSON in self.visible
            self.presence.observe(now, active, bool(seen.get("face")))
            if self.presence.someone:
                self.everyone.observe(now, seen.get("people"), [(name, box) for name, _, box in faces])
                if self.everyone.stays(now):
                    self.presence.last_sign = now
            else:
                self.everyone.leave()
            for name, presence in self.objects.items():
                presence.observe(now, name in (self.visible or ()))
            self.publish()

    def tick(self) -> None:
        with self.lock:
            now = time.monotonic()
            for presence in (self.presence, self.everyone, *self.objects.values()):
                presence.tick(now)
            if not self.presence.someone:
                self.everyone.leave()
            if self.process and now - self.heard > SILENCE:
                _LOGGER.error("no picture for %d seconds, the camera is restarted", SILENCE)
                self.process.kill()
            self.publish()

    def here(self) -> list[str]:
        """Everybody in the picture."""
        # movement without a face, when nothing else finds people
        unseen = [SOMEONE] if self.presence.someone and self.visible is None else []
        return self.everyone.here() or unseen

    def publish(self) -> None:
        on = self.enabled.is_set()
        self.entities.publish(
            {
                entities.CAMERA: "online" if self.sees or not on else "offline",
                entities.SOMEONE: "ON" if self.presence.someone else "OFF",
                entities.PERSON: self.everyone.person(),
                entities.PEOPLE: ", ".join(self.here())[: entities.MAX_STATE] or NOBODY,
                entities.RECOGNITION: "ON" if on else "OFF",
                entities.HAILO: "online" if self.visible is not None or not on else "offline",
            }
            | {entities.object_topic(name): "ON" if thing.someone else "OFF" for name, thing in self.objects.items()}
        )

    def state(self) -> dict:
        with self.lock:
            return {
                "recognition": self.enabled.is_set(),
                "camera": self.sees,
                "mqtt": self.entities.connected,
                "someone": self.presence.someone,
                "person": self.everyone.person(),
                "here": self.here() or ([SOMEONE] if self.presence.someone else []),
                "face": self.face,
                "similarity": self.similarity,
                "objects": self.visible,
                "people": [
                    {"id": key, "name": person.name, "pictures": person.pictures}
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
                self.visible = None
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
            case ["video"]:
                self.video()
            case ["people", key]:
                self.picture(self.app.people.picture(key))
            case _:
                self.send_error(404)

    def picture(self, body: bytes | None) -> None:
        if body:
            self.answer(body, "image/jpeg")
        else:
            self.send_error(404)

    def video(self) -> None:
        """The newest picture again and again, until the page is closed or the camera stops.

        Each one comes after its length in four bytes. The usual multipart/x-mixed-replace does not work here:
        Home Assistant forwards its content type without the boundary. A slow connection gets fewer pictures.
        """
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        sent = changed(VIDEO)  # left over from the last time
        try:
            while self.app.enabled.is_set() and self.app.sees:
                WATCHED.touch()
                newest = changed(VIDEO)
                if newest != sent and (picture := read(VIDEO)):
                    sent = newest
                    self.wfile.write(len(picture).to_bytes(4) + picture)
                time.sleep(0.005)
        except ConnectionError:
            pass  # the page was closed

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


def changed(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # how the Supervisor stops the app
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    options = json.loads(read(DATA / "options.json") or "{}")
    hailo = options.get("hailo", True)
    camera = CAMERA if hailo else [*CAMERA, "--no-hailo"]
    snapshots = options.get("snapshots", False)
    app = App(DATA, options.get("away_delay", 30), camera, options.get("objects", ()), snapshots)
    _LOGGER.info("ready: %d people known", len(app.people.people))
    Page.app = app
    app.entities.start()

    def watch() -> None:
        model = DATA / "arcface_r50.hef"
        if hailo and options.get("face_model") == "arcface_r50" and arcface.download(model):
            app.command = [*app.command, "--arcface", str(model)]
        app.watch()

    threading.Thread(target=watch, daemon=True).start()
    threading.Thread(target=ThreadingHTTPServer(("", PORT), Page).serve_forever, daemon=True).start()
    while True:
        app.tick()
        time.sleep(1)


if __name__ == "__main__":
    main()
