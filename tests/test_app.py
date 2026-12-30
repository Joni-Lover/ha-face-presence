"""Tests of the app without a camera, models or a broker: faces are made up by FakeFaces."""

import base64
import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "face_presence"))
import camera  # noqa: E402
import entities  # noqa: E402
import server  # noqa: E402
from people import People  # noqa: E402
from presence import NOBODY, STRANGER, Presence  # noqa: E402
from vision import flaw  # noqa: E402


def face(size: float = 200, nose: float = 0.5, x: float = 100) -> np.ndarray:
    """A face as the detector returns it; `nose` is its place between the eyes."""
    eyes = [x + 0.3 * size, 100, x + 0.7 * size, 100]
    return np.array([x, 50, size, size, *eyes, x + (0.3 + 0.4 * nose) * size, 150, 0, 0, 0, 0, 0.9], np.float32)


class FakeFaces:
    """The colour of the picture decides whose face it is."""

    def __init__(self, *args) -> None:
        self.found = [face()]
        self.searches = 0

    def find(self, image: np.ndarray) -> list[np.ndarray]:
        self.searches += 1
        return self.found

    def describe(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        vector = image.reshape(-1, 3).mean(axis=0) + 0.001
        return vector / np.linalg.norm(vector)


def picture(*color: int) -> np.ndarray:
    return np.full((400, 400, 3), color, np.uint8)


BLUE, GREEN, RED = picture(255, 0, 0), picture(0, 255, 0), picture(0, 0, 255)


def encoded(image: np.ndarray) -> str:
    return base64.b64encode(cv2.imencode(".jpg", image)[1].tobytes()).decode()


def wait_for(condition, seconds: float = 10) -> None:
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("it did not happen in time")
        time.sleep(0.02)


class Folder(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)


class PresenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.presence = Presence(away_delay=30)

    def see(self, now: float, moving=False, face=False, identity=None, times=1) -> tuple[bool, str]:
        for _ in range(times):
            self.presence.observe(now, moving, face, identity)
        return self.presence.someone, self.presence.person

    def test_a_name_needs_three_matches(self) -> None:
        self.assertEqual(self.see(1, face=True, identity="Ann", times=2), (True, NOBODY))
        self.assertEqual(self.see(2, face=True, identity="Ann"), (True, "Ann"))

    def test_single_mistakes_do_not_change_the_name(self) -> None:
        self.see(1, face=True, identity="Ann", times=5)
        self.assertEqual(self.see(2, face=True, identity="Bob", times=2), (True, "Ann"))
        self.assertEqual(self.see(3, face=True, identity="Bob"), (True, "Bob"))

    def test_a_stranger_needs_all_votes(self) -> None:
        self.assertEqual(self.see(1, face=True, identity=STRANGER, times=4), (True, NOBODY))
        self.assertEqual(self.see(1, face=True, identity=STRANGER), (True, STRANGER))

    def test_a_change_of_light_is_nobody(self) -> None:
        self.see(1, moving=True, times=2)
        self.assertEqual(self.see(1), (False, NOBODY))

    def test_movement_is_someone(self) -> None:
        self.assertEqual(self.see(1, moving=True, times=3), (True, NOBODY))

    def test_the_name_stays_while_there_is_movement(self) -> None:
        self.see(1, face=True, identity="Ann", times=3)
        self.assertEqual(self.see(25, moving=True), (True, "Ann"))
        self.assertEqual(self.see(54), (True, "Ann"))
        self.assertEqual(self.see(56), (False, NOBODY))

    def test_nobody_after_the_delay_without_pictures(self) -> None:
        self.see(1, face=True, identity="Ann", times=3)
        self.presence.tick(32)
        self.assertEqual(self.see(32, face=True, identity="Ann"), (True, NOBODY))


class WatcherTest(unittest.TestCase):
    def setUp(self) -> None:
        self.faces = FakeFaces()
        self.faces.found = []
        self.watcher = camera.Watcher(self.faces)
        self.room = np.full((720, 1280, 3), 90, np.uint8)
        self.person = self.room.copy()
        self.person[200:600, 400:700] = 200

    def look(self, image: np.ndarray, now: float) -> dict:
        """What the server gets, which is JSON."""
        return json.loads(json.dumps(self.watcher.look(image, now)))

    def test_an_empty_room_is_not_searched(self) -> None:
        self.look(self.room, 0)
        self.assertEqual(self.look(self.room, 11), {"moving": False})
        self.assertEqual(self.faces.searches, 1)

    def test_movement_starts_the_search_and_a_face_keeps_it(self) -> None:
        self.look(self.room, 0)
        self.look(self.room, 20)
        self.faces.found = [face()]
        seen = self.look(self.person, 21)
        self.assertEqual((seen["moving"], seen["face"], len(seen["vector"])), (True, "good", 3))
        self.assertEqual(self.look(self.person, 21.2), {"moving": False})
        self.assertEqual(self.look(self.person, 30)["face"], "good")
        self.assertEqual(self.look(self.person, 39)["face"], "good")

    def test_light_is_not_movement(self) -> None:
        self.look(self.room, 0)
        self.assertEqual(self.look(self.room + 60, 20), {"moving": False})

    def test_a_turned_face_is_not_described(self) -> None:
        self.faces.found = [face(nose=1)]
        self.assertEqual(self.look(self.room, 0), {"moving": True, "face": "turned"})

    def test_flaws(self) -> None:
        self.assertEqual([flaw(face()), flaw(face(size=40)), flaw(face(nose=0.05))], [None, "small", "turned"])


class PeopleTest(Folder):
    def setUp(self) -> None:
        super().setUp()
        self.faces = FakeFaces()
        self.people = People(self.folder, self.faces)

    def names(self, people: People) -> list[tuple[str, int]]:
        return [(person.name, len(person.vectors)) for person in people.people.values()]

    def who(self, people: People, image: np.ndarray) -> str:
        return people.who(self.faces.describe(image, None))[0]

    def test_people_survive_a_restart(self) -> None:
        self.people.add("  Анна   Б ", BLUE)
        self.people.add("анна б", GREEN)
        self.people.add("Bob", RED)
        for people in (self.people, People(self.folder, self.faces)):
            self.assertEqual(sorted(self.names(people)), [("Bob", 1), ("Анна Б", 2)])
            self.assertEqual([self.who(people, image) for image in (BLUE, GREEN, RED)], ["Анна Б", "Анна Б", "Bob"])

    def test_a_stranger(self) -> None:
        self.assertEqual(self.who(self.people, BLUE), STRANGER)
        self.people.add("Ann", BLUE)
        self.assertEqual(self.who(self.people, RED), STRANGER)

    def test_removed_from_the_disk(self) -> None:
        self.people.add("Ann", BLUE)
        self.people.remove(next(iter(self.people.people)))
        self.assertEqual((self.who(self.people, BLUE), list(self.folder.iterdir())), (STRANGER, []))

    def test_what_cannot_be_added(self) -> None:
        cases = [
            ("bad_name", " ", BLUE, [face()]),
            ("bad_name", "x" * 41, BLUE, [face()]),
            ("bad_name", "Nobody", BLUE, [face()]),
            ("not_a_picture", "Ann", None, [face()]),
            ("no_face", "Ann", BLUE, []),
            ("small", "Ann", BLUE, [face(size=40)]),
            ("turned", "Ann", BLUE, [face(nose=1)]),
            ("several_faces", "Ann", BLUE, [face(), face(size=150)]),
        ]
        for error, name, image, found in cases:
            with self.subTest(error), self.assertRaisesRegex(ValueError, error):
                self.faces.found = found
                self.people.add(name, image)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_somebody_far_behind_does_not_matter(self) -> None:
        self.faces.found = [face(), face(size=40)]
        self.people.add("Ann", BLUE)
        self.assertEqual(self.names(self.people), [("Ann", 1)])


class AppCase(Folder):
    camera = "import time; time.sleep(60)"

    def setUp(self) -> None:
        super().setUp()
        for target, value in {
            "server.Faces": FakeFaces,
            "server.FRAME": self.folder / "frame.jpg",
            "server.PAUSE": 0.1,
        }.items():
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = self.make()

    def make(self) -> server.App:
        return server.App(self.folder, 30, [sys.executable, "-u", "-c", self.camera])

    def watch(self) -> None:
        threading.Thread(target=self.app.watch, daemon=True).start()
        self.addCleanup(self.app.switch, False)


class PageTest(AppCase):
    def setUp(self) -> None:
        super().setUp()
        page = type("TestPage", (server.Page,), {"app": self.app})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), page)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, method: str, path: str, body: dict | bytes | None = None) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path, json.dumps(body) if isinstance(body, dict) else body)
        response = connection.getresponse()
        return response.status, response.read()

    def test_the_page(self) -> None:
        status, body = self.ask("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"<title>Face Presence</title>", body)

    def test_add_show_and_delete_a_person(self) -> None:
        self.assertEqual(self.ask("POST", "/people", {"name": "Ann", "picture": encoded(BLUE)}), (200, b"{}"))
        [person] = json.loads(self.ask("GET", "/state")[1])["people"]
        self.assertEqual((person["name"], person["pictures"]), ("Ann", 1))
        self.assertEqual(self.ask("GET", f"/people/{person['id']}")[1][:2], b"\xff\xd8")
        self.assertEqual(self.ask("DELETE", f"/people/{person['id']}")[0], 200)
        self.assertEqual(json.loads(self.ask("GET", "/state")[1])["people"], [])

    def test_the_live_picture_is_used_when_none_is_sent(self) -> None:
        self.assertEqual(self.ask("POST", "/people", {"name": "Ann"}), (400, b'{"error": "no_picture"}'))
        server.FRAME.write_bytes(base64.b64decode(encoded(BLUE)))
        self.assertEqual(self.ask("POST", "/people", {"name": "Ann"})[0], 200)

    def test_bad_requests(self) -> None:
        for body in (b"", b"[]", b"\xff", {"name": "Ann", "picture": "%"}, {"name": "Ann", "picture": "aGVsbG8="}):
            with self.subTest(body):
                self.assertEqual(self.ask("POST", "/people", body)[0], 400)
        for method, path in (("GET", "/people/.."), ("DELETE", "/people/.."), ("GET", "/x"), ("POST", "/x")):
            with self.subTest(path):
                self.assertEqual(self.ask(method, path)[0], 404)

    def test_only_home_assistant_is_let_in(self) -> None:
        with mock.patch("server.ALLOWED", {"172.30.32.2"}):
            for method in ("GET", "POST", "DELETE"):
                self.assertEqual(self.ask(method, "/state")[0], 403)

    def test_the_switch_survives_a_restart(self) -> None:
        server.FRAME.write_bytes(b"picture")
        self.ask("POST", "/recognition", {"on": False})
        self.assertFalse(server.FRAME.exists())
        self.assertFalse(self.make().state()["recognition"])
        self.ask("POST", "/recognition", {"on": True})
        self.assertTrue(self.make().state()["recognition"])


SEES = """
import json, time
for _ in range(4):
    print(json.dumps({"moving": True, "face": "good", "vector": [1, 0, 0]}))
"""


class CameraTest(AppCase):
    camera = SEES + "time.sleep(60)"

    def test_a_known_face_becomes_the_person(self) -> None:
        self.app.people.add("Ann", BLUE)
        self.watch()
        wait_for(lambda: self.app.state()["person"] == "Ann")
        self.assertEqual(
            self.app.entities.states,
            {entities.CAMERA: "online", entities.SOMEONE: "ON", entities.PERSON: "Ann", entities.RECOGNITION: "ON"},
        )

    def test_switched_off_and_on(self) -> None:
        self.watch()
        wait_for(lambda: self.app.state()["someone"])
        process = self.app.process
        self.app.switch(False)
        process.wait(5)
        state = self.app.state()
        self.assertEqual((state["someone"], state["person"]), (False, NOBODY))
        self.assertEqual(self.app.entities.states[entities.CAMERA], "online")
        self.app.switch(True)
        wait_for(lambda: self.app.state()["someone"])

    def test_a_silent_camera_is_restarted(self) -> None:
        self.watch()
        wait_for(lambda: self.app.state()["someone"])
        process = self.app.process
        with mock.patch("server.SILENCE", 0), self.assertLogs("face_presence", "ERROR"):
            time.sleep(0.05)
            self.app.tick()
            process.wait(5)
            wait_for(lambda: self.app.process not in (None, process))


class CrashTest(AppCase):
    camera = SEES + "raise SystemExit(3)"

    def test_the_entities_become_unavailable(self) -> None:
        with mock.patch("server.PAUSE", 60), self.assertLogs("face_presence", "ERROR") as logs:
            self.watch()
            wait_for(lambda: self.app.entities.states.get(entities.CAMERA) == "offline")
            wait_for(lambda: logs.output)
        self.assertIn("code 3", logs.output[0])


class Supervisor(BaseHTTPRequestHandler):
    status = 200

    def do_GET(self) -> None:
        self.server.asked = (self.path, self.headers["Authorization"])
        self.send_response(self.status)
        self.end_headers()
        self.wfile.write(json.dumps({"data": {"host": "core-mosquitto", "port": 1883}}).encode())

    def log_message(self, *args) -> None:
        pass


class EntitiesTest(unittest.TestCase):
    def test_the_login_comes_from_the_supervisor(self) -> None:
        httpd = HTTPServer(("127.0.0.1", 0), Supervisor)
        self.addCleanup(httpd.server_close)
        for status, host in ((200, "core-mosquitto"), (400, None)):
            threading.Thread(target=httpd.handle_request, daemon=True).start()
            connection = http.client.HTTPConnection("127.0.0.1", httpd.server_port)
            with (
                mock.patch("entities.supervisor", return_value=(connection, {"Authorization": "Bearer x"})),
                mock.patch.object(Supervisor, "status", status),
            ):
                self.assertEqual((entities.broker() or {}).get("host"), host)
            self.assertEqual(httpd.asked, ("/services/mqtt", "Bearer x"))

    def test_only_changes_are_sent(self) -> None:
        device = entities.Entities(mock.Mock())
        device.client = mock.Mock()
        device.publish({entities.PERSON: "Ann"})
        device.client.publish.assert_not_called()
        device._on_connect(device.client, None, None, mock.Mock(is_failure=False), None)
        sent = [call.args[:2] for call in device.client.publish.call_args_list]
        self.assertEqual(sent[1:], [(entities.PERSON, "Ann"), (entities.STATUS, "online")])
        device.client.reset_mock()
        device.publish({entities.PERSON: "Ann"})
        device.client.publish.assert_not_called()
        device.publish({entities.PERSON: NOBODY})
        device.client.publish.assert_called_once()

    def test_the_switch(self) -> None:
        switched = mock.Mock()
        device = entities.Entities(switched)
        for payload in (b"OFF", b"ON", b"what"):
            device._on_message(device.client, None, mock.Mock(payload=payload))
        self.assertEqual(switched.call_args_list, [mock.call(False), mock.call(True)])


if __name__ == "__main__":
    unittest.main()
