"""Tests of the app without a camera, models or a broker: faces are made up by FakeFaces."""

import base64
import ctypes
import hashlib
import http.client
import json
import os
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
import arcface  # noqa: E402
import camera  # noqa: E402
import entities  # noqa: E402
import objects  # noqa: E402
import server  # noqa: E402
from people import Known, People  # noqa: E402
from presence import NOBODY, SOMEONE, STRANGER, SURE, Everyone, Presence  # noqa: E402
from vision import flaw  # noqa: E402


def face(size: float = 200, nose: float = 0.5, x: float = 100) -> np.ndarray:
    """A face as the detector returns it; `nose` is its place between the eyes."""
    eyes = [x + 0.3 * size, 100, x + 0.7 * size, 100]
    return np.array([x, 50, size, size, *eyes, x + (0.3 + 0.4 * nose) * size, 150, 0, 0, 0, 0, 0.9], np.float32)


FACE = [0.078, 0.039, 0.234, 0.195]  # its box as a part of a picture 1280 pixels wide


class FakeFaces:
    """The colour of the picture decides whose face it is."""

    same_person = 0.363
    same_flawed_person = None

    def __init__(self, *args) -> None:
        self.found = [face()]
        self.searches = 0

    def find(self, image: np.ndarray) -> list[np.ndarray]:
        self.searches += 1
        return self.found

    def align(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        return cv2.resize(image, (112, 112))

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


class FakeHailo:
    """Stands for libdetect.so: `scores` is what the chip answers."""

    def __init__(self, status: int = 0, **scores: float) -> None:
        self.status = status
        self.describe_status = 0
        self.scores = scores
        self.people = 1  # boxes for people
        self.detect_error = mock.Mock(return_value=b"HAILO_ERROR")
        self.detect_close = mock.Mock()

    def detect_open(self, path: bytes) -> int:
        return self.status

    def describe_open(self, path: bytes) -> int:
        self.model = path
        return self.describe_status

    def describe(self, image, size, vector, vector_size) -> int:
        if size.value != 112 * 112 * 3 or vector_size.value != 512 * 4:
            return 2
        for index in range(3):  # the colour of the first pixel
            colour = ctypes.cast(image, ctypes.POINTER(ctypes.c_uint8))[index]
            ctypes.cast(vector, ctypes.POINTER(ctypes.c_float))[index] = 20.0 * colour
        return self.describe_status

    def detect(self, image, size, scores, count, people, number, enough) -> int:
        if size.value != 640 * 640 * 3 or count.value != 80:
            return 2
        number = ctypes.cast(number, ctypes.POINTER(ctypes.c_uint32))
        score = self.scores.get("person", 0)
        number[0] = min(number[0], self.people) if score >= enough.value else 0
        for index in range(number[0]):
            for place, value in enumerate((0.1, 0.2, 0.5, 0.4, score)):  # top, left, bottom, right
                ctypes.cast(people, ctypes.POINTER(ctypes.c_float))[5 * index + place] = value
        for name, score in self.scores.items():
            ctypes.cast(scores, ctypes.POINTER(ctypes.c_float))[objects.NAMES.index(name)] = score
        return self.status


class Folder(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)


class PresenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.presence = Presence(away_delay=30)

    def see(self, now: float, moving=False, face=False, times=1) -> bool:
        for _ in range(times):
            self.presence.observe(now, moving, face)
        return self.presence.someone

    def test_a_change_of_light_is_nobody(self) -> None:
        self.see(1, moving=True, times=2)
        self.assertFalse(self.see(1))

    def test_movement_is_someone(self) -> None:
        self.assertTrue(self.see(1, moving=True, times=3))

    def test_somebody_stays_until_the_delay_is_over(self) -> None:
        self.see(1, face=True)
        self.assertEqual([self.see(25, moving=True), self.see(54), self.see(56)], [True, True, False])

    def test_nobody_after_the_delay_without_pictures(self) -> None:
        self.see(1, face=True)
        self.presence.tick(32)
        self.assertFalse(self.presence.someone)


DESK = [0.3, 0.05, 0.7, 0.56]  # a person at the desk
SOFA = [0.1, 0.35, 0.2, 0.5]  # and one far behind
DOOR = [0.8, 0.3, 0.9, 0.55]


def head(person: list[float]) -> list[float]:
    """The box of the face of a person."""
    left, top, right, bottom = person
    width, height = right - left, bottom - top
    return [left + 0.4 * width, top + 0.05 * height, left + 0.6 * width, top + 0.35 * height]


class EveryoneTest(unittest.TestCase):
    def setUp(self) -> None:
        self.everyone = Everyone(away_delay=30)
        self.now = 0.0

    def see(self, *people: tuple, times: int = 5, score: float = 0.9) -> tuple[str, list[str]]:
        """Each of `people` is a box and, when there is a face, a name, STRANGER or None."""
        boxes = [[*box, score] for box, *_ in people]
        faces = [(name[0], head(box)) for box, *name in people if name]
        for _ in range(times):
            self.now += 0.2
            self.everyone.observe(self.now, boxes, faces)
        return self.everyone.person(), self.everyone.here()

    def test_the_name_leaves_with_the_person(self) -> None:
        self.assertEqual(self.see((DESK, "Ann"), (SOFA, None)), ("Ann", ["Ann", SOMEONE]))
        self.assertEqual(self.see((SOFA, None), times=30), (NOBODY, [SOMEONE]))

    def test_the_name_does_not_pass_to_somebody_who_comes(self) -> None:
        self.see((DESK, "Ann"))
        self.assertEqual(self.see((SOFA,), (DOOR, None), times=30), (NOBODY, [SOMEONE, SOMEONE]))

    def test_a_name_needs_three_matches(self) -> None:
        self.assertEqual(self.see((DESK, "Ann"), times=2), (NOBODY, []))
        self.assertEqual(self.see((DESK, "Ann"), times=1), ("Ann", ["Ann"]))

    def test_single_mistakes_do_not_change_the_name(self) -> None:
        self.see((DESK, "Ann"))
        self.assertEqual(self.see((DESK, "Bob"), times=2)[1], ["Ann"])
        self.assertEqual(self.see((DESK, STRANGER), times=2)[1], ["Ann"])
        self.assertEqual(self.see((DESK, STRANGER), times=3), (STRANGER, [STRANGER]))
        self.assertEqual(self.see((DESK, "Bob"), times=3), ("Bob", ["Bob"]))

    def test_who_turns_away_keeps_the_name(self) -> None:
        self.see((DESK, "Ann"), (SOFA, "Bob"))
        self.assertEqual(self.see((DESK,), (SOFA, None), times=300), ("Ann", ["Ann", "Bob"]))

    def test_who_moves_keeps_the_name(self) -> None:
        self.see((DESK, "Ann"))
        for step in range(1, 20):
            box = [DESK[0] - 0.02 * step, DESK[1], DESK[2] - 0.02 * step, DESK[3]]
            self.assertEqual(self.see((box,), (SOFA,), times=1)[0], "Ann")

    def test_a_thing_does_not_keep_the_name_of_who_has_left(self) -> None:
        def see(score: float, *others: list[float], seconds: int) -> list[str]:
            for _ in range(5 * seconds):
                self.now += 0.2
                self.everyone.observe(self.now, [[*DESK, score], *([*box, 0.9] for box in (SOFA, *others))], [])
            return self.everyone.here()

        self.see((DESK, "Ann"), (SOFA, "Bob"))
        self.assertEqual(see(0.55, seconds=4), ["Ann", "Bob"])  # seen badly for a moment
        self.assertEqual(see(0.65, seconds=60), ["Ann", "Bob"])
        self.assertEqual(see(0.55, seconds=6), ["Bob"])
        # who is seen badly is still one person when another one comes
        self.see((DESK,), (SOFA, "Bob"))
        self.assertEqual(see(0.55, DOOR, seconds=1), ["Bob", SOMEONE, SOMEONE])

    def test_somebody_who_is_hidden_for_a_moment_keeps_the_name(self) -> None:
        self.see((DESK,), (SOFA, "Bob"))
        self.assertEqual(self.see((DESK,), times=20)[1], ["Bob", SOMEONE])
        self.assertEqual(self.see((DESK,), (SOFA,))[1], ["Bob", SOMEONE])

    def test_an_uncertain_box_continues_a_person_but_does_not_start_one(self) -> None:
        self.assertEqual(self.see((SOFA,), score=0.6)[1], [])
        self.see((SOFA,), score=0.75)
        self.assertEqual(self.see((SOFA,), score=0.65, times=100)[1], [SOMEONE])

    def faces(self, *faces: tuple[str | None, list[float]], bodies: tuple = (), times: int = 5) -> list[str]:
        """Faces are searched for in some of the pictures only."""
        for _ in range(times):
            self.now += 0.5
            self.everyone.observe(self.now, [[*box, 0.9] for box in bodies], list(faces))
        return self.everyone.here()

    def test_a_face_is_enough_when_the_body_is_not_found(self) -> None:
        self.assertEqual(self.faces(("Ann", head(DESK)), (STRANGER, head(SOFA))), ["Ann", STRANGER])
        self.assertEqual(self.everyone.person(), "Ann")
        self.assertEqual(self.faces(times=11), [])

    def test_a_body_that_is_found_later_is_not_one_more_person(self) -> None:
        self.faces(("Ann", head(DESK)))
        for _ in range(3):
            self.assertEqual(self.faces(bodies=(DESK,), times=1), ["Ann"])
            self.assertEqual(self.faces(("Ann", head(DESK)), times=1), ["Ann"])
        self.assertEqual(self.faces((None, head(DESK)), times=20), ["Ann"])

    def test_two_faces_in_one_box_are_two_people(self) -> None:
        behind = [0.6, 0.1, 0.64, 0.16]
        for faces in ((("Ann", head(DESK)), ("Bob", behind)), (("Bob", behind), ("Ann", head(DESK)))):
            self.everyone.leave()
            self.assertEqual(self.faces(*faces, bodies=(DESK,)), ["Ann", "Bob"])
            self.assertEqual(self.everyone.nearest.box, DESK)
            # Ann leaves, and her name goes with her
            self.assertEqual(self.faces(("Bob", behind), times=12), ["Bob"])
        # the one in front has turned away: the name behind is not theirs
        self.everyone.leave()
        self.assertEqual(self.faces(("Bob", behind), bodies=(DESK,)), ["Bob", SOMEONE])
        self.assertEqual(self.faces(bodies=(DESK,), times=12), [SOMEONE])

    def test_a_face_far_behind_does_not_keep_the_name_of_who_has_left(self) -> None:
        behind = [0.49, 0.2, 0.52, 0.24]
        self.faces(("Ann", head(DESK)), bodies=(DESK,))
        self.assertEqual(self.faces((None, behind), times=12), [SOMEONE])
        # and who sits down in front of it does not get its name
        self.faces(("Bob", behind))
        self.assertEqual(self.faces(bodies=(DESK,), times=1), ["Bob"])
        self.assertEqual(self.faces(bodies=(DESK,), times=12), [SOMEONE])

    def test_a_face_belongs_to_the_smallest_person_around_it(self) -> None:
        behind = [0.6, 0.06, 0.69, 0.3]
        self.assertEqual(self.see((DESK, "Ann"), (behind, "Bob"))[1], ["Ann", "Bob"])
        self.assertEqual(self.see((DESK,), times=30)[1], ["Ann"])

    def test_a_box_for_the_head_is_not_another_person(self) -> None:
        shoulders = [0.31, 0.05, 0.68, 0.3]
        self.assertEqual(self.see((shoulders,), (DESK, "Ann"))[1], ["Ann"])
        # now one, now the other
        for _ in range(5):
            self.see((shoulders,), times=1)
            self.assertEqual(self.see((DESK,), times=1)[1], ["Ann"])

    def test_who_walks_fast_is_not_two_people(self) -> None:
        # two pictures in a row from a real room
        self.see(([0.33, 0.35, 0.45, 0.5], "Bob"))
        self.assertEqual(self.see(([0.41, 0.34, 0.48, 0.54],))[1], ["Bob"])
        self.see(([0.39, 0.35, 0.47, 0.5], "Bob"))
        self.assertEqual(self.see(([0.42, 0.36, 0.54, 0.54],))[1], ["Bob"])
        # much larger: somebody else has come to the desk
        self.assertEqual(self.see((DESK,))[1], ["Bob", SOMEONE])

    def test_who_walks_and_is_missed_for_a_second_keeps_the_name(self) -> None:
        # boxes and pauses of real people
        for before, pause, after in (
            ([0.27, 0.20, 0.46, 0.55], 0.7, [0.01, 0.14, 0.25, 0.55]),
            ([0.23, 0.46, 0.32, 0.60], 1.0, [0.33, 0.47, 0.43, 0.64]),
            ([0.21, 0.47, 0.31, 0.64], 1.4, [0.08, 0.48, 0.18, 0.60]),
            ([0.30, 0.48, 0.36, 0.60], 0.2, [0.21, 0.48, 0.32, 0.61]),  # the first box is cut
        ):
            with self.subTest(pause=pause):
                self.setUp()
                self.see((before, "Ann"))
                self.now += pause - 0.2
                self.assertEqual(self.see((after,), times=30), ("Ann", ["Ann"]))

    def test_the_name_does_not_jump_to_somebody_farther_away_or_later(self) -> None:
        for pause, left in ((1.0, 0.45), (2.0, 0.33)):
            with self.subTest(pause=pause):
                self.setUp()
                self.see(([0.23, 0.46, 0.32, 0.60], "Ann"))
                self.now += pause - 0.2
                self.assertEqual(self.see(([left, 0.46, left + 0.1, 0.60],), times=30), (NOBODY, [SOMEONE]))

    def test_the_nearest_of_two_who_are_missed_is_found_again(self) -> None:
        self.see(([0.20, 0.46, 0.30, 0.60], "Ann"), ([0.47, 0.46, 0.57, 0.60], "Bob"))
        self.now += 0.8
        self.assertEqual(self.see(([0.345, 0.46, 0.445, 0.60],), times=30)[1], ["Bob"])

    def test_who_is_lost_and_found_again_is_one_person(self) -> None:
        self.see((DESK, "Ann"), (SOFA,))
        for _ in range(5):
            self.assertEqual(self.see((DESK,), (DOOR,), times=1)[1], ["Ann", SOMEONE])
        # but a name stays with its place, and somebody else is one more
        self.assertEqual(self.see((SOFA,), (DOOR,))[1], ["Ann", SOMEONE, SOMEONE])

    def test_nobody_is_two_people(self) -> None:
        self.assertEqual(self.see((DESK, "Ann"), (SOFA, "Ann"))[1], ["Ann", SOMEONE])

    def test_the_person_is_the_nearest_known_one(self) -> None:
        self.assertEqual(self.see((SOFA, "Bob"), (DOOR, STRANGER)), ("Bob", ["Bob", STRANGER]))
        self.assertEqual(self.see((SOFA,), (DESK, "Ann"))[0], "Ann")
        # not from picture to picture between two of about the same size
        larger = [0.29, 0.05, 0.71, 0.56]
        beside = [0.72, 0.05, 1.0, 0.56]
        self.assertEqual(self.see((larger,), (beside, "Cid"))[0], "Ann")

    def test_without_a_network_the_faces_are_followed(self) -> None:
        def see(*faces: tuple[str | None, list[float]], seconds: int) -> list[str]:
            for _ in range(2 * seconds):
                self.now += 0.5
                self.everyone.observe(self.now, None, list(faces))
            return self.everyone.here()

        self.assertEqual(see(("Ann", head(DESK)), (None, head(SOFA)), seconds=3), ["Ann", SOMEONE])
        self.assertEqual(see(seconds=20), ["Ann"])
        self.assertEqual(see(seconds=15), [])


class WatcherTest(Folder):
    def setUp(self) -> None:
        super().setUp()
        self.faces = FakeFaces()
        self.faces.found = []
        self.watcher = camera.Watcher(self.faces, Known(self.folder, self.faces, self.faces))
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
        self.assertEqual((seen["moving"], seen["face"], seen["faces"]), (True, "good", [[STRANGER, 0.0, FACE]]))
        self.assertEqual(self.look(self.person, 21.2), {"moving": False})
        self.assertEqual(self.look(self.person, 30)["face"], "good")
        self.assertEqual(self.look(self.person, 39)["face"], "good")

    def test_the_page_shows_the_video_in_its_own_shape(self) -> None:
        page = Path(camera.__file__).with_name("page.html").read_text("utf-8")
        width, height = camera.VIDEO_SIZE
        self.assertIn(f'<canvas id="frame" width="{width}" height="{height}"', page)
        self.assertIn("aspect-ratio:4/3", page)
        self.assertEqual((width * 3, camera.SIZE[0] * 3), (height * 4, camera.SIZE[1] * 4))

    def test_light_is_not_movement(self) -> None:
        self.look(self.room, 0)
        self.assertEqual(self.look(self.room + 60, 20), {"moving": False})

    def test_a_turned_face_is_not_described(self) -> None:
        self.faces.found = [face(nose=1)]
        self.assertEqual(self.look(self.room, 0), {"moving": True, "face": "turned", "faces": [[None, None, FACE]]})

    def test_many_pictures_of_people_do_not_silence_the_camera(self) -> None:
        self.faces.found = [face()]
        people = People(self.folder, self.faces)
        for _ in range(4):
            people.add("Ann", BLUE)
        clock = [100.0]
        describe = self.faces.describe

        def slowly(*args) -> np.ndarray:
            clock[0] += 10
            return describe(*args)

        names, longest = [], 0.0
        with mock.patch("time.monotonic", lambda: clock[0]), mock.patch.object(self.faces, "describe", slowly):
            for now in range(4):
                before = clock[0]
                names.append(self.look(BLUE, now)["faces"][0][0])
                longest = max(longest, clock[0] - before)
        self.assertLess(longest, server.SILENCE)
        self.assertEqual(names, [None, None, None, "Ann"])  # nobody is a stranger before all are compared

    def test_flaws(self) -> None:
        self.assertEqual([flaw(face()), flaw(face(size=40)), flaw(face(nose=0.05))], [None, "small", "turned"])


class HailoTest(Folder):
    def setUp(self) -> None:
        super().setUp()
        self.faces = FakeFaces()
        self.faces.found = []
        self.chip = FakeHailo(cat=0.6, person=0.9, dog=0.4)
        known = Known(self.folder, self.faces, self.faces)
        self.watcher = camera.Watcher(self.faces, known, objects.Objects(self.chip))
        self.room = np.full((720, 1280, 3), 90, np.uint8)

    def test_what_is_certain_enough(self) -> None:
        self.assertEqual(self.watcher.objects.find(self.room), (["person", "cat"], [[0.2, 0.1, 0.4, 0.5, 0.9]]))

    def test_a_person_who_sits_still_is_searched_for_a_face(self) -> None:
        for now in (0, 20, 40):
            self.assertIn("face", self.watcher.look(self.room, now))
        self.assertEqual(self.watcher.look(self.room, 60)["objects"], ["person", "cat"])

    def test_a_person_the_chip_is_less_certain_of_is_searched_for_a_face(self) -> None:
        self.watcher.look(self.room, 0)
        self.chip.scores["person"] = 0.65
        self.watcher.look(self.room, 20)  # turned away for longer than the search goes on
        self.faces.found = [face()]
        self.assertEqual(self.watcher.look(self.room, 40).get("face"), "good")

    def test_a_thing_like_a_person_is_not_searched_for_a_face(self) -> None:
        self.chip.scores["person"] = 0.55
        self.assertNotIn("face", self.watcher.look(self.room, 0))

    def test_movement_without_a_person_is_not_searched(self) -> None:
        self.chip.scores["person"] = 0.1
        self.assertEqual(self.watcher.look(self.room, 0), {"moving": True, "objects": ["cat"], "people": []})

    def test_movement_is_enough_when_the_chip_fails(self) -> None:
        self.chip.status = 8
        with self.assertLogs("face_presence.camera", "ERROR"):
            seen = self.watcher.look(self.room, 0)
        self.assertEqual(seen, {"moving": True, "face": None})
        self.assertEqual(self.watcher.look(self.room, 20), {"moving": False})
        self.chip.detect_close.assert_called_once()

    def test_every_face_is_compared(self) -> None:
        self.chip.people = 3
        self.faces.found = [face(), face(nose=1), face(size=40)]
        seen = self.watcher.look(self.room, 0)
        self.assertEqual((len(seen["people"]), seen["face"]), (3, "good"))
        self.assertEqual([name for name, _, _ in seen["faces"]], [STRANGER, None, None])

    def test_the_boxes_of_all_faces_are_kept(self) -> None:
        self.faces.found = [face() for _ in range(camera.MAX_FACES + 2)]
        names = [name for name, _, box in self.watcher.look(self.room, 0)["faces"] if box == FACE]
        self.assertEqual(names, [STRANGER] * camera.MAX_FACES + [None, None])

    def test_a_thing_that_looks_a_little_like_a_person(self) -> None:
        self.chip.scores = {"person": 0.65, "chair": 0.6}
        self.assertEqual(self.watcher.look(self.room, 0)["objects"], ["chair"])
        self.chip.scores["person"] = 0.75
        self.assertEqual(self.watcher.look(self.room, 1)["objects"], ["person", "chair"])

    def test_faces_are_compared_on_the_chip(self) -> None:
        self.faces.found = [face()]
        People(self.folder, self.faces).add("Ann", BLUE)
        _, arc = camera.describer(self.faces, self.watcher.objects, Path("model"))
        self.assertEqual((type(arc), self.chip.model), (arcface.ArcFace, b"model"))
        self.watcher.known = Known(self.folder, self.faces, arc)
        self.assertEqual(self.watcher.look(BLUE, 0)["faces"][0][:2], ("Ann", 1.0))
        self.assertEqual(self.watcher.look(RED, 1)["faces"][0][:2], (STRANGER, 0.0))
        self.assertEqual(self.watcher.known.vectors.popitem()[1][1].shape, (512,))
        # the same people are known without the chip
        self.chip.describe_status = 8
        with self.assertLogs("face_presence.camera", "ERROR"):
            seen = self.watcher.look(BLUE, 2)
        self.assertEqual((seen["faces"][0][:2], self.watcher.objects), (("Ann", 1.0), None))
        self.chip.detect_close.assert_called_once()

    def test_a_small_or_turned_face_can_be_known_but_not_a_stranger(self) -> None:
        self.faces.found = [face()]
        People(self.folder, self.faces).add("Ann", BLUE)
        _, arc = camera.describer(self.faces, self.watcher.objects, Path("model"))
        self.watcher.known = Known(self.folder, self.faces, arc)
        self.watcher.known.update()
        self.faces.found = [face(size=40), face(nose=1)]
        self.assertEqual([name for name, _, _ in self.watcher.look(BLUE, 0)["faces"]], ["Ann", "Ann"])
        self.assertEqual([name for name, _, _ in self.watcher.look(RED, 1)["faces"]], [None, None])
        # like Ann, but not enough for such a face
        with mock.patch.object(arc, "same_flawed_person", 1.1):
            self.assertEqual([name for name, _, _ in self.watcher.look(BLUE, 2)["faces"]], [None, None])

    def test_people_are_found_by_the_chip_when_arcface_does_not_start(self) -> None:
        self.chip.describe_status = 8
        again = objects.Objects(FakeHailo())
        with mock.patch("camera.hailo", return_value=again), self.assertLogs("face_presence.camera", "ERROR"):
            found = camera.describer(self.faces, self.watcher.objects, Path("model"))
        self.assertEqual(found, (again, self.faces))
        self.chip.detect_close.assert_called_once()

    def test_the_channels_for_arcface_are_red_green_blue(self) -> None:
        arc = arcface.ArcFace(Path("model"), self.watcher.objects, self.faces)
        self.assertEqual(int(arc.describe(BLUE, None).argmax()), 2)

    def test_no_chip(self) -> None:
        chip = FakeHailo(status=61)
        with self.assertRaisesRegex(objects.HailoError, "HAILO_ERROR"):
            objects.Objects(chip)
        chip.detect_close.assert_called_once()

    def test_the_picture_fits_the_network(self) -> None:
        for size in ((720, 1280, 3), (1280, 720, 3)):
            square = objects.fit(np.full(size, (255, 0, 0), np.uint8))
            self.assertEqual(square.shape, (640, 640, 3))
            self.assertEqual((*square[0, 0], *square[639, 639]), (0, 0, 255, 114, 114, 114))

    def test_every_object_can_be_chosen(self) -> None:
        config = (Path(server.__file__).parent / "config.yaml").read_text("utf-8")
        self.assertIn(f"- list({'|'.join(objects.NAMES[1:])})", config)


class PeopleTest(Folder):
    def setUp(self) -> None:
        super().setUp()
        self.faces = FakeFaces()
        self.people = People(self.folder, self.faces)

    def names(self, people: People) -> list[tuple[str, int]]:
        return [(person.name, person.pictures) for person in people.people.values()]

    def who(self, image: np.ndarray, known: Known | None = None) -> str:
        known = known or Known(self.folder, self.faces, self.faces)
        known.update()
        return known.who(image, None)[0]

    def test_people_survive_a_restart(self) -> None:
        self.people.add("  Анна   Б ", BLUE)
        self.people.add("анна б", GREEN)
        self.people.add("Bob", RED)
        for people in (self.people, People(self.folder, self.faces)):
            self.assertEqual(sorted(self.names(people)), [("Bob", 1), ("Анна Б", 2)])
            self.assertEqual([self.who(image) for image in (BLUE, GREEN, RED)], ["Анна Б", "Анна Б", "Bob"])

    def test_a_stranger(self) -> None:
        self.assertEqual(self.who(BLUE), STRANGER)
        self.people.add("Ann", BLUE)
        self.assertEqual(self.who(RED), STRANGER)

    def test_the_camera_process_follows_changes(self) -> None:
        known = Known(self.folder, self.faces, self.faces)
        self.assertEqual(self.who(BLUE, known), STRANGER)
        self.people.add("Ann", BLUE)
        self.assertEqual(self.who(BLUE, known), "Ann")
        self.people.remove(next(iter(self.people.people)))
        self.assertEqual((self.who(BLUE, known), list(self.folder.iterdir())), (STRANGER, []))

    def test_a_broken_picture_is_skipped(self) -> None:
        self.people.add("Ann", BLUE)
        next(self.folder.glob("*/*.jpg")).with_name("0.jpg").write_bytes(b"broken")
        with self.assertLogs("people", "WARNING") as logs:
            known = Known(self.folder, self.faces, self.faces)
            self.assertEqual([self.who(BLUE, known), self.who(BLUE, known)], ["Ann", "Ann"])
        self.assertEqual(len(logs.output), 1)

    def test_what_cannot_be_added(self) -> None:
        cases = [
            ("bad_name", " ", BLUE, [face()]),
            ("bad_name", "x" * 41, BLUE, [face()]),
            ("bad_name", "Nobody", BLUE, [face()]),
            ("bad_name", "Someone", BLUE, [face()]),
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
            "server.VIDEO": self.folder / "video.jpg",
            "server.WATCHED": self.folder / "watched",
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

    def test_the_video(self) -> None:
        self.assertEqual(self.ask("GET", "/video"), (200, b""))  # the camera does not work
        self.app.sees = True
        server.VIDEO.write_bytes(b"old")
        connection = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=10)
        self.addCleanup(connection.close)
        connection.request("GET", "/video")
        response = connection.getresponse()
        self.assertEqual(response.headers.get_content_type(), "application/octet-stream")
        with mock.patch("camera.WATCHED", server.WATCHED):
            wait_for(camera.watched)
        time.sleep(0.1)
        for image in (BLUE, RED):
            camera.save(server.VIDEO, image, 80)
            picture = server.VIDEO.read_bytes()
            self.assertEqual(int.from_bytes(response.read(4)), len(picture))
            self.assertEqual(response.read(len(picture)), picture)
        self.app.sees = False
        self.assertEqual(response.read(), b"")
        self.app.switch(False)
        self.assertFalse(server.VIDEO.exists())

    def test_nobody_watches(self) -> None:
        with mock.patch("camera.WATCHED", server.WATCHED):
            self.assertFalse(camera.watched())
            server.WATCHED.touch()
            self.assertTrue(camera.watched())
            os.utime(server.WATCHED, (0, 0))
            self.assertFalse(camera.watched())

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
    print(json.dumps({"moving": True, "face": "good", "faces": [["Ann", 0.7, [0.4, 0.1, 0.5, 0.2]]]}))
"""


class CameraTest(AppCase):
    camera = SEES + "time.sleep(60)"

    def test_a_known_face_becomes_the_person(self) -> None:
        self.app.people.add("Ann", BLUE)
        self.watch()
        wait_for(lambda: self.app.state()["person"] == "Ann")
        self.assertEqual(
            self.app.entities.states,
            {
                entities.CAMERA: "online",
                entities.SOMEONE: "ON",
                entities.PERSON: "Ann",
                entities.PEOPLE: "Ann",
                entities.RECOGNITION: "ON",
                entities.HAILO: "offline",
            },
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


class SeveralPeopleTest(AppCase):
    def test_who_is_in_the_picture(self) -> None:
        sent = self.app.entities.states

        def see(*people: tuple[list[float], str | None], seconds: int = 2) -> tuple[str, str]:
            line = {
                "moving": True,
                "objects": ["person"],
                "people": [[*box, 0.9] for box, _ in people],
                "face": "good",
                "faces": [[name, name and 0.7, head(box)] for box, name in people],
            }
            for _ in range(5 * seconds):
                clock.return_value += 0.2
                self.app.observe(line)
            return sent[entities.PERSON], sent[entities.PEOPLE]

        with mock.patch("server.time.monotonic", return_value=100.0) as clock:
            self.assertEqual(see((DESK, "Ann"), (SOFA, "Bob")), ("Ann", "Ann, Bob"))
            self.assertEqual(see((DESK, None), (SOFA, "Bob"), (DOOR, STRANGER)), ("Ann", "Ann, Bob, stranger"))
            self.assertEqual(see((DOOR, None), seconds=6), (STRANGER, STRANGER))
            self.assertEqual(sent[entities.SOMEONE], "ON")
            self.app.switch(False)
            self.assertEqual((sent[entities.PERSON], sent[entities.PEOPLE]), (NOBODY, NOBODY))

    def test_somebody_who_is_seen_less_well_stays(self) -> None:
        sent = self.app.entities.states

        def see(score: float, face: bool = False, seconds: int = 60) -> tuple[str, str]:
            line = {"moving": False, "objects": ["person"] if score >= SURE else [], "people": [[*DESK, score]]}
            if face:
                line |= {"face": "good", "faces": [["Ann", 0.7, head(DESK)]]}
            for _ in range(5 * seconds):
                clock.return_value += 0.2
                self.app.observe(line)
            return sent[entities.SOMEONE], sent[entities.PEOPLE]

        with mock.patch("server.time.monotonic", return_value=100.0) as clock:
            self.assertEqual(see(0.65), ("OFF", NOBODY))
            self.assertEqual(see(0.9, face=True), ("ON", "Ann"))
            self.assertEqual(see(0.65), ("ON", "Ann"))
            # a thing in an empty room got up to 0.55
            self.assertEqual(see(0.55), ("OFF", NOBODY))

    def test_the_page_says_someone_until_the_delay_is_over(self) -> None:
        def see(*people: list[float], seconds: int) -> tuple[bool, list[str]]:
            for _ in range(5 * seconds):
                clock.return_value += 0.2
                self.app.observe({"moving": False, "objects": ["person"] * len(people), "people": list(people)})
            state = self.app.state()
            return state["someone"], state["here"]

        with mock.patch("server.time.monotonic", return_value=100.0) as clock:
            self.assertEqual(see([*DESK, 0.9], seconds=2), (True, [SOMEONE]))
            self.assertEqual(see(seconds=10), (True, [SOMEONE]))
            self.assertEqual(self.app.entities.states[entities.PEOPLE], NOBODY)
            self.assertEqual(see(seconds=30), (False, []))

    def test_without_hailo(self) -> None:
        for _ in range(3):
            self.app.observe({"moving": True})
        self.assertEqual(self.app.state()["here"], [SOMEONE])
        for _ in range(5):
            faces = [[STRANGER, 0.1, head(DESK)], [STRANGER, 0.2, head(SOFA)]]
            self.app.observe({"moving": True, "face": "good", "faces": faces})
        self.assertEqual(self.app.entities.states[entities.PEOPLE], "stranger, stranger")

    def test_long_names_fit(self) -> None:
        with mock.patch.object(self.app.everyone, "here", return_value=["Ann"] * 80):
            self.app.publish()
        self.assertEqual(len(self.app.entities.states[entities.PEOPLE]), 255)


class ObjectsTest(AppCase):
    def test_people_and_chosen_objects(self) -> None:
        app = server.App(self.folder, 30, objects=["cell phone"])
        sent = app.entities.states
        app.observe({"moving": True})
        self.assertEqual((sent[entities.HAILO], app.state()["objects"]), ("offline", None))
        for _ in range(3):
            app.observe({"moving": True, "objects": ["cell phone", "cat"]})
        self.assertEqual((sent[entities.HAILO], sent["face_presence/object/cell_phone"]), ("online", "ON"))
        self.assertEqual(sent[entities.SOMEONE], "OFF")
        for _ in range(3):
            app.observe({"moving": False, "objects": ["person"]})
        self.assertEqual(sent[entities.SOMEONE], "ON")
        app.switch(False)
        self.assertEqual((sent[entities.SOMEONE], sent["face_presence/object/cell_phone"]), ("OFF", "OFF"))

    def test_sensors_of_other_objects_are_removed(self) -> None:
        components = entities.device(["cell phone"])["components"]
        self.assertEqual(components["object_cell_phone"]["name"], "Cell phone")
        self.assertEqual(components["object_cat"], {"platform": "binary_sensor"})
        self.assertNotIn("object_person", components)
        self.assertIn("person", components)


class DownloadTest(Folder):
    def test_only_the_expected_file_is_kept(self) -> None:
        source, target = self.folder / "source", self.folder / "arcface_r50.hef"
        source.write_bytes(b"model")
        right = hashlib.sha256(b"model").hexdigest()
        with mock.patch("arcface.URL", source.as_uri()):
            with self.assertLogs("arcface", "ERROR"):
                self.assertFalse(arcface.download(target))
            self.assertEqual(list(self.folder.iterdir()), [source])
            with mock.patch("arcface.SHA256", right):
                self.assertTrue(arcface.download(target))
                # a damaged file is replaced
                target.write_bytes(b"mod")
                self.assertTrue(arcface.download(target))
                self.assertEqual(target.read_bytes(), b"model")
                source.unlink()
                self.assertTrue(arcface.download(target))
                target.write_bytes(b"mod")
                with self.assertLogs("arcface", "ERROR"):
                    self.assertFalse(arcface.download(target))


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


class SnapshotTest(AppCase):
    def press(self, app: server.App, payload: bytes = b"PRESS", retain: bool = False) -> list:
        """What the button sends."""
        client = mock.Mock()
        message = mock.Mock(topic=entities.TAKE_SNAPSHOT, payload=payload, retain=retain)
        app.entities._on_message(client, None, message)
        return client.publish.call_args_list

    def test_without_the_option_there_are_none(self) -> None:
        server.FRAME.write_bytes(b"picture")
        self.app.observe({"moving": False})
        self.assertEqual(self.press(self.app), [])
        client = mock.Mock()
        self.app.entities._on_connect(client, None, None, mock.Mock(is_failure=False), None)
        client.subscribe.assert_called_once_with(entities.SET_RECOGNITION, qos=1)
        components = self.app.entities.device["components"]
        self.assertEqual(
            (components["snapshot"], components["take_snapshot"]), ({"platform": "image"}, {"platform": "button"})
        )

    def test_one_picture_for_each_press(self) -> None:
        app = server.App(self.folder, 30, snapshots=True)
        self.assertEqual(app.entities.device["components"]["snapshot"]["image_topic"], entities.SNAPSHOT)
        server.FRAME.write_bytes(b"picture")
        self.assertEqual(self.press(app), [])  # left over: the camera does not work
        app.observe({"moving": False})
        self.assertEqual(self.press(app), [mock.call(entities.SNAPSHOT, b"picture", qos=1)])
        # nobody has pressed the button now
        self.assertEqual((self.press(app, b""), self.press(app, b"ON"), self.press(app, retain=True)), ([], [], []))
        app.switch(False)
        server.FRAME.write_bytes(b"picture")
        self.assertEqual(self.press(app), [])


if __name__ == "__main__":
    unittest.main()
