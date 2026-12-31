"""The camera process: one JSON line for every picture on the standard output.

It is separate from the server because the camera libraries can crash or hang.
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from arcface import ArcFace
from objects import HailoError, Objects
from people import Known
from presence import STAYS
from vision import Faces, flaw

_LOGGER = logging.getLogger("face_presence.camera")

FRAME = Path("/tmp/frame.jpg")
VIDEO = Path("/tmp/video.jpg")  # the newest picture of the video for the app's page
WATCHED = Path("/tmp/watched")  # touched by the server while somebody watches the video
SIZE = (1280, 960)  # all the sensor sees; 16:9 would cut off the head of who sits close
VIDEO_SIZE = (960, 720)
FRAME_US = (200_000, 200_000)  # five pictures a second, which also gives the sensor time in the dark
VIDEO_US = (33_333, 50_000)  # 20 to 30 pictures a second, depending on the light
LOOK_EVERY = 0.18  # seconds between pictures that are looked at, short enough to miss none of the five
SEARCH_EVERY = 0.5  # seconds between searches for a face
SEARCH_FOR = 10  # seconds the search goes on after the last person, face or, without Hailo, movement
MAX_FACES = 5  # the largest ones are compared
SHOW_EVERY = 1  # seconds between full pictures, from which people are added
WATCHED_FOR = 3  # seconds the video goes on after the last touch


def outline(image: np.ndarray) -> np.ndarray:
    """A small grey picture without noise, to compare with the next one."""
    small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)


def moved(before: np.ndarray, after: np.ndarray) -> bool:
    """Something moved. A change of nearly the whole picture is the light."""
    return bool(0.005 < np.count_nonzero(cv2.absdiff(before, after) > 12) / after.size < 0.6)


class Watcher:
    """What is worth telling about each picture; faces are searched for only while something happens."""

    def __init__(self, faces: Faces, known: Known, objects: Objects | None = None) -> None:
        self.faces = faces
        self.known = known
        self.objects = objects  # None: movement stands for people
        self.before: np.ndarray | None = None
        self.search_until = 0.0
        self.next_search = 0.0

    def look(self, image: np.ndarray, now: float) -> dict:
        after = outline(image)
        moving = self.before is None or moved(self.before, after)
        self.before = after
        seen: dict = {"moving": moving}
        if self.objects:
            try:
                seen["objects"], seen["people"] = self.objects.find(image)
            except HailoError as error:
                self.leave_hailo(error)
        # a person who is followed can turn to the camera at any time
        if any(box[4] >= STAYS for box in seen["people"]) if "people" in seen else moving:
            self.search_until = now + SEARCH_FOR
        if self.next_search <= now < self.search_until:
            self.next_search = now + SEARCH_EVERY
            faces = self.faces.find(image)
            seen["face"] = None
            if faces:
                self.search_until = now + SEARCH_FOR
                seen["face"] = flaw(faces[0]) or "good"
                try:
                    seen["faces"] = self.compare(image, faces)
                except HailoError as error:
                    self.leave_hailo(error)
                    seen["faces"] = self.compare(image, faces)
        return seen

    def compare(self, image: np.ndarray, faces: list[np.ndarray]) -> list[tuple[str | None, float | None, list]]:
        """Name, similarity and box of each face; no name for a face that cannot be compared.

        A small or turned face can tell who somebody is, but not that somebody is a stranger.
        """
        ready = self.known.update()  # before that, somebody known would be a stranger
        compared = []
        for index, face in enumerate(faces):
            enough = self.known.describer.same_flawed_person if flaw(face) else 0
            comparable = ready and enough is not None and index < MAX_FACES
            name, similarity = self.known.who(image, face) if comparable else (None, None)
            if enough and name and similarity < enough:
                name, similarity = None, None
            x, y, width, height = (float(value) for value in face[:4] / max(image.shape))
            compared.append((name, similarity, [round(value, 3) for value in (x, y, x + width, y + height)]))
        return compared

    def leave_hailo(self, error: HailoError) -> None:
        _LOGGER.error("Hailo stopped working, movement and SFace on the CPU are used now: %s", error)
        self.objects = None
        self.known = Known(self.known.folder, self.faces, self.faces)


def hailo() -> Objects | None:
    try:
        objects = Objects()
    except (HailoError, OSError) as error:
        _LOGGER.warning("Hailo is not used, people are noticed by movement: %s", error)
        return None
    _LOGGER.info("people and objects are found by Hailo")
    return objects


def describer(faces: Faces, objects: Objects | None, model: Path | None) -> tuple[Objects | None, Faces | ArcFace]:
    """What describes faces: ArcFace on the chip if it is wanted and works, otherwise SFace."""
    if objects and model:
        try:
            arcface = ArcFace(model, objects, faces)
            _LOGGER.info("faces are compared by ArcFace R50 on Hailo")
            return objects, arcface
        except HailoError as error:
            _LOGGER.error("ArcFace does not work on Hailo: %s", error)
            objects = hailo()  # the error has freed the chip
    _LOGGER.info("faces are compared by SFace on the CPU")
    return objects, faces


def save(path: Path, image: np.ndarray, quality: int) -> None:
    part = path.with_suffix(".part")
    part.write_bytes(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes())
    part.replace(path)


def watched() -> bool:
    try:
        return time.time() - WATCHED.stat().st_mtime < WATCHED_FOR
    except FileNotFoundError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("people", help="folder with the pictures of the known people")
    parser.add_argument("--no-hailo", action="store_true")
    parser.add_argument("--arcface", help="the model of ArcFace")
    arguments = parser.parse_args()
    # the libraries print to the standard output too: send that to the log
    output = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from picamera2 import Picamera2, dma_heap

    # Raspberry Pi OS does the same on a Pi 5 with a link named vidbuf_cached. The other heaps share 64 MB with
    # the display, and there is not always room for the camera.
    dma_heap.heapNames.insert(0, "/dev/dma_heap/system")

    cv2.setNumThreads(2)
    faces = Faces()
    model = Path(arguments.arcface) if arguments.arcface else None
    objects, describes = describer(faces, None if arguments.no_hailo else hailo(), model)
    watcher = Watcher(faces, Known(Path(arguments.people), faces, describes), objects)

    def look(image: np.ndarray, now: float) -> None:
        print(json.dumps(watcher.look(image, now)), file=output, flush=True)

    next_show = next_look = 0.0
    video = False
    looking = None
    # looking takes longer than the time between two pictures of the video, so it has its own thread
    with ThreadPoolExecutor(1) as looker, Picamera2() as picam:
        picam.configure(
            picam.create_video_configuration(
                {"size": SIZE, "format": "RGB888"},  # blue, green, red in memory, as OpenCV expects
                controls={"FrameDurationLimits": FRAME_US},
                buffer_count=3,
            )
        )
        picam.start()
        while True:
            image = picam.capture_array("main")
            now = time.monotonic()
            if video != watched():
                video = not video
                picam.set_controls({"FrameDurationLimits": VIDEO_US if video else FRAME_US})
            if video:
                save(VIDEO, cv2.resize(image, VIDEO_SIZE), 80)
            if now >= next_show:
                next_show = now + SHOW_EVERY
                save(FRAME, image, 90)
            if now >= next_look and (looking is None or looking.done()):
                if looking:
                    looking.result()  # an error ends the process
                next_look = now + LOOK_EVERY
                looking = looker.submit(look, image, now)


if __name__ == "__main__":
    sys.exit(main())
