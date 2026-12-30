"""The camera process: one JSON line for every picture on the standard output.

It is separate from the server because the camera libraries can crash or hang.
"""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from vision import Faces, flaw

FRAME = Path("/tmp/frame.jpg")
SIZE = (1280, 720)
FRAME_US = 200_000  # five pictures a second, which also gives the sensor time in the dark
SEARCH_EVERY = 0.5  # seconds between searches for a face
SEARCH_FOR = 10  # seconds the search goes on after the last movement or face
SHOW_EVERY = 1  # seconds between pictures for the app's page


def outline(image: np.ndarray) -> np.ndarray:
    """A small grey picture without noise, to compare with the next one."""
    small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)


def moved(before: np.ndarray, after: np.ndarray) -> bool:
    """Something moved. A change of nearly the whole picture is the light."""
    return bool(0.005 < np.count_nonzero(cv2.absdiff(before, after) > 12) / after.size < 0.6)


class Watcher:
    """What is worth telling about each picture; faces are searched for only while something happens."""

    def __init__(self, faces: Faces) -> None:
        self.faces = faces
        self.before: np.ndarray | None = None
        self.search_until = 0.0
        self.next_search = 0.0

    def look(self, image: np.ndarray, now: float) -> dict:
        after = outline(image)
        moving = self.before is None or moved(self.before, after)
        self.before = after
        if moving:
            self.search_until = now + SEARCH_FOR
        seen: dict = {"moving": moving}
        if self.next_search <= now < self.search_until:
            self.next_search = now + SEARCH_EVERY
            faces = self.faces.find(image)
            seen["face"] = None
            if faces:
                self.search_until = now + SEARCH_FOR
                seen["face"] = flaw(faces[0]) or "good"
                if seen["face"] == "good":
                    seen["vector"] = [round(float(value), 5) for value in self.faces.describe(image, faces[0])]
        return seen


def main() -> None:
    # the libraries print to the standard output too: send that to the log
    output = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    from picamera2 import Picamera2

    cv2.setNumThreads(2)
    watcher = Watcher(Faces())
    next_show = 0.0
    with Picamera2() as picam:
        picam.configure(
            picam.create_video_configuration(
                {"size": SIZE, "format": "RGB888"},  # blue, green, red in memory, as OpenCV expects
                controls={"FrameDurationLimits": (FRAME_US, FRAME_US)},
                buffer_count=3,
            )
        )
        picam.start()
        while True:
            image = picam.capture_array("main")
            now = time.monotonic()
            if now >= next_show:
                next_show = now + SHOW_EVERY
                part = FRAME.with_suffix(".part")
                part.write_bytes(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
                part.replace(FRAME)
            print(json.dumps(watcher.look(image, now)), file=output, flush=True)


if __name__ == "__main__":
    sys.exit(main())
