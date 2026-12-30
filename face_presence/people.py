"""The people the app knows. Only pictures of faces are stored, so another model can describe them again.

The server changes them (People), the camera process compares faces with them (Known).
"""

import logging
import secrets
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from presence import NOBODY, SOMEONE, STRANGER
from vision import Faces, flaw

_LOGGER = logging.getLogger(__name__)

MAX_PICTURES = 20
MAX_NAME = 40
LOAD_FOR = 1  # seconds in a row; the server restarts a camera that is silent for long


@dataclass
class Person:
    name: str
    pictures: int = 0


class People:
    def __init__(self, folder: Path, faces: Faces) -> None:
        self.folder = folder
        self.faces = faces
        self.people: dict[str, Person] = {}
        for path in sorted(folder.glob("*/name.txt")):
            pictures = len(list(path.parent.glob("*.jpg")))
            self.people[path.parent.name] = Person(path.read_text("utf-8"), pictures)

    def find(self, image: np.ndarray | None) -> np.ndarray:
        """The only face of a picture; ValueError says what is wrong with the picture."""
        if image is None:
            raise ValueError("not_a_picture")
        faces = self.faces.find(image)
        if not faces:
            raise ValueError("no_face")
        if problem := flaw(faces[0]):
            raise ValueError(problem)
        if len(faces) > 1 and flaw(faces[1]) != "small":
            raise ValueError("several_faces")
        return faces[0]

    def add(self, name: str, image: np.ndarray | None) -> None:
        """Add a picture of a new or a known person."""
        name = " ".join(name.split())
        if not name or len(name) > MAX_NAME or name.lower() in (NOBODY, SOMEONE, STRANGER):
            raise ValueError("bad_name")
        picture = crop(image, self.find(image))
        encoded = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        self.find(cv2.imdecode(encoded, cv2.IMREAD_COLOR))  # what will be compared

        key = next((key for key, person in self.people.items() if person.name.lower() == name.lower()), None)
        if key and self.people[key].pictures >= MAX_PICTURES:
            raise ValueError("enough_pictures")
        if key is None:
            key = secrets.token_hex(8)
            (self.folder / key).mkdir(parents=True)
            (self.folder / key / "name.txt").write_text(name, "utf-8")
            self.people[key] = Person(name)
        part = self.folder / key / f"{secrets.token_hex(8)}.part"
        part.write_bytes(encoded.tobytes())
        part.replace(part.with_suffix(".jpg"))  # the camera process sees complete files only
        self.people[key].pictures += 1

    def remove(self, key: str) -> None:
        del self.people[key]  # KeyError for anything that is not a person
        shutil.rmtree(self.folder / key)

    def picture(self, key: str) -> bytes | None:
        """A picture to show for a person."""
        if key not in self.people:
            return None
        path = next(iter(sorted((self.folder / key).glob("*.jpg"))), None)
        return path.read_bytes() if path else None


class Known:
    """The same people as vectors. `describer` is what makes a vector from a face."""

    def __init__(self, folder: Path, faces: Faces, describer) -> None:
        self.folder = folder
        self.faces = faces
        self.describer = describer
        self.vectors: dict[Path, tuple[str, np.ndarray] | None] = {}  # None: cannot be used

    def update(self) -> bool:
        """Follow what the server has added and deleted; False when there was no time for all of it."""
        end = time.monotonic() + LOAD_FOR
        pictures = set(self.folder.glob("*/*.jpg"))
        for path in self.vectors.keys() - pictures:
            del self.vectors[path]
        for path in sorted(pictures - self.vectors.keys()):
            if time.monotonic() >= end:
                return False
            image = cv2.imread(str(path))
            faces = [] if image is None else self.faces.find(image)
            if not faces or flaw(faces[0]):
                _LOGGER.warning("a picture of a person is skipped")
                self.vectors[path] = None
                continue
            try:
                name = (path.parent / "name.txt").read_text("utf-8")
            except FileNotFoundError:
                continue  # deleted just now
            self.vectors[path] = name, self.describer.describe(image, faces[0])
        return True

    def who(self, image: np.ndarray, face: np.ndarray) -> tuple[str, float]:
        """The most similar person, or STRANGER, and the similarity."""
        vector = self.describer.describe(image, face)
        similarity, name = max(
            ((float(known[1] @ vector), known[0]) for known in self.vectors.values() if known),
            default=(0.0, STRANGER),
        )
        return (name if similarity >= self.describer.same_person else STRANGER), round(similarity, 3)


def crop(image: np.ndarray, face: np.ndarray) -> np.ndarray:
    """The face with some space around it, which the search needs."""
    x, y, width, height = face[:4]
    space = 0.6 * max(width, height)
    top, left = max(0, int(y - space)), max(0, int(x - space))
    return image[top : int(y + height + space), left : int(x + width + space)]
