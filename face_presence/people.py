"""The people the app knows. Only pictures of faces are stored, so another model can describe them again."""

import logging
import secrets
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from presence import NOBODY, STRANGER
from vision import SAME_PERSON, Faces, flaw

_LOGGER = logging.getLogger(__name__)

MAX_PICTURES = 20
MAX_NAME = 40


@dataclass
class Person:
    name: str
    vectors: list[np.ndarray] = field(default_factory=list)


class People:
    def __init__(self, folder: Path, faces: Faces) -> None:
        self.folder = folder
        self.faces = faces
        self.people: dict[str, Person] = {}
        for path in sorted(folder.glob("*/name.txt")):
            person = self.people[path.parent.name] = Person(path.read_text("utf-8"))
            for picture in sorted(path.parent.glob("*.jpg")):
                try:
                    person.vectors.append(self.describe(cv2.imread(str(picture)))[1])
                except ValueError as error:
                    _LOGGER.warning("a picture of a person is skipped: %s", error)

    def describe(self, image: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """The only face of a picture and its vector; ValueError says what is wrong with the picture."""
        if image is None:
            raise ValueError("not_a_picture")
        faces = self.faces.find(image)
        if not faces:
            raise ValueError("no_face")
        if problem := flaw(faces[0]):
            raise ValueError(problem)
        if len(faces) > 1 and flaw(faces[1]) != "small":
            raise ValueError("several_faces")
        return faces[0], self.faces.describe(image, faces[0])

    def add(self, name: str, image: np.ndarray | None) -> None:
        """Add a picture of a new or a known person."""
        name = " ".join(name.split())
        if not name or len(name) > MAX_NAME or name.lower() in (NOBODY, STRANGER):
            raise ValueError("bad_name")
        face, _ = self.describe(image)
        picture = crop(image, face)
        encoded = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        # described as it will be after a restart
        _, vector = self.describe(cv2.imdecode(encoded, cv2.IMREAD_COLOR))

        key = next((key for key, person in self.people.items() if person.name.lower() == name.lower()), None)
        if key and len(self.people[key].vectors) >= MAX_PICTURES:
            raise ValueError("enough_pictures")
        if key is None:
            key = secrets.token_hex(8)
            (self.folder / key).mkdir(parents=True)
            (self.folder / key / "name.txt").write_text(name, "utf-8")
            self.people[key] = Person(name)
        (self.folder / key / f"{secrets.token_hex(8)}.jpg").write_bytes(encoded.tobytes())
        self.people[key].vectors.append(vector)

    def remove(self, key: str) -> None:
        del self.people[key]  # KeyError for anything that is not a person
        shutil.rmtree(self.folder / key)

    def picture(self, key: str) -> bytes | None:
        """A picture to show for a person."""
        if key not in self.people:
            return None
        path = next(iter(sorted((self.folder / key).glob("*.jpg"))), None)
        return path.read_bytes() if path else None

    def who(self, vector: np.ndarray) -> tuple[str, float]:
        """The most similar person, or STRANGER, and the similarity."""
        similarity, name = max(
            ((float(known @ vector), person.name) for person in self.people.values() for known in person.vectors),
            default=(0.0, STRANGER),
        )
        return (name if similarity >= SAME_PERSON else STRANGER), similarity


def crop(image: np.ndarray, face: np.ndarray) -> np.ndarray:
    """The face with some space around it, which the search needs."""
    x, y, width, height = face[:4]
    space = 0.6 * max(width, height)
    top, left = max(0, int(y - space)), max(0, int(x - space))
    return image[top : int(y + height + space), left : int(x + width + space)]
