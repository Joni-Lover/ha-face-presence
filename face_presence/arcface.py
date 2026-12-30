"""Describes faces with ArcFace R50 on the Hailo chip, more accurately than SFace on the CPU.

The model is not part of the app: its authors (InsightFace) allow non-commercial research only. It is downloaded
from Hailo when it is chosen in the options.
"""

import ctypes
import hashlib
import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from objects import Objects
from vision import Faces

_LOGGER = logging.getLogger(__name__)

URL = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.15.0/hailo8l/arcface_r50.hef"
SHA256 = "f144765480aa64450037dc7bbd25e87274ea940f50a23c068d0ace1ec3b823a9"
LENGTH = 512  # numbers in a description


class ArcFace:
    same_person = 0.35
    same_flawed_person = 0.4  # for a small or turned face

    def __init__(self, path: Path, objects: Objects, faces: Faces) -> None:
        """Uses the chip together with `objects`; HailoError when that does not work."""
        self.objects = objects
        self.faces = faces
        objects.check(objects.library.describe_open(str(path).encode()))

    def describe(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned = cv2.cvtColor(self.faces.align(image, face), cv2.COLOR_BGR2RGB)
        vector = np.zeros(LENGTH, np.float32)
        self.objects.check(
            self.objects.library.describe(
                aligned.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(aligned.nbytes),
                vector.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(vector.nbytes),
            )
        )
        return vector / max(np.linalg.norm(vector), 1e-6)


def download(path: Path) -> bool:
    """Fetch the model unless it is there and undamaged; False when that did not work."""
    if path.exists():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == SHA256:
                return True
    _LOGGER.info("ArcFace R50 is downloaded from Hailo (49 MB). Its authors allow non-commercial research only")
    part = path.with_suffix(".part")
    found = hashlib.sha256()
    try:
        with urllib.request.urlopen(URL, timeout=30) as answer, part.open("wb") as file:
            while block := answer.read(1 << 20):
                found.update(block)
                file.write(block)
        if found.hexdigest() != SHA256:
            raise OSError("the file is not the expected one")
        part.replace(path)
    except OSError as error:
        part.unlink(missing_ok=True)
        _LOGGER.error("ArcFace R50 could not be downloaded, SFace is used until the next start: %s", error)
        return False
    return True
