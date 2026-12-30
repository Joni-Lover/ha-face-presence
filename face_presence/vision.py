"""Finds and describes faces on the CPU."""

from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).parent / "models"
SEARCH_SIZE = 640  # the longer side of the picture the search runs on
MIN_FACE = 60  # pixels; smaller faces are recognized badly


class Faces:
    same_person = 0.363  # cosine similarity recommended for SFace
    same_flawed_person = None  # small and turned faces are not worth the 0.2 seconds each takes on the CPU

    def __init__(self, models: Path = MODELS) -> None:
        self.detector = cv2.FaceDetectorYN.create(str(models / "yunet.onnx"), "", (SEARCH_SIZE, SEARCH_SIZE), 0.8)
        self.recognizer = cv2.FaceRecognizerSF.create(str(models / "sface.onnx"), "")

    def find(self, image: np.ndarray) -> list[np.ndarray]:
        """Faces, the largest first: x, y, width, height, five points (eyes, nose, mouth), score."""
        height, width = image.shape[:2]
        scale = min(1.0, SEARCH_SIZE / max(height, width))
        small = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        faces = self.detector.detect(small)[1]
        if faces is None:
            return []
        faces[:, :14] /= scale
        return sorted(faces, key=lambda face: -face[2] * face[3])

    def align(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        """The face upright, 112x112, as SFace and ArcFace want it."""
        return self.recognizer.alignCrop(image, face)

    def describe(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        """A vector; the product of two is their similarity."""
        vector = self.recognizer.feature(self.align(image, face)).flatten()
        return vector / np.linalg.norm(vector)


def flaw(face: np.ndarray) -> str | None:
    """Why the face cannot be compared, None when it can."""
    if min(face[2], face[3]) < MIN_FACE:
        return "small"
    right_eye, left_eye, nose = face[4:6], face[6:8], face[8:10]
    eyes = left_eye - right_eye
    # where the nose is between the eyes: about 0.5 when looking into the camera
    position = np.dot(nose - right_eye, eyes) / max(np.dot(eyes, eyes), 1)
    return None if 0.2 < position < 0.8 else "turned"
