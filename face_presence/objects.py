"""Finds people and objects with the Hailo chip."""

import ctypes
from pathlib import Path

import cv2
import numpy as np

from presence import SURE

MODEL = Path(__file__).parent / "models" / "yolox.hef"
SIZE = 640  # the network looks at a square
MIN_SCORE = 0.5
MAX_PEOPLE = 20

PERSON = "person"
# the classes of the COCO data set, in the order of the network
NAMES = (
    PERSON, "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)  # fmt: skip


class HailoError(Exception):
    pass


class Objects:
    def __init__(self, library: ctypes.CDLL | None = None) -> None:
        """Raises HailoError when there is no chip, another app uses it, or its driver has another version."""
        self.library = library or ctypes.CDLL("libdetect.so")
        self.library.detect_error.restype = ctypes.c_char_p
        self.check(self.library.detect_open(str(MODEL).encode()))

    def check(self, status: int) -> None:
        if status:
            self.library.detect_close()  # nothing is found any more: free the chip
            raise HailoError(f"{self.library.detect_error(status).decode()} ({status})")

    def find(self, image: np.ndarray) -> tuple[list[str], list[list[float]]]:
        """The names of what is in the picture, the most certain first, and where people may be.

        For each: left, top, right, bottom as parts of the longer side of the picture, and the score.
        """
        square = fit(image)
        scores = np.zeros(len(NAMES), np.float32)
        people = np.zeros((MAX_PEOPLE, 5), np.float32)  # top, left, bottom, right, score
        number = ctypes.c_uint32(MAX_PEOPLE)
        self.check(
            self.library.detect(
                square.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(square.nbytes),
                scores.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_uint32(len(scores)),
                people.ctypes.data_as(ctypes.c_void_p),
                ctypes.byref(number),
                ctypes.c_float(MIN_SCORE),
            )
        )
        found = [(NAMES[index], scores[index]) for index in np.argsort(-scores)]
        names = [name for name, score in found if score >= (SURE if name == PERSON else MIN_SCORE)]
        boxes = people[: number.value, [1, 0, 3, 2, 4]]
        return names, [[round(float(value), 3) for value in box] for box in boxes]


def fit(image: np.ndarray) -> np.ndarray:
    """The picture as the network wants it: red, green, blue, in the upper left corner of a grey square."""
    height, width = image.shape[:2]
    scale = SIZE / max(height, width)
    small = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    square = np.full((SIZE, SIZE, 3), 114, np.uint8)
    cv2.cvtColor(small, cv2.COLOR_BGR2RGB, dst=square[: small.shape[0], : small.shape[1]])
    return square
