"""Turns what the camera sees into "is someone there" and "who is it"."""

import math
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field

NOBODY = "nobody"
STRANGER = "stranger"
SOMEONE = "someone"  # a person whose face has not been compared

MOVING_FRAMES = 3  # a change of light lasts one or two
VOTES = 5
VOTES_FOR_A_NAME = 3  # a stranger needs all the votes
SURE = 0.7  # score of a new person: people at a desk got 0.88 and more, a thing in an empty room about 0.5
STAYS = 0.6  # score that is enough for a person who is there already: that thing got up to 0.55
SAME_PLACE = 0.3  # overlap of the same person in two pictures
STEP = 0.5  # seconds in which somebody who walks can be followed without that overlap
MISSED = 1.5  # seconds in which this is possible with a longer step: the network can miss who walks
SIMILAR = 2.5  # times larger or smaller such a box may be
WIDEST = 6  # times the width of the face: a wider box is somebody else, nearer to the camera
GONE = 5  # seconds: somebody far away or behind another person is not found in every picture
NEARER = 1.5  # times larger, to become the person the entity "Person" is about

Box = Sequence[float]  # left, top, right, bottom


class Presence:
    def __init__(self, away_delay: float) -> None:
        self.away_delay = away_delay
        self.leave()

    def leave(self) -> None:
        self.someone = False
        self.moving_frames = 0
        self.last_sign = 0.0

    def observe(self, now: float, moving: bool, face: bool = False) -> None:
        """One picture."""
        self.moving_frames = self.moving_frames + 1 if moving else 0
        if face or self.moving_frames >= MOVING_FRAMES or (moving and self.someone):
            self.someone = True
            self.last_sign = now
        self.tick(now)

    def tick(self, now: float) -> None:
        if self.someone and now - self.last_sign > self.away_delay:
            self.leave()


@dataclass(eq=False)
class Figure:
    """One person, followed from picture to picture."""

    box: Box
    seen: float  # when it was last in the picture
    score: float
    pictures: int = 1
    name: str | None = None  # also STRANGER
    votes: deque[str] = field(default_factory=lambda: deque(maxlen=VOTES))
    face: Box | None = None  # while the network has found no box and only the face is followed


class Everyone:
    """All people in the picture. A name belongs to a figure and leaves the picture with it."""

    def __init__(self, away_delay: float) -> None:
        self.away_delay = away_delay
        self.leave()

    def leave(self) -> None:
        self.figures: list[Figure] = []
        self.nearest: Figure | None = None
        self.by_faces = False

    def observe(self, now: float, people: list[Box] | None, faces: list[tuple[str | None, Box]]) -> None:
        """One picture. `people` are boxes with a score, None without a network that finds people.

        `faces` are a name, STRANGER or None (cannot be compared) and the box of each face.
        """
        self.by_faces = people is None
        if self.by_faces:
            # the space around a face stands for the person
            figures = self._follow(now, [(*around(box), 1.0) for _, box in faces])
        else:
            found = self._follow(now, single(people))
            figures: list[Figure | None] = [None] * len(faces)
            # the largest face within a box is the one of the person, another one is of somebody behind
            for index in sorted(range(len(faces)), key=lambda index: -area(faces[index][1])):
                figures[index] = self._whose(now, faces[index][1], figures)
            # the network has missed these people, but their faces are there
            missed = [index for index, figure in enumerate(figures) if figure is None]
            boxes = [(*around(faces[index][1]), 1.0) for index in missed]
            for index, figure in zip(missed, self._follow(now, boxes, found + figures), strict=True):
                figures[index] = figure
                figure.face = faces[index][1]
        for (identity, _), figure in zip(faces, figures, strict=True):
            if identity and figure:
                self._vote(figure, identity)
        self.tick(now)

    def tick(self, now: float) -> None:
        # without the network somebody who turns the face away is still there
        self.figures = [
            figure
            for figure in self.figures
            if now - figure.seen <= (self.away_delay if self.by_faces and figure.name else GONE)
        ]
        named = [figure for figure in self.figures if figure.name and figure.name != STRANGER]
        largest = max(named, key=lambda figure: area(figure.box), default=None)
        if self.nearest not in named or area(largest.box) > NEARER * area(self.nearest.box):
            self.nearest = largest

    def stays(self, now: float) -> bool:
        """Somebody is still there, also when the network is less certain than for a new person."""
        return any(figure.seen == now and figure.score >= STAYS for figure in self.figures)

    def _follow(self, now: float, people: list[Box], taken: Sequence[Figure | None] = ()) -> list[Figure | None]:
        """Find the figure for each box, or start a new one. Those in `taken` have a box already."""
        found: list[Figure | None] = [None] * len(people)
        pairs = [
            (overlap(figure.box, box), index, figure)
            for index, box in enumerate(people)
            for figure in self.figures
            if figure not in taken
            and (
                overlap(figure.box, box) >= SAME_PLACE
                or walked(figure.box, box, now - figure.seen)
                or (figure.face and belongs(figure.face, box))
            )
        ]
        # the nearest one, if boxes do not overlap
        for _, index, figure in sorted(pairs, key=lambda pair: (-pair[0], apart(pair[2].box, people[pair[1]]))):
            if found[index] is None and figure not in found:
                found[index] = figure
                *figure.box, figure.score = people[index]
                figure.face = None
                if figure.score >= STAYS:  # else it can be a thing where somebody has been
                    figure.seen = now
                figure.pictures += 1
        for index, (*box, score) in enumerate(people):
            if found[index] is None and score >= SURE:
                found[index] = Figure(box, now, score)
                self.figures.append(found[index])
                # most likely somebody without a name who has just been lost, not one person more
                lost = [
                    figure
                    for figure in self.figures
                    if figure.seen < now and figure.name in (None, STRANGER) and figure not in (*found, *taken)
                ]
                if lost:
                    figure = min(lost, key=lambda figure: apart(figure.box, box))
                    self.figures.remove(figure)
                    found[index].pictures += figure.pictures
        return found

    def _whose(self, now: float, face: Box, taken: Sequence[Figure | None]) -> Figure | None:
        """The smallest figure the face is in: a person behind can be within the box of another.

        Those in `taken` have a face already. Somebody whose box is missing in this picture comes last.
        """
        around_it = [figure for figure in self.figures if figure not in taken and belongs(face, figure.box)]
        figure = min(around_it, key=lambda figure: (figure.seen < now, area(figure.box)), default=None)
        if figure and figure.seen < now:
            figure.seen = now
            figure.pictures += 1
        return figure

    def _vote(self, figure: Figure, identity: str) -> None:
        figure.votes.append(identity)
        winner, count = Counter(figure.votes).most_common(1)[0]
        if count < (VOTES if winner == STRANGER else VOTES_FOR_A_NAME) or winner == figure.name:
            return
        for other in self.figures:
            if other.name == winner != STRANGER:  # nobody is there twice
                other.name = None
                other.votes.clear()
        figure.name = winner

    def here(self) -> list[str]:
        """The names in the order of coming, then STRANGER and SOMEONE as often as there are such people."""
        names = [figure.name or SOMEONE for figure in self.figures if figure.name or figure.pictures >= MOVING_FRAMES]
        return sorted(names, key=lambda name: (name == SOMEONE, name in (STRANGER, SOMEONE)))

    def person(self) -> str:
        """The nearest known person."""
        if self.nearest:
            return self.nearest.name
        return STRANGER if any(figure.name for figure in self.figures) else NOBODY


def area(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def common(one: Box, other: Box) -> float:
    """The area that both cover."""
    width = min(one[2], other[2]) - max(one[0], other[0])
    height = min(one[3], other[3]) - max(one[1], other[1])
    return max(0.0, width) * max(0.0, height)


def belongs(face: Box, person: Box) -> bool:
    """The box can be the one of the person with this face."""
    return common(face, person) >= 0.8 * area(face) and person[2] - person[0] <= WIDEST * (face[2] - face[0])


def overlap(one: Box, other: Box) -> float:
    """From 0, apart, to 1, the same box."""
    both = common(one, other)
    return both / max(area(one) + area(other) - both, 1e-9)


def apart(one: Box, other: Box) -> float:
    """The distance between the middles."""
    return math.dist((one[0] + one[2], one[1] + one[3]), (other[0] + other[2], other[1] + other[3])) / 2


def walked(before: Box, after: Box, seconds: float) -> bool:
    """The same person can have come from one box to the other in this time."""
    similar = 1 / SIMILAR <= area(after) / max(area(before), 1e-9) <= SIMILAR
    x, y = (after[0] + after[2]) / 2, (after[1] + after[3]) / 2
    # a person far away moves by more than half of the box in 0.2 seconds
    step = max(before[2] - before[0], after[2] - after[0]) * (0.5 if seconds <= STEP else 1)
    return seconds <= MISSED and similar and before[0] - step <= x <= before[2] + step and before[1] <= y <= before[3]


def single(people: list[Box]) -> list[Box]:
    """Without second boxes for the same person, such as the head and shoulders within the whole figure.

    A much smaller box within a large one is somebody behind.
    """
    kept: list[Box] = []
    for box in sorted(people, key=lambda box: -box[4]):
        if not any(
            overlap(box, other) >= SAME_PLACE and common(box, other) >= 0.9 * min(area(box), area(other))
            for other in kept
        ):
            kept.append(box)
    return kept


def around(face: Box) -> Box:
    width, height = face[2] - face[0], face[3] - face[1]
    return face[0] - width, face[1] - height, face[2] + width, face[3] + height
