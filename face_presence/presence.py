"""Turns what the camera sees into "is someone there" and "who is it"."""

from collections import Counter, deque

NOBODY = "nobody"
STRANGER = "stranger"

MOVING_FRAMES = 3  # a change of light lasts one or two
VOTES = 5
VOTES_FOR_A_NAME = 3  # a stranger needs all the votes


class Presence:
    def __init__(self, away_delay: float) -> None:
        self.away_delay = away_delay
        self.leave()

    def leave(self) -> None:
        self.someone = False
        self.person = NOBODY
        self.moving_frames = 0
        self.last_sign = 0.0
        self.votes: deque[str] = deque(maxlen=VOTES)

    def observe(self, now: float, moving: bool, face: bool, identity: str | None) -> None:
        """One picture. `identity` is a name, STRANGER, or None when the face cannot be compared."""
        self.moving_frames = self.moving_frames + 1 if moving else 0
        if face or self.moving_frames >= MOVING_FRAMES or (moving and self.someone):
            self.someone = True
            self.last_sign = now
        if identity:
            self.votes.append(identity)
            winner, count = Counter(self.votes).most_common(1)[0]
            if count >= (VOTES if winner == STRANGER else VOTES_FOR_A_NAME):
                self.person = winner
        self.tick(now)

    def tick(self, now: float) -> None:
        if self.someone and now - self.last_sign > self.away_delay:
            self.leave()
