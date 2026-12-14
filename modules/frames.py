# Copied unchanged from Tell It (our own app, Apache-2.0), modules/frames.py at commit e9da823.
"""The front camera's newest picture, and how old it is.

The camera numbers its frames; ``FrameKeeper.update()`` (called from the app's loop) keeps the newest
one with the time it was first seen. A picture is only used while it is fresh: ``newest()`` gives it
when it is at most ``max_age_s`` old (1 s), and, given ``not_before``, only one first seen after the arm
stopped, so the arm is out of it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

MAX_AGE_S = 1.0


class FrameKeeper:
    def __init__(self, camera: Any, clock: Callable[[], float], *, max_age_s: float = MAX_AGE_S) -> None:
        self.camera = camera
        self.clock = clock
        self.max_age_s = float(max_age_s)
        self.frame: np.ndarray | None = None
        self.seq: int | None = None
        self.seen_at: float = -1e18
        self.failed: str | None = None

    def update(self) -> None:
        """Reads the camera's newest frame; a new number counts as a new picture."""
        try:
            latest = getattr(self.camera, "latest_frame", None)
            if callable(latest):
                frame, seq = latest()
                if frame is None or seq == self.seq:
                    return
            else:
                frame, seq = self.camera.get_frame(), None
                if frame is None:
                    return
        except Exception as exc:  # a camera that went away: pictures just get old
            self.failed = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            return
        self.frame = np.asarray(frame)
        self.seq = seq
        self.seen_at = self.clock()

    def age_s(self) -> float:
        return self.clock() - self.seen_at

    def newest(self, *, not_before: float | None = None) -> np.ndarray | None:
        """The newest picture if it is fresh (and first seen at ``not_before`` or later), else None."""
        if self.frame is None or self.age_s() > self.max_age_s:
            return None
        if not_before is not None and self.seen_at < not_before:
            return None
        return self.frame
