# Copied unchanged from Tell It (our own app, Apache-2.0), modules/effects.py at commit e9da823.
"""What a running request asks of the app's loop.

A request, a program and the calibration dance are generators. Each ``yield`` hands the loop one of:

- ``Move(segments)``: run these motion segments, one tick at a time, then come back;
- ``Wait(pending)``: a model call is on its way; come back with its answer (or its error) once it is done;
- ``None``: come back on the next tick.

The loop checks Stop and the inbox on every tick, so it can end the generator between any two of these.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Move:
    segments: Sequence[Any]     # the SDK's motion Segments, already checked by the arm's planner
    label: str


@dataclass(frozen=True)
class Wait:
    pending: Any                # the model client's Pending: done(), result(), cancel()
    what: str
