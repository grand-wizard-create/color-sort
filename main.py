"""Color Sort: the SO-101 sorts toy blocks into cups by the colour on each cup's label.

You put 2 to 12 blocks (3 to 4 cm) on the desk in front of the arm, and 2 to 4 cups (4 to 6 cm tall),
each with a colour label, inside the work area. Then you type ``sort`` (or a rule, such as ``only blue``).

One sort, step by step, with a check between every two steps:

1. Look: one front-camera picture, taken once the arm is still and out of view. A vision model points at
   the middle of each cup's opening (the cup named by its label colour), and finds the blocks
   (``detect("small block")``). The calibration turns each pixel into table millimetres; a block outside the
   work area is left out, and said so, and a cup outside it stops the sort before anything moves.
2. Decide: one choice question per block, on a picture cut around that block: which cup's colour, or
   ``none``. With a rule, the rule goes into the question. This is the only thing a model chooses for a
   block: a cup or none. It never chooses a position, a speed or a move.
3. Act: for each block with a cup, the arm picks it at the middle of its box (the wrist not turned) and
   lets it go 100 mm over the matching cup. All motion is computed here and checked by the SDK's SO-101
   planner before anything moves (``modules/arms.py``, from Tell It).
4. Check: after every pick the gripper must be holding something; after every drop the app looks again and
   counts a block as sorted only when it is gone from where it was on the desk, no block showed up anywhere
   else (it may have fallen: not counted, not tried again) and no more is seen beside its cup than before (it
   landed beside the cup). A look that shows a surprise (a block missing, one more, one beside a cup) is
   checked with a second look before anything is decided. A block that fails gets one more try from where
   it is seen now. When the same failure comes twice in a row, the app changes
   approach: it then locates each block by pointing at it in a close crop, not by its box. When the same
   failure comes twice again after that, the whole sort stops. Any failed check (no fresh picture, a model
   call that fails or would pass the budget, more blocks than before, a refused move) stops the whole sort.
5. Report: how many of the blocks found in the first look were sorted (that total never changes), and
   why each other one was not. Saved under ``runs/<date-time>/`` in the app's data folder.

The workflow ideas (a check between steps, stop the chain on a failed check, re-check before counting,
report unsorted items without changing the total, change approach after two identical failures) were
inspired by an open-source agent skill; see the README's Credits. No code was copied from it.

On the simulated SO-101 follower (no camera, no blocks) the app rehearses: the same picks and drops at
fixed demo spots, with no picture and no model call. The ``rehearse`` setting does the same on the real arm.

The loop never blocks: model calls run on the model client's workers and the loop polls them, so a Stop
lands on the next tick, even during a call.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import deque
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from monorobot.sdk.app import App

from modules import arms, calibration
from modules.effects import Move, Wait
from modules.frames import FrameKeeper

log = logging.getLogger("color-sort")

APP_NAME = "color-sort"
SO101 = arms.SO101
CAMERA = "front"
FRAME_EVERY_TICKS = 3               # the camera's newest frame is read 10 times a second at 30 Hz
SETTLE_S = 0.5                      # a picture counts once the arm has been still this long
PICTURE_WAIT_S = 2.0                # then wait at most this long for one
TAG_FILE = "print-this-tag.png"

# ---- the props (millimetres)

BLOCK_SIZE = "small"                # Tell It's small thing: the tip closes 20 mm above the table (3-4 cm blocks)
BLOCK_MID_MM = 15.0                 # a block's box middle is read at this height: the middle of a 3 cm block
CUP_TOP_MM = 50.0                   # a cup's opening is read at this height: the middle of 4 to 6 cm cups
CUP_CLEAR_MM = 50.0                 # a "block" found this close to a cup's middle may be the cup itself: it is
                                    # counted per cup, not tracked; one more there after a drop landed beside it
OUTSIDE = "outside"                 # blocks seen outside the work area are counted under this name
CUP_MARGIN_MM = 0.0                 # a cup may be nearer the work area's edge than a block (its 20 mm), but inside it
MIN_CUP_GAP_MM = 60.0               # two cups found closer than this are one cup found twice
MATCH_MM = 35.0                     # the same block, seen again, is at most this far from where it was
MAX_BLOCKS = 12
MAX_TRIES = 2                       # a block gets one more try after a failure
HELD_MIN_OPENING = 0.05             # after closing, an opening at least this wide means a block is held

# ---- the model

DETECT_WHAT = "small block"
CUP_WHAT = "the middle of the opening of the cup with the {color} label"
POINT_WHAT = "the block"
QUESTION = "cup"
NONE = "none"
COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "white", "black", "grey")
DEFAULT_BINS = ("red", "blue", "green")
MIN_BINS, MAX_BINS = 2, 4
SORT_BUDGET_USD = 0.50
RUN_BUDGET_USD = 2.00
MAX_RULE_CHARS = 100
MAX_INSTRUCTIONS = 300              # the SDK's limit for a decision's instructions
CROP_MARGIN = 0.5                   # a block's crop: its box and half its size again on every side
CROP_MIN_PX = 48

STOP_WORDS = frozenset({"stop", "halt", "wait"})
RULE_WORDS = frozenset({"only", "leave", "skip", "just"})    # a message starting with one of these is a sort's rule

# ---- the rehearsal: demo spots around the arm's turning axis (radius mm, angle degrees; positive is the arm's
# left), checked by the planner at start. No blocks or cups are needed: the gripper closes on nothing.

REHEARSAL_BLOCKS: tuple[tuple[float, float], ...] = ((220.0, -22.0), (220.0, 0.0), (220.0, 22.0))
REHEARSAL_CUPS: tuple[tuple[float, float], ...] = ((170.0, -28.0), (170.0, 0.0), (170.0, 28.0))


# --------------------------------------------------------------------------- small helpers


def first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def money(usd: float) -> str:
    return f"${usd:.2f}" if usd >= 0.01 or usd == 0 else f"${usd:.4f}"


def app_data_dir() -> Path:
    """The app's data folder: ``MONOROBOT_APP_DATA`` under Robot App Store, else ``data/`` (a terminal run)."""
    path = Path(os.environ.get("MONOROBOT_APP_DATA") or "data").expanduser()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def real_type(robot_type: str) -> str | None:
    """``hf_so101_follower`` for the SO-101 follower or a simulated one; None for anything else."""
    if robot_type == SO101:
        return SO101
    from monorobot.detect.types import stands_in_for

    return SO101 if stands_in_for(robot_type) == SO101 else None


def one_line(text: Any, limit: int) -> str:
    """Printable words on one line, at most ``limit`` characters."""
    words = " ".join("".join(c if c.isprintable() else " " for c in str(text or "")).split())
    return words[:limit].rstrip()


def parse_message(text: str) -> tuple[str, str]:
    """``(what, rule)``: ``("stop", "")``, ``("calibrate", "")``, ``("sort", rule)``, ``("help", "")`` for a
    message that is none of these, or ``("", "")`` for nothing.

    A sort starts only on a leading "sort" (the words after it are its rule) or a rule that starts with "only",
    "leave", "skip" or "just" (the whole message is the rule): a question never moves the arm."""
    words = one_line(text, 400)
    low = words.lower().strip(" .!")
    if not low:
        return "", ""
    if low in STOP_WORDS:
        return "stop", ""
    if low == "calibrate":
        return "calibrate", ""
    first = low.split()[0].strip(",.:;!")
    if first == "sort":
        rule = words.split(None, 1)[1] if len(words.split(None, 1)) > 1 else ""
        return "sort", one_line(rule.lstrip(" ,.:;-"), MAX_RULE_CHARS)
    if first in RULE_WORDS:
        return "sort", one_line(words, MAX_RULE_CHARS)
    return "help", ""


def instructions_for(bins: Sequence[str], rule: str) -> str:
    """The decision's instructions, at most ``MAX_INSTRUCTIONS`` characters (the rule is cut to fit)."""
    base = ("One block, cut from a picture of a desk. Choose the cup it goes in: the cup whose label colour "
            "matches the block's colour. Answer none if no cup matches or there is no block. "
            f"Cups: {', '.join(bins)}.")
    if not rule:
        return base
    lead = " The user's rule, which comes first: "
    room = MAX_INSTRUCTIONS - len(base) - len(lead)
    return base + lead + rule[:max(0, room)].rstrip() if room > 10 else base


def read_choice(answer: Any, options: Sequence[str]) -> str | None:
    """The cup colour from ``decide()``'s answer; None for ``none``, a missing answer or an unknown option."""
    decision = answer.get(QUESTION) if isinstance(answer, dict) else None
    value = getattr(decision, "value", None)
    if not isinstance(value, str) or value not in options or value == NONE:
        return None
    return value


def box_pixels(shape: Sequence[int], box: Any) -> tuple[float, float, float, float] | None:
    """A model's box (fractions from the top left) as pixels ``(left, top, right, bottom)``; None if it is bad."""
    try:
        left, top, right, bottom = (float(getattr(box, k)) for k in ("left", "top", "right", "bottom"))
    except (TypeError, ValueError, AttributeError):
        return None
    if not all(0.0 <= v <= 1.0 for v in (left, top, right, bottom)) or right <= left or bottom <= top:
        return None
    h, w = int(shape[0]), int(shape[1])
    return left * w, top * h, right * w, bottom * h


def crop_around(frame: np.ndarray, box_px: Sequence[float]) -> tuple[np.ndarray, tuple[int, int]]:
    """The picture cut around a box (with ``CROP_MARGIN`` on every side, at least ``CROP_MIN_PX``), and the
    crop's top-left corner in the picture."""
    h, w = frame.shape[:2]
    left, top, right, bottom = box_px
    cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
    half_w = max((right - left) * (0.5 + CROP_MARGIN), CROP_MIN_PX / 2.0)
    half_h = max((bottom - top) * (0.5 + CROP_MARGIN), CROP_MIN_PX / 2.0)
    x0, x1 = max(0, int(cx - half_w)), min(w, int(math.ceil(cx + half_w)))
    y0, y1 = max(0, int(cy - half_h)), min(h, int(math.ceil(cy + half_h)))
    return np.ascontiguousarray(frame[y0:y1, x0:x1]), (x0, y0)


def match(old: Sequence[tuple[float, float]], new: Sequence[tuple[float, float]],
          within: float = MATCH_MM) -> dict[int, int]:
    """Pairs ``{old index: new index}``, nearest first, each at most ``within`` apart; each used once."""
    pairs = sorted((math.dist(a, b), i, j) for i, a in enumerate(old) for j, b in enumerate(new))
    out: dict[int, int] = {}
    used: set[int] = set()
    for d, i, j in pairs:
        if d > within:
            break
        if i in out or j in used:
            continue
        out[i] = j
        used.add(j)
    return out


def polar_xy(axis_mm: Sequence[float], radius: float, angle_deg: float) -> tuple[float, float]:
    a = math.radians(angle_deg)
    return (round(axis_mm[0] + radius * math.cos(a), 1), round(axis_mm[1] + radius * math.sin(a), 1))


# --------------------------------------------------------------------------- settings


@dataclass
class Settings:
    rehearse: bool = False
    bins: tuple[str, ...] = DEFAULT_BINS
    sort_budget_usd: float = SORT_BUDGET_USD
    run_budget_usd: float = RUN_BUDGET_USD
    save_pictures: bool = True


def _flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("true or false")
    return value


def _usd(low: float, high: float) -> Callable[[Any], float]:
    def check(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float) or not low <= float(value) <= high:
            raise ValueError(f"a number of dollars from {low:g} to {high:g}")
        return float(value)

    return check


def _bins(value: Any) -> tuple[str, ...]:
    words = f"a list of {MIN_BINS} to {MAX_BINS} different colours from {', '.join(COLORS)}"
    if not isinstance(value, list) or not MIN_BINS <= len(value) <= MAX_BINS:
        raise ValueError(words)
    out = tuple("grey" if str(v).strip().lower() == "gray" else str(v).strip().lower() for v in value
                if isinstance(v, str))
    if len(out) != len(value) or len(set(out)) != len(out) or not all(c in COLORS for c in out):
        raise ValueError(words)
    return out


SETTING_CHECKS: dict[str, Callable[[Any], Any]] = {
    "rehearse": _flag,
    "bins": _bins,
    "sort_budget_usd": _usd(0.05, 2.0),
    "run_budget_usd": _usd(0.5, 10.0),
    "save_pictures": _flag,
}


def load_settings(path: Path) -> tuple[Settings, list[str]]:
    """``settings.json``: every key optional; a wrong value keeps its default, with a note saying so."""
    settings, notes = Settings(), []
    if not path.exists():
        return settings, notes
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return settings, [f"settings.json can't be read ({first_line(exc)}); using the defaults."]
    if not isinstance(data, dict):
        return settings, ["settings.json is not a JSON object; using the defaults."]
    for key, value in data.items():
        check = SETTING_CHECKS.get(key)
        if check is None:
            notes.append(f"settings.json: {key!r} is not a setting; it is ignored.")
            continue
        try:
            setattr(settings, key, check(value))
        except ValueError as exc:
            notes.append(f"settings.json: {key} must be {exc}; keeping {getattr(settings, key)!r}.")
    return settings, notes


# --------------------------------------------------------------------------- one sort's state


class ChainStopped(RuntimeError):
    """A failed check: the whole sort stops here. ``kind`` names it in the outcome."""

    def __init__(self, kind: str, words: str) -> None:
        super().__init__(words)
        self.kind = kind


@dataclass
class Cup:
    color: str
    pixel: tuple[float, float]
    xy_mm: tuple[float, float]


@dataclass
class Item:
    number: int
    box_px: tuple[float, float, float, float]
    xy_mm: tuple[float, float]
    cup: str | None = None
    status: str = "waiting"             # waiting, sorted, unsorted
    why: str = ""
    tries: int = 0
    failures: list[str] = field(default_factory=list)
    lost: bool = False                  # no longer seen where it was
    misses: int = 0                     # looks in a row it was not seen in; lost after two (a detector misses some)

    @property
    def on_desk(self) -> bool:
        return self.status != "sorted" and not self.lost


@dataclass
class SortRun:
    """One sort: its folder, what was found, and what happened."""

    folder: Path | None
    rule: str
    bins: tuple[str, ...]
    cups: list[Cup] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    approach: str = "box"
    last_failure: str | None = None
    same_failures: int = 0
    untracked_seen: int = 0             # of those, how many are no block of this sort's (over the 12, say)
    near_cups: dict[str, int] = field(default_factory=dict)     # "blocks" seen near each cup, at most so far
    outcome: str = ""
    stopped_why: str = ""
    spent_usd: float = 0.0

    def note(self, line: str) -> None:
        self.events.append(line)
        log.info("%s", line)

    def sorted_count(self) -> int:
        return sum(1 for item in self.items if item.status == "sorted")

    def summary(self) -> str:
        total = len(self.items)
        lines = [f"Sorted {self.sorted_count()} of {total} block{'' if total == 1 else 's'}."]
        for item in self.items:
            if item.status != "sorted":
                lines.append(f"Block {item.number} ({item.cup or 'no cup'}): not sorted, {item.why or 'not tried'}.")
        lines += [f"Left out: {why}." for why in self.left_out]
        if self.stopped_why:
            lines.append(f"The sort stopped: {self.stopped_why}.")
        return " ".join(lines)

    def record(self) -> dict[str, Any]:
        return {
            "rule": self.rule, "bins": list(self.bins), "outcome": self.outcome, "stopped_why": self.stopped_why,
            "total": len(self.items), "sorted": self.sorted_count(), "approach": self.approach,
            "cups": [{"color": c.color, "xy_mm": list(c.xy_mm)} for c in self.cups],
            "blocks": [{"number": i.number, "cup": i.cup, "status": i.status, "why": i.why, "tries": i.tries,
                        "failures": i.failures, "xy_mm": list(i.xy_mm)} for i in self.items],
            "left_out": self.left_out, "events": self.events, "spent_usd": round(self.spent_usd, 6),
        }


# --------------------------------------------------------------------------- the app


class ColorSort(App):
    models_url: str | None = None       # a test points the model client at a stand-in; None is OpenRouter

    # ---- what setup makes; a test replaces these

    def make_arm(self, rate_hz: float) -> arms.SO101Arm:
        from monorobot.sdk.kinematics.so101 import SO101Planner

        return arms.SO101Arm(SO101Planner(), rate_hz)

    def make_models(self) -> Any:
        from monorobot.sdk.api_keys import MissingApiKey
        from monorobot.sdk.models import Budget, ModelClient

        try:
            client = ModelClient(slot="model", app=APP_NAME, base_url=self.models_url,
                                 budget=Budget(self.settings.sort_budget_usd))
        except MissingApiKey as exc:
            raise RuntimeError(f"Color Sort needs an OpenRouter key to sort. {exc}") from None
        try:
            client.check_key()
        except Exception as exc:  # the client's ModelError
            if getattr(exc, "kind", None) in ("key_rejected", "no_credit"):
                client.close()
                raise RuntimeError(first_line(exc)) from None
            log.warning("Couldn't check the OpenRouter key (%s); going on.", first_line(exc))
        return client

    def make_inbox(self) -> Any:
        return self.inbox

    # ---- start

    def setup(self) -> None:
        if real_type(self.config.robot.type) is None:
            raise RuntimeError("Color Sort runs on the SO-101 follower arm (or the simulated one).")
        self.simulated = self.config.robot.type != SO101
        self.data_dir = app_data_dir()
        self.settings, notes = load_settings(self.data_dir / "settings.json")
        for note in notes:
            log.warning("%s", note)
        self.rehearsal = self.simulated or self.settings.rehearse
        self._halted = False
        self._motion: Any = None
        self._wait: Wait | None = None
        self.job: Generator[Any, Any, str] | None = None
        self.job_name = ""
        self.queue: deque[tuple[str, str]] = deque()
        self.outcomes: list[str] = []
        self.sorts = 0
        self.reports: list[SortRun] = []
        self.current: SortRun | None = None
        self.holding = False
        self._label = ""
        self.models: Any = None
        self.frames: FrameKeeper | None = None
        self.cal: calibration.Calibration | None = None
        self.still_since = -1e18

        self.arm = self.make_arm(self.rate_hz)
        self._at = [math.degrees(float(v)) for v in self.robot.get_joint_positions()][:len(self.arm.look_deg)]
        self._grip = min(1.0, max(0.0, float(self.robot.gripper_get_width())))
        try:
            first = self.arm.plan_look(self._at, self._grip)
        except arms.Refused as exc:
            raise RuntimeError(f"Color Sort won't move from where the arm is ({exc}). Fold the arm to its rest "
                               "pose and start again.") from None
        self.rehearsal_moves = self._rehearsal_plans()

        if self.rehearsal:
            why = "the simulated arm has no camera" if self.simulated else "the rehearse setting is on"
            log.info("Rehearsal (%s): each sort runs the picks and drops at %d demo spots, with no picture and no "
                     "model call. Motion only, no real sorting.", why, len(REHEARSAL_BLOCKS))
        else:
            camera = (getattr(self.robot, "devices", None) or {}).get(CAMERA)
            if camera is None:
                raise RuntimeError(f"Color Sort needs its front camera ({CAMERA}): pick one for the arm in My robots, "
                                   "or turn on the rehearse setting to run the motion only.")
            try:
                import cv2  # noqa: F401  (the calibration's tag finder)
            except ImportError:
                raise RuntimeError("Color Sort needs OpenCV for its camera calibration. Install monorobot with its "
                                   "camera extra (pip install 'monorobot[camera]'), or turn on the rehearse setting "
                                   "to run the motion only.") from None
            self.frames = FrameKeeper(camera, self.now)
            self.models = self.make_models()
            self.cal_path = self.data_dir / f"calibration-{SO101}.json"
            self.cal = calibration.load(self.cal_path, SO101)
            tag = self.data_dir / TAG_FILE
            if not tag.exists():
                calibration.write_tag_png(tag)
            if self.cal is None:
                log.info("No calibration yet. Print %s (in %s) at 100%%, tape it flat on the gripper facing the "
                         "camera; the calibration starts now.", TAG_FILE, self.data_dir)
                self.queue.append(("calibrate", ""))
            else:
                log.info("Calibration: off by %.1f px, %.1f mm.", self.cal.rms_px, self.cal.rms_mm)
            log.info("Cups: %s. Each sort may spend %s on models, and this run %s.", ", ".join(self.settings.bins),
                     money(self.settings.sort_budget_usd), money(self.settings.run_budget_usd))
        self.messages = self.make_inbox()
        self._start_motion(first)
        log.info('Ready. Type "sort", or a rule such as "only blue"; "stop" stops.')

    def now(self) -> float:
        """The app's clock: ticks over the loop rate, so a test runs without sleeping."""
        return self.tick / self.rate_hz

    def _rehearsal_plans(self) -> list[tuple[list[Any], list[Any]]]:
        """Every rehearsal pick and drop, planned from the look pose and checked now: a refused one ends the start."""
        axis = self.arm.pan_axis_mm
        out = []
        for block, cup in zip(REHEARSAL_BLOCKS, REHEARSAL_CUPS, strict=True):
            try:
                pick = self.arm.plan_pick(polar_xy(axis, *block), arms.grasp_mm(BLOCK_SIZE), self.arm.look_deg,
                                          arms.GRIP_POINT)
                place = self.arm.plan_place(polar_xy(axis, *cup), arms.DROP_MM, pick[-1].goal_deg, arms.GRIP_SHUT)
            except arms.Refused as exc:
                raise RuntimeError(f"Color Sort's rehearsal spots are refused by the planner ({exc}).") from None
            out.append((pick, place))
        return out

    # ---- the loop

    def loop(self) -> None:
        if self._halted:
            return
        if self.stopping:
            self._halt()
            return
        if self.frames is not None and self.tick % FRAME_EVERY_TICKS == 0:
            self.frames.update()
        for message in self.messages.poll():
            self._take(str(getattr(message, "text", "") or ""))
        if self._motion is not None:
            self._step_motion()
            return
        if self._wait is not None:
            if not self._wait.pending.done():
                return
            wait, self._wait = self._wait, None
            try:
                value = wait.pending.result(0)
            except Exception as exc:
                self._advance(throw=exc)
                return
            self._advance(value)
            return
        if self.job is not None:
            self._advance(None)
            return
        self._start_next()

    def _take(self, text: str) -> None:
        what, rule = parse_message(text)
        if what == "stop":
            self._typed_stop()
        elif what == "calibrate":
            if self.rehearsal:
                log.info("A rehearsal needs no calibration.")
                return
            self.queue.append(("calibrate", ""))
            log.info("Calibration asked for.")
        elif what == "help":
            log.info('Type "sort" to start, or a rule such as "only blue"; "stop" stops; "calibrate" calibrates.')
        elif what == "sort":
            self.queue = deque(item for item in self.queue if item[0] != "sort")
            self.queue.append(("sort", rule))
            if self.job is not None:
                log.info("Got it; I'll sort once this is done.")

    def _start_next(self) -> None:
        if not self.queue:
            return
        what, rule = self.queue.popleft()
        if what == "calibrate":
            self.job, self.job_name = self._calibrate(), "calibration"
        elif self.rehearsal:
            self.sorts += 1
            self.job, self.job_name = self._rehearse(), f"rehearsal {self.sorts}"
        else:
            self.sorts += 1
            self.job, self.job_name = self._sort(rule), f"sort {self.sorts}"
        self._advance(None)

    def _advance(self, value: Any = None, *, throw: BaseException | None = None) -> None:
        assert self.job is not None
        try:
            effect = self.job.throw(throw) if throw is not None else self.job.send(value)
        except StopIteration as done:
            self._job_done(str(done.value))
            return
        except arms.Refused as exc:
            log.warning("%s: refused: %s", self.job_name, exc)
            self._job_done("refused")
            return
        if isinstance(effect, Move):
            self._start_motion(effect.segments)
        elif isinstance(effect, Wait):
            self._wait = effect

    def _job_done(self, outcome: str) -> None:
        log.info("%s: %s.", self.job_name.capitalize(), outcome)
        self.outcomes.append(outcome)
        self.job, self._wait = None, None

    # ---- motion

    def _start_motion(self, segments: Any) -> None:
        from monorobot.sdk.motion import MotionRunner

        self._motion = MotionRunner(self._at, self._grip, segments, self.rate_hz)

    def _step_motion(self) -> None:
        from monorobot.sdk.motion import send_tick

        tick = self._motion.step()
        if tick is None:
            self._motion = None
            self.still_since = self.now()
            self._grip_label("")
            return
        self._grip_label(tick.label)
        if tick.say:
            log.info("%s", tick.say)
        if not tick.send:
            return
        # Not caught: a command refused because Stop latched the arm ends the app, as the SDK intends.
        ok = send_tick(self.robot, self.config.robot.type, tick, rate_hz=self.rate_hz)
        self._at, self._grip = list(tick.joints_deg), float(tick.gripper)
        if not ok:
            log.warning("The arm refused a move, so everything stops here and the arm stays where it is.")
            self._motion = None
            if self.current is not None:
                self.current.stopped_why = "the arm refused a move"
            self._end_job("stopped: arm refused")

    def _grip_label(self, label: str) -> None:
        """``holding``: from the moment the gripper starts closing on a block until it has let go (the label after
        "letting go"), whatever the job is doing in between."""
        if label != self._label and self._label == "letting go":
            self.holding = False
        if label == "closing":
            self.holding = True
        self._label = label

    # ---- model calls and pictures, inside a job

    def _ask(self, method: str, *args: Any, what: str, **kwargs: Any) -> Generator[Any, Any, Any]:
        """One model call on the client's worker; any failure is a failed check that stops the sort."""
        try:
            pending = self.models.background(method, *args, **kwargs)
        except Exception as exc:
            raise ChainStopped("model error", f"the model call ({what}) couldn't start: {first_line(exc)}") from None
        try:
            return (yield Wait(pending, what))
        except Exception as exc:  # the client's ModelError
            kind = getattr(exc, "kind", "error")
            if kind == "budget":
                raise ChainStopped("model budget", f"the next model call ({what}) could pass this sort's budget of "
                                   f"{money(self.settings.sort_budget_usd)}, so it was not sent") from None
            raise ChainStopped("model error", f"the model call ({what}) failed: {first_line(exc)}") from None

    def _picture(self, *, fresh: bool = False) -> Generator[Any, Any, np.ndarray]:
        """A fresh picture, first seen once the arm has been still for ``SETTLE_S`` (and, with ``fresh``, a new
        one, first seen after now)."""
        assert self.frames is not None and self.cal is not None
        not_before = self.still_since + SETTLE_S
        if fresh:
            not_before = max(not_before, self.now() + 1e-6)
        deadline = max(self.now(), not_before) + PICTURE_WAIT_S
        while True:
            frame = self.frames.newest(not_before=not_before)
            if frame is not None:
                break
            if self.now() >= deadline:
                raise ChainStopped("camera", "the front camera sent no new picture"
                                   + (f" ({self.frames.failed})" if self.frames.failed else ""))
            yield None
        frame = np.asarray(frame)
        if (frame.shape[1], frame.shape[0]) != (self.cal.fit.width, self.cal.fit.height):
            raise ChainStopped("camera", "the camera's picture size changed since the calibration; type calibrate")
        return frame

    def _find_cups(self, run: SortRun, frame: np.ndarray) -> Generator[Any, Any, None]:
        assert self.cal is not None
        for color in run.bins:
            what = CUP_WHAT.format(color=color)
            answer = yield from self._ask("point", frame, what, what=f"find {what}")
            points = list(getattr(answer, "points", []) or [])
            if not points:
                raise ChainStopped("cups", f"I can't see {what}")
            px = (float(points[0].x) * frame.shape[1], float(points[0].y) * frame.shape[0])
            xy = self.cal.to_table(px[0], px[1], CUP_TOP_MM)
            if xy is None or self.cal.area.depth_mm(xy) < CUP_MARGIN_MM:
                raise ChainStopped("cups", f"{what} is outside where I can work")
            xy = (round(xy[0], 1), round(xy[1], 1))
            if not self.arm.reachable(xy, arms.DROP_MM, "drop"):
                raise ChainStopped("cups", f"I can't reach over {what}")
            for other in run.cups:
                if math.dist(other.xy_mm, xy) < MIN_CUP_GAP_MM:
                    raise ChainStopped("cups", f"the {other.color} and {color} cups were found at the same place")
            run.cups.append(Cup(color, px, xy))
            run.note(f"The {color} cup is at {xy[0]:.0f}, {xy[1]:.0f} mm.")

    def _blocks(self, run: SortRun, frame: np.ndarray, *, first: bool) -> Generator[
            Any, Any, tuple[list[tuple[tuple[float, float, float, float], tuple[float, float]]], dict[str, int]]]:
        """The blocks on the desk: ``(box pixels, table point)``, left to right in the picture; only those inside
        the work area and away from the cups. On the first look, what is left out is noted. Also how many were
        found near each cup (the cup itself, or a block beside it) and outside the work area: ``{cup colour or
        OUTSIDE: count}``."""
        assert self.cal is not None
        answer = yield from self._ask("detect", frame, DETECT_WHAT, what="find the blocks")
        out = []
        near: dict[str, int] = {cup.color: 0 for cup in run.cups} | {OUTSIDE: 0}
        for box in list(getattr(answer, "boxes", []) or []):
            px = box_pixels(frame.shape, box)
            if px is None:
                continue
            centre = ((px[0] + px[2]) / 2.0, (px[1] + px[3]) / 2.0)
            xy = self.cal.to_table(centre[0], centre[1], BLOCK_MID_MM)
            close = [cup for cup in run.cups if xy is not None and math.dist(cup.xy_mm, xy) < CUP_CLEAR_MM]
            if close:
                near[min(close, key=lambda cup: math.dist(cup.xy_mm, xy)).color] += 1
                continue
            if xy is None or not self.cal.area.contains(xy):
                near[OUTSIDE] += 1
                if first:
                    run.left_out.append(f"a block at pixel {centre[0]:.0f}, {centre[1]:.0f} is outside where "
                                        "I can work")
                continue
            out.append((px, (round(xy[0], 1), round(xy[1], 1))))
        out.sort(key=lambda b: (b[0][0] + b[0][2]) / 2.0)
        return out, near

    def _decide(self, run: SortRun, frame: np.ndarray, item: Item) -> Generator[Any, Any, None]:
        from monorobot.sdk.models import Question

        crop, _ = crop_around(frame, item.box_px)
        options = (*run.bins, NONE)
        question = Question(kind="choice", instructions=instructions_for(run.bins, run.rule), options=options)
        answer = yield from self._ask("decide", {QUESTION: question}, image=crop, what=f"which cup for block "
                                      f"{item.number}")
        item.cup = read_choice(answer, options)
        run.note(f"Block {item.number} at {item.xy_mm[0]:.0f}, {item.xy_mm[1]:.0f} mm: "
                 + (f"the {item.cup} cup." if item.cup else "no cup (the model said none)."))

    def _point_at(self, run: SortRun, frame: np.ndarray, item: Item) -> Generator[Any, Any, None]:
        """The changed approach: the block's middle from a point in a close crop, not from its box."""
        assert self.cal is not None
        crop, (x0, y0) = crop_around(frame, item.box_px)
        answer = yield from self._ask("point", crop, POINT_WHAT, what=f"point at block {item.number}")
        points = list(getattr(answer, "points", []) or [])
        if not points:
            return
        px = (x0 + float(points[0].x) * crop.shape[1], y0 + float(points[0].y) * crop.shape[0])
        xy = self.cal.to_table(px[0], px[1], BLOCK_MID_MM)
        if xy is not None and self.cal.area.contains(xy) and math.dist(xy, item.xy_mm) <= MATCH_MM:
            item.xy_mm = (round(xy[0], 1), round(xy[1], 1))

    # ---- one sort

    def _sort(self, rule: str) -> Generator[Any, Any, str]:
        settings = self.settings
        spent = float(self.models.spent_usd)
        if spent + settings.sort_budget_usd > settings.run_budget_usd + 1e-9:
            log.warning("This run has spent %s of its %s, so it starts no more sorts. Start it again for more.",
                        money(spent), money(settings.run_budget_usd))
            return "run budget spent"
        if self.cal is None:
            log.warning("I need to calibrate first: tape the printed tag on the gripper and type calibrate.")
            return "needs calibration"
        from monorobot.sdk.models import Budget

        self.models.budget = Budget(settings.sort_budget_usd)
        run = SortRun(self._new_folder(), rule, settings.bins)
        self.current = run
        self.reports.append(run)
        log.info("Sort %d%s: cups %s.", self.sorts, f' with the rule "{rule}"' if rule else "", ", ".join(run.bins))
        outcome = "done"
        try:
            yield from self._sort_chain(run)
        except ChainStopped as exc:
            outcome = f"stopped: {exc.kind}"
            run.stopped_why = str(exc)
            log.warning("The sort stops: %s.", exc)
        except arms.Refused as exc:
            outcome = "refused"
            run.stopped_why = f"a move was refused ({exc})"
            log.warning("The sort stops: %s.", run.stopped_why)
        self._finish_report(run, outcome)
        if any(abs(a - b) > 0.5 for a, b in zip(self._at, self.arm.look_deg, strict=True)):
            yield Move(self.arm.plan_look(self._at, self._grip), "back to look")
        return outcome

    def _sort_chain(self, run: SortRun) -> Generator[Any, Any, None]:
        frame = yield from self._picture()
        self._save_picture(run, "first", frame)
        yield from self._find_cups(run, frame)
        found, near = yield from self._blocks(run, frame, first=True)
        run.near_cups = dict(near)
        for _px, xy in found[MAX_BLOCKS:]:
            run.left_out.append(f"a block at {xy[0]:.0f}, {xy[1]:.0f} mm, over the {MAX_BLOCKS} a sort takes")
        run.items = [Item(n, px, xy) for n, (px, xy) in enumerate(found[:MAX_BLOCKS], start=1)]
        run.untracked_seen = len(found) - len(run.items)
        run.note(f"Found {len(run.items)} block{'' if len(run.items) == 1 else 's'} to sort"
                 + (f" and left out {len(run.left_out)}" if run.left_out else "") + ".")
        if not run.items:
            return
        for item in run.items:
            yield from self._decide(run, frame, item)
        for item in run.items:
            if item.status != "waiting":
                continue
            if item.cup is None:
                item.status, item.why = "unsorted", "the model said no cup fits it"
                continue
            yield from self._sort_item(run, item)

    def _sort_item(self, run: SortRun, item: Item) -> Generator[Any, Any, None]:
        cup = next(c for c in run.cups if c.color == item.cup)
        while item.tries < MAX_TRIES:
            item.tries += 1
            if run.approach == "point":
                frame = yield from self._picture()
                yield from self._point_at(run, frame, item)
            try:
                pick = self.arm.plan_pick(item.xy_mm, arms.grasp_mm(BLOCK_SIZE), self._at, self._grip)
                place = self.arm.plan_place(cup.xy_mm, arms.DROP_MM, pick[-1].goal_deg, arms.GRIP_SHUT)
            except arms.Refused as exc:
                item.status, item.why = "unsorted", f"the arm can't reach it ({exc})"
                run.note(f"Block {item.number}: {item.why}.")
                return
            run.note(f"Block {item.number}: try {item.tries}, to the {cup.color} cup.")
            yield Move(pick, f"pick block {item.number}")
            failure: str | None = None
            if float(self.robot.gripper_get_width()) < HELD_MIN_OPENING:
                failure = "the gripper closed on nothing"
                yield Move(self.arm.plan_let_go(self._at, self._grip), "letting go")
            else:
                yield Move(place, f"drop block {item.number}")
            # Look again: count it only once it is gone from the desk, and not beside the cup.
            still_there, beside, appeared = yield from self._recheck(run, item, cup)
            if failure is None and still_there:
                failure = "it was still on the desk after the drop"
            elif failure is None and beside:
                failure = f"it landed beside the {cup.color} cup, not in it"
            elif failure is None and appeared:
                failure = "a block showed up elsewhere on the desk, so it may have fallen out of the gripper"
            if failure is None:
                item.status, item.why = "sorted", ""
                run.last_failure, run.same_failures = None, 0
                run.note(f"Block {item.number}: sorted into the {cup.color} cup (gone from the desk).")
                return
            item.failures.append(failure)
            run.note(f"Block {item.number}: {failure}.")
            self._count_failure(run, failure)
            if not still_there:
                item.status, item.lost = "unsorted", True
                item.why = failure if (appeared or beside) else "it was no longer where it was at the next look"
                return
        item.status, item.why = "unsorted", f"{item.failures[-1]}, twice" if len(set(item.failures)) == 1 \
            else "; ".join(item.failures)

    def _recheck(self, run: SortRun, item: Item, cup: Cup) -> Generator[Any, Any, tuple[bool, bool, bool]]:
        """The look after a try: every block still on the desk matched to where it was. ``(still, beside,
        appeared)``: whether ``item`` is still where it was, whether one more "block" is now seen near ``cup``
        (it landed beside the cup), and whether a block showed up where none was tracked.

        A detector misses a small block now and then, so one look never decides a surprise on its own: when a
        block is missing, more blocks are seen than could be there, or one showed up, the app looks once more
        (a new picture) and goes by that look. A block missed in two looks in a row is lost; more blocks than
        before, seen twice, stops the sort."""
        result = None
        for look in (1, 2):
            frame = yield from self._picture(fresh=look == 2)
            seen, near = yield from self._blocks(run, frame, first=False)
            result = self._compare(run, item, cup, seen, near)
            if not result["surprise"]:
                break
            if look == 1:
                run.note("That look didn't match what I expected; looking once more before deciding.")
        assert result is not None
        if result["more"]:
            raise ChainStopped("more blocks", f"I see {result['count']} blocks on the desk, more than the "
                               f"{result['bound']} that can be there; something changed that I didn't do")
        for other in result["missed"]:
            if other.misses >= 2 and other.status == "waiting":
                other.lost = True
                other.status, other.why = "unsorted", "it was no longer where it was at two later looks"
                run.note(f"Block {other.number} is no longer where it was; it is left out of this sort.")
        run.untracked_seen = max(run.untracked_seen, result["unmatched"])
        for color, count in near.items():
            run.near_cups[color] = max(run.near_cups.get(color, 0), count)
        return result["still"], result["beside"], result["appeared"]

    def _compare(self, run: SortRun, item: Item, cup: Cup,
                 seen: list[tuple[tuple[float, float, float, float], tuple[float, float]]],
                 near: dict[str, int]) -> dict[str, Any]:
        """One look against what is tracked: moves each matched block to where it is seen, counts each missed
        one's misses, and says what is surprising. Blocks already lost still match (they may be there), so they
        never count as showing up."""
        tracked = [i for i in run.items if i.status != "sorted"]
        on_desk = [i for i in tracked if not i.lost]
        bound = len(on_desk) + run.untracked_seen
        pairs = match([i.xy_mm for i in tracked], [xy for _, xy in seen])
        still, missed = False, []
        for k, other in enumerate(tracked):
            if k in pairs:
                other.box_px, other.xy_mm = seen[pairs[k]]
                other.misses = 0
                still = still or other is item
            elif other is not item and not other.lost:
                other.misses += 1
                missed.append(other)
        unmatched = len(seen) - len(pairs)
        appeared = unmatched > run.untracked_seen
        beside = near.get(cup.color, 0) > run.near_cups.get(cup.color, 0)
        elsewhere = any(n > run.near_cups.get(c, 0) for c, n in near.items() if c != cup.color)
        more = len(seen) > bound
        return {"still": still, "beside": beside, "appeared": appeared or elsewhere, "more": more,
                "missed": missed, "unmatched": unmatched, "count": len(seen), "bound": bound,
                "surprise": bool(missed) or more or appeared or beside or elsewhere}

    def _count_failure(self, run: SortRun, failure: str) -> None:
        """Two identical failures in a row: change approach (point, not box); twice again after that: stop."""
        if failure == run.last_failure:
            run.same_failures += 1
        else:
            run.last_failure, run.same_failures = failure, 1
        if run.same_failures < 2:
            return
        if run.approach == "box":
            run.approach = "point"
            run.last_failure, run.same_failures = None, 0
            run.note(f"The same failure twice ({failure}): changing approach. From now on each block is located by "
                     "pointing at it in a close picture, not by its box.")
            return
        raise ChainStopped("same failure", f"the same failure came twice again after changing approach ({failure}); "
                           "check the calibration, the blocks' size and the gripper")

    # ---- the report

    def _new_folder(self) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = self.data_dir / "runs" / stamp
        folder, n = base, 1
        while folder.exists():
            n += 1
            folder = base.with_name(f"{stamp}-{n}")
        folder.mkdir(parents=True, mode=0o700)
        return folder

    def _save_picture(self, run: SortRun, name: str, frame: np.ndarray) -> None:
        if run.folder is None or not self.settings.save_pictures:
            return
        try:
            from monorobot.sdk.models import encode_image

            data, _media = encode_image(np.ascontiguousarray(frame))
            (run.folder / f"{name}.jpg").write_bytes(data)
        except (ValueError, OSError) as exc:
            log.warning("Couldn't save the %s picture (%s).", name, first_line(exc))

    def _finish_report(self, run: SortRun, outcome: str) -> None:
        run.outcome = outcome
        run.spent_usd = float(getattr(self.models.budget, "spent_usd", 0.0)) if self.models is not None else 0.0
        if run.folder is not None:
            try:
                (run.folder / "report.json").write_text(json.dumps(run.record(), indent=2) + "\n", encoding="utf-8")
            except OSError as exc:
                log.warning("Couldn't save the report (%s).", first_line(exc))
        log.info("%s Spent %s on models.", run.summary(), money(run.spent_usd))
        self.current = None

    # ---- the rehearsal

    def _rehearse(self) -> Generator[Any, Any, str]:
        log.info("Rehearsal: motion only, no real sorting. No picture is taken and no model is asked.")
        for n, (pick, place) in enumerate(self.rehearsal_moves, start=1):
            if any(abs(a - b) > 0.5 for a, b in zip(self._at, self.arm.look_deg, strict=True)):
                yield Move(self.arm.plan_look(self._at, self._grip), "back to look")
            log.info("Rehearsal: pick at demo spot %d, drop over demo cup %d.", n, n)
            yield Move(pick, f"rehearse pick {n}")
            yield Move(place, f"rehearse drop {n}")
        return "rehearsed"

    # ---- calibration (Tell It's dance)

    def _calibrate(self) -> Generator[Any, Any, str]:
        assert self.frames is not None
        log.info("Calibrating: the arm shows the tag to the camera at 12 places. Keep hands off the table.")
        try:
            cal = yield from calibration.dance(self.arm, self.frames, at=lambda: (list(self._at), self._grip),
                                               clock=self.now, robot_type=SO101,
                                               log=lambda line: log.info("%s", line))
        except (calibration.CalibrationRefused, arms.Refused) as exc:
            log.warning("The calibration didn't work: %s.", exc)
            yield Move(self.arm.plan_look(self._at, self._grip), "back to look")
            return "calibration refused"
        try:
            cal.save(self.cal_path)
        except OSError as exc:
            log.warning("Couldn't save the calibration (%s); it holds for this run only.", first_line(exc))
        self.cal = cal
        log.info("Calibrated: off by %.1f px, %.1f mm; the work area has %d corners.", cal.rms_px, cal.rms_mm,
                 len(cal.area.hull))
        return "calibrated"

    # ---- stopping

    def _end_job(self, outcome: str) -> None:
        if self._wait is not None:
            self._wait.pending.cancel()
            self._wait = None
        run = self.current
        if self.job is not None:
            self.job.close()
            self._job_done(outcome)
        if run is not None:
            if not run.stopped_why:
                run.stopped_why = "stopped by you"
            self._finish_report(run, outcome)
        self._motion = None

    def _typed_stop(self) -> None:
        """A typed stop: the sort ends now (a model call in flight is dropped); the arm lets go of a block it holds
        and goes back to its look pose."""
        self.queue.clear()
        if self.job is None and self._motion is None:
            log.info("Typed stop: nothing to stop.")
            return
        log.info("Typed stop.")
        holding = self.holding
        self._end_job("stopped")
        self.holding, self._label = False, ""
        try:
            plan = self.arm.plan_let_go(self._at, self._grip) if holding else self.arm.plan_look(self._at, self._grip)
            self._start_motion(plan)
        except arms.Refused as exc:
            log.warning("Stopped where it is: the way back is refused (%s).", exc)

    def _halt(self) -> None:
        """Stop in the window, Ctrl+C or the run ending: nothing more is sent, and a model call is dropped."""
        self._halted = True
        self.queue.clear()
        self._end_job("stopped")
        if self.models is not None:
            self.models.close()

    def on_shutdown(self) -> None:
        if hasattr(self, "_halted") and not self._halted:
            self._halt()
        models = getattr(self, "models", None)
        spent = float(getattr(models, "spent_usd", 0.0) or 0.0) if models is not None else 0.0
        count = getattr(self, "sorts", 0)
        log.info("Done: %d sort%s, about %s spent on models.", count, "" if count == 1 else "s", money(spent))
