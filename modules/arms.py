# Copied from Tell It (our own app, Apache-2.0), modules/arms.py at commit e9da823, cut down to the SO-101:
# the AL5D arm, the point, push and gesture plans and their constants are left out (Color Sort runs on the
# SO-101 only, and only looks, picks and places), and so is the can_stack flag only Tell It reads. The code kept
# is unchanged. Tell It's header follows; its AL5D lines describe Tell It, not this app.
"""The motions behind Tell It's functions, planned and checked per arm.

Every function that moves becomes a list of the SDK's motion ``Segment`` here, built only from this
file's constants and a table point the app has already checked against the work area. Nothing a
model says is a speed, an angle or a duration. Each plan is checked before it is handed back:

- SO-101: each pose is solved and checked by ``SO101Planner`` (the tip within 5 mm of its target by
  two kinematics, the gripper's lean per kind, the envelope, four points of the arm 15 mm above the
  table along every path), with Desk Helper's heights: hover 80 mm, dip 60, descent in 15 mm steps,
  drop 100.
- AL5D: each pose comes from ``al5d_ik`` (refused, never clipped) at a pitch tried from a preferred one
  outward, inside the envelope (the joint limits less 10 degrees), and every path between poses keeps
  the wrist and the tip 10 mm above the table: point at pitch -45, push at pitch 0 and 20 mm (down
  to -15 where pitch 0 can't reach, nearer than 210 mm from the base). The
  AL5D does not pick, place or stack in this version.

Speeds are only the SDK's named ones (``AIR_DEG_S``, ``CARRY_DEG_S``, ``NEAR_DEG_S``) capped for the
motion's rate with ``speed()``. A refused plan raises ``Refused`` and nothing moves. Every plan that
ends a function brings the arm back to its look pose, out of the camera's view.

This module imports the SDK's motion and kinematics only when an arm is made.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

SO101 = "hf_so101_follower"

# Heights of the gripper's tip above the table, in mm.
HOVER_MM = 80.0
DIP_MM = 60.0
DROP_MM = 100.0
LIFT_MM = 100.0             # a picked thing is lifted this high
DESCENT_STEP_MM = 15.0

# A thing's height and width for every plan come from its size, never from pixels.
SIZE_HEIGHT_MM: dict[str, float] = {"small": 20.0, "medium": 40.0, "large": 60.0}
SIZE_WIDTH_MM: dict[str, float] = {"small": 30.0, "medium": 60.0, "large": 90.0}

GRIP_POINT = 0.1            # nearly closed: a pointing finger
GRIP_OPEN = 0.7             # open around a thing 2 to 4 cm wide
GRIP_SHUT = 0.0
GRIP_SETTLE_S = 0.3

# SO-101: where it waits and looks (Desk Helper's look pose: behind the table, out of the camera's view).
SO101_LOOK_DEG: tuple[float, ...] = (0.0, -60.0, -35.0, 85.0, 0.0)
SO101_DANCE_RADII_MM = (160.0, 260.0)
SO101_DANCE_ANGLES_DEG = (-40.0, 0.0, 40.0)


class Refused(ValueError):
    """A motion the arm won't make; one line a person can read."""


def height_of(size: str) -> float:
    return SIZE_HEIGHT_MM.get(size, SIZE_HEIGHT_MM["small"])


def width_of(size: str) -> float:
    return SIZE_WIDTH_MM.get(size, SIZE_WIDTH_MM["small"])


def grasp_mm(size: str) -> float:
    """Where the tip closes on a thing: half its height, at least 20 mm."""
    return max(20.0, height_of(size) / 2.0)


def _down_steps(top_mm: float, bottom_mm: float) -> list[float]:
    """Heights from just under ``top_mm`` down to ``bottom_mm`` in ``DESCENT_STEP_MM`` steps (``bottom_mm`` last)."""
    out, z = [], top_mm - DESCENT_STEP_MM
    while z > bottom_mm + 1e-6:
        out.append(z)
        z -= DESCENT_STEP_MM
    return [*out, bottom_mm]


class _Arm:
    """What both arms share: the segment builders and the speeds for the motion's rate."""

    robot_type: str
    look_deg: tuple[float, ...]
    can_pick: bool
    dance_xy_mm: list[tuple[float, float]]
    point_grip: float

    def __init__(self, rate_hz: float) -> None:
        from monorobot.sdk import motion

        self.motion = motion
        self.rate_hz = float(rate_hz)
        self.air = motion.speed(motion.AIR_DEG_S, rate_hz)
        self.carry = motion.speed(motion.CARRY_DEG_S, rate_hz)
        self.near = motion.speed(motion.NEAR_DEG_S, rate_hz)
        self.envelope = motion.envelope_for(self.robot_type)

    def seg(self, goal: Sequence[float], grip: float, speed: float, label: str, *, hold_s: float = 0.0,
            say: str | None = None) -> Any:
        return self.motion.Segment(tuple(float(v) for v in goal), grip, speed, label, hold_s=hold_s, say=say)

    # ---- what each arm gives

    def solve(self, xyz: Sequence[float], kind: str) -> tuple[float, ...]:
        raise NotImplementedError

    def check(self, start: Sequence[float], segments: Sequence[Any], label: str) -> None:
        raise NotImplementedError

    def reachable(self, xy: Sequence[float], z_mm: float, kind: str = "hover") -> bool:
        try:
            self.solve((xy[0], xy[1], z_mm), kind)
        except Refused:
            return False
        return True

    # ---- plans

    def _done(self, start: Sequence[float], segments: list[Any], label: str) -> list[Any]:
        self.check(start, segments, label)
        return segments

    def plan_look(self, start: Sequence[float], grip: float) -> list[Any]:
        return self._done(start, [self.seg(self.look_deg, self.point_grip, self.air, "back to look")], "back to look")

    def _back(self, grip: float | None = None) -> Any:
        return self.seg(self.look_deg, self.point_grip if grip is None else grip, self.air, "back to look")

    def plan_tag_pose(self, xyz: Sequence[float], start: Sequence[float], grip: float) -> list[Any]:
        above = self.solve((xyz[0], xyz[1], max(xyz[2], DROP_MM)), "tag")
        pose = self.solve(xyz, "tag")
        segs = [self.seg(above, self.point_grip, self.air, "to the calibration position")]
        if xyz[2] < DROP_MM - 1e-6:
            segs.append(self.seg(pose, self.point_grip, self.near, "down to the calibration position"))
        return self._done(start, segs, "calibration")

    def plan_pick(self, xy: Sequence[float], grasp_z: float, start: Sequence[float], grip: float) -> list[Any]:
        raise Refused("I can't pick with this arm yet.")

    def plan_place(self, xy: Sequence[float], release_z: float, start: Sequence[float], grip: float) -> list[Any]:
        raise Refused("I can't pick with this arm yet.")

    def plan_let_go(self, start: Sequence[float], grip: float) -> list[Any]:
        """After a pick that held nothing: open, then back to look."""
        segs = [self.seg(start, GRIP_OPEN, self.near, "letting go"), self._back()]
        return self._done(start, segs, "letting go")


class SO101Arm(_Arm):
    robot_type = SO101
    look_deg = SO101_LOOK_DEG
    can_pick = True
    point_grip = GRIP_POINT
    KINDS = {"hover": "hover", "dip": "dip", "push": "push", "grasp": "grasp", "descent": "descent", "drop": "drop",
             "tag": "drop"}

    def __init__(self, planner: Any, rate_hz: float) -> None:
        super().__init__(rate_hz)
        self.planner = planner
        ax, ay = (v * 1000.0 for v in planner.kin.pan_axis_xy)
        self.pan_axis_mm = (ax, ay)
        self.dance_xy_mm = [(ax + r * math.cos(math.radians(a)), ay + r * math.sin(math.radians(a)))
                            for r in SO101_DANCE_RADII_MM for a in SO101_DANCE_ANGLES_DEG]

    def _pan_hint(self, xy: Sequence[float]) -> float:
        ax, ay = self.pan_axis_mm
        lo, hi = self.envelope["shoulder_pan"]
        return min(max(-math.degrees(math.atan2(xy[1] - ay, xy[0] - ax)), lo), hi)

    def solve(self, xyz: Sequence[float], kind: str) -> tuple[float, ...]:
        try:
            return tuple(self.planner.solve(tuple(xyz), kind=self.KINDS[kind], pan_hint_deg=self._pan_hint(xyz)))
        except ValueError as exc:       # the SDK's PlanError is a ValueError
            raise Refused(str(exc)) from None

    def check(self, start: Sequence[float], segments: Sequence[Any], label: str) -> None:
        try:
            self.planner.check_start(tuple(start), segments[0].goal_deg)
            self.planner.check_pose(segments[0].goal_deg, kind=segments[0].label)
            self.planner.check_motion(segments[0].goal_deg, segments[1:], label)
        except ValueError as exc:
            raise Refused(str(exc)) from None

    def plan_pick(self, xy: Sequence[float], grasp_z: float, start: Sequence[float], grip: float) -> list[Any]:
        hover = self.solve((xy[0], xy[1], HOVER_MM), "hover")
        segs = [self.seg(hover, GRIP_OPEN, self.air, "to the thing")]
        steps = _down_steps(HOVER_MM, grasp_z)
        for z in steps[:-1]:
            segs.append(self.seg(self.solve((xy[0], xy[1], z), "descent"), GRIP_OPEN, self.near, "down to the thing"))
        grasp = self.solve((xy[0], xy[1], grasp_z), "grasp")
        segs.append(self.seg(grasp, GRIP_OPEN, self.near, "down to the thing"))
        segs.append(self.seg(grasp, GRIP_SHUT, self.near, "closing", hold_s=GRIP_SETTLE_S))
        for z in reversed(steps[:-1]):
            segs.append(self.seg(self.solve((xy[0], xy[1], z), "descent"), GRIP_SHUT, self.near, "lifting"))
        segs.append(self.seg(hover, GRIP_SHUT, self.near, "lifting"))
        segs.append(self.seg(self.solve((xy[0], xy[1], LIFT_MM), "drop"), GRIP_SHUT, self.near, "lifting"))
        return self._done(start, segs, "pick")

    def plan_place(self, xy: Sequence[float], release_z: float, start: Sequence[float], grip: float) -> list[Any]:
        top = max(DROP_MM, release_z)
        segs = [self.seg(self.solve((xy[0], xy[1], top), "drop"), GRIP_SHUT, self.carry, "carrying")]
        if release_z < top - 1e-6:
            for z in _down_steps(top, release_z):
                segs.append(self.seg(self.solve((xy[0], xy[1], z), "drop"), GRIP_SHUT, self.near, "lowering"))
        here = segs[-1].goal_deg
        segs.append(self.seg(here, GRIP_OPEN, self.near, "letting go", hold_s=GRIP_SETTLE_S))
        if release_z < top - 1e-6:
            segs.append(self.seg(self.solve((xy[0], xy[1], top), "drop"), GRIP_OPEN, self.near, "up from the place"))
        segs.append(self._back())
        return self._done(start, segs, "place")
