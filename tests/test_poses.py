"""Every pose and path the app can send passes the SDK's SO-101 planner: picks over the whole work area, drops
over every place a cup may be, letting go, the look pose, the calibration dance and the rehearsal. Speeds are only
the SDK's named ones, goals stay inside the envelope, and the motion keeps to one small step a tick at 30 Hz."""

from __future__ import annotations

import math
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytest.importorskip("monorobot.sdk.kinematics")
pytest.importorskip("monorobot.sdk.motion")

from conftest import REST_DEG, at_polar, true_calibration, true_camera  # noqa: E402
from monorobot.sdk import motion  # noqa: E402
from monorobot.sdk.kinematics.so101 import SO101Planner  # noqa: E402

from modules import arms  # noqa: E402
from modules.calibration import dance_points  # noqa: E402

RATE_HZ = 30.0


@pytest.fixture(scope="module")
def arm() -> arms.SO101Arm:
    return arms.SO101Arm(SO101Planner(), RATE_HZ)


@pytest.fixture(scope="module")
def area() -> Any:
    return true_calibration(true_camera()).area


def look(arm: arms.SO101Arm) -> list[float]:
    return list(arm.look_deg)


def assert_plan_ok(arm: arms.SO101Arm, start: list[float], segments: list[Any], *, ends_at_look: bool = True) -> None:
    named = {motion.speed(motion.AIR_DEG_S, RATE_HZ), motion.speed(motion.CARRY_DEG_S, RATE_HZ),
             motion.speed(motion.NEAR_DEG_S, RATE_HZ)}
    for seg in segments:
        assert seg.deg_per_s in named, seg
        assert motion.inside_envelope(seg.goal_deg, arm.envelope), seg
        assert seg.goal_deg[4] == 0.0, seg                     # the wrist is never turned
    arm.planner.check_motion(segments[0].goal_deg, segments[1:], "again")
    if ends_at_look:
        assert segments[-1].goal_deg == arm.look_deg
    runner = motion.MotionRunner(start, 0.1, segments, RATE_HZ)
    prev = list(start)
    while (tick := runner.step()) is not None:
        assert max(abs(a - b) for a, b in zip(prev, tick.joints_deg, strict=True)) <= 1.5 + 1e-9
        prev = tick.joints_deg


def cup_spots(area: Any, step: float = 20.0) -> list[tuple[float, float]]:
    """Every point of a grid inside the calibrated hull itself, where a cup is allowed (no margin)."""
    xs = [p[0] for p in area.hull]
    ys = [p[1] for p in area.hull]
    return [(float(x), float(y)) for x in np.arange(math.floor(min(xs)), max(xs) + step, step)
            for y in np.arange(math.floor(min(ys)), max(ys) + step, step) if area.depth_mm((x, y)) >= 0.0]


def test_the_look_pose_from_rest(arm: arms.SO101Arm) -> None:
    segs = arm.plan_look(list(REST_DEG), 0.0)
    assert segs[-1].goal_deg == arm.look_deg
    assert motion.inside_envelope(arm.look_deg, arm.envelope)


def test_the_calibration_positions_are_reachable(arm: arms.SO101Arm) -> None:
    for xyz in dance_points(arm.dance_xy_mm):
        segs = arm.plan_tag_pose(xyz, look(arm), 0.1)
        tip = arm.planner.kin.tip(segs[-1].goal_deg)[:3, 3] * 1000.0
        assert math.dist(tip, xyz) < 5.0


def test_a_pick_anywhere_in_the_work_area(main: ModuleType, arm: arms.SO101Arm, area: Any) -> None:
    grid = area.grid(20.0)
    assert len(grid) >= 30
    for xy in grid:
        pick = arm.plan_pick(xy, arms.grasp_mm(main.BLOCK_SIZE), look(arm), 0.1)
        assert_plan_ok(arm, look(arm), pick, ends_at_look=False)
        assert pick[0].gripper == arms.GRIP_OPEN and pick[-1].gripper == arms.GRIP_SHUT
        grasp = next(s for s in pick if s.label == "closing").goal_deg
        tip = arm.planner.kin.tip(grasp)[:3, 3] * 1000.0
        assert math.dist(tip[:2], xy) < 5.0 and tip[2] == pytest.approx(20.0, abs=5.0)
        lifted = list(pick[-1].goal_deg)
        assert arm.planner.kin.tip(lifted)[2, 3] * 1000.0 == pytest.approx(arms.LIFT_MM, abs=5.0)
        # Letting go after a grasp that held nothing, from where the pick ends.
        assert_plan_ok(arm, lifted, arm.plan_let_go(lifted, arms.GRIP_SHUT))


def test_a_drop_over_every_place_a_cup_may_be(main: ModuleType, arm: arms.SO101Arm, area: Any) -> None:
    spots = cup_spots(area)
    assert len(spots) >= 40
    blocks = area.grid(40.0)
    for k, cup in enumerate(spots):
        block = blocks[k % len(blocks)]
        pick = arm.plan_pick(block, arms.grasp_mm(main.BLOCK_SIZE), look(arm), 0.1)
        lifted = list(pick[-1].goal_deg)
        place = arm.plan_place(cup, arms.DROP_MM, lifted, arms.GRIP_SHUT)
        assert_plan_ok(arm, lifted, place)
        release = next(s for s in place if s.label == "letting go").goal_deg
        tip = arm.planner.kin.tip(release)[:3, 3] * 1000.0
        assert math.dist(tip[:2], cup) < 5.0 and tip[2] == pytest.approx(arms.DROP_MM, abs=5.0)


def test_the_rehearsal_spots(main: ModuleType, arm: arms.SO101Arm, area: Any) -> None:
    axis = arm.pan_axis_mm
    for block, cup in zip(main.REHEARSAL_BLOCKS, main.REHEARSAL_CUPS, strict=True):
        bxy, cxy = main.polar_xy(axis, *block), main.polar_xy(axis, *cup)
        assert area.contains(bxy) and area.depth_mm(cxy) >= 0.0
        assert math.dist(bxy, cxy) >= main.CUP_CLEAR_MM
        pick = arm.plan_pick(bxy, arms.grasp_mm(main.BLOCK_SIZE), look(arm), 0.1)
        assert_plan_ok(arm, look(arm), pick, ends_at_look=False)
        assert_plan_ok(arm, list(pick[-1].goal_deg), arm.plan_place(cxy, arms.DROP_MM, pick[-1].goal_deg, 0.0))


def test_the_test_desk_is_inside_the_work_area(main: ModuleType, area: Any) -> None:
    from conftest import default_desk

    desk = default_desk()
    for t in desk.blocks():
        assert area.contains((t.x, t.y))
    for c in desk.cups():
        assert area.depth_mm((c.x, c.y)) >= main.CUP_MARGIN_MM


def test_refusals(arm: arms.SO101Arm) -> None:
    with pytest.raises(arms.Refused):
        arm.plan_pick(at_polar(520.0, 0.0), 20.0, look(arm), 0.1)
    with pytest.raises(arms.Refused):
        arm.plan_place(at_polar(30.0, 0.0), arms.DROP_MM, look(arm), 0.0)
    assert not arm.reachable(at_polar(520.0, 0.0), arms.DROP_MM, "drop")
