"""Whole sorts on a recording fake arm with a drawn desk, against the SDK's stand-in OpenRouter on 127.0.0.1
answering from that desk: the look, the cups, one decision per block, pick and drop, the look after each, a
retry, the change of approach after two identical failures, the report, the rule, the budget refusal, Stop
during a model call, a typed stop, and the failed checks that stop the chain. No network, no real key, no
camera."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytest.importorskip("monorobot.sdk.testing.openrouter")

from conftest import (  # noqa: E402
    CHAT,
    DECISIONS,
    FAKE_KEY,
    DeskModel,
    Rig,
    Thing,
    assert_motion_ok,
    at_polar,
    default_desk,
    true_camera,
    write_settings,
)
from monorobot.sdk.testing.openrouter import Reply, StandIn  # noqa: E402

CUP = "the middle of the opening of the cup with the {color} label"


@pytest.fixture
def desk_model() -> DeskModel:
    return DeskModel(default_desk(), true_camera())


@pytest.fixture
def standin(fake_key: str, desk_model: DeskModel) -> Iterator[StandIn]:
    server = StandIn(key=fake_key, policy=desk_model)
    try:
        yield server
    finally:
        server.close()


def make_rig(main: ModuleType, data_dir: Path, standin: StandIn, desk_model: DeskModel, **kw: Any) -> Rig:
    r = Rig(main, data_dir, standin=standin, desk=desk_model.desk, **kw)
    return r


def objects(standin: StandIn) -> list[str]:
    out = []
    for call in standin.calls_to(CHAT):
        for m in call.body.get("messages") or []:
            content = m.get("content")
            for p in content if isinstance(content, list) else []:
                text = p.get("text", "") if isinstance(p, dict) else ""
                if text.startswith("/"):
                    out.append(json.loads(text.split(" ", 1)[1])["object"])
    return out


def report(data_dir: Path) -> dict[str, Any]:
    folders = sorted((data_dir / "runs").iterdir())
    return json.loads((folders[-1] / "report.json").read_text())


def test_a_sort_puts_each_block_in_its_cup(main: ModuleType, data_dir: Path, standin: StandIn,
                                           desk_model: DeskModel, caplog: pytest.LogCaptureFixture) -> None:
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    desk = desk_model.desk
    for color in ("red", "blue", "green"):
        assert [t.color for t in desk.in_cup(color)] == [color]
    assert desk.blocks() == []
    # One look: three cups pointed at, one detect, three decisions; then one detect after each drop.
    assert objects(standin) == [CUP.format(color="red"), CUP.format(color="blue"), CUP.format(color="green"),
                                "small block", "small block", "small block", "small block"]
    assert len(standin.calls_to(DECISIONS)) == 3
    assert all(c.key_matched for c in standin.calls if c.path != "/api/v1/key")
    assert FAKE_KEY not in caplog.text
    rec = report(data_dir)
    assert rec["outcome"] == "done" and rec["total"] == 3 and rec["sorted"] == 3 and rec["approach"] == "box"
    assert sorted(b["cup"] for b in rec["blocks"]) == ["blue", "green", "red"]
    assert {b["status"] for b in rec["blocks"]} == {"sorted"}
    assert (sorted((data_dir / "runs").iterdir())[-1] / "first.jpg").exists()
    assert "Sorted 3 of 3 blocks." in caplog.text
    assert r.arm.joints_deg == pytest.approx(list(r.app.arm.look_deg))
    assert_motion_ok(r.arm, 30.0)


def test_the_model_only_picks_a_cup_or_none(main: ModuleType, data_dir: Path, standin: StandIn,
                                             desk_model: DeskModel) -> None:
    """A yellow block has no cup: the model says none, it is never picked, and the total still counts it."""
    desk_model.desk.things.append(Thing("yellow", *at_polar(215.0, 12.0)))
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["total"] == 4 and rec["sorted"] == 3
    left = [b for b in rec["blocks"] if b["status"] != "sorted"]
    assert len(left) == 1 and left[0]["cup"] is None and left[0]["tries"] == 0
    assert "no cup fits" in left[0]["why"]
    assert [t.color for t in desk_model.desk.blocks()] == ["yellow"]
    body = standin.calls_to(DECISIONS)[0].body
    question = next(iter(body["questions"].values()))
    assert question["type"] == "choice" and list(question["criteria"]) == ["red", "blue", "green", "none"]


def test_a_rule_goes_into_each_question(main: ModuleType, data_dir: Path, standin: StandIn,
                                        desk_model: DeskModel) -> None:
    desk_model.rule = "blue"
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort, only blue") == "done"
    finally:
        r.close()
    for call in standin.calls_to(DECISIONS):
        question = next(iter(call.body["questions"].values()))
        assert question["instructions"].endswith("The user's rule, which comes first: only blue")
    rec = report(data_dir)
    assert rec["rule"] == "only blue" and rec["total"] == 3 and rec["sorted"] == 1
    assert [t.color for t in desk_model.desk.in_cup("blue")] == ["blue"]
    assert sorted(t.color for t in desk_model.desk.blocks()) == ["green", "red"]


def test_a_failed_grasp_is_tried_once_more(main: ModuleType, data_dir: Path, standin: StandIn,
                                           desk_model: DeskModel) -> None:
    desk_model.desk.things[1].slippery = 1          # the blue block slips out the first time
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["sorted"] == 3 and rec["approach"] == "box"
    blue = next(b for b in rec["blocks"] if b["cup"] == "blue")
    assert blue["tries"] == 2 and blue["failures"] == ["the gripper closed on nothing"]
    assert "letting go" in r.arm.labels()
    assert_motion_ok(r.arm, 30.0)


def test_two_identical_failures_change_the_approach(main: ModuleType, data_dir: Path, standin: StandIn,
                                                    desk_model: DeskModel, caplog: pytest.LogCaptureFixture) -> None:
    desk_model.desk.things[0].slippery = 2          # the red block slips twice: it stays unsorted
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["approach"] == "point" and rec["total"] == 3 and rec["sorted"] == 2
    red = next(b for b in rec["blocks"] if b["cup"] == "red")
    assert red["status"] == "unsorted" and red["tries"] == 2 and "closed on nothing, twice" in red["why"]
    assert "changing approach" in caplog.text
    assert objects(standin).count("the block") == 2     # the two blocks after the change are pointed at
    assert "Sorted 2 of 3 blocks." in caplog.text


def test_a_block_that_lands_on_the_desk_is_not_counted(main: ModuleType, data_dir: Path, standin: StandIn,
                                                       desk_model: DeskModel) -> None:
    """The red block falls on the way and lands elsewhere on the desk: it left its place, but a block showed up
    where none was, so it is not counted as sorted, and not tried again."""
    desk_model.desk.things[0].lands_at = at_polar(210.0, -12.0)
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["total"] == 3 and rec["sorted"] == 2
    red = next(b for b in rec["blocks"] if b["cup"] == "red")
    assert red["status"] == "unsorted" and red["tries"] == 1 and "may have fallen" in red["why"]
    assert desk_model.desk.in_cup("red") == []


def test_the_same_failure_twice_after_the_change_stops_the_chain(main: ModuleType, data_dir: Path,
                                                                  standin: StandIn, desk_model: DeskModel) -> None:
    for thing in desk_model.desk.blocks():
        thing.slippery = 2
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "stopped: same failure"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["sorted"] == 0 and rec["total"] == 3 and "twice again after changing approach" in rec["stopped_why"]
    assert r.arm.joints_deg == pytest.approx(list(r.app.arm.look_deg))


def test_a_sort_over_its_budget_stops_before_sending(main: ModuleType, data_dir: Path, standin: StandIn,
                                                     desk_model: DeskModel, caplog: pytest.LogCaptureFixture) -> None:
    """Each answer costs $0.0245: after two, the next call's reservation would pass the $0.05 budget, so it is
    refused before it is sent, and the sort stops with nothing moved."""
    desk_model.cost = 0.0245
    write_settings(data_dir, sort_budget_usd=0.05)
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "stopped: model budget"
    finally:
        r.close()
    assert objects(standin) == [CUP.format(color="red"), CUP.format(color="blue")]
    assert "budget" in report(data_dir)["stopped_why"]
    assert not any(label.startswith("to the thing") for label in r.arm.labels())
    assert "was not sent" in caplog.text


def test_the_run_budget_stops_new_sorts(main: ModuleType, data_dir: Path, standin: StandIn,
                                        desk_model: DeskModel) -> None:
    write_settings(data_dir, sort_budget_usd=0.5, run_budget_usd=0.5)
    desk_model.cost = 0.01
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
        sent = len(r.arm.targets)
        assert r.ask("sort") == "run budget spent"
    finally:
        r.close()
    assert len(r.arm.targets) == sent


def _until_thinking(r: Rig, standin: StandIn) -> None:
    """Set up (the key check answered at once), then a sort whose first model call answers only after 30 s."""
    r.setup()
    r.run(lambda rig: rig.idle())
    standin.script.append(Reply.json({"points": []}, delay_s=30.0))
    r.hold = True
    r.inbox.say("sort")
    r.run(lambda rig: rig.app._wait is not None)


def test_stop_during_a_model_call(main: ModuleType, data_dir: Path, standin: StandIn, desk_model: DeskModel) -> None:
    r = make_rig(main, data_dir, standin, desk_model)
    _until_thinking(r, standin)
    pending = r.app._wait.pending
    time.sleep(0.2)
    assert not pending.done()
    sent = len(r.arm.targets)

    r.app.finish()                                            # what Stop, Ctrl+C or the run ending sets
    started = time.monotonic()
    r.app.loop()
    assert time.monotonic() - started < 0.5                   # the loop doesn't wait for the call
    assert r.app._halted and pending.done()
    with pytest.raises(Exception, match="cancelled"):
        pending.result(0)
    for _ in range(30):
        r.app.loop()
        r.app.tick += 1
    assert len(r.arm.targets) == sent                         # nothing more is sent
    r.app.on_shutdown()
    assert r.app.models._closed
    assert len(standin.calls_to(CHAT)) == 1
    assert r.app.outcomes == ["stopped"]
    assert report(data_dir)["outcome"] == "stopped"


def test_a_typed_stop_during_a_model_call(main: ModuleType, data_dir: Path, standin: StandIn,
                                          desk_model: DeskModel) -> None:
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        _until_thinking(r, standin)
        pending = r.app._wait.pending
        r.inbox.say("stop")
        r.hold = False
        r.run(lambda rig: rig.idle())
        assert pending.done()
        assert r.app.outcomes == ["stopped"]
        assert r.arm.joints_deg == pytest.approx(list(r.app.arm.look_deg))
    finally:
        r.close()


def test_a_typed_stop_while_holding_lets_go(main: ModuleType, data_dir: Path, standin: StandIn,
                                            desk_model: DeskModel) -> None:
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        r.inbox.say("sort")
        r.run(lambda rig: rig.app.holding and rig.app._motion is not None and rig.app._motion.label == "carrying")
        r.inbox.say("stop")
        r.run(lambda rig: rig.idle())
        assert r.app.outcomes == ["stopped"]
        assert desk_model.desk.held is None
        assert r.arm.labels()[-1] == "back to look"
        assert "letting go" in r.arm.labels()[-200:]
        assert_motion_ok(r.arm, 30.0)
    finally:
        r.close()


@pytest.mark.parametrize("when", ["lifting", "between the pick and the drop"])
def test_a_typed_stop_once_the_gripper_has_closed_lets_go(main: ModuleType, data_dir: Path, standin: StandIn,
                                                           desk_model: DeskModel, when: str) -> None:
    """The gripper is shut on the block from "closing" on: a stop while lifting, or on the tick after the pick
    ends and before the drop starts, lets it go where the arm is, and the next sort starts with nothing held."""
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        r.inbox.say("sort")
        if when == "lifting":
            r.run(lambda rig: desk_model.desk.held is not None and rig.app._motion is not None
                  and rig.app._motion.label == "lifting")
        else:
            r.run(lambda rig: desk_model.desk.held is not None and rig.app._motion is not None
                  and rig.app._motion.label == "lifting")
            r.run(lambda rig: rig.app._motion is None)
        assert r.app.holding
        sent = len(r.arm.targets)
        r.inbox.say("stop")
        r.run(lambda rig: rig.idle())
        assert r.app.outcomes == ["stopped"] and not r.app.holding
        assert desk_model.desk.held is None
        after = r.arm.labels()[sent:]
        assert after[0] == "letting go" and after[-1] == "back to look"
        assert max(g for _m, _j, g, label in r.arm.targets[sent:] if label == "letting go") >= 0.5
        assert_motion_ok(r.arm, 30.0)
        assert r.ask("sort") == "done"
        assert desk_model.desk.held is None
    finally:
        r.close()


def test_a_stop_latched_by_the_sdk_ends_the_app(main: ModuleType, data_dir: Path, standin: StandIn,
                                                desk_model: DeskModel) -> None:
    from monorobot.hal.rpc_protocol import StoppedByUser

    r = make_rig(main, data_dir, standin, desk_model)
    try:
        r.inbox.say("sort")
        r.run(lambda rig: "to the thing" in rig.arm.labels())
        r.arm.latch()
        with pytest.raises(StoppedByUser):
            r.run(lambda rig: False, limit=100)
    finally:
        r.close()


# --------------------------------------------------------------------------- failed checks stop the chain


def test_a_missing_cup_stops_before_anything_moves(main: ModuleType, data_dir: Path, standin: StandIn,
                                                   desk_model: DeskModel) -> None:
    desk_model.desk.things = [t for t in desk_model.desk.things if not (t.kind == "cup" and t.color == "green")]
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        r.run(lambda rig: rig.idle())
        sent = len(r.arm.targets)
        assert r.ask("sort") == "stopped: cups"
    finally:
        r.close()
    assert len(r.arm.targets) == sent
    assert "green label" in report(data_dir)["stopped_why"]


def test_more_blocks_than_before_stops_the_chain(main: ModuleType, data_dir: Path, standin: StandIn,
                                                 desk_model: DeskModel) -> None:
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        r.inbox.say("sort")
        r.run(lambda rig: "carrying" in rig.arm.labels())
        desk_model.desk.things += [Thing("red", *at_polar(205.0, -12.0)), Thing("blue", *at_polar(205.0, 12.0))]
        r.run(lambda rig: rig.idle())
    finally:
        r.close()
    assert r.app.outcomes == ["stopped: more blocks"]
    rec = report(data_dir)
    assert rec["total"] == 3 and rec["sorted"] == 0


def test_a_camera_that_stops_stops_the_chain(main: ModuleType, data_dir: Path, standin: StandIn,
                                             desk_model: DeskModel) -> None:
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        r.inbox.say("sort")
        r.run(lambda rig: "carrying" in rig.arm.labels())
        r.camera.blank = True
        r.run(lambda rig: rig.idle())
    finally:
        r.close()
    assert r.app.outcomes == ["stopped: camera"]
    assert "no new picture" in report(data_dir)["stopped_why"]
    assert r.arm.joints_deg == pytest.approx(list(r.app.arm.look_deg))


def test_a_model_that_is_down_stops_the_chain(main: ModuleType, data_dir: Path, standin: StandIn,
                                              desk_model: DeskModel) -> None:
    standin.policy = lambda call: Reply.error(503, "down") if call.path == CHAT else None
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "stopped: model error"
    finally:
        r.close()
    assert "failed" in report(data_dir)["stopped_why"]


def test_a_block_outside_the_work_area_is_left_out_and_said(main: ModuleType, data_dir: Path, standin: StandIn,
                                                           desk_model: DeskModel) -> None:
    desk_model.desk.things.append(Thing("red", *at_polar(330.0, -50.0)))
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["total"] == 3 and rec["sorted"] == 3
    assert len(rec["left_out"]) == 1 and "outside where I can work" in rec["left_out"][0]


# --------------------------------------------------------------------------- refusing to start, and calibration


def test_the_real_arm_needs_its_front_camera(main: ModuleType, data_dir: Path, standin: StandIn,
                                             desk_model: DeskModel) -> None:
    r = make_rig(main, data_dir, standin, desk_model, camera=None)
    with pytest.raises(RuntimeError, match="front camera"):
        r.setup()
    assert standin.calls == []


def test_the_real_arm_needs_a_key(main: ModuleType, data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MONOROBOT_API_KEYS", json.dumps({"model": {"provider": "openrouter",
                                                                   "env": "OPENROUTER_API_KEY"}}))
    r = Rig(main, data_dir)
    with pytest.raises(RuntimeError, match="needs an OpenRouter key"):
        r.setup()


def test_a_refused_key_stops_the_start(main: ModuleType, data_dir: Path, standin: StandIn,
                                       desk_model: DeskModel) -> None:
    standin.script.append(Reply.error(401, "No auth credentials found"))
    r = make_rig(main, data_dir, standin, desk_model)
    with pytest.raises(RuntimeError, match="OpenRouter refused the key"):
        r.setup()


def test_another_robot_is_refused(main: ModuleType, data_dir: Path) -> None:
    r = Rig(main, data_dir, robot_type="lynxmotion_al5d")
    with pytest.raises(RuntimeError, match="SO-101"):
        r.setup()


def test_with_no_calibration_the_arm_calibrates_first(main: ModuleType, data_dir: Path, standin: StandIn,
                                                      desk_model: DeskModel, caplog: pytest.LogCaptureFixture) -> None:
    """Tell It's calibration dance, run by this app on the drawn desk with the tag on the gripper."""
    desk_model.desk.tag_on_gripper = True
    r = make_rig(main, data_dir, standin, desk_model, calibrated=False)
    try:
        r.setup()
        assert (data_dir / "print-this-tag.png").exists()
        r.run(lambda rig: rig.app.outcomes and rig.idle())
        assert r.app.outcomes == ["calibrated"]
        assert (data_dir / "calibration-hf_so101_follower.json").exists()
        assert r.app.cal.rms_mm < 3.0
        desk_model.desk.tag_on_gripper = False
        assert r.ask("sort") == "done"
    finally:
        r.close()
    assert report(data_dir)["sorted"] == 3
    assert_motion_ok(r.arm, 30.0)


def test_the_key_never_reaches_the_log(main: ModuleType, data_dir: Path, standin: StandIn, desk_model: DeskModel,
                                       caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        r.ask("sort")
    finally:
        r.close()
    assert FAKE_KEY not in caplog.text
    assert all(c.headers.get("authorization") == "(blanked)" for c in standin.calls)


# --------------------------------------------------------------------------- what the look after a drop must catch


def test_a_block_that_lands_beside_its_cup_is_not_counted(main: ModuleType, data_dir: Path, standin: StandIn,
                                                          desk_model: DeskModel) -> None:
    """The blue block bounces off the rim and lands 45 mm from the cup's middle, where a block is taken for
    part of the cup: one more "block" near the blue cup than before means it landed beside it, not in it."""
    desk = desk_model.desk
    cup = next(t for t in desk.cups() if t.color == "blue")
    block = next(t for t in desk.blocks() if t.color == "blue")
    block.lands_at = (cup.x - 45.0, cup.y)        # on the arm's side of the cup
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["total"] == 3 and rec["sorted"] == 2
    blue = next(b for b in rec["blocks"] if b["cup"] == "blue")
    assert blue["status"] == "unsorted" and blue["tries"] == 1 and "beside the blue cup" in blue["why"]
    assert desk.in_cup("blue") == [] and block in desk.blocks()


def test_a_block_that_lands_outside_the_work_area_is_not_counted(main: ModuleType, data_dir: Path,
                                                                 standin: StandIn, desk_model: DeskModel) -> None:
    desk_model.desk.things[0].lands_at = at_polar(330.0, -50.0)
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["total"] == 3 and rec["sorted"] == 2
    red = next(b for b in rec["blocks"] if b["cup"] == "red")
    assert red["status"] == "unsorted" and "may have fallen" in red["why"]


def test_one_missed_detection_is_checked_with_a_second_look(main: ModuleType, data_dir: Path, standin: StandIn,
                                                            desk_model: DeskModel,
                                                            caplog: pytest.LogCaptureFixture) -> None:
    """The detector misses the green block once, right after the first drop: a second look finds it, so it is
    still sorted, and the block just dropped is not taken for one that fell."""
    caplog.set_level(logging.INFO)
    desk_model.misses = {2: {"green"}}
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["total"] == 3 and rec["sorted"] == 3, rec["blocks"]
    assert "looking once more" in caplog.text
    assert desk_model.desk.blocks() == []
    assert objects(standin).count("small block") == 5     # the first look, one after each drop, one to check


def test_a_detector_that_misses_one_block_now_and_then_stops_nothing(main: ModuleType, data_dir: Path,
                                                                     standin: StandIn,
                                                                     desk_model: DeskModel) -> None:
    """Missed in one look, seen again in the next, every few looks: no block is lost and nothing stops."""
    desk_model.misses = {2: {"green"}, 4: {"blue"}, 6: {"green"}}
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    assert report(data_dir)["sorted"] == 3


def test_a_block_missed_in_two_looks_in_a_row_is_lost(main: ModuleType, data_dir: Path, standin: StandIn,
                                                      desk_model: DeskModel) -> None:
    """Gone from both looks after the first drop, the green block is left out (not tried); when it shows up again
    at a later look, it is matched to where it was, so it is not taken for a block that fell."""
    desk_model.misses = {2: {"green"}, 3: {"green"}}
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    assert rec["total"] == 3 and rec["sorted"] == 2
    green = next(b for b in rec["blocks"] if b["cup"] == "green")
    assert green["status"] == "unsorted" and green["tries"] == 0 and "two later looks" in green["why"]
    assert [t.color for t in desk_model.desk.blocks()] == ["green"]


def test_a_block_too_small_for_the_grasp_height_is_not_held(main: ModuleType, data_dir: Path, standin: StandIn,
                                                            desk_model: DeskModel) -> None:
    """The tip closes 20 mm above the desk: on a 2 cm block that is its top edge, so the grasp holds nothing (the
    README asks for 3 to 4 cm blocks)."""
    desk_model.desk.things[0].size_mm = 20.0
    r = make_rig(main, data_dir, standin, desk_model)
    try:
        assert r.ask("sort") == "done"
    finally:
        r.close()
    rec = report(data_dir)
    small = next(b for b in rec["blocks"] if b["cup"] == "red")
    assert small["status"] == "unsorted" and small["failures"] == ["the gripper closed on nothing"] * 2
