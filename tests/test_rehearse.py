"""The rehearsal: on the simulated SO-101 follower (no camera), and with the rehearse setting on the real arm, a
sort runs the picks and drops at the demo spots with no picture, no calibration and no model call: motion only,
no real sorting. Then a whole rehearsal on the SDK's own simulated follower under the SDK's own ``run()``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import ModuleType

import pytest
from conftest import SIM, Rig, assert_motion_ok, run_under_sdk, write_settings


def _no_models(app) -> None:
    def refuse() -> None:
        raise AssertionError("a rehearsal must not make a model client")

    app.make_models = refuse


def _order(labels: list[str]) -> list[str]:
    return [label for i, label in enumerate(labels) if i == 0 or labels[i - 1] != label]


ONE_CYCLE = ["to the thing", "down to the thing", "closing", "lifting", "carrying", "letting go", "back to look"]


@pytest.mark.parametrize("camera", [None, "front"])
def test_the_simulated_arm_rehearses(main: ModuleType, data_dir: Path, camera: str | None,
                                     caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    r = Rig(main, data_dir, robot_type=SIM, camera=camera, calibrated=False)
    _no_models(r.app)
    try:
        assert r.ask("sort") == "rehearsed"
    finally:
        r.close()
    assert r.app.rehearsal and r.app.models is None and r.app.frames is None and r.app.cal is None
    if r.camera is not None:
        assert r.camera.reads == 0                    # a host webcam on the simulated arm is never read
    labels = _order(r.arm.labels())
    assert labels == ["back to look", *ONE_CYCLE * len(main.REHEARSAL_BLOCKS)]
    assert "Rehearsal (the simulated arm has no camera)" in caplog.text
    assert "Motion only, no real sorting" in caplog.text
    assert not (data_dir / "runs").exists()           # nothing to report
    assert not (data_dir / "print-this-tag.png").exists()
    assert r.arm.joints_deg == pytest.approx(list(r.app.arm.look_deg))
    assert_motion_ok(r.arm, 30.0)


def test_the_rehearse_setting_on_the_real_arm(main: ModuleType, data_dir: Path) -> None:
    write_settings(data_dir, rehearse=True)
    r = Rig(main, data_dir, camera=None, calibrated=False)          # no camera, no key, no calibration needed
    _no_models(r.app)
    try:
        assert r.ask("sort only blue") == "rehearsed"
        r.inbox.say("calibrate")                                    # nothing to calibrate in a rehearsal
        r.run(lambda rig: rig.idle())
    finally:
        r.close()
    assert r.app.outcomes == ["rehearsed"]
    assert _order(r.arm.labels()).count("carrying") == len(main.REHEARSAL_BLOCKS)
    assert_motion_ok(r.arm, 30.0)


def test_a_typed_stop_during_a_rehearsal(main: ModuleType, data_dir: Path) -> None:
    r = Rig(main, data_dir, robot_type=SIM, camera=None, calibrated=False)
    try:
        r.inbox.say("sort")
        r.run(lambda rig: "carrying" in rig.arm.labels())
        r.inbox.say("stop")
        r.run(lambda rig: rig.idle())
    finally:
        r.close()
    assert r.app.outcomes == ["stopped"]
    assert r.arm.joints_deg == pytest.approx(list(r.app.arm.look_deg))
    assert_motion_ok(r.arm, 30.0)


def test_a_rehearsal_spot_the_planner_refuses_ends_the_start(main: ModuleType, data_dir: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "REHEARSAL_BLOCKS", ((520.0, 0.0), *main.REHEARSAL_BLOCKS[1:]))
    r = Rig(main, data_dir, robot_type=SIM, camera=None, calibrated=False)
    with pytest.raises(RuntimeError, match="rehearsal spots are refused"):
        r.setup()
    assert r.arm.targets == []


@pytest.mark.slow
def test_a_rehearsal_on_the_simulated_follower_under_run(main: ModuleType, data_dir: Path, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    run_input = data_dir / "run.input.jsonl"
    run_input.write_text(json.dumps({"seq": 1, "at": 1765670400000, "kind": "text", "text": "sort"}) + "\n")
    run_input.chmod(0o600)
    monkeypatch.setenv("MONOROBOT_RUN_INPUT", str(run_input))
    def done(a) -> bool:
        return a.outcomes == ["rehearsed"] and a.job is None and a._motion is None

    app, code, state = run_under_sdk(main, tmp_path, until=done)
    assert code == 0
    assert app.outcomes == ["rehearsed"] and app.models is None
    assert state
    assert app._at == pytest.approx(list(app.arm.look_deg))     # the last target sent was the look pose
