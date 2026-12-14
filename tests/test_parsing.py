"""Reading what comes in: typed messages, settings, the model's boxes and choices, the decision's words, the crop
around a block, matching blocks between two looks, and the report's counts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from conftest import DeskModel, Thing, at_polar, default_desk, true_calibration, true_camera, write_settings


@pytest.mark.parametrize(("text", "want"), [
    ("sort", ("sort", "")),
    ("Sort.", ("sort", "")),
    ("sort, only blue", ("sort", "only blue")),
    ("sort: leave the green ones", ("sort", "leave the green ones")),
    ("only blue", ("sort", "only blue")),
    ("sorting hat", ("help", "")),
    ("what are you doing?", ("help", "")),
    ("leave the yellow ones", ("sort", "leave the yellow ones")),
    ("Just red.", ("sort", "Just red.")),
    ("  STOP! ", ("stop", "")),
    ("halt", ("stop", "")),
    ("wait", ("stop", "")),
    ("calibrate", ("calibrate", "")),
    ("", ("", "")),
    ("\x00\x07", ("", "")),
])
def test_messages(main: ModuleType, text: str, want: tuple[str, str]) -> None:
    assert main.parse_message(text) == want


def test_a_long_rule_is_cut(main: ModuleType) -> None:
    what, rule = main.parse_message("sort " + "only blue " * 40)
    assert what == "sort" and len(rule) <= main.MAX_RULE_CHARS


def test_the_decision_words(main: ModuleType) -> None:
    from monorobot.sdk.models import Question

    plain = main.instructions_for(("red", "blue", "green", "yellow"), "")
    assert "Cups: red, blue, green, yellow." in plain and "none" in plain
    for rule in ("only blue", "x" * main.MAX_RULE_CHARS):
        words = main.instructions_for(("red", "blue", "green", "yellow"), rule)
        assert len(words) <= main.MAX_INSTRUCTIONS
        assert "The user's rule, which comes first: " in words
        Question(kind="choice", instructions=words, options=("red", "blue", "green", "yellow", "none"))
    assert main.instructions_for(("red", "blue"), "only blue").endswith("only blue")


def test_reading_a_choice(main: ModuleType) -> None:
    options = ("red", "blue", "none")

    def answer(value: object) -> dict[str, object]:
        return {"cup": SimpleNamespace(value=value)}

    assert main.read_choice(answer("red"), options) == "red"
    assert main.read_choice(answer("none"), options) is None
    assert main.read_choice(answer("green"), options) is None      # not an option
    assert main.read_choice(answer(0.7), options) is None
    assert main.read_choice({}, options) is None
    assert main.read_choice(None, options) is None


def test_reading_a_box(main: ModuleType) -> None:
    box = SimpleNamespace(left=0.25, top=0.5, right=0.5, bottom=0.75)
    assert main.box_pixels((360, 640, 3), box) == (160.0, 180.0, 320.0, 270.0)
    for bad in (SimpleNamespace(left=0.5, top=0.5, right=0.4, bottom=0.6),
                SimpleNamespace(left=-0.1, top=0.5, right=0.4, bottom=0.6),
                SimpleNamespace(left=0.1, top=0.5, right=1.4, bottom=0.6),
                SimpleNamespace(left="x", top=0.5, right=0.4, bottom=0.6),
                SimpleNamespace(left=0.1)):
        assert main.box_pixels((360, 640, 3), bad) is None


def test_a_block_box_becomes_its_table_point(main: ModuleType) -> None:
    """The middle of a block's box, read at 15 mm, lands within 8 mm of the block's middle (a 3 cm block)."""
    camera = true_camera()
    cal = true_calibration(camera)
    model = DeskModel(default_desk(), camera)
    for t in model.desk.blocks():
        b = model._box(t)
        u, v = (b["x_min"] + b["x_max"]) / 2 * camera.width, (b["y_min"] + b["y_max"]) / 2 * camera.height
        xy = cal.to_table(u, v, main.BLOCK_MID_MM)
        assert math.dist(xy, (t.x, t.y)) < 8.0


def test_the_crop_around_a_block(main: ModuleType) -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    crop, (x0, y0) = main.crop_around(frame, (300.0, 100.0, 340.0, 120.0))
    assert (x0, y0) == (280, 86) and crop.shape[:2] == (48, 80)
    crop, (x0, y0) = main.crop_around(frame, (630.0, 350.0, 638.0, 358.0))     # at the corner, kept inside
    assert x0 + crop.shape[1] <= 640 and y0 + crop.shape[0] <= 360 and min(crop.shape[:2]) >= 10


def test_matching_two_looks(main: ModuleType) -> None:
    old = [(200.0, -50.0), (210.0, 0.0), (200.0, 50.0)]
    new = [(201.0, 49.0), (230.0, 0.0), (199.0, -52.0)]
    assert main.match(old, new) == {2: 0, 0: 2, 1: 1}
    assert main.match(old, [(260.0, 0.0)]) == {}
    assert main.match([(0.0, 0.0), (10.0, 0.0)], [(5.0, 0.0)]) in ({0: 0}, {1: 0})


def test_settings(main: ModuleType, data_dir: Path) -> None:
    settings, notes = main.load_settings(data_dir / "settings.json")
    assert settings.bins == ("red", "blue", "green") and notes == []
    assert settings.sort_budget_usd == 0.50 and settings.run_budget_usd == 2.00 and settings.rehearse is False
    write_settings(data_dir, bins=["Yellow", "gray", "blue", "red"], sort_budget_usd=0.2, rehearse=True)
    settings, notes = main.load_settings(data_dir / "settings.json")
    assert settings.bins == ("yellow", "grey", "blue", "red") and settings.sort_budget_usd == 0.2
    assert settings.rehearse is True and notes == []
    for bad in (["red"], ["red", "red"], ["red", "teal"], ["a", "b", "c", "d", "e"], "red", ["red", 3]):
        write_settings(data_dir, bins=bad)
        settings, notes = main.load_settings(data_dir / "settings.json")
        assert settings.bins == ("red", "blue", "green") and len(notes) == 1, bad
    write_settings(data_dir, sort_budget_usd=9.0, run_budget_usd=True, colour="red")
    settings, notes = main.load_settings(data_dir / "settings.json")
    assert settings.sort_budget_usd == 0.5 and settings.run_budget_usd == 2.0 and len(notes) == 3
    (data_dir / "settings.json").write_text("{not json")
    settings, notes = main.load_settings(data_dir / "settings.json")
    assert settings.bins == ("red", "blue", "green") and "can't be read" in notes[0]


def test_the_report_keeps_the_total(main: ModuleType, tmp_path: Path) -> None:
    run = main.SortRun(tmp_path, "only blue", ("red", "blue"))
    run.items = [main.Item(1, (0, 0, 1, 1), (200.0, 0.0), cup="blue", status="sorted"),
                 main.Item(2, (0, 0, 1, 1), (210.0, 40.0), cup=None, status="unsorted",
                           why="the model said no cup fits it"),
                 main.Item(3, (0, 0, 1, 1), (220.0, -40.0), cup="blue", status="unsorted",
                           why="the gripper closed on nothing, twice", tries=2)]
    run.left_out = ["a block at 400, 0 mm is outside where I can work"]
    run.stopped_why = "the front camera sent no new picture"
    text = run.summary()
    assert text.startswith("Sorted 1 of 3 blocks.")
    assert "Block 2 (no cup): not sorted, the model said no cup fits it." in text
    assert "Block 3 (blue): not sorted, the gripper closed on nothing, twice." in text
    assert "Left out: a block at 400, 0 mm" in text and "The sort stopped: the front camera" in text
    record = json.loads(json.dumps(run.record()))
    assert record["total"] == 3 and record["sorted"] == 1 and len(record["blocks"]) == 3


def test_a_thing_close_to_a_cup_is_not_a_block(main: ModuleType) -> None:
    """The test desk keeps blocks at least ``CUP_CLEAR_MM`` from every cup, as the README asks of a real desk."""
    desk = default_desk()
    for t in desk.blocks():
        for c in desk.cups():
            assert math.dist((t.x, t.y), (c.x, c.y)) >= main.CUP_CLEAR_MM
    assert Thing("red", *at_polar(220.0, 0.0)).height == 30.0
