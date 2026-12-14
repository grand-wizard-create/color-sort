"""The listing, robot.yaml, README, NOTICE and the copied modules say what the proposal and the house style ask,
and ``monorobot build`` packages the app."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from conftest import APP_DIR, built_package

FORBIDDEN = ("RUA", "Hebbian", "Unitree", "RobotSkills", "Navi", "Roomba")
CREDIT = (
    "Inspired by r17a-marker-sort in Unitree RobotSkills (https://github.com/unitreerobotics/unitree_robotskills, "
    "commit 8385ad7, Apache-2.0). We borrowed its agent workflow: check the camera image between every step, stop "
    "the whole chain on any failed check, re-check the desk before counting an item as sorted, report unsorted "
    "items without changing the total, and change approach after two identical failures. No code, calibration "
    "data or measured values were copied. Our task (colour bins, front camera, SO-101) and our grasping are our "
    "own. Unitree is a trademark of its owner; this app is not made or endorsed by Unitree."
)
SHIPPED = ["main.py", "robot.yaml", "pyproject.toml", "README.md", "LICENSE", "NOTICE", ".gitignore",
           "modules/__init__.py", "modules/arms.py", "modules/calibration.py", "modules/effects.py",
           "modules/frames.py"]


def text(name: str) -> str:
    return (APP_DIR / name).read_text(encoding="utf-8")


def flat(value: str) -> str:
    return " ".join(value.split())


def has_word(value: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", value) is not None


def test_pyproject() -> None:
    data = tomllib.loads(text("pyproject.toml"))
    project, tool = data["project"], data["tool"]["monorobot"]
    assert project["name"] == "color-sort" and project["version"] == "0.1.0"
    assert project["dependencies"] == ["monorobot"] and project["requires-python"] == ">=3.12"
    assert tool["author"] == "grand-wizard-create" and tool["license"] == "Apache-2.0"
    assert tool["network"] is True                      # it calls models
    assert tool["robots"] == ["hf_so101_follower"]
    assert tool["inputs"] == ["text"] and tool["whats_new"] == "First version."
    assert tool["description"] == project["description"]
    assert [k["name"] for k in tool["api_keys"]] == ["model"] and tool["api_keys"][0]["required"] is False
    description = tool["description"]
    for word in (*FORBIDDEN, "Claude", "OpenRouter", "Moondream", "Sonnet"):
        assert not has_word(description, word), word
    assert "not yet run on a real robot" in description
    assert "simulated arm" in description and "stand-in model" in description and "motion only" in description


def test_robot_yaml() -> None:
    from monorobot.sdk.app_config import AppConfig

    config = AppConfig.load(APP_DIR / "robot.yaml")
    assert config.rate_hz == 30 and config.robot.type == "hf_so101_follower" and config.robot.isolate is True
    assert config.robot.kwargs == {"use_default_calibration": True}
    assert [(d.name, d.type, d.required) for d in config.devices] == [("front", "camera", False)]


def test_the_simulated_follower_plays_the_so101_with_no_camera() -> None:
    from monorobot.sdk.app_config import AppConfig
    from monorobot.sdk.bindings import RunSettings, apply_run_settings

    out = apply_run_settings(AppConfig.load(APP_DIR / "robot.yaml"),
                             RunSettings(robot_type="sim_so101_follower", devices={}),
                             app_robots=["hf_so101_follower"])
    assert out.robot.type == "sim_so101_follower" and out.devices == []


def test_names_appear_only_in_the_credits() -> None:
    readme = text("README.md")
    body, credits = readme.split("## Credits", 1)
    assert readme.splitlines()[0] == "# Color Sort"
    for word in FORBIDDEN:
        assert not has_word(body, word), word
    assert CREDIT in flat(credits)
    assert "Not affiliated with or endorsed by Unitree." in credits
    assert "Tell It" in credits


def test_the_code_names_no_one() -> None:
    for path in [APP_DIR / "main.py", *sorted((APP_DIR / "modules").glob("*.py"))]:
        for word in FORBIDDEN:
            assert not has_word(path.read_text(encoding="utf-8"), word), (path.name, word)


def test_readme_says_what_was_tested_and_no_more() -> None:
    readme = flat(text("README.md"))
    assert "has not yet run on a real robot or a real camera" in readme
    assert "motion only, no real sorting" in readme
    for section in ("## What it does, honestly", "## What it runs on", "## What was tested", "## What you need",
                    "## Set it up", "## Tell it things", "## Settings", "## What it costs", "## Safety",
                    "## Limits", "## Not measured yet", "## Stop it", "## Credits", "## License"):
        assert section in text("README.md"), section
    low = readme.lower()
    assert "works in simulation" not in low and "frontier" not in low and "skill app" not in low
    assert "Blocks only. Markers, pens and other long things are not supported in this version." in readme


def test_notice_and_copied_modules() -> None:
    notice = text("NOTICE")
    assert notice.startswith("Color Sort\n\nThis product is licensed under the Apache License, Version 2.0 (see "
                             "LICENSE).")
    assert "Workflow ideas from Unitree RobotSkills (Apache-2.0)" in notice
    assert "Tell It" in notice
    assert "Version 2.0, January 2004" in text("LICENSE")
    assert not (APP_DIR / "licenses").exists()          # nothing of theirs is copied, so no licence text to ship
    for name in ("calibration.py", "effects.py", "frames.py"):
        assert text(f"modules/{name}").startswith(f"# Copied unchanged from Tell It (our own app, Apache-2.0), "
                                                  f"modules/{name} at commit e9da823.\n")
    assert text("modules/arms.py").startswith("# Copied from Tell It (our own app, Apache-2.0), modules/arms.py "
                                              "at commit e9da823, cut down to the SO-101")


@pytest.mark.slow
def test_it_builds(tmp_path: Path) -> None:
    manifest, names = built_package(tmp_path)
    for name in SHIPPED:
        assert name in names, name
    assert not any(n.startswith("tests") for n in names)
    assert manifest["name"] == "color-sort" and manifest["version"] == "0.1.0"
    assert manifest["permissions"]["network"] is True
    assert manifest["compat"]["robots"] == ["hf_so101_follower"]
    assert manifest["api_keys"][0]["name"] == "model" and manifest["api_keys"][0]["required"] is False
    assert manifest["inputs"] == ["text"]
