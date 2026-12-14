"""Test set-up and doubles for Color Sort.

``main.py`` is loaded by path, listed in ``sys.modules`` as ``monorobot start`` lists it, with the app folder on
``sys.path`` so ``from modules ...`` works. Every test runs with HOME, MONOROBOT_HOME and the app's data folder
in its own temp folder, the sim-only interlock on and no real key in the environment. No real camera,
microphone, robot or model is ever used: the desk is drawn through a pinhole camera of known pose, the arm is
``FakeArm`` (it records every target and moves blocks the way a gripper would) or the SDK's simulated SO-101
follower, and the model is the SDK's stand-in OpenRouter on 127.0.0.1
(``monorobot.sdk.testing.openrouter.StandIn``) with a made-up key, answering from the drawn desk.

The camera model, the drawn desk and the tag drawing follow Tell It's tests (``tests/fakes.py``, our own app).

Run from the app folder with a Python that has the engine and OpenCV (the engine's ``camera`` extra), as the
app itself needs for its calibration: ``"$PY" -m pytest tests -q``. The engine's own locked venv
(``$MR/.venv``) has no OpenCV, so it can't run these tests. On 2026-12-14 they ran in a separate venv with
the engine checkout on its path and opencv-python-headless 4.13 added (not pinned by the engine's lock).
"""

from __future__ import annotations

import base64
import importlib.util
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

APP_CLASS = "ColorSort"
SO101 = "hf_so101_follower"
SIM = "sim_so101_follower"
REST_DEG: tuple[float, ...] = (0.0, -98.0, 94.0, -94.0, 0.0)     # the follower's folded rest pose
MAX_STEP_DEG = 3.0
EPS = 1e-6
SIM_SPEEDUP = 4.0
SINGLE_GOAL = "single goal"
CUT_GOAL = "was cut to"
CHAT = "/api/v1/chat/completions"
DECISIONS = "/api/alpha/decisions"
TOKEN_VARS = ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN",
              "OPENROUTER_API_KEY", "MONOROBOT_API_KEYS", "MONOROBOT_RUN_INPUT", "MONOROBOT_MODELS_URL",
              "MONOROBOT_TEST_SEAMS", "MONOROBOT_SERVE_REPORT")
SIM_ONLY_SWITCHES = {"MONOROBOT_SIM_ONLY": "1", "MONOROBOT_USB_WATCH": "0", "MONOROBOT_FAKE_CAMERAS": "0"}
# A made-up key shaped like an OpenRouter key: tests check it never shows up in a log line or a request body.
FAKE_KEY = "sk-or-v1-" + "c0de" * 16


def load_main() -> ModuleType:
    name = f"{APP_DIR.name.replace('-', '_')}_main"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, APP_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: runs the app under the SDK's own run(), or builds the package")


@pytest.fixture(scope="session")
def main() -> ModuleType:
    pytest.importorskip("monorobot.sdk.motion")
    pytest.importorskip("monorobot.sdk.kinematics.so101")
    return load_main()


@pytest.fixture(autouse=True)
def _sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """HOME, MONOROBOT_HOME and MONOROBOT_APP_DATA inside the test's temp folder, checked before the test runs."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    data = tmp_path / "app-data"
    data.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / "monorobot-home"))
    monkeypatch.setenv("MONOROBOT_APP_DATA", str(data))
    for name in ("HOME", "MONOROBOT_HOME", "MONOROBOT_APP_DATA"):
        assert Path(os.environ[name]).resolve().is_relative_to(tmp_path.resolve()), f"{name} is outside the temp folder"
    assert Path.home().resolve().is_relative_to(tmp_path.resolve())
    for name in TOKEN_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in SIM_ONLY_SWITCHES.items():
        monkeypatch.setenv(name, value)
    return data


@pytest.fixture
def data_dir(_sandbox: Path) -> Path:
    return _sandbox


@pytest.fixture
def fake_key(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> str:
    """The made-up key the way serve hands one over: the slot named in MONOROBOT_API_KEYS, the value in its variable."""
    monkeypatch.setenv("MONOROBOT_API_KEYS", json.dumps({"model": {"provider": "openrouter",
                                                                   "env": "OPENROUTER_API_KEY"}}))
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    caplog.set_level(logging.INFO)
    return FAKE_KEY


def write_settings(data_dir: Path, **values: Any) -> None:
    (data_dir / "settings.json").write_text(json.dumps(values))


# --------------------------------------------------------------------------- the camera (after Tell It's tests)


def look_at(position: Sequence[float], target: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """``(rvec, tvec)`` of a camera at ``position`` looking at ``target``, with the table's z up."""
    import cv2

    c, t = np.asarray(position, dtype=float), np.asarray(target, dtype=float)
    forward = (t - c) / np.linalg.norm(t - c)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    r = np.vstack([right, down, forward])
    rvec, _ = cv2.Rodrigues(r)
    return rvec.flatten(), -r @ c


def true_camera(width: int = 640, height: int = 360) -> Any:
    from modules.calibration import CameraFit

    rvec, tvec = look_at((650.0, 0.0, 420.0), (220.0, 0.0, 0.0))
    return CameraFit(f=0.9 * width, cx=width / 2.0, cy=height / 2.0, rvec=tuple(rvec), tvec=tuple(tvec),
                     width=width, height=height)


def dance_xy() -> list[tuple[float, float]]:
    from monorobot.sdk.kinematics.so101 import SO101Kinematics

    from modules import arms

    ax, ay = (v * 1000.0 for v in SO101Kinematics().pan_axis_xy)
    return [(ax + r * math.cos(math.radians(a)), ay + r * math.sin(math.radians(a)))
            for r in arms.SO101_DANCE_RADII_MM for a in arms.SO101_DANCE_ANGLES_DEG]


def true_calibration(camera: Any) -> Any:
    from modules.calibration import Calibration, WorkArea, convex_hull, dance_points

    points = dance_points(dance_xy())
    area = WorkArea(tuple(convex_hull([(p[0], p[1]) for p in points])))
    return Calibration(camera, area, 0.0, 0.0, SO101)


def pan_axis_mm() -> tuple[float, float]:
    from monorobot.sdk.kinematics.so101 import SO101Kinematics

    ax, ay = SO101Kinematics().pan_axis_xy
    return ax * 1000.0, ay * 1000.0


def at_polar(radius: float, angle_deg: float) -> tuple[float, float]:
    ax, ay = pan_axis_mm()
    a = math.radians(angle_deg)
    return ax + radius * math.cos(a), ay + radius * math.sin(a)


# --------------------------------------------------------------------------- the desk


COLORS: dict[str, tuple[int, int, int]] = {"red": (210, 30, 30), "blue": (30, 60, 210), "green": (30, 170, 60),
                                           "yellow": (230, 210, 30), "white": (240, 240, 240)}
BLOCK_MM, CUP_MM, CUP_WIDE_MM = 30.0, 60.0, 70.0


@dataclass
class Thing:
    color: str
    x: float
    y: float
    kind: str = "block"                 # block or cup
    z: float = 0.0                      # its bottom
    in_cup: str | None = None
    slippery: int = 0                   # this many grasps close on nothing
    lands_at: tuple[float, float] | None = None     # let go anywhere, it lands here (it fell on the way)
    size_mm: float | None = None        # a block of another size (each way)

    @property
    def height(self) -> float:
        return (self.size_mm or BLOCK_MM) if self.kind == "block" else CUP_MM

    @property
    def width(self) -> float:
        return (self.size_mm or BLOCK_MM) if self.kind == "block" else CUP_WIDE_MM

    def front(self, camera: Any) -> tuple[float, float]:
        """The point of its side nearest the camera, on the desk's plane (where a cup's label is)."""
        c = camera.centre_mm()
        d = math.hypot(c[0] - self.x, c[1] - self.y)
        return (self.x + (c[0] - self.x) / d * self.width / 2.0, self.y + (c[1] - self.y) / d * self.width / 2.0)

    def corners(self) -> np.ndarray:
        h, w = self.height, self.width / 2.0
        return np.array([[self.x + dx, self.y + dy, self.z + dz] for dx in (-w, w) for dy in (-w, w) for dz in (0, h)])


@dataclass
class Desk:
    """The blocks and cups, and what the gripper holds."""

    things: list[Thing] = field(default_factory=list)
    held: Thing | None = None
    last_gripper: float = 0.0
    tip_mm: tuple[float, float, float] | None = None
    tag_on_gripper: bool = False

    def blocks(self) -> list[Thing]:
        return [t for t in self.things if t.kind == "block" and t.in_cup is None and t is not self.held]

    def cups(self) -> list[Thing]:
        return [t for t in self.things if t.kind == "cup"]

    def in_cup(self, color: str) -> list[Thing]:
        return [t for t in self.things if t.in_cup == color]

    def tip_moved(self, tip: tuple[float, float, float], gripper: float) -> None:
        self.tip_mm = tip
        x, y, z = tip
        closing = gripper < 0.3 <= self.last_gripper
        opening = gripper >= 0.5 > self.last_gripper
        self.last_gripper = gripper
        if self.held is not None:
            self.held.x, self.held.y, self.held.z = x, y, max(0.0, z - self.held.height / 2.0)
            if opening:
                self._let_go(self.held)
            return
        if closing:
            for t in self.blocks():     # the tip must close at least 5 mm below the block's top
                if math.hypot(t.x - x, t.y - y) < 20.0 and z < t.z + t.height - 5.0:
                    if t.slippery > 0:
                        t.slippery -= 1
                        return
                    self.held = t
                    return

    def _let_go(self, t: Thing) -> None:
        self.held = None
        if t.lands_at is not None:
            (t.x, t.y), t.z, t.lands_at = t.lands_at, 0.0, None
            return
        for cup in self.cups():
            if math.hypot(cup.x - t.x, cup.y - t.y) < cup.width / 2.0:
                t.in_cup, t.x, t.y, t.z = cup.color, cup.x, cup.y, 0.0
                return
        t.z = 0.0

    def render(self, camera: Any) -> np.ndarray:
        import cv2

        frame = np.full((camera.height, camera.width, 3), (120, 110, 100), dtype=np.uint8)
        centre = camera.centre_mm()
        shown = [t for t in self.things if t.in_cup is None]
        for t in sorted(shown, key=lambda t: -math.hypot(t.x - centre[0], t.y - centre[1])):
            pts = camera.project(t.corners())
            hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(frame, hull, COLORS[t.color] if t.kind == "block" else (200, 200, 200))
            if t.kind == "cup":                     # the label: a patch of the cup's colour on its front
                label = camera.project(np.array([[*t.front(camera), t.height * 0.5]]))[0]
                cv2.circle(frame, (int(label[0]), int(label[1])), 6, COLORS[t.color], -1)
        if self.tag_on_gripper and self.tip_mm is not None:
            draw_tag(frame, camera, self.tip_mm)
        return frame


def draw_tag(frame: np.ndarray, camera: Any, tip: Sequence[float]) -> None:
    """The ArUco tag, 25 mm, centred on the tip and facing the camera, with a white margin (Tell It's drawing)."""
    import cv2

    from modules.calibration import TAG_MM, tag_pixels

    p = np.asarray(tip, dtype=float)
    n = camera.centre_mm() - p
    n /= np.linalg.norm(n)
    a = np.cross([0.0, 0.0, 1.0], n)
    a /= np.linalg.norm(a)
    b = np.cross(a, n)

    def quad(half: float) -> np.ndarray:
        corners = [p - a * half - b * half, p + a * half - b * half, p + a * half + b * half, p - a * half + b * half]
        return camera.project(np.array(corners)).astype(np.float32)

    cv2.fillConvexPoly(frame, quad(TAG_MM * 0.8).astype(np.int32), (255, 255, 255))
    marker = cv2.cvtColor(tag_pixels(120), cv2.COLOR_GRAY2RGB)
    src = np.array([[0, 0], [119, 0], [119, 119], [0, 119]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, quad(TAG_MM / 2.0))
    warped = cv2.warpPerspective(marker, m, (frame.shape[1], frame.shape[0]), flags=cv2.INTER_LINEAR,
                                 borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((120, 120), 255, np.uint8), m, (frame.shape[1], frame.shape[0]))
    frame[mask > 127] = warped[mask > 127]


def default_desk() -> Desk:
    """Three blocks and, nearer the arm (so they hide no block from the camera in front), three cups, all inside
    the calibrated work area."""
    return Desk([
        Thing("red", *at_polar(220.0, -22.0)), Thing("blue", *at_polar(220.0, 2.0)),
        Thing("green", *at_polar(220.0, 22.0)),
        Thing("red", *at_polar(170.0, -28.0), kind="cup"), Thing("blue", *at_polar(170.0, 0.0), kind="cup"),
        Thing("green", *at_polar(170.0, 28.0), kind="cup"),
    ])


# --------------------------------------------------------------------------- doubles


class FakeArm:
    """An SO-101 follower double: keeps a joint state, records every target, and moves blocks on the desk.

    ``targets`` holds ``(method, joints_deg, gripper, label)``; ``label()`` names the app's motion at each command.
    ``latch()`` makes every later command raise ``StoppedByUser``, as a Stop does.
    """

    def __init__(self, desk: Desk, start_deg: Sequence[float] = REST_DEG, *,
                 devices: dict[str, Any] | None = None) -> None:
        from monorobot.sdk.kinematics.so101 import SO101Kinematics

        self.kin = SO101Kinematics()
        self.desk = desk
        self.start_deg = [float(v) for v in start_deg]
        self.joints_deg = list(self.start_deg)
        self.start_gripper = 0.0
        self.gripper = 0.0
        self.devices: dict[str, Any] = dict(devices or {})
        self.targets: list[tuple[str, list[float], float | None, str]] = []
        self.label: Callable[[], str] = lambda: ""
        self.latched = False

    def latch(self) -> None:
        self.latched = True

    def tip(self, joints_deg: Sequence[float]) -> tuple[float, float, float]:
        p = self.kin.tip(joints_deg)[:3, 3] * 1000.0
        return float(p[0]), float(p[1]), float(p[2])

    def get_joint_positions(self) -> list[float]:
        return [math.radians(v) for v in self.joints_deg]

    def gripper_get_width(self) -> float:
        return max(self.gripper, 0.3) if self.desk.held is not None else self.gripper

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float) -> bool:
        if self.latched:
            from monorobot.hal.rpc_protocol import StoppedByUser

            raise StoppedByUser("[SO101FollowerAdapter.send_teleop_action] not run: stopped by the user",
                                call="SO101FollowerAdapter.send_teleop_action")
        assert len(arm_joints_rad) == 5, arm_joints_rad
        assert all(math.isfinite(v) for v in arm_joints_rad)
        assert 0.0 <= gripper_width <= 1.0, gripper_width
        joints = [math.degrees(v) for v in arm_joints_rad]
        self.targets.append(("send_teleop_action", joints, float(gripper_width), self.label()))
        self.joints_deg, self.gripper = joints, float(gripper_width)
        self.desk.tip_moved(self.tip(joints), self.gripper)
        return True

    def move_joints(self, joints: list[float], speed: float = 0.5, **kwargs: Any) -> bool:
        raise AssertionError("the app must never call move_joints on an SO-101")

    def move_to_pose(self, *args: Any, **kwargs: Any) -> bool:
        raise AssertionError("the app must never call move_to_pose")

    def labels(self) -> list[str]:
        return [label for *_, label in self.targets]


class FakeCamera:
    """A camera in its own process: ``latest_frame()`` gives ``(frame, seq)``, the desk drawn anew each read."""

    def __init__(self, desk: Desk, camera: Any, *, blank: bool = False) -> None:
        self.desk = desk
        self.camera = camera
        self.reads = 0
        self.blank = blank

    def is_connected(self) -> bool:
        return True

    def latest_frame(self) -> tuple[np.ndarray | None, int]:
        if self.blank:
            return None, 0
        self.reads += 1
        return self.desk.render(self.camera), self.reads


class FakeInbox:
    def __init__(self) -> None:
        self.waiting: list[Any] = []

    def say(self, text: str) -> None:
        self.waiting.append(SimpleNamespace(text=text, kind="text"))

    def poll(self) -> list[Any]:
        out, self.waiting = self.waiting, []
        return out


# --------------------------------------------------------------------------- the stand-in model, from the desk


def _image_of(body: dict[str, Any]) -> np.ndarray | None:
    import cv2

    urls = []
    for m in body.get("messages") or []:
        for p in m.get("content") or [] if isinstance(m.get("content"), list) else []:
            if isinstance(p, dict) and p.get("type") == "image_url":
                urls.append(p["image_url"]["url"])
    for p in body.get("state") or []:
        if isinstance(p, dict) and p.get("type") == "image_url":
            urls.append(p["image_url"]["url"])
    if not urls:
        return None
    raw = base64.b64decode(urls[0].split(",", 1)[1])
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _nearest_color(rgb: Sequence[float]) -> str:
    return min(COLORS, key=lambda c: sum((a - b) ** 2 for a, b in zip(COLORS[c], rgb, strict=True)))


def _object_of(body: dict[str, Any]) -> str:
    for m in body.get("messages") or []:
        content = m.get("content")
        text = content if isinstance(content, str) else next(
            (p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text"), "")
        for verb in ("/point ", "/detect "):
            if text.startswith(verb):
                return json.loads(text[len(verb):])["object"]
    return ""


class DeskModel:
    """A stand-in policy that answers as a good vision model would, from the drawn desk: ``detect`` gives a box
    round each block on the desk, ``point`` gives the middle of a cup's opening (its rim's centre; asked for the
    label, it gives the label on the cup's front), or, in a crop, its middle, and a decision names the colour in
    the middle of the picture it is sent (``none`` for a colour with no cup). ``rule`` (a colour) makes every
    other colour ``none``. ``cost`` is each answer's ``usage.cost``. ``misses`` makes the detector miss blocks:
    ``{detect call number (from 1): colours it leaves out}``, as a real detector now and then does."""

    def __init__(self, desk: Desk, camera: Any, *, cost: float = 0.0004) -> None:
        self.desk = desk
        self.camera = camera
        self.cost = cost
        self.rule: str | None = None
        self.misses: dict[int, set[str]] = {}
        self.detects = 0

    def __call__(self, call: Any) -> Any:
        from monorobot.sdk.testing.openrouter import Reply

        body = call.body if isinstance(call.body, dict) else {}
        if call.path == CHAT:
            what = _object_of(body)
            image = _image_of(body)
            if what == "small block":
                self.detects += 1
                left_out = self.misses.get(self.detects, set())
                return Reply.json({"objects": [self._box(t) for t in self.desk.blocks() if t.color not in left_out]},
                                  model=call.model, cost=self.cost)
            if "cup with the " in what:
                color = what.split("cup with the ", 1)[1].split()[0]
                cup = next((t for t in self.desk.cups() if t.color == color), None)
                spot = None if cup is None else (
                    (cup.x, cup.y, cup.height) if "opening" in what else (*cup.front(self.camera), cup.height * 0.5))
                points = [] if spot is None else [self._point(spot)]
                return Reply.json({"points": points}, model=call.model, cost=self.cost)
            if what == "the block" and image is not None:
                return Reply.json({"points": [{"x": 0.5, "y": 0.5}]}, model=call.model, cost=self.cost)
            return None
        if call.path == DECISIONS:
            image = _image_of(body)
            name, question = next(iter(body["questions"].items()))
            options = list(question["criteria"])
            h, w = image.shape[:2]
            middle = image[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3].reshape(-1, 3).mean(axis=0)
            color = _nearest_color(middle)
            choice = color if color in options and (self.rule is None or color == self.rule) else "none"
            return Reply.decisions({name: {"type": "choice", "choice": choice, "confidence": 0.9}}, cost=self.cost)
        return None

    def _point(self, xyz: Sequence[float]) -> dict[str, float]:
        u, v = self.camera.project(np.array([xyz]))[0]
        return {"x": float(u) / self.camera.width, "y": float(v) / self.camera.height}

    def _box(self, t: Thing) -> dict[str, float]:
        pts = self.camera.project(t.corners())
        w, h = self.camera.width, self.camera.height
        return {"x_min": float(pts[:, 0].min()) / w, "y_min": float(pts[:, 1].min()) / h,
                "x_max": float(pts[:, 0].max()) / w, "y_max": float(pts[:, 1].max()) / h}


# --------------------------------------------------------------------------- the app on a fake arm


class Rig:
    """The app on a ``FakeArm`` with a drawn desk, a camera, an inbox and (optionally) the stand-in model, stepped
    tick by tick. A tick waits in real time for a model call in flight (unless ``hold``)."""

    def __init__(self, main: ModuleType, data_dir: Path, *, robot_type: str = SO101, camera: str | None = "front",
                 standin: Any = None, desk: Desk | None = None, calibrated: bool = True,
                 start: Sequence[float] = REST_DEG) -> None:
        from monorobot.sdk.app_config import AppConfig

        self.desk = desk if desk is not None else default_desk()
        self.fit = true_camera()
        self.arm = FakeArm(self.desk, start)
        self.camera: FakeCamera | None = None
        if camera is not None:
            self.camera = FakeCamera(self.desk, self.fit, blank=camera == "blank")
            self.arm.devices["front"] = self.camera
        if calibrated:
            cal = true_calibration(self.fit)
            (data_dir / f"calibration-{SO101}.json").write_text(json.dumps(cal.to_json()))
        config = AppConfig.load(APP_DIR / "robot.yaml")
        config.robot.type = robot_type
        self.app = getattr(main, APP_CLASS)(config)
        self.app.robot = self.arm
        self.inbox = FakeInbox()
        self.app.make_inbox = lambda: self.inbox
        if standin is not None:
            self.app.models_url = standin.url
        self.arm.label = lambda: self.app._motion.label if getattr(self.app, "_motion", None) is not None else ""
        self.hold = False
        self.set_up = False

    def setup(self) -> None:
        self.app.setup()
        self.set_up = True

    def tick(self) -> None:
        if not self.set_up:
            self.setup()
        wait = getattr(self.app, "_wait", None)
        deadline = time.monotonic() + 15.0
        while wait is not None and not self.hold and not wait.pending.done() and time.monotonic() < deadline:
            time.sleep(0.002)
        self.app.loop()
        self.app.tick += 1

    def run(self, until: Callable[[Rig], bool], *, limit: int = 60000) -> int:
        for n in range(limit):
            if self.set_up and until(self):
                return n
            self.tick()
        raise AssertionError(f"not done after {limit} ticks; outcomes {getattr(self.app, 'outcomes', None)}")

    def idle(self) -> bool:
        app = self.app
        return app.job is None and app._motion is None and not app.queue

    def ask(self, text: str) -> str:
        """Types ``text`` once the app is idle, and runs until that job is over; its outcome."""
        self.run(lambda r: r.idle())
        before = len(self.app.outcomes)
        self.inbox.say(text)
        self.run(lambda r: len(r.app.outcomes) > before and r.idle())
        return self.app.outcomes[-1]

    def close(self) -> None:
        if self.set_up:
            self.app.on_shutdown()


# --------------------------------------------------------------------------- the motion rules


def urdf_limits_deg() -> list[tuple[float, float]]:
    from monorobot.sdk.kinematics.so101 import JOINTS, urdf_path

    limits: dict[str, tuple[float, float]] = {}
    for joint in ET.parse(urdf_path()).getroot().iter("joint"):
        limit = joint.find("limit")
        if joint.get("name") in JOINTS and limit is not None:
            limits[joint.get("name", "")] = (math.degrees(float(limit.get("lower", "0"))),
                                             math.degrees(float(limit.get("upper", "0"))))
    return [limits[name] for name in JOINTS]


def _outside_by(joints: Sequence[float], limits: Sequence[tuple[float, float]]) -> list[float]:
    return [max(lo - v, v - hi, 0.0) for v, (lo, hi) in zip(joints, limits, strict=True)]


def assert_motion_ok(arm: FakeArm, rate_hz: float) -> None:
    """Every target the app sent follows the rules: at most ``min(45, 3 x rate) / rate`` degrees from the last one
    (the first from where the arm started); inside the SDK's SO-101 envelope (or, in a glide that starts outside
    it, never further out), the URDF limits and the SDK's own safety check; only ``send_teleop_action``; the
    gripper between 0 and 1 and never faster than 0 to 1 in a second."""
    from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter
    from monorobot.hal.safety import SafetyMonitor
    from monorobot.sdk.motion import AIR_DEG_S, envelope_for

    assert arm.targets, "the app commanded nothing"
    assert {m for m, *_ in arm.targets} == {"send_teleop_action"}
    envelope = list(envelope_for(SO101).values())
    urdf = urdf_limits_deg()
    monitor = SafetyMonitor.for_adapter(SO101FollowerAdapter)
    step = min(MAX_STEP_DEG, AIR_DEG_S / rate_hz)
    prev, prev_gripper = arm.start_deg, arm.start_gripper
    for i, (_method, joints, gripper, label) in enumerate(arm.targets):
        for a, b in zip(prev, joints, strict=True):
            assert abs(b - a) <= step + EPS, f"target {i} ({label}): a joint moves {abs(b - a):.3f} degrees in a tick"
        out, prev_out = _outside_by(joints, envelope), _outside_by(prev, envelope)
        if any(o > EPS for o in out):
            assert all(o <= p + EPS for o, p in zip(out, prev_out, strict=True)), \
                f"target {i} ({label}): further outside the envelope"
        assert not any(o > EPS for o in _outside_by(joints, urdf)), f"target {i} ({label}): outside the URDF limits"
        monitor.validate_call("move_joints", [[math.radians(v) for v in joints]], {})
        assert gripper is not None and 0.0 <= gripper <= 1.0
        assert abs(gripper - prev_gripper) <= 1.0 / rate_hz + EPS, f"target {i}: the gripper snaps"
        prev, prev_gripper = joints, gripper


# --------------------------------------------------------------------------- the simulated follower under run()


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def run_under_sdk(main: ModuleType, tmp_path: Path, *, until: Callable[[Any], bool],
                  timeout_s: float = 180.0) -> tuple[Any, int, dict[str, Any]]:
    """Run the app with the SDK's own ``run()`` on the simulated follower, in this process (its clock
    ``SIM_SPEEDUP`` times real time); ``until(app)``, checked from another thread, ends the run with ``finish()``.
    Returns ``(app, exit code, the simulated arm's state)``. Fails on a "single goal" or "was cut to" warning."""
    pytest.importorskip("monorobot.hal.adapters.sim_so101")
    from monorobot.sdk.app_config import AppConfig

    config = AppConfig.load(APP_DIR / "robot.yaml")
    config.robot.type = SIM
    config.robot.isolate = False
    config.robot.kwargs = {"robot_id": "sim-follower-1", "state_dir": str(tmp_path / "sim"), "time_scale": SIM_SPEEDUP}
    config.devices = []
    app = getattr(main, APP_CLASS)(config)
    done, timed_out = threading.Event(), threading.Event()

    def watch() -> None:
        deadline = time.monotonic() + timeout_s
        while not done.wait(0.02):
            if time.monotonic() > deadline:
                timed_out.set()
                app.finish()
                return
            try:
                if until(app):
                    app.finish()
                    return
            except AttributeError:      # setup() hasn't run yet
                pass

    records = _Records()
    sim_log = logging.getLogger("monorobot.hal.adapters.sim_so101")
    sim_log.addHandler(records)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        code = app.run()
    finally:
        done.set()
        watcher.join(timeout=1.0)
        sim_log.removeHandler(records)
    assert not timed_out.is_set(), f"the run took over {timeout_s} s"
    jumps = [m for m in records.messages if SINGLE_GOAL in m or CUT_GOAL in m]
    assert not jumps, jumps
    assert app.robot.big_goals == 0 and getattr(app.robot, "cut_goals", 0) == 0
    state = json.loads((tmp_path / "sim" / "sim-follower-1.json").read_text())
    return app, code, state


# --------------------------------------------------------------------------- build


def built_package(tmp_path: Path) -> tuple[dict[str, Any], list[str]]:
    """``monorobot build`` on a copy of the app folder, in a sandbox home with no tokens; the manifest and names."""
    copy = tmp_path / "build" / APP_DIR.name
    shutil.copytree(APP_DIR, copy, ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", ".pytest_cache",
                                                                  ".ruff_cache", ".venv"))
    home = tmp_path / "build-home"
    (home / "gh").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS}
    env.update({"HOME": str(home), "MONOROBOT_HOME": str(home / ".monorobot"), "GH_CONFIG_DIR": str(home / "gh")})
    env.update(SIM_ONLY_SWITCHES)
    out = tmp_path / "build" / "out"
    proc = subprocess.run([sys.executable, "-m", "monorobot", "build", str(copy), "--out-dir", str(out)],
                          cwd=copy, env=env, capture_output=True, text=True, timeout=180, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    packages = list(out.glob("*.mrbot"))
    assert len(packages) == 1, packages
    with tarfile.open(packages[0], "r:gz") as tar:
        names = tar.getnames()
        member = tar.extractfile("manifest.json")
        assert member is not None
        manifest = json.loads(member.read())
    return manifest, names
