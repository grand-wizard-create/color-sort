# Copied unchanged from Tell It (our own app, Apache-2.0), modules/calibration.py at commit e9da823.
"""From the picture to table millimetres: the arm teaches the camera where the table is.

A printed ArUco tag (4x4, id 0, 25 mm) is taped on the gripper. The calibration dance takes the
gripper's tip to 12 positions over the work area (6 spots at 20 and at 100 mm), finds the tag in each
front picture, and fits the camera: ``cv2.solvePnP`` for each focal length of a search, then
``scipy.optimize.least_squares`` on the focal length and the pose together. The fit's error is
measured in pixels and in table millimetres; a fit over 3 px or 10 mm is refused.

A pixel becomes a table point by cutting the camera ray with the plane ``z = height``. The work area
is the convex hull of the 12 positions seen from above, shrunk by 20 mm; every target a model's
answer leads to must lie inside it, or it is refused (never clipped).

Positions are millimetres in the arm's frame: ``x`` forward from the base, ``y`` to the arm's left,
``z = 0`` at the table.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from modules.effects import Move

TAG_ID = 0
TAG_MM = 25.0
TAG_DPI = 300
DANCE_HEIGHTS_MM = (20.0, 100.0)
MAX_RMS_PX = 3.0
MAX_RMS_MM = 10.0
WORK_MARGIN_MM = 20.0
MIN_TAGS_SEEN = 10          # of the 12 positions
SETTLE_S = 0.5              # the arm holds still this long before a picture counts
PICTURE_WAIT_S = 2.0
FILE_VERSION = 1


class CalibrationRefused(ValueError):
    """The fit can't be used; the text says why and what to do."""


# --------------------------------------------------------------------------- the tag


def _aruco() -> Any:
    import cv2

    return cv2.aruco


def tag_pixels(px: int) -> np.ndarray:
    """The tag (black border included) as a ``px`` x ``px`` grey image."""
    aruco = _aruco()
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    return aruco.generateImageMarker(dictionary, TAG_ID, px, borderBits=1)


def _png(grey: np.ndarray, dpi: int) -> bytes:
    """A greyscale PNG that says its print size (``dpi``), so it prints at the tag's true size."""
    height, width = grey.shape
    raw = b"".join(b"\x00" + grey[row].astype(np.uint8).tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    per_m = round(dpi / 0.0254)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"pHYs", struct.pack(">IIB", per_m, per_m, 1))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def write_tag_png(path: Path) -> Path:
    """``print-this-tag.png``: the 25 mm tag at 300 dpi, with a white margin to cut along."""
    px = round(TAG_MM / 25.4 * TAG_DPI)
    margin = px // 3
    page = np.full((px + 2 * margin, px + 2 * margin), 255, dtype=np.uint8)
    page[margin:margin + px, margin:margin + px] = tag_pixels(px)
    path.write_bytes(_png(page, TAG_DPI))
    return path


def find_tag(frame: np.ndarray) -> tuple[float, float] | None:
    """The tag's centre in the picture (pixels), where its diagonals cross; None when it isn't seen."""
    import cv2

    aruco = _aruco()
    grey = cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_4X4_50), aruco.DetectorParameters())
    corners, ids, _rejected = detector.detectMarkers(grey)
    if ids is None:
        return None
    for quad, marker in zip(corners, ids.flatten(), strict=True):
        if int(marker) == TAG_ID:
            p = np.asarray(quad, dtype=float).reshape(4, 2)
            return _crossing(p[0], p[2], p[1], p[3])
    return None


def _crossing(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    """Where the line a-b crosses the line c-d."""
    r, s = b - a, d - c
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        m = (a + b + c + d) / 4
        return float(m[0]), float(m[1])
    t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den
    p = a + t * r
    return float(p[0]), float(p[1])


# --------------------------------------------------------------------------- the camera model


def _rotation(rvec: Sequence[float]) -> np.ndarray:
    import cv2

    matrix, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    return matrix


@dataclass(frozen=True)
class CameraFit:
    """A pinhole camera: focal length ``f`` and centre ``(cx, cy)`` in pixels, its pose as ``rvec`` / ``tvec``
    (table millimetres to camera millimetres), and the size of the pictures it was fitted on."""

    f: float
    cx: float
    cy: float
    rvec: tuple[float, float, float]
    tvec: tuple[float, float, float]
    width: int
    height: int

    def matrix(self) -> np.ndarray:
        return np.array([[self.f, 0.0, self.cx], [0.0, self.f, self.cy], [0.0, 0.0, 1.0]])

    def project(self, points_mm: np.ndarray) -> np.ndarray:
        """Table points (N x 3, mm) to pixels (N x 2)."""
        pts = np.asarray(points_mm, dtype=float).reshape(-1, 3)
        cam = pts @ _rotation(self.rvec).T + np.asarray(self.tvec)
        return np.column_stack([self.f * cam[:, 0] / cam[:, 2] + self.cx, self.f * cam[:, 1] / cam[:, 2] + self.cy])

    def centre_mm(self) -> np.ndarray:
        """Where the camera is, in table millimetres."""
        r = _rotation(self.rvec)
        return -r.T @ np.asarray(self.tvec)

    def ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """The camera's centre and the direction of the ray through pixel ``(u, v)``, in the table frame."""
        r = _rotation(self.rvec)
        d = r.T @ np.array([(u - self.cx) / self.f, (v - self.cy) / self.f, 1.0])
        return self.centre_mm(), d / np.linalg.norm(d)

    def to_table(self, u: float, v: float, z_mm: float = 0.0) -> tuple[float, float] | None:
        """The table point (x, y mm) where the ray through ``(u, v)`` reaches height ``z_mm``; None if it never does."""
        c, d = self.ray(u, v)
        if abs(d[2]) < 1e-9:
            return None
        t = (z_mm - c[2]) / d[2]
        if t <= 0:
            return None
        p = c + t * d
        return float(p[0]), float(p[1])

    def axes_on_table(self) -> tuple[np.ndarray, np.ndarray]:
        """The camera's right and its forward (away from it), flattened onto the table, as unit vectors."""
        r = _rotation(self.rvec)
        right, forward = r.T @ np.array([1.0, 0.0, 0.0]), r.T @ np.array([0.0, 0.0, 1.0])
        out = []
        for v in (right, forward):
            flat = np.array([v[0], v[1]])
            n = float(np.linalg.norm(flat))
            out.append(flat / n if n > 1e-9 else np.array([1.0, 0.0]))
        return out[0], out[1]


def fit_camera(points_mm: Sequence[Sequence[float]], pixels: Sequence[Sequence[float]],
               size: tuple[int, int]) -> tuple[CameraFit, float, float]:
    """``(fit, rms_px, rms_mm)`` from table points and where they were seen. Raises ``CalibrationRefused``."""
    import cv2
    from scipy.optimize import least_squares

    obj = np.asarray(points_mm, dtype=float).reshape(-1, 3)
    img = np.asarray(pixels, dtype=float).reshape(-1, 2)
    if len(obj) < 6 or len(obj) != len(img):
        raise CalibrationRefused(f"the tag was seen in {len(img)} positions, at least 6 are needed")
    width, height = int(size[0]), int(size[1])
    cx, cy = width / 2.0, height / 2.0

    def solve_at(f: float) -> tuple[float, np.ndarray, np.ndarray] | None:
        k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        ok, rvec, tvec = cv2.solvePnP(obj, img, k, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        proj, _ = cv2.projectPoints(obj, rvec, tvec, k, None)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        return err, rvec.flatten(), tvec.flatten()

    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for f in np.geomspace(0.3 * width, 4.0 * width, 48):
        got = solve_at(float(f))
        if got is not None and (best is None or got[0] < best[0]):
            best = (got[0], float(f), got[1], got[2])
    if best is None:
        raise CalibrationRefused("the camera couldn't be fitted; move the camera or add light, then type calibrate")
    _, f0, r0, t0 = best

    def residual(x: np.ndarray) -> np.ndarray:
        fit = CameraFit(float(x[0]), cx, cy, tuple(x[1:4]), tuple(x[4:7]), width, height)  # type: ignore[arg-type]
        return (fit.project(obj) - img).ravel()

    result = least_squares(residual, np.concatenate([[f0], r0, t0]), x_scale="jac")
    x = result.x
    fit = CameraFit(float(x[0]), cx, cy, (float(x[1]), float(x[2]), float(x[3])),
                    (float(x[4]), float(x[5]), float(x[6])), width, height)
    rms_px = float(np.sqrt(np.mean(np.sum((fit.project(obj) - img) ** 2, axis=1))))
    misses = []
    for (u, v), p in zip(img, obj, strict=True):
        got_xy = fit.to_table(float(u), float(v), float(p[2]))
        misses.append(math.inf if got_xy is None else math.dist(got_xy, (p[0], p[1])))
    rms_mm = float(np.sqrt(np.mean(np.square(misses))))
    return fit, rms_px, rms_mm


# --------------------------------------------------------------------------- the work area


def convex_hull(points: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    """The convex hull of 2-D points, counter-clockwise, without repeats (Andrew's monotone chain)."""
    pts = sorted({(round(float(p[0]), 6), round(float(p[1]), 6)) for p in points})
    if len(pts) < 3:
        return pts

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


@dataclass(frozen=True)
class WorkArea:
    """A convex polygon on the table (counter-clockwise, mm) shrunk by ``margin_mm``."""

    hull: tuple[tuple[float, float], ...]
    margin_mm: float = WORK_MARGIN_MM

    def depth_mm(self, xy: Sequence[float]) -> float:
        """How far inside the hull ``xy`` is (negative outside): the distance to its nearest edge."""
        x, y = float(xy[0]), float(xy[1])
        if len(self.hull) < 3:
            return -math.inf
        best = math.inf
        for (ax, ay), (bx, by) in zip(self.hull, self.hull[1:] + self.hull[:1], strict=True):
            ex, ey = bx - ax, by - ay
            n = math.hypot(ex, ey)
            if n < 1e-9:
                continue
            best = min(best, (ex * (y - ay) - ey * (x - ax)) / n)     # left of each edge is inside
        return best

    def contains(self, xy: Sequence[float]) -> bool:
        return self.depth_mm(xy) >= self.margin_mm - 1e-9

    def grid(self, step_mm: float = 10.0) -> list[tuple[float, float]]:
        """Points of a ``step_mm`` grid that lie inside the area."""
        xs = [p[0] for p in self.hull]
        ys = [p[1] for p in self.hull]
        out = []
        for x in np.arange(math.floor(min(xs)), max(xs) + step_mm, step_mm):
            for y in np.arange(math.floor(min(ys)), max(ys) + step_mm, step_mm):
                if self.contains((x, y)):
                    out.append((float(x), float(y)))
        return out

    def centre(self) -> tuple[float, float]:
        return (float(np.mean([p[0] for p in self.hull])), float(np.mean([p[1] for p in self.hull])))


def dance_points(spots_xy_mm: Sequence[tuple[float, float]]) -> list[tuple[float, float, float]]:
    """The 12 tip positions: each of the 6 spots at each dance height."""
    return [(x, y, z) for z in DANCE_HEIGHTS_MM for (x, y) in spots_xy_mm]


# --------------------------------------------------------------------------- what is saved


@dataclass(frozen=True)
class Calibration:
    fit: CameraFit
    area: WorkArea
    rms_px: float
    rms_mm: float
    robot_type: str

    def to_table(self, u: float, v: float, z_mm: float = 0.0) -> tuple[float, float] | None:
        return self.fit.to_table(u, v, z_mm)

    def to_json(self) -> dict[str, Any]:
        f = self.fit
        return {"version": FILE_VERSION, "robot_type": self.robot_type, "f": f.f, "cx": f.cx, "cy": f.cy,
                "rvec": list(f.rvec), "tvec": list(f.tvec), "width": f.width, "height": f.height,
                "rms_px": self.rms_px, "rms_mm": self.rms_mm, "hull_mm": [list(p) for p in self.area.hull],
                "margin_mm": self.area.margin_mm}

    @classmethod
    def from_json(cls, data: Any) -> Calibration:
        if not isinstance(data, dict) or data.get("version") != FILE_VERSION:
            raise ValueError("it is not a calibration this version of Tell It wrote")
        try:
            fit = CameraFit(float(data["f"]), float(data["cx"]), float(data["cy"]),
                            tuple(float(v) for v in data["rvec"]), tuple(float(v) for v in data["tvec"]),  # type: ignore[arg-type]
                            int(data["width"]), int(data["height"]))
            hull = tuple((float(p[0]), float(p[1])) for p in data["hull_mm"])
            area = WorkArea(hull, float(data.get("margin_mm", WORK_MARGIN_MM)))
            out = cls(fit, area, float(data["rms_px"]), float(data["rms_mm"]), str(data["robot_type"]))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"it is missing a value ({exc})") from None
        if len(fit.rvec) != 3 or len(fit.tvec) != 3 or len(hull) < 3 or not fit.f > 0:
            raise ValueError("its numbers don't make a camera")
        if out.rms_px > MAX_RMS_PX or out.rms_mm > MAX_RMS_MM:
            raise ValueError("its fit is over the limits")
        return out

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_json(), indent=1), encoding="utf-8")
        tmp.replace(path)


def load(path: Path, robot_type: str) -> Calibration | None:
    """The calibration saved for this arm, or None (with nothing raised) when there is none or it is bad."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cal = Calibration.from_json(data)
    except (OSError, ValueError):
        return None
    return cal if cal.robot_type == robot_type else None


def build(points_mm: Sequence[Sequence[float]], seen: Sequence[tuple[float, float] | None], size: tuple[int, int],
          robot_type: str) -> Calibration:
    """The calibration from the dance: ``seen[i]`` is where the tag was at ``points_mm[i]`` (None if not seen)."""
    pairs = [(p, s) for p, s in zip(points_mm, seen, strict=True) if s is not None]
    if len(pairs) < MIN_TAGS_SEEN:
        raise CalibrationRefused(f"the tag was seen in only {len(pairs)} of {len(points_mm)} positions; "
                                 "check it is taped on the gripper facing the camera, add light, then type calibrate")
    fit, rms_px, rms_mm = fit_camera([p for p, _ in pairs], [s for _, s in pairs], size)
    if rms_px > MAX_RMS_PX or rms_mm > MAX_RMS_MM:
        raise CalibrationRefused(f"the fit is off by {rms_px:.1f} px, {rms_mm:.1f} mm (at most {MAX_RMS_PX:g} px and "
                                 f"{MAX_RMS_MM:g} mm); move the camera or add light, then type calibrate")
    area = WorkArea(tuple(convex_hull([(p[0], p[1]) for p in points_mm])))
    return Calibration(fit, area, rms_px, rms_mm, robot_type)


# --------------------------------------------------------------------------- the dance


def dance(arm: Any, frames: Any, *, at: Callable[[], tuple[list[float], float]], clock: Callable[[], float],
          robot_type: str, log: Callable[[str], None]) -> Generator[Any, Any, Calibration]:
    """Takes the tip to the 12 positions and fits the camera; returns the calibration or raises ``CalibrationRefused``.

    ``arm`` plans each move (``plan_tag_pose``, ``plan_look``), ``frames`` gives the pictures, ``at()``
    says where the arm was last sent.
    """
    points = dance_points(arm.dance_xy_mm)
    seen: list[tuple[float, float] | None] = []
    size: tuple[int, int] | None = None
    for i, xyz in enumerate(points, start=1):
        start, grip = at()
        yield Move(arm.plan_tag_pose(xyz, start, grip), f"calibration position {i}")
        still_since = clock()
        frame = None
        while clock() - still_since < SETTLE_S + PICTURE_WAIT_S:
            got = frames.newest(not_before=still_since + SETTLE_S)
            if got is not None:
                frame = got
                break
            yield None
        if frame is None:
            raise CalibrationRefused("the camera stopped during the calibration; check it, then type calibrate")
        size = (int(frame.shape[1]), int(frame.shape[0]))
        found = find_tag(frame)
        seen.append(found)
        log(f"calibration position {i} of {len(points)}: tip at {xyz[0]:.0f}, {xyz[1]:.0f}, {xyz[2]:.0f} mm, "
            + (f"tag at {found[0]:.0f}, {found[1]:.0f} px" if found else "tag not seen"))
    start, grip = at()
    yield Move(arm.plan_look(start, grip), "back to look")
    assert size is not None
    return build(points, seen, size, robot_type)
