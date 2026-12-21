"""Pitch markings in metres. Origin is the centre spot, X runs along the pitch (towards the right goal as the camera sees
it), Y runs across it (towards the far touchline), Z is up.

Only the size of the pitch (LENGTH, WIDTH) is a guess. Circle, boxes and goal use the standard law of the game sizes, and
the calibration checks that they fit what the video shows.
"""
from __future__ import annotations

import numpy as np

CIRCLE_R = 9.15
PEN_DEPTH, PEN_WIDTH = 16.5, 40.32
GOAL_AREA_DEPTH, GOAL_AREA_WIDTH = 5.5, 18.32
PEN_SPOT = 11.0
GOAL_WIDTH = 7.32


def _arc(cx, cy, r, a0, a1, n=90):
    a = np.linspace(np.radians(a0), np.radians(a1), n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def lines(length: float = 105.0, width: float = 68.0, parts=("centre", "outline", "boxes")) -> dict[str, np.ndarray]:
    """Polylines of the markings, each an (n, 2) array of pitch metres."""
    hl, hw = length / 2, width / 2
    out: dict[str, np.ndarray] = {}
    if "centre" in parts:
        out["halfway"] = np.array([[0.0, -hw], [0.0, hw]])
        out["circle"] = _arc(0, 0, CIRCLE_R, 0, 360, 180)
    if "outline" in parts:
        out["near_touch"] = np.array([[-hl, -hw], [hl, -hw]])
        out["far_touch"] = np.array([[-hl, hw], [hl, hw]])
        out["left_goal_line"] = np.array([[-hl, -hw], [-hl, hw]])
        out["right_goal_line"] = np.array([[hl, -hw], [hl, hw]])
    if "boxes" in parts:
        for s, name in ((-1, "left"), (1, "right")):
            gx = s * hl
            px = s * (hl - PEN_DEPTH)
            gax = s * (hl - GOAL_AREA_DEPTH)
            out[f"{name}_pen"] = np.array([[gx, -PEN_WIDTH / 2], [px, -PEN_WIDTH / 2], [px, PEN_WIDTH / 2], [gx, PEN_WIDTH / 2]])
            out[f"{name}_goal_area"] = np.array([[gx, -GOAL_AREA_WIDTH / 2], [gax, -GOAL_AREA_WIDTH / 2],
                                                 [gax, GOAL_AREA_WIDTH / 2], [gx, GOAL_AREA_WIDTH / 2]])
            spot = s * (hl - PEN_SPOT)
            dx = PEN_DEPTH - PEN_SPOT                      # the arc only exists outside the penalty area
            half = np.degrees(np.arccos(dx / CIRCLE_R))
            a = _arc(spot, 0, CIRCLE_R, -half, half, 60) if s == -1 else _arc(spot, 0, CIRCLE_R, 180 - half, 180 + half, 60)
            if s == -1:
                a = _arc(spot, 0, CIRCLE_R, -half, half, 60)
            out[f"{name}_arc"] = a
    return out


def sample(polyline: np.ndarray, step: float = 0.5) -> np.ndarray:
    """Points every `step` metres along a polyline."""
    pts = [polyline[0]]
    for a, b in zip(polyline[:-1], polyline[1:]):
        d = np.linalg.norm(b - a)
        n = max(1, int(np.ceil(d / step)))
        pts.extend(a + (b - a) * (i / n) for i in range(1, n + 1))
    return np.array(pts)


def template_points(length: float = 105.0, width: float = 68.0, parts=("centre",), step: float = 0.4) -> dict[str, np.ndarray]:
    return {k: sample(v, step) for k, v in lines(length, width, parts).items()}
