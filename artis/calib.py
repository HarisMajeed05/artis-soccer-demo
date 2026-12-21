"""Pinhole model of a camera that sits still and only pans, tilts, rolls and zooms (a Veo virtual camera).

World: X along the pitch, Y across it, Z up, metres, origin at the centre spot. Camera: position C (the same for every
frame), and per frame a pan, tilt, roll and focal length f in pixels. The principal point is the frame centre.
"""
from __future__ import annotations

import cv2
import numpy as np

W, H = 1920, 1080
CX, CY = W / 2, H / 2


def rotation(pan: float, tilt: float, roll: float) -> np.ndarray:
    """World to camera rotation. pan 0 / tilt 0 looks along +Y, pan > 0 turns towards +X, tilt > 0 looks down."""
    fwd = np.array([np.sin(pan) * np.cos(tilt), np.cos(pan) * np.cos(tilt), -np.sin(tilt)])
    right = np.array([np.cos(pan), -np.sin(pan), 0.0])
    down = np.cross(fwd, right)
    c, s = np.cos(roll), np.sin(roll)
    right, down = c * right + s * down, -s * right + c * down
    return np.stack([right, down, fwd])


def K(f: float) -> np.ndarray:
    return np.array([[f, 0, CX], [0, f, CY], [0, 0, 1.0]])


def pitch_to_image(f: float, pan: float, tilt: float, roll: float, C) -> np.ndarray:
    """3x3 homography from pitch (X, Y, 1) to pixels, for points on the ground."""
    R = rotation(pan, tilt, roll)
    return K(f) @ R @ np.column_stack([[1.0, 0, 0], [0, 1.0, 0], -np.asarray(C, float)])


def project(Hm: np.ndarray, xy: np.ndarray):
    """Pixels of pitch points and a flag for points in front of the camera."""
    p = np.c_[xy, np.ones(len(xy))] @ Hm.T
    ok = p[:, 2] > 1e-6
    q = p[:, :2] / np.where(ok, p[:, 2], 1.0)[:, None]
    return q, ok


def image_to_pitch(Hm: np.ndarray, px: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(Hm)
    p = np.c_[px, np.ones(len(px))] @ inv.T
    return p[:, :2] / p[:, 2:3]


def sample_field(field: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Bilinear lookup of a distance field at pixel positions (outside the image counts as far, 40)."""
    x, y = q[:, 0], q[:, 1]
    inside = (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1)
    out = np.full(len(q), np.nan, np.float32)
    if inside.any():
        out[inside] = cv2.remap(field, x[inside].astype(np.float32).reshape(-1, 1),
                                y[inside].astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR).ravel()
    return out
