"""Pitch geometry for every frame: pixel <-> pitch metres.

Three things feed this: the keyframe rotations and focal lengths from the bundle adjustment (rotation.py), the camera's
position and the pitch orientation (fitted once to the white lines, stored in config.json), and the neighbour frame
homographies (camera.py) that carry a keyframe model over the few frames in between.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import calib, camera, rotation

LENGTH, WIDTH = 105.0, 68.0
PLAYER_H = 1.77          # median apparent height of the players, measured on this clip


class World:
    def __init__(self, rotation_npz: Path, steps_npz: Path, config: Path):
        rot = np.load(rotation_npz)
        self.key = int(rot["key"])
        self.f = rot["f"]
        self.RK = rotation.rodrigues(rot["rvec"])
        cfg = json.loads(Path(config).read_text())
        v = np.array(cfg["camera"])
        self.Rg = cv2.Rodrigues(v[:3])[0]
        self.C = v[3:6]
        M = camera.chain(np.load(steps_npz)["H"])
        self.n = len(M)
        Minv = np.linalg.inv(M)
        k = np.clip(np.round(np.arange(self.n) / self.key).astype(int), 0, len(self.f) - 1)
        self.k = k
        E = np.column_stack([[1.0, 0, 0], [0, 1.0, 0], -self.C])
        Hk = np.array([calib.K(self.f[j]) @ self.RK[j] @ self.Rg @ E for j in range(len(self.f))])
        kf = np.minimum(k * self.key, self.n - 1)           # frame number of the keyframe each frame leans on
        self.H = np.einsum("nab,nbc,ncd->nad", Minv, M[kf], Hk[k])
        self.H /= self.H[:, 2:3, 2:3]
        self.Hinv = np.linalg.inv(self.H)

    def to_pitch(self, i: int, px: np.ndarray) -> np.ndarray:
        p = np.c_[px, np.ones(len(px))] @ self.Hinv[i].T
        return p[:, :2] / p[:, 2:3]

    def to_image(self, i: int, xy: np.ndarray) -> np.ndarray:
        p = np.c_[xy, np.ones(len(xy))] @ self.H[i].T
        return p[:, :2] / p[:, 2:3]

    def metres_per_pixel(self, i: int, px: np.ndarray) -> np.ndarray:
        """(n, 2) metres on the pitch for a one pixel step right and down at each point: the noise scale of a foot position."""
        a = self.to_pitch(i, px)
        dx = np.linalg.norm(self.to_pitch(i, px + [1.0, 0.0]) - a, axis=1)
        dy = np.linalg.norm(self.to_pitch(i, px + [0.0, 1.0]) - a, axis=1)
        return np.c_[dx, dy]

    def head_height_px(self, i: int, xy: np.ndarray, height: float = PLAYER_H) -> np.ndarray:
        """Pixel height of a person of `height` metres standing at pitch point xy."""
        P = calib.K(self.f[self.k[i]]) @ self.RK[self.k[i]] @ self.Rg
        # the full projection for frame i is P with the same chain correction; use H for the foot and the pole ratio from P
        ground = np.c_[xy, np.zeros(len(xy))] - self.C
        top = np.c_[xy, np.full(len(xy), height)] - self.C
        pg, pt = ground @ P.T, top @ P.T
        return np.abs(pg[:, 1] / pg[:, 2] - pt[:, 1] / pt[:, 2])

    def footprint(self, i: int, margin: int = 0) -> np.ndarray:
        """The part of the pitch plane the frame sees, as 4 pitch points (clipped just below the horizon)."""
        corners = np.array([[margin, 360], [1920 - margin, 360], [1920 - margin, 1080 - margin], [margin, 1080 - margin]], float)
        return self.to_pitch(i, corners)
