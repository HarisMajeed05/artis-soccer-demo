"""White pitch markings found in a frame: thin bright structures sitting on grass, also in shade."""
from __future__ import annotations

import cv2
import numpy as np


def grass_mask(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] > 30) & (hsv[..., 0] < 95) & (hsv[..., 1] > 45) & (hsv[..., 2] > 15)).astype(np.uint8)
    return cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def line_mask(frame: np.ndarray, thr: float = 0.22, min_len: int = 22) -> np.ndarray:
    """Full resolution binary mask of the lines. Brightness is compared with the local grass, so shade does not hide them."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = grass_mask(frame)
    lum = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.8)
    op = cv2.morphologyEx(lum, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
    rel = (lum - op) / (op + 12.0)
    on_grass = cv2.blur(grass.astype(np.float32), (31, 31)) > 0.45
    m = ((rel > thr) & (hsv[..., 1] < 120) & on_grass).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        keep[i] = max(w, h) >= min_len and a < 0.6 * w * h + 40      # long and thin, not a blob
    return keep[lab].astype(np.uint8)


def distance_field(mask: np.ndarray, scale: float = 0.5, cap: float = 40.0) -> np.ndarray:
    """Distance (in full resolution pixels) to the nearest line pixel, computed at `scale` for speed."""
    small = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) > 0
    dt = cv2.distanceTransform((~small).astype(np.uint8), cv2.DIST_L2, 3) / scale
    dt = cv2.resize(np.minimum(dt, cap), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
    return dt.astype(np.float32)
