"""Look and feel: colours, fonts, anti-aliased panels and cached text for the video overlays."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# colours are BGR for OpenCV
RED = (66, 62, 235)            # team red
BLUE = (255, 160, 40)          # the white team is drawn bright blue so the two teams separate at a glance
RED_DARK = (40, 36, 150)
BLUE_DARK = (170, 95, 15)
GOLD = (40, 196, 255)
INK = (30, 24, 18)             # panel base, a very dark navy
WHITE = (255, 255, 255)
MUTED = (200, 190, 180)
GREEN_DARK = (46, 84, 40)

FONT_DIR = Path("C:/Windows/Fonts")
_REG, _BOLD, _LIGHT = "segoeui.ttf", "segoeuib.ttf", "segoeuil.ttf"


@lru_cache(maxsize=64)
def font(size: int, weight: str = "bold") -> ImageFont.FreeTypeFont:
    name = {"bold": _BOLD, "regular": _REG, "light": _LIGHT}[weight]
    for cand in (FONT_DIR / name, FONT_DIR / "arialbd.ttf", FONT_DIR / "arial.ttf"):
        if cand.exists():
            return ImageFont.truetype(str(cand), size)
    return ImageFont.load_default()


@lru_cache(maxsize=8192)
def _patch(text: str, size: int, weight: str, color: tuple, spacing: float):
    f = font(size, weight)
    if spacing:
        widths = [f.getlength(c) + spacing for c in text]
        w = int(sum(widths)) + 4
    else:
        w = int(f.getlength(text)) + 4
    asc, desc = f.getmetrics()
    h = asc + desc + 4
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rgb = (color[2], color[1], color[0])
    if spacing:
        x = 2.0
        for c, cw in zip(text, widths):
            d.text((x, 2), c, font=f, fill=rgb + (255,))
            x += cw
    else:
        d.text((2, 2), text, font=f, fill=rgb + (255,))
    return np.array(img)


def text_size(text: str, size: int, weight: str = "bold", spacing: float = 0.0) -> tuple[int, int]:
    p = _patch(text, size, weight, (255, 255, 255), spacing)
    return p.shape[1] - 4, p.shape[0] - 4


def put_text(img, text, x, y, size=22, weight="bold", color=WHITE, anchor="l", alpha=1.0, shadow=True, spacing=0.0):
    """Draw text with its left (l), centre (m) or right (r) edge at x and its vertical middle at y."""
    if alpha <= 0.01 or not text:
        return
    p = _patch(text, size, weight, tuple(int(c) for c in color), spacing)
    h, w = p.shape[:2]
    x0 = int(x - (w / 2 if anchor == "m" else w if anchor == "r" else 0))
    y0 = int(y - h / 2)
    _blend_patch(img, p, x0, y0, alpha, shadow)


def _blend_patch(img, p, x0, y0, alpha=1.0, shadow=False):
    H, W = img.shape[:2]
    h, w = p.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(w, W - x0), min(h, H - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    sub = p[sy0:sy1, sx0:sx1]
    roi = img[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1]
    a = sub[..., 3:4].astype(np.float32) / 255.0 * alpha
    if shadow:
        sh = np.zeros_like(a)
        sh[2:, 1:] = a[:-2, :-1] if a.shape[0] > 2 and a.shape[1] > 1 else 0
        roi[:] = (roi * (1 - 0.45 * sh)).astype(np.uint8)
    rgb = sub[..., 2::-1].astype(np.float32)
    roi[:] = (roi * (1 - a) + rgb * a).astype(np.uint8)


def rrect_mask(w: int, h: int, r: int) -> np.ndarray:
    """Anti-aliased rounded rectangle, 0..1, drawn 3x larger and shrunk."""
    k = 3
    m = np.zeros((h * k, w * k), np.uint8)
    rr = r * k
    cv2.rectangle(m, (rr, 0), (w * k - rr, h * k), 255, -1)
    cv2.rectangle(m, (0, rr), (w * k, h * k - rr), 255, -1)
    for cx, cy in ((rr, rr), (w * k - rr, rr), (rr, h * k - rr), (w * k - rr, h * k - rr)):
        cv2.circle(m, (cx, cy), rr, 255, -1, cv2.LINE_AA)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


@lru_cache(maxsize=512)
def _rr(w, h, r):
    return rrect_mask(w, h, r)


def panel(img, x0, y0, x1, y1, color=INK, alpha=0.62, radius=14, border=0.14, shadow=True):
    """Dark translucent rounded panel with a thin light border and a soft shadow."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4 or x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return
    m = _rr(w, h, min(radius, h // 2, w // 2))
    if shadow:
        pad = 14
        big = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
        big[pad:pad + h, pad:pad + w] = m
        big = cv2.GaussianBlur(big, (0, 0), 7)
        gx0, gy0 = x0 - pad, y0 - pad + 6
        sx0, sy0, sx1, sy1 = max(0, gx0), max(0, gy0), min(W, gx0 + big.shape[1]), min(H, gy0 + big.shape[0])
        if sx1 > sx0 and sy1 > sy0:
            roi = img[sy0:sy1, sx0:sx1]
            bb = big[sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0]
            roi[:] = (roi * (1 - 0.35 * bb[..., None])).astype(np.uint8)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    mm = m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0, None]
    roi = img[cy0:cy1, cx0:cx1]
    col = np.array(color, np.float32)
    roi[:] = (roi * (1 - alpha * mm) + col * alpha * mm).astype(np.uint8)
    if border > 0:
        edge = np.clip(mm - cv2.erode(mm, np.ones((3, 3), np.uint8))[..., None] if mm.ndim == 3 else mm, 0, 1)
        e = (mm[..., 0] - cv2.erode(mm[..., 0], np.ones((3, 3), np.uint8)))[..., None]
        roi[:] = (roi * (1 - border * e) + 255 * border * e).astype(np.uint8)


def fill_rrect(img, x0, y0, x1, y1, color, alpha=1.0, radius=6):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    w, h = x1 - x0, y1 - y0
    if w < 2 or h < 2:
        return
    m = _rr(w, h, min(radius, h // 2, w // 2))
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    mm = m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0, None] * alpha
    roi = img[cy0:cy1, cx0:cx1]
    roi[:] = (roi * (1 - mm) + np.array(color, np.float32) * mm).astype(np.uint8)


def ease_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def ease_in_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 3 * t * t - 2 * t ** 3


def ease_back(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    c1 = 1.70158; c3 = c1 + 1
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2


def mix(a, b, t):
    return tuple(int(x * (1 - t) + y * t) for x, y in zip(a, b))


def glow(img, layer, sigma=8, strength=0.9):
    """Add a blurred copy of `layer` (uint8 BGR, black = nothing) to the image: the soft halo around bright shapes."""
    g = cv2.GaussianBlur(layer, (0, 0), sigma)
    img[:] = np.clip(img.astype(np.int16) + (g * strength).astype(np.int16), 0, 255).astype(np.uint8)
