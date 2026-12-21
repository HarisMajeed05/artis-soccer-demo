"""Draw the analytics on the video: ground-plane space control, speed chips, ball trail, tactical minimap, stats bar."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import stats, world as W
from .stats import FPS, GRID, GXX, GYY

RED = (52, 52, 225)            # BGR, the maroon team on screen
WHITE_FILL = (235, 175, 70)    # the white team is filled sky blue so it separates from the lines and the grass
WHITE_DOT = (245, 245, 245)
YELLOW = (0, 215, 255)
TEAM_FILL = [RED, WHITE_FILL]
TEAM_NAME = ["RED", "WHITE"]
FONT = cv2.FONT_HERSHEY_DUPLEX
SS = 4.6                       # minimap pixels per metre


@dataclass
class Scene:
    world: W.World
    P: stats.Players
    ball: np.ndarray             # (n,2) pitch metres, NaN unknown
    ball_measured: np.ndarray    # (n,) bool, a detection supports this frame
    owner: np.ndarray            # (n,) track index or -1
    table: dict
    ctrl_s: np.ndarray           # smoothed space control (n,2)
    area_s: np.ndarray           # smoothed team hull area (n,2)


def smooth_nan(a: np.ndarray, k: int = 31) -> np.ndarray:
    out = np.full_like(a, np.nan)
    h = k // 2
    for i in range(len(a)):
        w = a[max(0, i - h):i + h + 1]
        w = w[~np.isnan(w)]
        if len(w) >= k // 4:
            out[i] = w.mean()
    return out


def make_scene(world, P, ball, ball_measured, owner, table) -> Scene:
    ctrl_s = np.stack([smooth_nan(table["ctrl"][:, t]) for t in (0, 1)], 1)
    area_s = np.stack([smooth_nan(table["shape"][t]["area"]) for t in (0, 1)], 1)
    return Scene(world, P, ball, ball_measured, owner, table, ctrl_s, area_s)


def _pitch_image() -> np.ndarray:
    from . import pitch
    pad = 14
    w, h = int(W.LENGTH * SS) + 2 * pad, int(W.WIDTH * SS) + 2 * pad
    img = np.full((h, w, 3), (36, 92, 40), np.uint8)
    for name, poly in pitch.lines(W.LENGTH, W.WIDTH, parts=("centre", "outline", "boxes")).items():
        pts = np.c_[(poly[:, 0] + W.LENGTH / 2) * SS + pad, (poly[:, 1] + W.WIDTH / 2) * SS + pad].astype(np.int32)
        cv2.polylines(img, [pts], False, (225, 235, 225), 1, cv2.LINE_AA)
    return img


_PITCH = None


def to_map(xy: np.ndarray, pad: int = 14) -> np.ndarray:
    return np.c_[(xy[:, 0] + W.LENGTH / 2) * SS + pad, (xy[:, 1] + W.WIDTH / 2) * SS + pad]


def ground_voronoi(scene: Scene, frame: np.ndarray, i: int, alpha: float = 0.22) -> np.ndarray:
    world, P = scene.world, scene.P
    sel = np.where((P.team >= 0) & ~np.isnan(P.pos[:, i, 0]))[0]
    if len(sel) < 3:
        return frame
    xs = np.arange(2, 1920, 4); ys = np.arange(346, 1080, 4)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.c_[gx.ravel(), gy.ravel()].astype(float)
    xy = world.to_pitch(i, pts)
    on = (np.abs(xy[:, 0]) <= W.LENGTH / 2) & (np.abs(xy[:, 1]) <= W.WIDTH / 2)
    _, nn = cKDTree(P.pos[sel, i]).query(xy)
    lab = P.team[sel][nn].reshape(gx.shape)
    on = on.reshape(gx.shape)
    layer = np.zeros(lab.shape + (3,), np.uint8)
    layer[lab == 0] = RED
    layer[lab == 1] = WHITE_FILL
    big = cv2.resize(layer, (xs.size * 4, ys.size * 4), interpolation=cv2.INTER_NEAREST)
    onb = cv2.resize(on.astype(np.uint8), (xs.size * 4, ys.size * 4), interpolation=cv2.INTER_NEAREST).astype(bool)
    labb = cv2.resize(lab.astype(np.uint8) + 1, (xs.size * 4, ys.size * 4), interpolation=cv2.INTER_NEAREST)
    edge = np.zeros(labb.shape, bool)
    edge[:, 1:] |= labb[:, 1:] != labb[:, :-1]
    edge[1:, :] |= labb[1:, :] != labb[:-1, :]
    y0, x0 = 346 - 2, 2 - 2
    reg = frame[y0:y0 + big.shape[0], x0:x0 + big.shape[1]] if False else None
    H, Wd = big.shape[:2]
    y1 = min(1080, 344 + H); hh = y1 - 344
    roi = frame[344:y1, 0:min(1920, Wd)]
    bg = big[:hh, :roi.shape[1]]; m = onb[:hh, :roi.shape[1]]; e = edge[:hh, :roi.shape[1]] & m
    blend = (roi * (1 - alpha) + bg * alpha).astype(np.uint8)
    roi[m] = blend[m]
    e = cv2.dilate(e.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & m
    roi[e] = (roi[e] * 0.35 + 255 * 0.65).astype(np.uint8)
    return frame


def _chip(img, text, org, fill, scale=0.5, taken=None):
    """Draw a label above `org`; if it would cover a label already drawn, move it up once, else skip it."""
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    w, h = tw + 10, th + 8
    x = int(org[0] - tw / 2 - 5)
    for shift in (0, h + 3):
        y = int(org[1] - th - 6) - shift
        box = (x, y, x + w, y + h)
        if taken is None or not any(box[0] < t[2] and box[2] > t[0] and box[1] < t[3] and box[3] > t[1] for t in taken):
            break
    else:
        return False
    if taken is not None:
        taken.append(box)
    cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x + 5, y + th + 3), FONT, scale, (255, 255, 255) if fill != WHITE_FILL else (30, 30, 30), 1, cv2.LINE_AA)
    return True


def draw_players(scene: Scene, frame: np.ndarray, i: int):
    world, P = scene.world, scene.P
    vis = np.where(~np.isnan(P.pos[:, i, 0]))[0]
    if not len(vis):
        return
    xy = P.pos[vis, i]
    px = world.to_image(i, xy)
    hpx = world.head_height_px(i, xy)
    order = np.argsort(px[:, 1])
    chips = []
    for o in order:
        m = vis[o]
        x, y = px[o]; h = hpx[o]
        if not (-30 < x < 1950 and 330 < y < 1110):
            continue
        team = P.team[m]
        if P.role[m] == 2:                                              # referee
            cv2.ellipse(frame, (int(x), int(y)), (int(h * 0.26) + 2, int(h * 0.08) + 1), 0, 0, 360, YELLOW, 2, cv2.LINE_AA)
            continue
        if team < 0:
            continue
        col = TEAM_FILL[team]
        r = int(P.role[m] in (3, 4))
        has = scene.owner[i] == m
        cv2.ellipse(frame, (int(x), int(y)), (int(h * 0.30) + 2, int(h * 0.095) + 1), 0, 0, 360, (255, 255, 255) if has else col, 3 if has else 2, cv2.LINE_AA)
        cv2.ellipse(frame, (int(x), int(y)), (int(h * 0.30) + 2, int(h * 0.095) + 1), 0, 0, 360, col, 1, cv2.LINE_AA)
        sp = P.speed[m, i]
        if h >= 20 and not np.isnan(sp):
            label = f"{sp * 3.6:.0f} km/h" if h < 70 else f"#{P.ids[m] % 1000}  {sp * 3.6:.1f} km/h"
            chips.append((h, x, y, ("GK " if r else "") + label, col, float(np.clip(h / 120, 0.38, 0.6))))
        if has:
            cv2.fillPoly(frame, [np.array([[x - 7, y - h - 34], [x + 7, y - h - 34], [x, y - h - 22]], np.int32)], (255, 255, 255), cv2.LINE_AA)
    taken = []
    for h, x, y, label, col, scale in sorted(chips, key=lambda c: -c[0]):
        _chip(frame, label, (x, y - h - 4), col, scale=scale, taken=taken)


def draw_ball(scene: Scene, frame: np.ndarray, i: int):
    world = scene.world
    if np.isnan(scene.ball[i, 0]):
        return
    cur = world.to_image(i, scene.ball[i:i + 1])[0]
    trail = []
    for k in range(max(0, i - 24), i + 1):
        if not np.isnan(scene.ball[k, 0]):
            trail.append(world.to_image(i, scene.ball[k:k + 1])[0])
    for a, b, k in zip(trail[:-1], trail[1:], range(len(trail))):
        if np.hypot(*(a - b)) < 250:
            c = (int(40 + 215 * k / len(trail)),) * 0
            cv2.line(frame, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, int(120 + 135 * k / len(trail)), 255), 2, cv2.LINE_AA)
    col = (0, 215, 255) if scene.ball_measured[i] else (0, 150, 190)
    cv2.circle(frame, (int(cur[0]), int(cur[1])), 12, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(frame, (int(cur[0]), int(cur[1])), 12, col, 2, cv2.LINE_AA)


def draw_minimap(scene: Scene, i: int) -> np.ndarray:
    global _PITCH
    if _PITCH is None:
        _PITCH = _pitch_image()
    P, world = scene.P, scene.world
    img = _PITCH.copy()
    pad = 14
    lab, sel = stats.voronoi(P, i)
    vm = stats.view_mask(world, i)
    if len(sel) >= 4:
        layer = np.zeros(lab.shape + (3,), np.uint8)
        layer[lab == 0] = RED; layer[lab == 1] = WHITE_FILL
        big = cv2.resize(layer, (int(W.LENGTH * SS), int(W.WIDTH * SS)), interpolation=cv2.INTER_NEAREST)
        vb = cv2.resize(vm.astype(np.uint8), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        roi = img[pad:pad + big.shape[0], pad:pad + big.shape[1]]
        mix = (roi * 0.35 + big * 0.65).astype(np.uint8)
        dim = (roi * 0.8 + big * 0.2).astype(np.uint8)
        roi[vb] = mix[vb]; roi[~vb] = dim[~vb]
        lb = cv2.resize(lab.astype(np.uint8) + 1, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST)
        e = np.zeros(lb.shape, bool); e[:, 1:] |= lb[:, 1:] != lb[:, :-1]; e[1:, :] |= lb[1:, :] != lb[:-1, :]
        roi[e & vb] = (roi[e & vb] * 0.4 + 255 * 0.6).astype(np.uint8)
        # redraw the pitch lines over the colours
        base = _PITCH[pad:pad + big.shape[0], pad:pad + big.shape[1]]
        lines = (base[..., 0] > 200) & (base[..., 1] > 200)
        roi[lines] = (roi[lines] * 0.4 + np.array([235, 240, 235]) * 0.6).astype(np.uint8)
    # camera footprint: outline of what the picture shows
    vb2 = cv2.resize(vm.astype(np.uint8), (int(W.LENGTH * SS), int(W.WIDTH * SS)), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(vb2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        cv2.polylines(img, [c + pad], True, (255, 255, 255), 1, cv2.LINE_AA)
    # trail of the ball
    tr = [scene.ball[k] for k in range(max(0, i - 40), i + 1) if not np.isnan(scene.ball[k, 0])]
    if len(tr) > 1:
        pts = to_map(np.array(tr)).astype(np.int32)
        cv2.polylines(img, [pts], False, (0, 200, 255), 2, cv2.LINE_AA)
    for m in np.where(~np.isnan(P.pos[:, i, 0]))[0]:
        x, y = to_map(P.pos[m, i][None])[0]
        if P.role[m] == 2:
            cv2.circle(img, (int(x), int(y)), 3, YELLOW, -1, cv2.LINE_AA); continue
        if P.team[m] < 0:
            continue
        col = TEAM_FILL[P.team[m]]
        keeper = P.role[m] in (3, 4)
        if keeper:
            cv2.rectangle(img, (int(x) - 5, int(y) - 5), (int(x) + 5, int(y) + 5), col, -1)
            cv2.rectangle(img, (int(x) - 5, int(y) - 5), (int(x) + 5, int(y) + 5), (255, 255, 255), 1)
        else:
            cv2.circle(img, (int(x), int(y)), 6, col if P.team[m] == 0 else (250, 250, 250), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255) if P.team[m] == 0 else (110, 70, 20), 1, cv2.LINE_AA)
        if scene.owner[i] == m:
            cv2.circle(img, (int(x), int(y)), 10, (0, 255, 255), 2, cv2.LINE_AA)
    if not np.isnan(scene.ball[i, 0]):
        x, y = to_map(scene.ball[i][None])[0]
        cv2.circle(img, (int(x), int(y)), 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 4, (0, 220, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (255, 255, 255), 1)
    return img


def _bar(img, x, y, w, h, frac_red, label_l, label_r):
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE_FILL, -1)
    if not np.isnan(frac_red):
        cv2.rectangle(img, (x, y), (x + int(w * frac_red), y + h), RED, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 1)
    cv2.putText(img, label_l, (x + 6, y + h - 6), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(label_r, FONT, 0.5, 1)
    cv2.putText(img, label_r, (x + w - tw - 6, y + h - 6), FONT, 0.5, (20, 20, 20), 1, cv2.LINE_AA)


def draw_bar(scene: Scene, frame: np.ndarray, i: int):
    t = scene.table
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (1920, 92), (18, 18, 18), -1)
    cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)
    sec = i / FPS
    cv2.putText(frame, "MATCH ANALYTICS", (24, 34), FONT, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{int(sec // 60):02d}:{sec % 60:04.1f}", (24, 70), FONT, 0.75, (0, 215, 255), 1, cv2.LINE_AA)
    # possession (cumulative)
    pr, pw = t["poss"][i]
    tot = pr + pw
    fr = pr / tot if tot > 0 else np.nan
    cv2.putText(frame, "POSSESSION", (290, 26), FONT, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    _bar(frame, 290, 36, 330, 34, fr, "" if np.isnan(fr) else f"{fr * 100:.0f}%", "" if np.isnan(fr) else f"{(1 - fr) * 100:.0f}%")
    # space control now
    c = scene.ctrl_s[i]
    cv2.putText(frame, "SPACE CONTROL (in view)", (650, 26), FONT, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    _bar(frame, 650, 36, 330, 34, c[0] / (c[0] + c[1]) if not np.isnan(c[0]) else np.nan,
         "" if np.isnan(c[0]) else f"{c[0] * 100:.0f}%", "" if np.isnan(c[1]) else f"{c[1] * 100:.0f}%")
    # team spacing
    a = scene.area_s[i]
    cv2.putText(frame, "TEAM SPACING m2", (1010, 26), FONT, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(frame, "--" if np.isnan(a[0]) else f"{a[0]:.0f}", (1010, 66), FONT, 0.9, (110, 110, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "--" if np.isnan(a[1]) else f"{a[1]:.0f}", (1115, 66), FONT, 0.9, (255, 200, 110), 1, cv2.LINE_AA)
    # distance
    d = t["dist"][i] / 1000
    cv2.putText(frame, "DISTANCE km (tracked)", (1240, 26), FONT, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{d[0]:.2f}", (1240, 66), FONT, 0.9, (110, 110, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{d[1]:.2f}", (1345, 66), FONT, 0.9, (255, 200, 110), 1, cv2.LINE_AA)
    # ball and passes
    bs = t["bspeed"][i]
    cv2.putText(frame, "BALL km/h", (1480, 26), FONT, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(frame, "--" if np.isnan(bs) else f"{bs * 3.6:.0f}", (1480, 66), FONT, 0.9, (0, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "PASSES", (1640, 26), FONT, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    ps = t["passes"][i]
    cv2.putText(frame, f"{ps[0]}", (1640, 66), FONT, 0.9, (110, 110, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{ps[1]}", (1720, 66), FONT, 0.9, (255, 200, 110), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (1790, 30), (1806, 46), RED, -1); cv2.putText(frame, "RED", (1814, 45), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (1790, 56), (1806, 72), WHITE_FILL, -1); cv2.putText(frame, "WHITE", (1814, 71), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_frame(scene: Scene, frame: np.ndarray, i: int) -> np.ndarray:
    ground_voronoi(scene, frame, i)
    draw_players(scene, frame, i)
    draw_ball(scene, frame, i)
    mm = draw_minimap(scene, i)
    h, w = mm.shape[:2]
    frame[1080 - h - 18:1080 - 18, 18:18 + w] = mm
    draw_bar(scene, frame, i)
    return frame


def render(scene: Scene, video: Path, out: Path, start: int = 0, end: int | None = None, log=print):
    cap = cv2.VideoCapture(str(video))
    n = scene.world.n
    end = n if end is None else min(end, n)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", "30000/1001", "-i", "-",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    import time
    t0 = time.time()
    for i in range(start, end):
        ok, f = cap.read()
        if not ok:
            break
        p.stdin.write(draw_frame(scene, f, i).tobytes())
        if (i - start) % 300 == 0:
            log(f"  rendered {i - start}/{end - start} frames, {time.time() - t0:.0f}s")
    p.stdin.close(); p.wait()
