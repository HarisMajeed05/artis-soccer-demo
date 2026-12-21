"""Draw the analytics on the video: soft space control on the grass, player rings and speed pills, ball trail,
tactical minimap, scoreboard and stat cards, event toasts."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import stats, world as W
from . import style as S
from .stats import FPS, GXX

RED, BLUE, GOLD = S.RED, S.BLUE, S.GOLD
TEAM = [RED, BLUE]
TEAM_NAME = ["RED", "WHITE"]
SS = 3.4                                  # minimap pixels per metre
PAD = 9
SPRINT_KMH = stats.SPRINT * 3.6
TOAST_S = 2.4


@dataclass
class Scene:
    world: W.World
    P: stats.Players
    ball: np.ndarray
    ball_measured: np.ndarray
    owner: np.ndarray
    table: dict
    ctrl_s: np.ndarray
    area_s: np.ndarray
    top_kmh: np.ndarray                  # best speed so far (km/h) and the team that holds it
    top_team: np.ndarray
    toasts: list = field(default_factory=list)   # (frame, kind, title, sub, team)
    events: list = field(default_factory=list)


def smooth_nan(a: np.ndarray, k: int = 31) -> np.ndarray:
    out = np.full_like(a, np.nan)
    h = k // 2
    for i in range(len(a)):
        w = a[max(0, i - h):i + h + 1]
        w = w[~np.isnan(w)]
        if len(w) >= k // 4:
            out[i] = w.mean()
    return out


def make_scene(world, P, ball, ball_measured, owner, table, events=None) -> Scene:
    n = P.n
    ctrl_s = np.stack([smooth_nan(table["ctrl"][:, t]) for t in (0, 1)], 1)
    area_s = np.stack([smooth_nan(table["shape"][t]["area"]) for t in (0, 1)], 1)
    sp = np.nan_to_num(P.speed, nan=0.0) * 3.6
    sp[P.team < 0] = 0
    best_i = sp.argmax(0)
    best = sp[best_i, np.arange(n)]
    top = np.maximum.accumulate(best)
    top_team = np.zeros(n, int)
    cur = 0
    for i in range(n):
        if best[i] >= top[i] - 1e-9:
            cur = max(P.team[best_i[i]], 0)
        top_team[i] = cur
    toasts = []
    for e in (events or []):
        if e["type"] == "pass":
            toasts.append((e["end"], "pass", "PASS", f"{e['dist']:.0f} m", e["team"]))
        elif e["type"] == "turnover":
            toasts.append((e["end"], "turn", "BALL WON", TEAM_NAME[e["team"]].title(), e["team"]))
    for m in range(len(P.pos)):
        if P.team[m] < 0 or P.role[m] in (3, 4):
            continue
        v = sp[m] / 3.6
        for a, b in stats.runs(v > stats.SPRINT, int(FPS)):
            toasts.append((a, "sprint", "SPRINT", f"{sp[m, a:b].max():.0f} km/h", int(P.team[m])))
    toasts.sort()
    kept, last = [], {}
    for t in toasts:                                  # no two toasts of one kind within 3 s
        if t[0] - last.get(t[1], -999) < 3 * FPS:
            continue
        last[t[1]] = t[0]
        kept.append(t)
    return Scene(world, P, ball, ball_measured, owner, table, ctrl_s, area_s, top, top_team, kept, events or [])


# ------------------------------------------------------------------ ground

def _team_idx(P, i):
    red = np.where((P.team == 0) & ~np.isnan(P.pos[:, i, 0]))[0]
    wht = np.where((P.team == 1) & ~np.isnan(P.pos[:, i, 0]))[0]
    return red, wht


def ground_overlay(scene: Scene, frame: np.ndarray, i: int, strength: float = 1.0):
    """Soft tint of the grass by who is closest, fading where no player is near; a thin line where the control changes."""
    world, P = scene.world, scene.P
    red, wht = _team_idx(P, i)
    if len(red) < 1 or len(wht) < 1 or len(red) + len(wht) < 4:
        return
    st = 6
    xs = np.arange(0, 1920, st); ys = np.arange(348, 1080, st)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.c_[gx.ravel(), gy.ravel()].astype(float)
    xy = world.to_pitch(i, pts)
    dR = cKDTree(P.pos[red, i]).query(xy)[0]
    dW = cKDTree(P.pos[wht, i]).query(xy)[0]
    on = ((np.abs(xy[:, 0]) <= W.LENGTH / 2) & (np.abs(xy[:, 1]) <= W.WIDTH / 2)).reshape(gx.shape).astype(np.float32)
    s = ((dW - dR) / (dW + dR + 1e-6)).reshape(gx.shape).astype(np.float32)
    dmin = np.minimum(dR, dW).reshape(gx.shape).astype(np.float32)
    wR = 1 / (1 + np.exp(-s * 6.0))
    a = 0.28 * np.clip(1 - (dmin - 3) / 20, 0.0, 1.0) * on * strength
    h, w = s.shape
    up = (w * st, h * st)
    wR_u = cv2.resize(wR, up, interpolation=cv2.INTER_LINEAR)
    a_u = cv2.GaussianBlur(cv2.resize(a, up, interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    roi = frame[348:348 + up[1], :up[0]]
    col = wR_u[..., None] * np.array(RED, np.float32) + (1 - wR_u[..., None]) * np.array(BLUE, np.float32)
    roi[:] = (roi * (1 - a_u[..., None]) + col * a_u[..., None]).astype(np.uint8)
    gy_, gx_ = np.gradient(s, st)
    d_px = np.abs(s) / (np.hypot(gx_, gy_) + 1e-6)                      # distance to the control boundary in pixels
    d_up = cv2.resize(d_px.astype(np.float32), up, interpolation=cv2.INTER_LINEAR)
    gate = np.clip(cv2.resize((on * np.clip(1 - (dmin - 2) / 9, 0, 1) * strength).astype(np.float32), up, interpolation=cv2.INTER_LINEAR), 0, 1)
    la = np.clip(1.6 - d_up / 1.6, 0, 1) * gate * 0.75
    roi[:] = (roi * (1 - la[..., None]) + 255 * la[..., None]).astype(np.uint8)


# ------------------------------------------------------------------ players and ball

def _pill(frame, text, size, cx, bottom, team_col, taken, gold=False):
    tw, th = S.text_size(text, size)
    w, h = tw + 22, size + 12
    x0 = int(cx - w / 2)
    box = None
    for shift in (0, h + 4, 2 * (h + 4)):
        y0 = int(bottom - h) - shift
        b = (x0, y0, x0 + w, y0 + h)
        if not any(b[0] < t[2] + 2 and b[2] > t[0] - 2 and b[1] < t[3] + 1 and b[3] > t[1] - 1 for t in taken):
            box = b
            break
    if box is None:
        return None
    taken.append(box)
    x0, y0, x1, y1 = box
    if gold:
        S.fill_rrect(frame, x0, y0, x1, y1, GOLD, 0.95, 8)
        S.put_text(frame, text, cx + 3, y0 + h / 2, size, "bold", (20, 20, 20), "m", shadow=False)
    else:
        S.fill_rrect(frame, x0, y0, x1, y1, S.INK, 0.80, 8)
        S.fill_rrect(frame, x0, y0 + 3, x0 + 5, y1 - 3, team_col, 1.0, 2)
        S.put_text(frame, text, cx + 3, y0 + h / 2, size, "bold", S.WHITE, "m", shadow=False)
    return box


def draw_players(scene: Scene, frame: np.ndarray, i: int):
    world, P = scene.world, scene.P
    vis = np.where(~np.isnan(P.pos[:, i, 0]))[0]
    if not len(vis):
        return
    xy = P.pos[vis, i]
    px = world.to_image(i, xy)
    hpx = world.head_height_px(i, xy)
    ok = (px[:, 0] > -30) & (px[:, 0] < 1950) & (px[:, 1] > 340) & (px[:, 1] < 1110)
    vis, px, hpx = vis[ok], px[ok], hpx[ok]
    tint = np.zeros_like(frame[340:])
    ring = []
    for o in np.argsort(px[:, 1]):
        m = vis[o]
        x, y = px[o]; h = hpx[o]
        team = P.team[m]
        a, b = int(h * 0.30) + 3, int(h * 0.10) + 2
        if P.role[m] == 2:
            ring.append((x, y, a, b, GOLD, 2, False))
            continue
        if team < 0:
            continue
        col = TEAM[team]
        cv2.ellipse(tint, (int(x), int(y) - 340), (a + 4, b + 3), 0, 0, 360, col, -1, cv2.LINE_AA)
        ring.append((x, y, a, b, col, 3 if h > 40 else 2, scene.owner[i] == m))
    tint = cv2.GaussianBlur(tint, (0, 0), 3)
    frame[340:] = np.clip(frame[340:].astype(np.int16) + (tint * 0.55).astype(np.int16), 0, 255).astype(np.uint8)
    for x, y, a, b, col, th, has in ring:
        cv2.ellipse(frame, (int(x), int(y)), (a, b), 0, 0, 360, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.ellipse(frame, (int(x), int(y)), (a, b), 0, 0, 360, col, th, cv2.LINE_AA)
        if has:
            pulse = 3 + 3 * np.sin(i / 4.0)
            cv2.ellipse(frame, (int(x), int(y)), (int(a + 6 + pulse), int(b + 3 + pulse / 2)), 0, 0, 360, (255, 255, 255), 2, cv2.LINE_AA)
    taken = []
    for o in np.argsort(-hpx):                 # the nearest (largest) players claim their label space first
        m = vis[o]
        x, y = px[o]; h = hpx[o]
        team = P.team[m]
        if team < 0 or h < 26 or np.isnan(P.speed[m, i]):
            continue
        kmh = P.speed[m, i] * 3.6
        size = int(np.clip(h * 0.17, 12, 21))
        txt = f"{kmh:.1f} km/h" if h >= 80 else f"{kmh:.0f} km/h"
        if P.role[m] in (3, 4):
            txt = "GK  " + txt
        box = _pill(frame, txt, size, x, y - h - 6, TEAM[team], taken, gold=kmh >= SPRINT_KMH)
        if box is not None:
            if y - h + 4 - box[3] < 40:
                cv2.line(frame, (int(x), box[3]), (int(x), int(y - h + 4)), TEAM[team], 1, cv2.LINE_AA)
            if scene.owner[i] == m:
                cx, cy = int(x), int(box[1] - 12 + 4 * np.sin(i / 5.0))
                tri = np.array([[cx - 8, cy - 8], [cx + 8, cy - 8], [cx, cy + 5]], np.int32)
                cv2.fillPoly(frame, [tri], (255, 255, 255), cv2.LINE_AA)
                cv2.polylines(frame, [tri], True, TEAM[team], 2, cv2.LINE_AA)


def draw_ball(scene: Scene, frame: np.ndarray, i: int):
    world = scene.world
    if np.isnan(scene.ball[i, 0]):
        return
    cur = world.to_image(i, scene.ball[i:i + 1])[0]
    pts = [world.to_image(i, scene.ball[k:k + 1])[0] for k in range(max(0, i - 22), i + 1) if not np.isnan(scene.ball[k, 0])]
    lay = np.zeros_like(frame)
    n = len(pts)
    for k in range(n - 1):
        a, b = pts[k], pts[k + 1]
        if np.hypot(*(a - b)) > 260:
            continue
        t = (k + 1) / n
        cv2.line(lay, tuple(int(v) for v in a), tuple(int(v) for v in b), (int(40 + 60 * t), int(150 + 80 * t), 255), int(1 + 4 * t), cv2.LINE_AA)
    g = cv2.GaussianBlur(lay, (0, 0), 5)
    frame[:] = np.clip(frame.astype(np.int16) + (g * 1.1).astype(np.int16) + (lay * 0.85).astype(np.int16), 0, 255).astype(np.uint8)
    c = (int(cur[0]), int(cur[1]))
    pulse = 2 + 2 * np.sin(i / 3.0)
    cv2.circle(frame, c, int(15 + pulse), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(frame, c, int(15 + pulse), GOLD if scene.ball_measured[i] else (60, 140, 190), 2, cv2.LINE_AA)
    cv2.circle(frame, c, 5, (255, 255, 255), -1, cv2.LINE_AA)


# ------------------------------------------------------------------ minimap

_BASE = None


def _base_pitch() -> np.ndarray:
    from . import pitch
    w, h = int(W.LENGTH * SS) + 2 * PAD, int(W.WIDTH * SS) + 2 * PAD
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (34, 74, 36)
    bw = W.LENGTH * SS / 10
    for k in range(1, 10, 2):
        img[PAD:h - PAD, int(PAD + k * bw):int(PAD + (k + 1) * bw)] = (40, 84, 42)
    for poly in pitch.lines(W.LENGTH, W.WIDTH, parts=("centre", "outline", "boxes")).values():
        cv2.polylines(img, [to_map(poly).astype(np.int32)], False, (225, 235, 225), 1, cv2.LINE_AA)
    return img


def to_map(xy: np.ndarray) -> np.ndarray:
    return np.c_[(xy[:, 0] + W.LENGTH / 2) * SS + PAD, (xy[:, 1] + W.WIDTH / 2) * SS + PAD]


def minimap(scene: Scene, i: int) -> np.ndarray:
    global _BASE
    if _BASE is None:
        _BASE = _base_pitch()
    P, world = scene.P, scene.world
    img = _BASE.copy()
    mw, mh = int(W.LENGTH * SS), int(W.WIDTH * SS)
    vm = stats.view_mask(world, i).astype(np.float32)
    vm_u = cv2.GaussianBlur(cv2.resize(vm, (mw, mh), interpolation=cv2.INTER_LINEAR), (0, 0), 2)
    red, wht = _team_idx(P, i)
    roi = img[PAD:PAD + mh, PAD:PAD + mw]
    if len(red) and len(wht) and len(red) + len(wht) >= 4:
        dR = cKDTree(P.pos[red, i]).query(stats.GRIDPTS)[0].reshape(GXX.shape)
        dW = cKDTree(P.pos[wht, i]).query(stats.GRIDPTS)[0].reshape(GXX.shape)
        s = ((dW - dR) / (dW + dR + 1e-6)).astype(np.float32)
        s_u = cv2.resize(s, (mw, mh), interpolation=cv2.INTER_CUBIC)
        d_u = cv2.resize(np.minimum(dR, dW).astype(np.float32), (mw, mh), interpolation=cv2.INTER_LINEAR)
        wR = 1 / (1 + np.exp(-s_u * 6.0))
        alpha = (0.18 + 0.50 * vm_u) * np.clip(1 - (d_u - 3) / 26, 0.25, 1.0)
        col = wR[..., None] * np.array(RED, np.float32) + (1 - wR[..., None]) * np.array(BLUE, np.float32)
        roi[:] = (roi * (1 - alpha[..., None]) + col * alpha[..., None]).astype(np.uint8)
        gy_, gx_ = np.gradient(s_u)
        d_line = np.abs(s_u) / (np.hypot(gx_, gy_) + 1e-6)
        la = np.clip(1.5 - d_line / 1.2, 0, 1) * (0.25 + 0.6 * vm_u) * np.clip(1 - (d_u - 2) / 10, 0, 1)
        roi[:] = (roi * (1 - la[..., None]) + 255 * la[..., None]).astype(np.uint8)
    roi[:] = (roi * (0.72 + 0.28 * vm_u[..., None])).astype(np.uint8)          # dim what the camera does not see
    cs, _ = cv2.findContours((vm_u > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        cv2.polylines(roi, [c], True, (255, 255, 255), 1, cv2.LINE_AA)
    j = max(0, i - 12)                                                          # tails: the last 0.4 s of movement
    for m in np.where(~np.isnan(P.pos[:, i, 0]) & ~np.isnan(P.pos[:, j, 0]))[0]:
        if P.team[m] < 0:
            continue
        a, b = to_map(P.pos[m, [j, i]]) - PAD
        cv2.line(roi, tuple(int(v) for v in a), tuple(int(v) for v in b), TEAM[P.team[m]], 2, cv2.LINE_AA)
    tr = [scene.ball[k] for k in range(max(0, i - 45), i + 1) if not np.isnan(scene.ball[k, 0])]
    if len(tr) > 1:
        cv2.polylines(roi, [(to_map(np.array(tr)) - PAD).astype(np.int32)], False, GOLD, 2, cv2.LINE_AA)
    for m in np.where(~np.isnan(P.pos[:, i, 0]))[0]:
        c = tuple(int(v) for v in (to_map(P.pos[m, i][None])[0] - PAD))
        if P.role[m] == 2:
            cv2.circle(roi, c, 3, GOLD, -1, cv2.LINE_AA)
            continue
        if P.team[m] < 0:
            continue
        col = TEAM[P.team[m]]
        if P.role[m] in (3, 4):
            cv2.rectangle(roi, (c[0] - 5, c[1] - 5), (c[0] + 5, c[1] + 5), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.rectangle(roi, (c[0] - 3, c[1] - 3), (c[0] + 3, c[1] + 3), col, -1, cv2.LINE_AA)
        else:
            cv2.circle(roi, c, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(roi, c, 4, col, -1, cv2.LINE_AA)
        if scene.owner[i] == m:
            cv2.circle(roi, c, int(8 + 2 * np.sin(i / 4)), GOLD, 2, cv2.LINE_AA)
    if not np.isnan(scene.ball[i, 0]):
        c = tuple(int(v) for v in (to_map(scene.ball[i][None])[0] - PAD))
        cv2.circle(roi, c, 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(roi, c, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(roi, c, 3, GOLD, -1, cv2.LINE_AA)
    return img


def draw_minimap(scene: Scene, frame: np.ndarray, i: int, dx: int = 0):
    """Top right, under the top-speed card; slides in from the right edge."""
    mm = minimap(scene, i)
    h, w = mm.shape[:2]
    x0 = 1920 - 24 - w + dx
    top = 104
    S.panel(frame, x0 - 10, top - 4, x0 + w + 10, top + 34 + h + 10, S.INK, 0.93, 18)
    S.put_text(frame, "TACTICAL VIEW", x0 + 4, top + 16, 13, "bold", (230, 225, 220), "l", spacing=2.0, shadow=False)
    S.fill_rrect(frame, x0 + w - 142, top + 10, x0 + w - 132, top + 20, RED, 1.0, 3)
    S.put_text(frame, "RED", x0 + w - 126, top + 15, 12, "bold", S.WHITE, "l", shadow=False)
    S.fill_rrect(frame, x0 + w - 84, top + 10, x0 + w - 74, top + 20, BLUE, 1.0, 3)
    S.put_text(frame, "WHITE", x0 + w - 68, top + 15, 12, "bold", S.WHITE, "l", shadow=False)
    ys0 = top + 30
    m = S.rrect_mask(w, h, 9)[..., None]
    cx0, cx1 = max(x0, 0), min(x0 + w, 1920)
    if cx1 > cx0:
        roi = frame[ys0:ys0 + h, cx0:cx1]
        mk, mi = m[:, cx0 - x0:cx1 - x0], mm[:, cx0 - x0:cx1 - x0]
        roi[:] = (roi * (1 - mk) + mi * mk).astype(np.uint8)


# ------------------------------------------------------------------ scoreboard and cards

def _tug(frame, x0, y0, w, h, frac, ca=RED, cb=BLUE):
    if np.isnan(frac):
        S.fill_rrect(frame, x0, y0, x0 + w, y0 + h, (85, 75, 68), 1.0, h // 2)
        return
    S.fill_rrect(frame, x0, y0, x0 + w, y0 + h, cb, 1.0, h // 2)
    if frac > 0.01:
        S.fill_rrect(frame, x0, y0, x0 + max(h, int(w * frac)), y0 + h, ca, 1.0, h // 2)
        gap = int(x0 + w * frac)
        cv2.line(frame, (gap, y0), (gap, y0 + h), (255, 255, 255), 2, cv2.LINE_AA)


def draw_hud(scene: Scene, frame: np.ndarray, i: int, dy: int = 0):
    t = scene.table
    cx = 960
    S.panel(frame, cx - 430, 16 + dy, cx + 430, 86 + dy, S.INK, 0.74, 22)
    pr, pw = t["poss"][i]
    tot = pr + pw
    ok = tot > 4 * FPS
    fr = pr / tot if ok else np.nan
    S.put_text(frame, "POSSESSION", cx, 30 + dy, 12, "bold", (190, 185, 180), "m", spacing=2.5, shadow=False)
    S.put_text(frame, "RED", cx - 410, 55 + dy, 15, "bold", RED, "l", spacing=1.5, shadow=False)
    S.put_text(frame, f"{fr * 100:.0f}%" if ok else "--", cx - 346, 56 + dy, 32, "bold", S.WHITE, "l", shadow=False)
    S.put_text(frame, "WHITE", cx + 410, 55 + dy, 15, "bold", BLUE, "r", spacing=1.5, shadow=False)
    S.put_text(frame, f"{(1 - fr) * 100:.0f}%" if ok else "--", cx + 346, 56 + dy, 32, "bold", S.WHITE, "r", shadow=False)
    _tug(frame, cx - 250, 52 + dy, 500, 12, fr)
    sec = i / FPS
    S.panel(frame, 24, 16 + dy, 270, 86 + dy, S.INK, 0.74, 22)
    S.put_text(frame, "AI MATCH ANALYTICS", 44, 33 + dy, 12, "bold", (190, 185, 180), "l", spacing=1.6, shadow=False)
    if int(sec * 2) % 2 == 0:
        cv2.circle(frame, (50, 62 + dy), 6, (60, 60, 240), -1, cv2.LINE_AA)
    S.put_text(frame, f"{int(sec // 60):02d}:{int(sec % 60):02d}", 66, 62 + dy, 28, "bold", S.WHITE, "l", shadow=False)
    S.put_text(frame, "/ 05:00", 160, 64 + dy, 15, "regular", (170, 165, 160), "l", shadow=False)
    S.panel(frame, 1650, 16 + dy, 1896, 86 + dy, S.INK, 0.74, 22)
    S.put_text(frame, "TOP SPEED SO FAR", 1672, 33 + dy, 12, "bold", (190, 185, 180), "l", spacing=1.6, shadow=False)
    ts = scene.top_kmh[i]
    S.put_text(frame, f"{ts:.1f}", 1672, 62 + dy, 28, "bold", TEAM[scene.top_team[i]], "l", shadow=False)
    S.put_text(frame, "km/h", 1672 + S.text_size(f"{ts:.1f}", 28)[0] + 8, 64 + dy, 15, "regular", (170, 165, 160), "l", shadow=False)
    c, a, ps, d = scene.ctrl_s[i], scene.area_s[i], t["passes"][i], t["dist"][i] / 1000
    f2 = lambda v, fmt: fmt.format(v) if not np.isnan(v) else "--"
    cards = [
        ("SPACE CONTROL", f2(c[0] * 100, "{:.0f}%"), f2(c[1] * 100, "{:.0f}%"), c[0] / (c[0] + c[1]) if not np.isnan(c[0]) else np.nan),
        (f"PASSES   TOTAL {ps[0] + ps[1]}", f"{ps[0]}", f"{ps[1]}", np.nan),
        ("TEAM AREA  m\u00b2", f2(a[0], "{:.0f}"), f2(a[1], "{:.0f}"), np.nan),
        ("DISTANCE RUN  km", f"{d[0]:.2f}", f"{d[1]:.2f}", np.nan),
    ]
    cw, gap = 236, 14
    x = cx - (len(cards) * cw + (len(cards) - 1) * gap) / 2
    for title, left, right, frac in cards:
        S.panel(frame, x, 98 + dy, x + cw, 172 + dy, S.INK, 0.66, 16)
        S.put_text(frame, title, x + cw / 2, 113 + dy, 11, "bold", (190, 185, 180), "m", spacing=1.8, shadow=False)
        S.put_text(frame, left, x + 18, 142 + dy, 26, "bold", RED, "l", shadow=False)
        S.put_text(frame, right, x + cw - 18, 142 + dy, 26, "bold", BLUE, "r", shadow=False)
        if not np.isnan(frac):
            _tug(frame, x + 18, 158 + dy, cw - 36, 6, frac)
        x += cw + gap


def draw_toasts(scene: Scene, frame: np.ndarray, i: int):
    live = [t for t in scene.toasts if 0 <= i - t[0] < TOAST_S * FPS][-2:]
    y = 188
    for f0, kind, title, sub, team in live:
        age = (i - f0) / FPS
        a_in = S.ease_back(age / 0.35)
        al = min(min(a_in, 1.0), 1 - S.ease_in_out((age - (TOAST_S - 0.4)) / 0.4))
        if al <= 0.02:
            continue
        w = 270
        x0 = 960 - w / 2
        yy = y - (1 - min(a_in, 1)) * 24
        S.panel(frame, x0, yy, x0 + w, yy + 44, S.INK, 0.80 * al, 22)
        S.fill_rrect(frame, x0 + 6, yy + 6, x0 + 12, yy + 38, TEAM[team], al, 3)
        S.put_text(frame, title, x0 + 28, yy + 22, 17, "bold", S.WHITE, "l", alpha=al, shadow=False, spacing=1.2)
        S.put_text(frame, sub, x0 + w - 20, yy + 22, 17, "bold", GOLD if kind == "sprint" else TEAM[team], "r", alpha=al, shadow=False)
        y += 52


_VIG = None


def _vignette():
    global _VIG
    if _VIG is None:
        yy, xx = np.mgrid[0:1080, 0:1920].astype(np.float32)
        r = np.hypot((xx - 960) / 1100, (yy - 540) / 700)
        v = 1 - 0.28 * np.clip(r - 0.55, 0, 1) ** 1.5
        top = 1 - 0.55 * np.clip(1 - yy / 260, 0, 1) ** 1.4
        _VIG = (v * top)[..., None].astype(np.float32)
    return _VIG


def draw_frame(scene: Scene, frame: np.ndarray, i: int, hud_in: float = 1.0) -> np.ndarray:
    frame[:] = (frame * _vignette()).astype(np.uint8)
    e = S.ease_out(hud_in)
    if e <= 0.0:
        return frame
    base = frame.copy() if e < 1.0 else None
    ground_overlay(scene, frame, i, strength=e)
    draw_players(scene, frame, i)
    draw_ball(scene, frame, i)
    draw_minimap(scene, frame, i, dx=int((1 - e) * 500))
    draw_hud(scene, frame, i, dy=int(-(1 - e) * 200))
    if hud_in >= 1.0:
        draw_toasts(scene, frame, i)
    if base is not None:
        frame[:] = (base * (1 - e) + frame * e).astype(np.uint8)
    return frame


# ------------------------------------------------------------------ video

def render(scene: Scene, video, out, summary: dict, limit: int | None = None, log=print):
    """Intro, annotated match and the closing result screens, piped to ffmpeg (h264)."""
    import subprocess
    import time
    from . import titles

    n = scene.P.n if limit is None else min(limit, scene.P.n)
    cap = cv2.VideoCapture(str(video))
    ok, first_raw = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    first_clean = draw_frame(scene, first_raw.copy(), 0, hud_in=0.0)       # the clean first frame: the intro dissolves into it
    intro = titles.make_intro_ctx(scene, first_clean, first_raw)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", f"{FPS}",
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for k in range(titles.N_INTRO):
        proc.stdin.write(titles.intro_frame(k, intro).tobytes())
    last = last_raw = None
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            f = last_raw
        last_raw = f
        g = draw_frame(scene, f.copy(), i, hud_in=min(1.0, i / (1.2 * FPS)))
        last = g
        proc.stdin.write(g.tobytes())
        if i % 300 == 0:
            log(f"  frame {i}/{n}  {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
    outro = titles.make_outro_ctx(scene, last, summary)
    for k in range(titles.N_OUTRO):
        proc.stdin.write(titles.outro_frame(k, outro).tobytes())
    proc.stdin.close()
    proc.wait()
    cap.release()
    log(f"  wrote {out}  ({titles.N_INTRO + n + titles.N_OUTRO} frames)", flush=True)


# ------------------------------------------------------------------ parallel video

_FF = ["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "2"]


def _open_ffmpeg(path):
    import subprocess
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", f"{FPS}", "-i", "-"] + _FF + [str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _worker(args):
    """One piece of the video (intro, a range of match frames, or the outro) written to its own file."""
    from pathlib import Path
    import json
    from . import analyse, titles
    cv2.setNumThreads(1)
    root, video, kind, a, b, path = args
    root = Path(root)
    res = analyse.load(root)
    scene = make_scene(res["world"], res["P"], res["ball_pos"], res["ball_measured"], res["owner"], res["table"], res["events"])
    summary = json.loads((root / "out" / "summary.json").read_text())
    cap = cv2.VideoCapture(str(video))

    def match_frame(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        return f if ok else None

    proc = _open_ffmpeg(path)
    if kind == "intro":
        raw = match_frame(0)
        ctx = titles.make_intro_ctx(scene, draw_frame(scene, raw.copy(), 0, hud_in=0.0), raw)
        for k in range(titles.N_INTRO):
            proc.stdin.write(titles.intro_frame(k, ctx).tobytes())
    elif kind == "outro":
        n = scene.P.n
        last = draw_frame(scene, match_frame(n - 1), n - 1)
        ctx = titles.make_outro_ctx(scene, last, summary)
        for k in range(titles.N_OUTRO):
            proc.stdin.write(titles.outro_frame(k, ctx).tobytes())
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        prev = None
        for i in range(a, b):
            ok, f = cap.read()
            if not ok:
                f = prev
            prev = f
            proc.stdin.write(draw_frame(scene, f.copy(), i, hud_in=min(1.0, i / (1.2 * FPS))).tobytes())
    proc.stdin.close()
    proc.wait()
    return kind, a, str(path)


def render_parallel(root, video, out, workers: int = 8, limit: int | None = None, log=print):
    """Same video as render(), cut into pieces that are drawn by separate processes and joined without re-encoding."""
    import subprocess
    import time
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    from . import analyse, titles
    root, out = Path(root), Path(out)
    n = analyse.load(root)["P"].n if limit is None else limit
    tmp = out.parent / "_parts"
    tmp.mkdir(exist_ok=True)
    for old in tmp.glob("*.mp4"):
        old.unlink()
    pieces = max(workers, 8)
    edges = np.linspace(0, n, pieces + 1).astype(int)
    jobs = [(str(root), str(video), "outro", 0, 0, tmp / "p9_outro.mp4"), (str(root), str(video), "intro", 0, 0, tmp / "p0_intro.mp4")]
    jobs += [(str(root), str(video), "match", int(edges[k]), int(edges[k + 1]), tmp / f"p1_{k:02d}.mp4") for k in range(pieces)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for kind, a, path in ex.map(_worker, jobs):
            log(f"  done {Path(path).name}  {(time.time() - t0) / 60:.1f} min", flush=True)
    parts = sorted(tmp.glob("p*.mp4"))
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    for p in parts:
        p.unlink()
    lst.unlink()
    tmp.rmdir()
    log(f"  wrote {out}", flush=True)
