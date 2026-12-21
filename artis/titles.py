"""Opening animation and the closing result screens."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from . import pitch, stats, world as W
from . import style as S
from .stats import FPS, GXX

RED, BLUE, GOLD = S.RED, S.BLUE, S.GOLD
INTRO_S = 6.0
OUTRO_S = 16.0
N_INTRO = int(round(INTRO_S * FPS))
N_OUTRO = int(round(OUTRO_S * FPS))
MUTED = (200, 192, 184)
FEATURES = [("PLAYER TRACKING", RED), ("TEAM SEPARATION", BLUE), ("BALL & POSSESSION", GOLD),
            ("SPEED & DISTANCE", RED), ("HEATMAPS", BLUE), ("SPACE CONTROL", GOLD)]


# ------------------------------------------------------------------ shared pieces

def dark(img: np.ndarray, level: float = 0.3, blur: float = 14.0) -> np.ndarray:
    out = cv2.GaussianBlur(img, (0, 0), blur) if blur > 0 else img.copy()
    return (out.astype(np.float32) * level).astype(np.uint8)


def gradient_wash(img: np.ndarray, alpha: float = 0.55):
    """A diagonal navy wash with a touch of team colour in the corners, so the card reads as one piece."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx / w * 0.6 + yy / h * 0.4)[..., None]
    base = np.array((34, 22, 16), np.float32) * (1 - t) + np.array((18, 12, 10), np.float32) * t
    red = np.exp(-(((xx - 0) / (w * 0.5)) ** 2 + ((yy - h) / (h * 0.6)) ** 2))[..., None] * np.array((60, 40, 200), np.float32) * 0.22
    blue = np.exp(-(((xx - w) / (w * 0.5)) ** 2 + ((yy - 0) / (h * 0.6)) ** 2))[..., None] * np.array((255, 150, 50), np.float32) * 0.22
    layer = base + red + blue
    img[:] = (img * (1 - alpha) + layer * alpha).astype(np.uint8)


def pitch_base(w: int, h: int, pad: int = 10, stripes: bool = True) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (34, 74, 36)
    sx, sy = (w - 2 * pad) / W.LENGTH, (h - 2 * pad) / W.WIDTH
    if stripes:
        bw = (w - 2 * pad) / 10
        for k in range(1, 10, 2):
            img[pad:h - pad, int(pad + k * bw):int(pad + (k + 1) * bw)] = (40, 84, 42)
    for poly in pitch.lines(W.LENGTH, W.WIDTH, parts=("centre", "outline", "boxes")).values():
        pts = np.c_[(poly[:, 0] + W.LENGTH / 2) * sx + pad, (poly[:, 1] + W.WIDTH / 2) * sy + pad]
        cv2.polylines(img, [pts.astype(np.int32)], False, (225, 235, 225), 1, cv2.LINE_AA)
    return img


def voronoi_layer(posR: np.ndarray, posW: np.ndarray, w: int, h: int):
    """(colour image, alpha) of the soft closest-team tint over a pitch of w x h pixels (pitch edge to edge)."""
    dR = cKDTree(posR).query(stats.GRIDPTS)[0].reshape(GXX.shape)
    dW = cKDTree(posW).query(stats.GRIDPTS)[0].reshape(GXX.shape)
    s = ((dW - dR) / (dW + dR + 1e-6)).astype(np.float32)
    s_u = cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC)
    d_u = cv2.resize(np.minimum(dR, dW).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    wR = 1 / (1 + np.exp(-s_u * 6.0))
    col = wR[..., None] * np.array(RED, np.float32) + (1 - wR[..., None]) * np.array(BLUE, np.float32)
    alpha = 0.62 * np.clip(1 - (d_u - 4) / 24, 0.3, 1.0)
    line = np.exp(-(s_u / 0.04) ** 2) * 0.3
    return col, alpha, line


# ------------------------------------------------------------------ intro

@dataclass
class IntroCtx:
    bg: np.ndarray                    # blurred, darkened first frame
    first: np.ndarray                 # first annotated frame (HUD not yet in)
    posR: np.ndarray
    posW: np.ndarray
    polys: list = field(default_factory=list)


def make_intro_ctx(scene, first_frame_annotated: np.ndarray, first_raw: np.ndarray) -> IntroCtx:
    P = scene.P
    vis = (~np.isnan(P.pos[:, :, 0])) & (P.team[:, None] >= 0) & (P.role[:, None] != 2)
    cnt = vis.sum(0)
    spread = np.array([np.nanstd(P.pos[vis[:, k], k, 0]) if cnt[k] > 3 else 0 for k in range(P.n)])
    i = int(np.argmax(np.minimum(cnt, 16) * spread))
    red = P.pos[(P.team == 0) & ~np.isnan(P.pos[:, i, 0]), i]
    wht = P.pos[(P.team == 1) & ~np.isnan(P.pos[:, i, 0]), i]
    polys = [p for p in pitch.lines(W.LENGTH, W.WIDTH, parts=("centre", "outline", "boxes")).values()]
    return IntroCtx(dark(first_raw, 0.30, 10), first_frame_annotated, red, wht, polys)


def _draw_progressive(img, poly_px, prog, color, th=2):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly_px, axis=0), axis=1))]
    if d[-1] <= 0 or prog <= 0:
        return
    upto = d[-1] * min(prog, 1.0)
    k = np.searchsorted(d, upto)
    pts = poly_px[:k]
    if k < len(poly_px) and k > 0:
        t = (upto - d[k - 1]) / max(d[k] - d[k - 1], 1e-6)
        pts = np.vstack([pts, poly_px[k - 1] + (poly_px[k] - poly_px[k - 1]) * t])
    if len(pts) > 1:
        cv2.polylines(img, [pts.astype(np.int32)], False, color, th, cv2.LINE_AA)


def intro_frame(k: int, ctx: IntroCtx) -> np.ndarray:
    t = k / FPS
    zoom = 1.0 + 0.05 * (t / INTRO_S)
    bg = cv2.resize(ctx.bg, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
    y0 = (bg.shape[0] - 1080) // 2; x0 = (bg.shape[1] - 1920) // 2
    f = bg[y0:y0 + 1080, x0:x0 + 1920].copy()
    gradient_wash(f, 0.55)
    fade_in = S.ease_out(t / 0.6)
    f[:] = (f * fade_in).astype(np.uint8)

    # pitch graphic on the right
    pw, ph = 860, 557
    px0, py0 = 1000, 270
    area = f[py0:py0 + ph, px0:px0 + pw]
    S.panel(f, px0 - 16, py0 - 16, px0 + pw + 16, py0 + ph + 16, S.INK, 0.55 * fade_in, 24)
    base = pitch_base(pw, ph, 12, stripes=False)
    base[:] = (22, 40, 24)
    lines_only = np.zeros((ph, pw, 3), np.uint8)
    sx, sy = (pw - 24) / W.LENGTH, (ph - 24) / W.WIDTH
    draw_p = S.ease_in_out((t - 0.3) / 1.8)
    for poly in ctx.polys:
        pts = np.c_[(poly[:, 0] + W.LENGTH / 2) * sx + 12, (poly[:, 1] + W.WIDTH / 2) * sy + 12]
        _draw_progressive(lines_only, pts, draw_p, (235, 240, 235), 2)
    layer = area.copy()
    layer[:] = (layer * 0.5 + base * 0.5).astype(np.uint8) if t > 0.3 else layer
    # voronoi tint
    vt = S.ease_out((t - 2.9) / 1.0)
    if vt > 0 and len(ctx.posR) and len(ctx.posW):
        col, al, ln = voronoi_layer(ctx.posR, ctx.posW, pw - 24, ph - 24)
        sub = layer[12:12 + ph - 24, 12:12 + pw - 24]
        a = (al * vt)[..., None]
        sub[:] = (sub * (1 - a) + col * a).astype(np.uint8)
        l_ = (ln * vt * 0.8)[..., None]
        sub[:] = (sub * (1 - l_) + 255 * l_).astype(np.uint8)
    layer[:] = np.clip(layer.astype(np.int16) + lines_only, 0, 255).astype(np.uint8)
    # dots pop in
    allp = [(p, 0) for p in ctx.posR] + [(p, 1) for p in ctx.posW]
    for n, (p, team) in enumerate(allp):
        s_ = S.ease_back((t - (1.7 + 0.055 * n)) / 0.45)
        if s_ <= 0.01:
            continue
        c = (int((p[0] + W.LENGTH / 2) * sx + 12), int((p[1] + W.WIDTH / 2) * sy + 12))
        col = RED if team == 0 else BLUE
        cv2.circle(layer, c, int(15 * s_), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(layer, c, int(11 * s_), col, -1, cv2.LINE_AA)
    # scanline sweep over the pitch
    sweep = ((t - 1.2) / 3.0) % 1.0
    if 1.2 < t < 4.6:
        xs_ = int(sweep * pw)
        sl = np.zeros_like(layer)
        cv2.line(sl, (xs_, 0), (xs_, ph), (255, 220, 160), 3, cv2.LINE_AA)
        sl = cv2.GaussianBlur(sl, (0, 0), 10)
        layer[:] = np.clip(layer.astype(np.int16) + (sl * 1.2).astype(np.int16), 0, 255).astype(np.uint8)
    m = S.rrect_mask(pw, ph, 14)[..., None]
    area[:] = (area * (1 - m * fade_in) + layer * m * fade_in).astype(np.uint8)

    # titles on the left
    x = 130
    a1 = S.ease_out((t - 0.5) / 0.7)
    S.put_text(f, "AI MATCH ANALYTICS", x, 330 - (1 - a1) * 18, 22, "bold", GOLD, "l", alpha=a1, spacing=6.0, shadow=False)
    for n, word in enumerate(("MATCH", "ANALYTICS")):
        a = S.ease_out((t - 0.8 - 0.25 * n) / 0.8)
        S.put_text(f, word, x - 4, 420 + 120 * n + (1 - a) * 60, 120, "bold", S.WHITE, "l", alpha=a, shadow=False)
    bar = S.ease_in_out((t - 1.5) / 0.9)
    S.fill_rrect(f, x, 668, x + 120 + int(380 * bar), 676, GOLD, 1.0, 4)
    S.fill_rrect(f, x, 668, x + 60 + int(190 * bar), 676, RED, 1.0, 4)
    S.fill_rrect(f, x + 60 + int(190 * bar), 668, x + 120 + int(380 * bar), 676, BLUE, 1.0, 4)
    a = S.ease_out((t - 1.7) / 0.7)
    S.put_text(f, "Tracking, possession, speed and space control from one camera", x, 716 + (1 - a) * 14, 28, "regular", MUTED, "l", alpha=a, shadow=False)
    for n, (label, col) in enumerate(FEATURES):
        a = S.ease_back((t - (2.3 + 0.14 * n)) / 0.5)
        if a <= 0.01:
            continue
        cx = x + (n % 3) * 280
        cy = 810 + (n // 3) * 64
        S.panel(f, cx, cy - 22 + (1 - min(a, 1)) * 14, cx + 260, cy + 22 + (1 - min(a, 1)) * 14, S.INK, 0.7 * min(a, 1), 22, shadow=False)
        cv2.circle(f, (cx + 26, int(cy + (1 - min(a, 1)) * 14)), 7, col, -1, cv2.LINE_AA)
        S.put_text(f, label, cx + 46, cy + (1 - min(a, 1)) * 14, 17, "bold", S.WHITE, "l", alpha=min(a, 1), shadow=False, spacing=1.0)

    # hand over to the match
    x_ = S.ease_in_out((t - (INTRO_S - 0.9)) / 0.9)
    if x_ > 0:
        f[:] = (f * (1 - x_) + ctx.first * x_).astype(np.uint8)
    return f


# ------------------------------------------------------------------ outro

@dataclass
class OutroCtx:
    last: np.ndarray                      # last annotated frame
    last_dark: np.ndarray
    rows: list                            # (label, left, right, fmt, kind)
    tiles: list
    panels: list                          # heat panels (BGR images, label)
    caption: str
    summary: dict
    red_defends: int = -1


def _team_sprints(P):
    out = [0, 0]
    sp = np.nan_to_num(P.speed, nan=0.0)
    for m in range(len(P.pos)):
        if not P.counted()[m]:                       # same rule as the sprint count in summary.json
            continue
        out[P.team[m]] += len(stats.runs(sp[m] > stats.SPRINT, int(stats.SPRINT_MIN * FPS)))
    return out


def _heat_panel(field_, exposure, rgb_hi, w, h, vmax=None, min_exp=3.0):
    base = pitch_base(w, h, 10, stripes=False)
    base[:] = (base * 0.55).astype(np.uint8)
    for poly in pitch.lines(W.LENGTH, W.WIDTH, parts=("centre", "outline", "boxes")).values():
        sx, sy = (w - 20) / W.LENGTH, (h - 20) / W.WIDTH
        pts = np.c_[(poly[:, 0] + W.LENGTH / 2) * sx + 10, (poly[:, 1] + W.WIDTH / 2) * sy + 10]
        cv2.polylines(base, [pts.astype(np.int32)], False, (190, 200, 190), 1, cv2.LINE_AA)
    f = gaussian_filter(np.nan_to_num(field_), 1.6)
    e = gaussian_filter(exposure, 1.6)
    z = np.where(exposure > min_exp, f / np.maximum(e, 1e-6), 0.0)
    vmax = vmax or np.percentile(z[exposure > min_exp], 94)
    v = np.clip(z / vmax, 0, 1) ** 0.75
    v_u = cv2.resize(v.astype(np.float32), (w - 20, h - 20), interpolation=cv2.INTER_CUBIC)
    sub = base[10:h - 10, 10:w - 10]
    a = (np.clip(v_u, 0, 1) * 0.92)[..., None]
    sub[:] = (sub * (1 - a) + np.array(rgb_hi, np.float32) * a).astype(np.uint8)
    seen = cv2.resize((exposure > min_exp).astype(np.float32), (w - 20, h - 20), interpolation=cv2.INTER_LINEAR)
    sub[:] = (sub * (0.6 + 0.4 * seen[..., None])).astype(np.uint8)
    return base


def _control_panel(control, exposure, w, h):
    base = pitch_base(w, h, 10, stripes=False)
    base[:] = (base * 0.55).astype(np.uint8)
    tot = control[0] + control[1]
    share = np.where(exposure > 8.0, control[0] / np.maximum(tot, 1e-6), 0.5)
    share = gaussian_filter(share, 1.4)
    s_u = cv2.resize(share.astype(np.float32), (w - 20, h - 20), interpolation=cv2.INTER_CUBIC)
    k = np.clip((s_u - 0.5) * 3.2, -1, 1)
    col = np.where((k > 0)[..., None], np.array(RED, np.float32), np.array(BLUE, np.float32))
    a = (np.abs(k) ** 0.9 * 0.85)[..., None]
    seen = cv2.resize((exposure > 8.0).astype(np.float32), (w - 20, h - 20), interpolation=cv2.INTER_LINEAR)[..., None]
    sub = base[10:h - 10, 10:w - 10]
    sub[:] = (sub * (1 - a * seen) + col * a * seen).astype(np.uint8)
    for poly in pitch.lines(W.LENGTH, W.WIDTH, parts=("centre", "outline", "boxes")).values():
        sx, sy = (w - 20) / W.LENGTH, (h - 20) / W.WIDTH
        pts = np.c_[(poly[:, 0] + W.LENGTH / 2) * sx + 10, (poly[:, 1] + W.WIDTH / 2) * sy + 10]
        cv2.polylines(base, [pts.astype(np.int32)], False, (210, 220, 210), 1, cv2.LINE_AA)
    return base


def make_outro_ctx(scene, last_annotated: np.ndarray, summary: dict) -> OutroCtx:
    t = scene.table
    P = scene.P
    sp = _team_sprints(P)
    s = summary
    zones = s["distance_by_speed_band_m"]
    rows = [
        ("POSSESSION", s["possession_pct"]["red"], s["possession_pct"]["white"], "{:.0f}%", 100),
        ("SPACE CONTROL", s["space_control_mean_pct"]["red"], s["space_control_mean_pct"]["white"], "{:.0f}%", 100),
        ("BALL IN ATTACKING THIRD", s["field_tilt_pct"]["red"], s["field_tilt_pct"]["white"], "{:.0f}%", 100),
        (f"PASSES   |   {s['passes_total']} TOTAL", s["passes"]["red"], s["passes"]["white"], "{:.0f}", None),
        ("BALL WON", s["turnovers_won"]["red"] + s["duels_won"]["red"], s["turnovers_won"]["white"] + s["duels_won"]["white"], "{:.0f}", None),
        ("SPRINTS", sp[0], sp[1], "{:.0f}", None),
        ("DISTANCE RUN  km", s["tracked_distance_km"]["red"], s["tracked_distance_km"]["white"], "{:.2f}", None),
        ("HIGH-SPEED RUNNING  m", zones["red"]["run"] + zones["red"]["sprint"], zones["white"]["run"] + zones["white"]["sprint"], "{:,.0f}", None),
    ]
    exposure = t["exposure"]
    pw_, ph_ = 560, 363
    panels = [
        (_heat_panel(t["occupancy"][0], exposure, RED, pw_, ph_), "RED  where the players were", RED),
        (_heat_panel(t["occupancy"][1], exposure, BLUE, pw_, ph_), "WHITE  where the players were", BLUE),
        (_control_panel(t["control"], exposure, pw_, ph_), "SPACE CONTROL  who was closest", GOLD),
    ]
    top_kmh = float(scene.top_kmh[-1])
    tiles = [
        ("TOP SPEED", f"{top_kmh:.1f}", "km/h", TEAM_COL(scene.top_team[-1])),
        ("LONGEST PASS", f"{s['ball']['longest_pass_m']:.1f}", "m", GOLD),
        ("TOTAL PASSES", f"{s['passes_total']}", f"{s['passes']['red']} Red + {s['passes']['white']} White", S.WHITE),
        ("SPRINTS  OVER 21.6 KM/H", f"{s['sprints']}", "runs", S.WHITE),
    ]
    return OutroCtx(last_annotated, dark(last_annotated, 0.22, 16), rows, tiles, panels, "", s, int(P.red_defends))


def TEAM_COL(team):
    return [RED, BLUE][int(team)]


def _count(v, p, fmt):
    return fmt.format(v * p)


def outro_frame(k: int, ctx: OutroCtx) -> np.ndarray:
    t = k / FPS
    # background: the last match frame fading into a dark blurred copy
    b = S.ease_in_out(t / 1.0)
    f = (ctx.last * (1 - b) + ctx.last_dark * b).astype(np.uint8)
    gradient_wash(f, 0.35 * b)
    end_fade = 1 - S.ease_in_out((t - (OUTRO_S - 0.9)) / 0.9)

    # phase windows
    ca = (0.7, 8.6)        # result card
    cb = (8.2, 12.8)       # heatmaps
    cc = (12.4, OUTRO_S)   # highlights and sign-off

    def win(a, b_, fade=0.45):
        return min(S.ease_out((t - a) / fade), 1 - S.ease_in_out((t - (b_ - fade)) / fade))

    # ---- result card
    w_a = win(*ca)
    if w_a > 0.01:
        S.put_text(f, "FINAL RESULT", 960, 120 - (1 - w_a) * 24, 72, "bold", S.WHITE, "m", alpha=w_a, spacing=6.0, shadow=False)
        S.put_text(f, "5-minute clip  |  measured from the video only", 960, 178, 22, "regular", MUTED, "m", alpha=w_a, shadow=False)
        cx0, cx1 = 330, 1590
        top = 222
        S.panel(f, cx0, top, cx1, top + 780, S.INK, 0.62 * w_a, 28)
        S.fill_rrect(f, cx0 + 40, top + 30, cx0 + 66, top + 56, RED, w_a, 8)
        S.put_text(f, "RED", cx0 + 80, top + 43, 26, "bold", RED, "l", alpha=w_a, spacing=3.0, shadow=False)
        S.fill_rrect(f, cx1 - 66, top + 30, cx1 - 40, top + 56, BLUE, w_a, 8)
        S.put_text(f, "WHITE", cx1 - 80, top + 43, 26, "bold", BLUE, "r", alpha=w_a, spacing=3.0, shadow=False)
        mid = (cx0 + cx1) / 2
        for n, (label, vl, vr, fmt, scale) in enumerate(ctx.rows):
            t0 = ca[0] + 0.5 + 0.30 * n
            g = S.ease_out((t - t0) / 0.9)
            fa = S.ease_out((t - t0 + 0.15) / 0.4) * w_a
            y = top + 112 + n * 82
            S.put_text(f, label, mid, y - 22 + (1 - fa) * 8, 15, "bold", (200, 195, 190), "m", alpha=fa, spacing=2.4, shadow=False)
            L = 430
            big = max(vl, vr, 1e-6)
            lw, rw = int(L * vl / big), int(L * vr / big)
            lw, rw = int(lw * g), int(rw * g)
            S.fill_rrect(f, mid - 10 - L, y + 2, mid - 10, y + 24, (60, 50, 44), 0.8 * fa, 11)
            S.fill_rrect(f, mid + 10, y + 2, mid + 10 + L, y + 24, (60, 50, 44), 0.8 * fa, 11)
            if lw > 2:
                S.fill_rrect(f, mid - 10 - max(lw, 22), y + 2, mid - 10, y + 24, RED, fa, 11)
            if rw > 2:
                S.fill_rrect(f, mid + 10, y + 2, mid + 10 + max(rw, 22), y + 24, BLUE, fa, 11)
            winner_l = vl > vr
            S.put_text(f, fmt.format(vl * g), mid - L - 40, y + 14, 44 if winner_l and g > 0.98 else 38, "bold", S.WHITE if winner_l else (190, 185, 180), "r", alpha=fa, shadow=False)
            S.put_text(f, fmt.format(vr * g), mid + L + 40, y + 14, 44 if (not winner_l) and g > 0.98 else 38, "bold", S.WHITE if not winner_l else (190, 185, 180), "l", alpha=fa, shadow=False)

    # ---- heatmaps
    w_b = win(*cb)
    if w_b > 0.01:
        S.put_text(f, "WHERE THE GAME WAS PLAYED", 960, 150 - (1 - w_b) * 20, 56, "bold", S.WHITE, "m", alpha=w_b, spacing=5.0, shadow=False)
        S.put_text(f, "normalised by how long each part of the pitch was in view", 960, 206, 22, "regular", MUTED, "m", alpha=w_b, shadow=False)
        for n, (img, label, col) in enumerate(ctx.panels):
            a = S.ease_out((t - (cb[0] + 0.25 + 0.22 * n)) / 0.6) * w_b
            if a <= 0.01:
                continue
            pw_, ph_ = img.shape[1], img.shape[0]
            x0 = 960 - (3 * pw_ + 2 * 36) / 2 + n * (pw_ + 36)
            y0 = 330 + (1 - a) * 40
            S.panel(f, x0 - 10, y0 - 10, x0 + pw_ + 10, y0 + ph_ + 62, S.INK, 0.66 * a, 22)
            reveal = int(pw_ * S.ease_in_out((t - (cb[0] + 0.4 + 0.22 * n)) / 1.0))
            area = f[int(y0):int(y0) + ph_, int(x0):int(x0) + pw_]
            m = S.rrect_mask(pw_, ph_, 12)[..., None]
            m = m.copy(); m[:, reveal:] = 0
            area[:] = (area * (1 - m * a) + img * m * a).astype(np.uint8)
            S.fill_rrect(f, x0 + 4, y0 + ph_ + 22, x0 + 16, y0 + ph_ + 34, col, a, 3)
            S.put_text(f, label, x0 + 28, y0 + ph_ + 28, 17, "bold", S.WHITE, "l", alpha=a, spacing=1.0, shadow=False)
        S.put_text(f, f"Red defended the {'right' if ctx.red_defends > 0 else 'left'} goal. The camera sees about 43% of the pitch at a time.", 960, 850, 22, "regular", MUTED, "m", alpha=w_b, shadow=False)

    # ---- highlights and sign-off
    w_c = win(*cc)
    if w_c > 0.01:
        for n, (label, val, unit, col) in enumerate(ctx.tiles):
            a = S.ease_back((t - (cc[0] + 0.2 + 0.25 * n)) / 0.6)
            aa = min(max(a, 0), 1) * w_c
            if aa <= 0.01:
                continue
            nt = len(ctx.tiles)
            tw = 410
            x0 = 960 - (nt * tw + (nt - 1) * 30) / 2 + n * (tw + 30)
            y0 = 250 + (1 - min(a, 1)) * 40
            S.panel(f, x0, y0, x0 + tw, y0 + 260, S.INK, 0.66 * aa, 28)
            S.put_text(f, label, x0 + tw / 2, y0 + 50, 20, "bold", MUTED, "m", alpha=aa, spacing=4.0, shadow=False)
            try:
                v = float(val) * S.ease_out((t - (cc[0] + 0.4 + 0.25 * n)) / 1.0)
                shown = f"{v:.1f}" if "." in val else f"{v:.0f}"
            except ValueError:
                shown = val
            S.put_text(f, shown, x0 + tw / 2, y0 + 125, 100, "bold", col, "m", alpha=aa, shadow=False)
            S.put_text(f, unit, x0 + tw / 2, y0 + 212, 26, "regular", MUTED, "m", alpha=aa, shadow=False)
        a = S.ease_out((t - (cc[0] + 1.3)) / 0.8) * w_c
        S.put_text(f, "AI MATCH ANALYTICS", 960, 640 - (1 - a) * 20, 64, "bold", S.WHITE, "m", alpha=a, spacing=8.0, shadow=False)
        S.fill_rrect(f, 760, 696, 960, 704, RED, a, 4)
        S.fill_rrect(f, 960, 696, 1160, 704, BLUE, a, 4)
        S.put_text(f, "Player tracking  |  Team separation  |  Ball and possession  |  Speed  |  Heatmaps  |  Space control",
                   960, 750, 24, "regular", MUTED, "m", alpha=a, shadow=False)
    f[:] = (f * end_fade).astype(np.uint8)
    return f
