"""Everything computed from tracks, ball and the camera model: speeds, distance, possession, passes, team shape, space control."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.ndimage import uniform_filter1d

from . import world as W

FPS = 30000 / 1001
ROLES = ["red", "white", "referee", "gk_orange", "gk_blue", "other"]
SPRINT = 5.5            # m/s a sprint has to exceed (youth match)
SPRINT_MIN = 1.0        # s
HIGH = 4.0              # m/s high-intensity running


class Players:
    """Dense arrays: pos (M, n, 2) NaN when the player is not seen, plus roles."""

    def __init__(self, tracks, n_frames, world: W.World):
        self.n = n_frames
        self.world = world
        self.tracks = tracks
        M = len(tracks)
        self.pos = np.full((M, n_frames, 2), np.nan)
        self.vel = np.full((M, n_frames, 2), np.nan)
        self.det = np.full((M, n_frames), -1, int)
        self.role = np.zeros(M, int)
        self.team = np.zeros(M, int)      # 0 red, 1 white, -1 referee/other
        self.ids = np.array([t["id"] for t in tracks])
        for m, t in enumerate(tracks):
            f = t["frames"]
            self.pos[m, f] = t["xs"][:, :2]
            self.vel[m, f] = t["xs"][:, 2:]
            self.det[m, f] = t["det"]
            self.role[m] = int(np.argmax(t["role"]))
        self.speed = np.hypot(self.vel[..., 0], self.vel[..., 1])
        self.refresh_teams()

    def refresh_teams(self, gk_side=None):
        # goalkeepers belong to the team that defends their goal; see assign_keepers
        self.team = np.where(self.role == 0, 0, np.where(self.role == 1, 1, -1))

    def assign_keepers(self):
        """The keepers wear kits of their own: Red's keeper plays in orange, White's in blue (confirmed by watching the clip).

        The side Red defends is the side of the goal where the orange keeper stands; the same side test then puts every
        keeper track on the right team, so the two keepers can never end up on one team.
        """
        side = {}
        for role in (3, 4):
            sel = np.where(self.role == role)[0]
            xs = np.concatenate([self.pos[m, ~np.isnan(self.pos[m, :, 0]), 0] for m in sel]) if len(sel) else np.array([])
            side[role] = 1 if len(xs) and np.median(xs) > 0 else -1
        self.red_defends = side[3]                         # orange keeper = Red
        for m in range(len(self.role)):
            if self.role[m] == 3:
                self.team[m] = 0
            elif self.role[m] == 4:
                self.team[m] = 1

    def counted(self) -> np.ndarray:
        """Boolean per track: belongs to a team (player or keeper) and is not an official."""
        return self.team >= 0


def clean_tracks(tracks, n_frames, margin: float = 1.0):
    """Remove people who are not players: spectators, staff and substitutes outside the lines, anything that never moves."""
    keep = []
    for t in tracks:
        xy = t["xs"][:, :2]
        out_x = np.maximum(np.abs(xy[:, 0]) - W.LENGTH / 2, 0)
        out_y = np.maximum(np.abs(xy[:, 1]) - W.WIDTH / 2, 0)
        outside = np.hypot(out_x, out_y)
        frac_out = float((outside > margin).mean())
        path = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))) if len(xy) > 1 else 0.0
        dur = len(xy) / FPS
        if frac_out > 0.5:
            continue
        if dur > 6 and path < 0.6 * dur and np.max(np.linalg.norm(xy - xy.mean(0), axis=1)) < 2.5 and frac_out > 0.1:
            continue
        # someone who stays within 1.5 m of one spot at the edge of the pitch is a coach, substitute or official, not a player
        med = np.median(xy, 0)
        radius = np.percentile(np.linalg.norm(xy - med, axis=1), 90)
        edge = min(W.LENGTH / 2 - abs(med[0]), W.WIDTH / 2 - abs(med[1]))
        if dur > 6 and radius < 1.5 and edge < 2.5 and int(np.argmax(t["role"])) not in (3, 4):
            continue
        keep.append(t)
    return keep


def link_tracks(tracks, max_gap_s: float = 6.0, max_speed: float = 5.0):
    """Join a track that ends to one of the same role that starts soon after, close enough to be the same person."""
    order = sorted(range(len(tracks)), key=lambda k: tracks[k]["frames"][0])
    ends = [(tracks[k]["frames"][-1], k) for k in order]
    used_start = set()
    nxt = {}
    cands = []
    for ke in range(len(tracks)):
        te = tracks[ke]
        fe = te["frames"][-1]; pe = te["xs"][-1, :2]; ve = te["xs"][-1, 2:]
        re = int(np.argmax(te["role"]))
        for ks in range(len(tracks)):
            if ks == ke:
                continue
            ts = tracks[ks]
            fs = ts["frames"][0]
            gap = (fs - fe) / FPS
            if gap <= 0 or gap > max_gap_s:
                continue
            if int(np.argmax(ts["role"])) != re:
                continue
            ps = ts["xs"][0, :2]
            d = float(np.linalg.norm(ps - (pe + ve * min(gap, 1.0))))
            allowed = 1.2 + max_speed * gap * 0.6
            if d > allowed:
                continue
            cands.append((d / allowed + 0.05 * gap, ke, ks))
    cands.sort()
    used_end = set()
    for c, ke, ks in cands:
        if ke in used_end or ks in used_start:
            continue
        nxt[ke] = ks; used_end.add(ke); used_start.add(ks)
    # build chains
    head = [k for k in range(len(tracks)) if k not in used_start]
    out = []
    for h in head:
        chain = [h]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        out.append(chain)
    merged = []
    for chain in out:
        if len(chain) == 1:
            merged.append(tracks[chain[0]]); continue
        parts = [tracks[k] for k in chain]
        frames = np.concatenate([p["frames"] for p in parts])
        xs = np.concatenate([p["xs"] for p in parts])
        det = np.concatenate([p["det"] for p in parts])
        sd = np.concatenate([p["sd"] for p in parts])
        w = np.array([p["hits"] for p in parts], float)
        role = sum(p["role"] * ww for p, ww in zip(parts, w)) / w.sum()
        merged.append({"id": parts[0]["id"], "frames": frames, "xs": xs, "sd": sd, "det": det, "role": role,
                       "hits": int(w.sum()), "parts": [p["id"] for p in parts]})
    return merged


MIN_SEG = int(1.5 * FPS)
EDGE = int(0.4 * FPS)


def smooth_speed(P: Players, win_s: float = 0.6):
    """Speed from positions over a window (the filter speed is a bit noisy), with the physical maximum respected."""
    k = max(int(round(win_s * FPS)) | 1, 3)
    sp = np.full(P.speed.shape, np.nan)
    for m in range(len(P.pos)):
        f = np.where(~np.isnan(P.pos[m, :, 0]))[0]
        if len(f) < k:
            continue
        # contiguous segments
        seg = np.split(f, np.where(np.diff(f) > 1)[0] + 1)
        for s in seg:
            if len(s) < MIN_SEG:                       # a fragment this short has no trustworthy speed
                continue
            xy = P.pos[m, s]
            kk = min(k, len(s) if len(s) % 2 else len(s) - 1)
            v = np.gradient(xy, axis=0) * FPS
            v = uniform_filter1d(v, kk, axis=0, mode="nearest")
            vv = np.minimum(np.hypot(v[:, 0], v[:, 1]), 9.0)
            vv[:EDGE] = np.nan                         # the first and last 0.4 s of a fragment are one-sided estimates
            vv[-EDGE:] = np.nan
            sp[m, s] = vv
    P.speed = sp


def runs(mask: np.ndarray, min_len: int):
    """Start/stop indices of True runs lasting at least min_len."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    ok = (e - s) >= min_len
    return list(zip(s[ok], e[ok]))


def player_table(P: Players):
    rows = []
    for m in range(len(P.pos)):
        if not P.counted()[m]:
            continue
        v = P.speed[m]
        seen = ~np.isnan(v)
        if seen.sum() < FPS * 2:
            continue
        dist = float(np.nansum(v[seen]) / FPS)
        sp = np.nan_to_num(v, nan=0)
        sprints = runs(sp > SPRINT, int(SPRINT_MIN * FPS))
        highs = runs(sp > HIGH, int(1.0 * FPS))
        rows.append({
            "track": int(P.ids[m]), "team": ["red", "white"][P.team[m]], "role": ROLES[P.role[m]],
            "seen_s": round(seen.sum() / FPS, 1), "distance_m": round(dist, 1),
            "avg_speed_ms": round(float(np.nanmean(v)), 2), "max_speed_ms": round(float(np.nanmax(v)), 2),
            "sprints": len(sprints), "high_speed_runs": len(highs),
            "first_s": round(np.where(seen)[0][0] / FPS, 1), "last_s": round(np.where(seen)[0][-1] / FPS, 1),
        })
    return rows


def possession(P: Players, ball_pos: np.ndarray, ball_ok: np.ndarray, near: float = 2.2, release: float = 4.0, hold: int = 6):
    """Who has the ball in every frame: -1 nobody, otherwise the track index.

    A player takes the ball when it is within `near` metres of their feet and they are the closest; they keep it until the
    ball is further than `release` or another player is closer than half of that for `hold` frames.
    """
    n = P.n
    owner = np.full(n, -1)
    cur = -1
    pending, pend_cnt = -1, 0
    counted = np.where(P.team >= 0)[0]
    for i in range(n):
        if not ball_ok[i]:
            owner[i] = cur if cur >= 0 and i > 0 and owner[i - 1] == cur else -1
            continue
        bp = ball_pos[i]
        d = np.linalg.norm(P.pos[counted, i] - bp, axis=1)
        d = np.where(np.isnan(d), 1e9, d)
        j = int(np.argmin(d)); dj = d[j]
        cand = counted[j] if dj < near else -1
        if cur >= 0:
            dc = np.linalg.norm(P.pos[cur, i] - bp)
            if np.isnan(dc) or dc > release:
                cur = -1
        if cand >= 0 and cand != cur:
            if cur < 0:
                cur = cand; pending, pend_cnt = -1, 0
            else:
                dcur = np.linalg.norm(P.pos[cur, i] - bp)
                if dj < 0.6 * dcur:
                    if pending == cand:
                        pend_cnt += 1
                    else:
                        pending, pend_cnt = cand, 1
                    if pend_cnt >= hold:
                        cur = cand; pending, pend_cnt = -1, 0
                else:
                    pending, pend_cnt = -1, 0
        owner[i] = cur
    return owner


def passes_and_turnovers(P: Players, owner: np.ndarray, ball_pos: np.ndarray, min_touch: int = 3, min_dist: float = 3.0):
    """Events from changes of the ball owner. A change inside a team with the ball travelling >= min_dist is a pass; a change
    between teams with the ball having moved is a turnover (interception or lost ball); a change between teams where the
    ball stayed put is a duel. Short flickers are removed first."""
    seg = []
    i = 0
    n = len(owner)
    while i < n:
        if owner[i] < 0:
            i += 1; continue
        j = i
        while j + 1 < n and owner[j + 1] == owner[i]:
            j += 1
        if j - i + 1 >= min_touch:
            seg.append([owner[i], i, j])
        i = j + 1
    ev = []
    for a, b in zip(seg[:-1], seg[1:]):
        if b[1] - a[2] > 4 * FPS:
            continue                                    # too long in between: the ball was lost track of
        ta, tb = P.team[a[0]], P.team[b[0]]
        pa = ball_pos[a[2]]; pb = ball_pos[b[1]]
        d = float(np.linalg.norm(pb - pa)) if not (np.isnan(pa).any() or np.isnan(pb).any()) else 0.0
        if ta == tb and d >= min_dist and a[0] != b[0]:
            ev.append({"type": "pass", "team": int(ta), "from": int(a[0]), "to": int(b[0]), "frame": int(a[2]), "end": int(b[1]), "dist": d})
        elif ta != tb and (b[1] - a[2]) <= 5 and d < 1.5:
            # the ball did not go anywhere: a 50-50 or a tackle, the owner simply changed
            ev.append({"type": "duel", "team": int(tb), "from": int(a[0]), "to": int(b[0]), "frame": int(a[2]), "end": int(b[1]), "dist": d})
        elif ta != tb:
            ev.append({"type": "turnover", "team": int(tb), "from": int(a[0]), "to": int(b[0]), "frame": int(a[2]), "end": int(b[1]), "dist": d})
    return seg, ev


def team_shape(P: Players, min_players: int = 4):
    """Per frame and team: players in view, centroid, width, depth and hull area of the outfield players seen."""
    n = P.n
    out = {}
    for t in (0, 1):
        sel = np.where((P.team == t) & (P.role != 3) & (P.role != 4))[0]
        cnt = np.zeros(n); cx = np.full(n, np.nan); cy = np.full(n, np.nan)
        wid = np.full(n, np.nan); dep = np.full(n, np.nan); area = np.full(n, np.nan)
        for i in range(n):
            q = P.pos[sel, i]
            q = q[~np.isnan(q[:, 0])]
            cnt[i] = len(q)
            if len(q) >= min_players:
                cx[i], cy[i] = q.mean(0)
                wid[i] = np.ptp(q[:, 1]); dep[i] = np.ptp(q[:, 0])
                if len(q) >= 3:
                    try:
                        area[i] = ConvexHull(q).volume
                    except Exception:
                        pass
        out[t] = {"count": cnt, "cx": cx, "cy": cy, "width": wid, "depth": dep, "area": area}
    return out


GRID = 1.0
GX = np.arange(-W.LENGTH / 2 + GRID / 2, W.LENGTH / 2, GRID)
GY = np.arange(-W.WIDTH / 2 + GRID / 2, W.WIDTH / 2, GRID)
GXX, GYY = np.meshgrid(GX, GY)
GRIDPTS = np.c_[GXX.ravel(), GYY.ravel()]


def view_mask(world: W.World, i: int) -> np.ndarray:
    """Which pitch cells the camera sees in frame i (below the far touchline of the crop, inside the picture)."""
    q = world.to_image(i, GRIDPTS)
    return ((q[:, 0] > 5) & (q[:, 0] < 1915) & (q[:, 1] > 350) & (q[:, 1] < 1075)).reshape(GXX.shape)


def voronoi(P: Players, i: int, include_gk: bool = True):
    """Label (0 red, 1 white, -1 nobody) of every pitch cell: the team of the closest player seen in frame i."""
    sel = np.where((P.team >= 0) & ~np.isnan(P.pos[:, i, 0]))[0]
    if not include_gk:
        sel = sel[(P.role[sel] != 3) & (P.role[sel] != 4)]
    if len(sel) < 2:
        return np.full(GXX.shape, -1), sel
    tree = cKDTree(P.pos[sel, i])
    _, nn = tree.query(GRIDPTS)
    return P.team[sel][nn].reshape(GXX.shape), sel


def frame_table(P: Players, world: W.World, owner: np.ndarray, ball_pos: np.ndarray, shape: dict, events: list):
    """One row per frame with everything the overlay and the report need. Also returns the heatmap accumulators."""
    n = P.n
    ctrl = np.full((n, 2), np.nan)                 # share of the visible pitch each team controls
    open_area = np.zeros((n, 2))                   # visible area controlled, m^2
    view_area = np.zeros(n)
    exposure = np.zeros(GXX.shape)                 # seconds each cell was in view
    control = np.zeros((2,) + GXX.shape)           # seconds each team controlled each cell
    occupancy = np.zeros((2,) + GXX.shape)         # seconds players of a team stood in each cell (player-seconds)
    for i in range(n):
        vm = view_mask(world, i)
        lab, sel = voronoi(P, i)
        a = vm.sum() * GRID * GRID
        view_area[i] = a
        exposure += vm / FPS
        if len(sel) >= 4 and a > 0:
            for t in (0, 1):
                m = (lab == t) & vm
                open_area[i, t] = m.sum() * GRID * GRID
                ctrl[i, t] = m.sum() * GRID * GRID / a
                control[t] += m / FPS
        for m_ in range(len(P.pos)):
            if P.team[m_] >= 0 and not np.isnan(P.pos[m_, i, 0]):
                ix = int((P.pos[m_, i, 0] + W.LENGTH / 2) // GRID); iy = int((P.pos[m_, i, 1] + W.WIDTH / 2) // GRID)
                if 0 <= ix < GXX.shape[1] and 0 <= iy < GXX.shape[0]:
                    occupancy[P.team[m_], iy, ix] += 1 / FPS
    # cumulative numbers
    dist = np.zeros((n, 2))
    sp = np.nan_to_num(P.speed, nan=0.0)
    for t in (0, 1):
        sel = np.where((P.team == t))[0]
        dist[:, t] = np.cumsum(sp[sel].sum(0) / FPS)
    tm = np.where(owner >= 0, P.team[np.maximum(owner, 0)], -1)
    poss = np.stack([np.cumsum(tm == 0), np.cumsum(tm == 1)], 1).astype(float)
    passes = np.zeros((n, 2), int); turn = np.zeros((n, 2), int)
    for e in events:
        if e["type"] in ("pass", "turnover"):
            (passes if e["type"] == "pass" else turn)[e["end"]:, e["team"]] += 1
    bspeed = np.full(n, np.nan)
    if len(ball_pos) > 6:
        v = np.linalg.norm(ball_pos[6:] - ball_pos[:-6], axis=1) * FPS / 6
        bspeed[3:-3] = np.minimum(v, 33.0)
    return {"ctrl": ctrl, "open_area": open_area, "view_area": view_area, "dist": dist, "poss": poss, "passes": passes,
            "turn": turn, "bspeed": bspeed, "owner_team": tm, "exposure": exposure, "control": control, "occupancy": occupancy,
            "shape": shape}
