"""Multi-person tracking in pitch metres.

Constant-velocity Kalman filter per player, Hungarian assignment per frame with a Mahalanobis gate and a role-agreement
penalty, tentative tracks that must prove themselves, then a Rauch-Tung-Striebel smoother over each finished track and a
second pass that joins tracks broken by occlusion or by the camera panning away.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

FPS = 30000 / 1001
DT = 1 / FPS
ACCEL = 4.0                  # m/s^2, 1 sigma of unmodelled acceleration (a sprint start is about 4)
R_FLOOR = 0.25               # m, the foot point is never trusted better than this
GATE = 3.5                   # Mahalanobis distance
MAX_COAST = 60               # frames a track survives without a detection (2 s)
CONF_BIRTH = 0.25
F = np.array([[1, 0, DT, 0], [0, 1, 0, DT], [0, 0, 1, 0], [0, 0, 0, 1.0]])
G = np.array([[DT ** 2 / 2, 0], [0, DT ** 2 / 2], [DT, 0], [0, DT]])
Q = ACCEL ** 2 * G @ G.T
Hm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


@dataclass
class Track:
    id: int
    x: np.ndarray
    P: np.ndarray
    role_sum: np.ndarray
    start: int
    last_hit: int
    hits: int = 1
    frames: list = field(default_factory=list)
    xf: list = field(default_factory=list)      # filtered state per frame
    Pf: list = field(default_factory=list)
    xp: list = field(default_factory=list)      # predicted state per frame
    Pp: list = field(default_factory=list)
    det: list = field(default_factory=list)     # detection index or -1
    confirmed: bool = False
    dead: bool = False

    def role(self) -> np.ndarray:
        return self.role_sum / max(self.role_sum.sum(), 1e-9)


def _predict(t: Track):
    t.x = F @ t.x
    t.P = F @ t.P @ F.T + Q


def run(d, n_frames: int, verbose: bool = True):
    """d is people.Dets. Returns the list of finished tracks (still unsmoothed)."""
    starts = np.searchsorted(d.frame, np.arange(n_frames + 1))
    active: list[Track] = []
    done: list[Track] = []
    nid = 0
    for i in range(n_frames):
        a, b = starts[i], starts[i + 1]
        idx = np.arange(a, b)
        for t in active:
            _predict(t)
            t.xp.append(t.x.copy()); t.Pp.append(t.P.copy())
        matched_det = set()
        if len(active) and len(idx):
            cost = np.full((len(active), len(idx)), 1e6)
            for ti, t in enumerate(active):
                S0 = Hm @ t.P @ Hm.T
                for dj, j in enumerate(idx):
                    R = np.diag(np.maximum(d.sigma[j], R_FLOOR) ** 2)
                    S = S0 + R
                    r = d.xy[j] - t.x[:2]
                    if abs(r[0]) > 6 or abs(r[1]) > 6:
                        continue
                    m = float(np.sqrt(r @ np.linalg.solve(S, r)))
                    if m > GATE:
                        continue
                    agree = float(t.role() @ d.role_p[j])
                    cost[ti, dj] = m + 4.0 * (1 - agree) - 1.0 * d.conf[j]
            ri, ci = linear_sum_assignment(cost)
            for ti, dj in zip(ri, ci):
                if cost[ti, dj] >= 1e5:
                    continue
                t, j = active[ti], idx[dj]
                R = np.diag(np.maximum(d.sigma[j], R_FLOOR) ** 2)
                S = Hm @ t.P @ Hm.T + R
                K = t.P @ Hm.T @ np.linalg.inv(S)
                t.x = t.x + K @ (d.xy[j] - Hm @ t.x)
                t.P = (np.eye(4) - K @ Hm) @ t.P
                t.role_sum = t.role_sum + d.role_p[j] * d.conf[j]
                t.hits += 1
                t.last_hit = i
                t.det.append(j)
                matched_det.add(dj)
                if t.hits >= 5:
                    t.confirmed = True
            matched_track = {ti for ti, dj in zip(ri, ci) if cost[ti, dj] < 1e5}
        else:
            matched_track = set()
        for ti, t in enumerate(active):
            if ti not in matched_track:
                t.det.append(-1)
            t.frames.append(i); t.xf.append(t.x.copy()); t.Pf.append(t.P.copy())
        # births
        pos = np.array([t.x[:2] for t in active]) if active else np.zeros((0, 2))
        for dj, j in enumerate(idx):
            if dj in matched_det or d.conf[j] < CONF_BIRTH:
                continue
            if len(pos) and np.min(np.linalg.norm(pos - d.xy[j], axis=1)) < 0.9:
                continue                                    # a second box on a player we already follow
            x0 = np.array([d.xy[j][0], d.xy[j][1], 0.0, 0.0])
            P0 = np.diag([max(d.sigma[j][0], R_FLOOR) ** 2, max(d.sigma[j][1], R_FLOOR) ** 2, 4.0, 4.0])
            t = Track(nid, x0, P0, d.role_p[j] * d.conf[j] + 1e-6, i, i)
            nid += 1
            t.frames.append(i); t.xf.append(x0.copy()); t.Pf.append(P0.copy())
            t.xp.append(x0.copy()); t.Pp.append(P0.copy()); t.det.append(j)
            active.append(t)
            pos = np.vstack([pos, x0[:2]])
        # deaths
        keep = []
        for t in active:
            age = i - t.last_hit
            if age > MAX_COAST or (not t.confirmed and age > 8):
                t.dead = True
                done.append(t)
            else:
                keep.append(t)
        active = keep
        if verbose and i % 1500 == 0:
            print(f"  frame {i}: {len(active)} active, {len(done)} finished", flush=True)
    done.extend(active)
    return done


def trim_and_smooth(t: Track) -> dict | None:
    """Cut the trailing coasted frames, then run the RTS smoother."""
    det = np.array(t.det)
    hit = np.where(det >= 0)[0]
    if len(hit) < 8:
        return None
    lo, hi = hit[0], hit[-1]
    n = hi - lo + 1
    xf = np.array(t.xf[lo:hi + 1]); Pf = np.array(t.Pf[lo:hi + 1])
    xp = np.array(t.xp[lo:hi + 1]); Pp = np.array(t.Pp[lo:hi + 1])
    xs, Ps = xf.copy(), Pf.copy()
    for k in range(n - 2, -1, -1):
        C = Pf[k] @ F.T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
    return {"id": t.id, "frames": np.array(t.frames[lo:hi + 1]), "xs": xs, "sd": np.sqrt(np.maximum(
        np.array([np.diag(P)[:2] for P in Ps]), 0)), "det": det[lo:hi + 1], "role": t.role(), "hits": len(hit)}
