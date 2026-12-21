"""Ball: pick the one real ball out of the detector's candidates with a Viterbi path over the whole clip.

Every frame has up to K candidates (socks, penalty spots, bright objects in the stands are among them). A path may skip
frames (the ball is hidden behind a player or too small) but each jump between candidates must be physically possible,
candidates that sit in the same place for most of the clip (marks on the pitch) are discouraged, and so are candidates
inside the body of a player.
"""
from __future__ import annotations

import numpy as np

from . import world as W

FPS = 30000 / 1001
K = 10                    # candidates kept per frame
GAP = 20                  # longest hidden stretch the path may bridge (frames)
VMAX = 28.0               # m/s, a hard kick of a youth player is below this
MISS = 1.0                # cost per frame without a ball
MARGIN = 3.0


def candidates(det, world: W.World, extra=None):
    fr, box, conf = det["b_frame"], det["b_box"], det["b_conf"]
    if extra is not None and len(extra["frame"]):
        fr = np.r_[fr, extra["frame"]]; box = np.vstack([box, extra["box"]]); conf = np.r_[conf, extra["conf"]]
    centre = np.c_[(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2]
    order = np.argsort(fr, kind="stable")
    fr, box, conf, centre = fr[order], box[order], conf[order], centre[order]
    xy = np.zeros((len(fr), 2))
    starts = np.searchsorted(fr, np.arange(world.n + 1))
    for i in range(world.n):
        a, b = starts[i], starts[i + 1]
        if b > a:
            xy[a:b] = world.to_pitch(i, centre[a:b])
    on = (np.abs(xy[:, 0]) < W.LENGTH / 2 + MARGIN) & (np.abs(xy[:, 1]) < W.WIDTH / 2 + MARGIN) & (centre[:, 1] > 340)
    return fr[on], box[on], conf[on], xy[on], centre[on]


def static_penalty(xy: np.ndarray, conf: np.ndarray, cell: float = 0.6, frames_limit: int = 220) -> np.ndarray:
    """Spots where candidates keep appearing for far longer than a ball would rest there."""
    ij = np.floor(xy / cell).astype(int)
    key = ij[:, 0] * 100000 + ij[:, 1]
    # smooth over neighbouring cells so a small shift does not split a spot
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    total = cnt[inv].astype(float)
    pen = np.clip((total - frames_limit) / frames_limit, 0, 2.0)
    return pen


def body_penalty(frames, centre, person_boxes, starts_p):
    """Candidates inside a person's upper body are socks, hands or numbers on shirts."""
    pen = np.zeros(len(frames))
    for i in np.unique(frames):
        a, b = starts_p[i], starts_p[i + 1]
        if b == a:
            continue
        m = np.where(frames == i)[0]
        pb = person_boxes[a:b]
        for j in m:
            cx, cy = centre[j]
            inside = (cx > pb[:, 0]) & (cx < pb[:, 2]) & (cy > pb[:, 1]) & (cy < pb[:, 1] + 0.72 * (pb[:, 3] - pb[:, 1]))
            if inside.any():
                pen[j] = 1.0
    return pen


def track(det, world: W.World, person_det=None, verbose=True, extra=None):
    fr, box, conf, xy, centre = candidates(det, world, extra)
    pen = static_penalty(xy, conf)
    if person_det is not None:
        pf = person_det["p_frame"]
        order = np.argsort(pf, kind="stable")
        pb = person_det["p_box"][order][person_det["p_conf"][order] > 0.3]
        pfs = pf[order][person_det["p_conf"][order] > 0.3]
        starts_p = np.searchsorted(pfs, np.arange(world.n + 1))
        pen = pen + 1.2 * body_penalty(fr, centre, pb, starts_p)
    unary = 1.0 - 2.6 * conf + 1.6 * pen
    # keep the K best per frame by unary cost
    starts = np.searchsorted(fr, np.arange(world.n + 1))
    node_idx = []
    for i in range(world.n):
        a, b = starts[i], starts[i + 1]
        if b == a:
            node_idx.append(np.zeros(0, int)); continue
        o = np.argsort(unary[a:b])[:K] + a
        node_idx.append(o)
    # DP: best[i][k] = min cost of a path whose last chosen candidate is node k at frame i
    best = [None] * world.n
    back = [None] * world.n
    far_val, far_ptr = 0.0 + MISS * 1, (-1, -1)       # the virtual start before frame 0: cost MISS per hidden frame
    for i in range(world.n):
        j_new = i - GAP - 1                            # frames that just became "too far back" to bridge directly
        if j_new >= 0 and best[j_new] is not None:
            k = best[j_new].argmin()
            v = best[j_new][k] - MISS * j_new
            if v < far_val - MISS * 0 - 1e-12 + 0:
                far_val, far_ptr = v, (j_new, k)
        idx = node_idx[i]
        if len(idx) == 0:
            continue
        # a restart after a long hole: pay MISS per hidden frame, no speed limit (the ball may have been anywhere)
        cost = unary[idx] + far_val + MISS * (i - 1)
        bp = np.tile(np.array(far_ptr), (len(idx), 1))
        for g in range(1, GAP + 1):
            j = i - g
            if j < 0:
                break
            pj = node_idx[j]
            if len(pj) == 0 or best[j] is None:
                continue
            d = np.linalg.norm(xy[idx][:, None, :] - xy[pj][None, :, :], axis=2)         # (k, kj)
            v = d / (g / FPS)
            trans = np.where(v > VMAX, 1e3, (v / 14.0) ** 2) + MISS * (g - 1)
            tot = best[j][None, :] + trans
            m = tot.argmin(1)
            val = tot[np.arange(len(idx)), m] + unary[idx]
            better = val < cost
            cost = np.where(better, val, cost)
            bp[better, 0] = j
            bp[better, 1] = m[better]
        best[i] = cost
        back[i] = bp
    # end: choose the best final node in the last GAP frames (plus the MISS for the trailing frames)
    bestv, bi, bk = 1e18, -1, -1
    for i in range(world.n - 1, max(world.n - 1 - GAP, -1), -1):
        if best[i] is None:
            continue
        k = best[i].argmin()
        v = best[i][k] + MISS * (world.n - 1 - i)
        if v < bestv:
            bestv, bi, bk = v, i, k
    path = []
    i, k = bi, bk
    while i >= 0 and k >= 0:
        path.append((i, node_idx[i][k]))
        j, m = back[i][k]
        i, k = j, m
    path.reverse()
    # arrays
    n = world.n
    pos = np.full((n, 2), np.nan); cf = np.zeros(n); px = np.full((n, 2), np.nan); measured = np.zeros(n, bool)
    for i, ni in path:
        pos[i] = xy[ni]; cf[i] = conf[ni]; px[i] = centre[ni]; measured[i] = True
    return {"pos": pos, "conf": cf, "px": px, "measured": measured, "path_frames": np.array([p[0] for p in path])}


def interpolate(res: dict, max_gap: int = GAP):
    """Fill short holes by straight-line interpolation, longer ones stay NaN."""
    pos = res["pos"].copy()
    n = len(pos)
    have = np.where(res["measured"])[0]
    filled = np.zeros(n, bool)
    for a, b in zip(have[:-1], have[1:]):
        if 1 < b - a <= max_gap:
            for c in range(2):
                pos[a + 1:b, c] = np.linspace(pos[a, c], pos[b, c], b - a + 1)[1:-1]
            filled[a + 1:b] = True
    return pos, filled


def zoom_search(video, world: W.World, res: dict, model_path, half: int = 220, scale: float = 2.8, max_gap: int = 60, log=print):
    """Second look for the ball in the frames where the path had to be interpolated.

    Around the interpolated position a 440 x 440 px window is cut out, enlarged 2.8x and shown to the detector again: the ball
    is then 16-20 px wide instead of 6-8 and its confidence roughly doubles.
    """
    import cv2
    from ultralytics import YOLO
    measured, pos = res["measured"], res["pos"]
    have = np.where(measured)[0]
    todo = {}
    for a, b in zip(have[:-1], have[1:]):
        g = b - a
        if 1 < g <= max_gap:
            for i in range(a + 1, b):
                p = pos[a] + (pos[b] - pos[a]) * (i - a) / g
                todo[i] = p
    log(f"  zoomed second look at {len(todo)} frames")
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(video))
    fr_out, box_out, conf_out = [], [], []
    batch, meta = [], []

    def flush():
        if not batch:
            return
        out = model.predict(batch, imgsz=int(2 * half * scale) // 32 * 32, classes=[32], conf=0.03, verbose=False, half=True)
        for r, (i, x0, y0) in zip(out, meta):
            b = r.boxes
            if len(b):
                xyxy = b.xyxy.cpu().numpy() / scale
                for bb, cc in zip(xyxy, b.conf.cpu().numpy()):
                    fr_out.append(i); box_out.append([bb[0] + x0, bb[1] + y0, bb[2] + x0, bb[3] + y0]); conf_out.append(cc)
        batch.clear(); meta.clear()

    last = max(todo) if todo else -1
    i = 0
    first = min(todo) if todo else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    i = first
    while i <= last:
        ok, f = cap.read()
        if not ok:
            break
        if i in todo:
            c = world.to_image(i, todo[i][None])[0]
            x0 = int(np.clip(c[0] - half, 0, 1920 - 2 * half)); y0 = int(np.clip(c[1] - half, 340, 1080 - 2 * half))
            crop = f[y0:y0 + 2 * half, x0:x0 + 2 * half]
            batch.append(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)); meta.append((i, x0, y0))
            if len(batch) >= 16:
                flush()
        i += 1
    flush()
    return {"frame": np.array(fr_out, int), "box": np.array(box_out, float).reshape(-1, 4), "conf": np.array(conf_out, float)}
