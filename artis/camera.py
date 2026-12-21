"""Camera motion of a Veo style virtual camera: it only pans and zooms, so two frames are related by a homography.

This file measures that homography between every pair of neighbouring frames (SIFT features on the trees, stands and
pitch, RANSAC throws away the players). Chaining them gives every frame's view relative to frame 0.
"""
from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np

SCALE = 0.5                     # features are found on a half size grey image
WATERMARK = (1650, 930, 1920, 1080)   # Veo logo, always at the same pixels, must never be matched


def _mask(shape):
    m = np.full(shape, 255, np.uint8)
    x0, y0, x1, y1 = (int(v * SCALE) for v in WATERMARK)
    m[y0:y1, x0:x1] = 0
    return m


def _features(sift, frame, mask):
    g = cv2.cvtColor(cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    kp, des = sift.detectAndCompute(g, mask)
    return np.float32([k.pt for k in kp]), des


def _pair(matcher, a, b):
    """Homography that maps points of frame b onto frame a (full resolution pixels), with inlier count."""
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(pa) < 12 or len(pb) < 12:
        return np.eye(3), 0, 99.0
    good = [m for m, n in matcher.knnMatch(db, da, k=2) if m.distance < 0.72 * n.distance]
    if len(good) < 12:
        return np.eye(3), 0, 99.0
    src = pb[[m.queryIdx for m in good]]
    dst = pa[[m.trainIdx for m in good]]
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 1.5, maxIters=3000, confidence=0.999)
    if H is None:
        return np.eye(3), 0, 99.0
    inl = inl.ravel().astype(bool)
    err = np.linalg.norm(cv2.perspectiveTransform(src[inl][None], H)[0] - dst[inl], axis=1)
    S = np.diag([SCALE, SCALE, 1.0])
    return np.linalg.inv(S) @ H @ S, int(inl.sum()), float(np.sqrt((err ** 2).mean()))


def _worker(args):
    video, i0, i1 = args
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    sift = cv2.SIFT_create(nfeatures=3000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    mask = None
    prev, out = None, []
    for i in range(i0, i1 + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if mask is None:
            mask = _mask((int(frame.shape[0] * SCALE), int(frame.shape[1] * SCALE)))
        cur = _features(sift, frame, mask)
        if prev is not None:
            out.append(_pair(matcher, prev, cur))
        prev = cur
    return i0, out


def frame_to_frame(video: Path, n_frames: int, workers: int = 14, chunk: int = 150):
    """H[i] maps frame i+1 onto frame i. Returns (H, inliers, rms)."""
    jobs = [(video, a, min(a + chunk, n_frames - 1)) for a in range(0, n_frames - 1, chunk)]
    with mp.Pool(workers) as pool:
        results = dict(pool.map(_worker, jobs))
    H, inl, rms = [], [], []
    for _, a, _ in sorted(jobs, key=lambda j: j[1]):
        for h, n, e in results[a]:
            H.append(h)
            inl.append(n)
            rms.append(e)
    return np.array(H), np.array(inl), np.array(rms)


def chain(H_step: np.ndarray) -> np.ndarray:
    """Frame t to frame 0 homographies from the step homographies."""
    out = np.empty((len(H_step) + 1, 3, 3))
    out[0] = np.eye(3)
    for t in range(len(H_step)):
        out[t + 1] = out[t] @ H_step[t]
        out[t + 1] /= out[t + 1][2, 2]
    return out


if __name__ == "__main__":
    import sys
    import time
    video = Path(sys.argv[1])
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t0 = time.time()
    H, inl, rms = frame_to_frame(video, n)
    np.savez_compressed(sys.argv[2], H=H, inliers=inl, rms=rms)
    print(f"{len(H)} steps in {time.time() - t0:.0f}s, inliers median {np.median(inl):.0f} min {inl.min()}, "
          f"rms median {np.median(rms):.2f}px, weak steps (<40 inliers): {(inl < 40).sum()}")
