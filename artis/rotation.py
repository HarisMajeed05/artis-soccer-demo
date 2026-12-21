"""Per keyframe pan / tilt / roll and focal length of the virtual camera, by bundle adjustment.

A Veo camera sits still and only rotates and zooms. Every keyframe (every KEY frames) gets a rotation R_k and a focal length
f_k, and SIFT matches between keyframes at several time gaps (all kept by RANSAC, so players do not count) pin them down.
Long gaps are what fixes the focal length and stops the drift that a plain chain of neighbour homographies has.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from . import camera

KEY = 10                   # frames between keyframes
GAPS = (1, 3, 9)           # keyframe distances that are matched
PER_PAIR = 120             # matches kept per pair
CX, CY = 960.0, 540.0
F0 = 1245.0


def _worker(args):
    video, ka, kb, n_keys = args
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(video))
    kend = min(kb + max(GAPS), n_keys - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ka * KEY)
    sift = cv2.SIFT_create(nfeatures=3500)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    feats, mask = {}, None
    for i in range(ka * KEY, kend * KEY + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if i % KEY == 0:
            if mask is None:
                mask = camera._mask((int(frame.shape[0] * camera.SCALE), int(frame.shape[1] * camera.SCALE)))
            feats[i // KEY] = camera._features(sift, frame, mask)
    rng = np.random.default_rng(ka)
    out = []
    for j in range(ka, kb + 1):
        for g in GAPS:
            k = j + g
            if j not in feats or k not in feats:
                continue
            (pj, dj), (pk, dk) = feats[j], feats[k]
            if dj is None or dk is None or len(pj) < 20 or len(pk) < 20:
                continue
            good = [m for m, n in bf.knnMatch(dk, dj, k=2) if m.distance < 0.75 * n.distance]
            if len(good) < 25:
                continue
            src = pk[[m.queryIdx for m in good]] / camera.SCALE        # points of keyframe k, full resolution
            dst = pj[[m.trainIdx for m in good]] / camera.SCALE        # the same points in keyframe j
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, maxIters=3000, confidence=0.999)
            if H is None:
                continue
            inl = inl.ravel().astype(bool)
            if inl.sum() < 25:
                continue
            s, d = src[inl], dst[inl]
            if len(s) > PER_PAIR:
                pick = rng.choice(len(s), PER_PAIR, replace=False)
                s, d = s[pick], d[pick]
            out.append((j, k, s.astype(np.float32), d.astype(np.float32)))
    return out


def collect_pairs(video: Path, n_frames: int, workers: int = 14, chunk: int = 20):
    n_keys = (n_frames - 1) // KEY + 1
    jobs = [(video, a, min(a + chunk - 1, n_keys - 1), n_keys) for a in range(0, n_keys, chunk)]
    with mp.Pool(workers) as pool:
        parts = pool.map(_worker, jobs)
    return [p for part in parts for p in part], n_keys


def rodrigues(rv: np.ndarray) -> np.ndarray:
    """(N,3) axis-angle to (N,3,3) rotations."""
    th = np.linalg.norm(rv, axis=1, keepdims=True)
    k = rv / np.maximum(th, 1e-12)
    th = th[:, 0]
    c, s = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
    kx = np.zeros((len(rv), 3, 3))
    kx[:, 0, 1], kx[:, 0, 2] = -k[:, 2], k[:, 1]
    kx[:, 1, 0], kx[:, 1, 2] = k[:, 2], -k[:, 0]
    kx[:, 2, 0], kx[:, 2, 1] = -k[:, 1], k[:, 0]
    return np.eye(3) + s * kx + (1 - c) * (kx @ kx)


def _arrays(pairs):
    J = np.concatenate([np.full(len(p[2]), p[0], np.int32) for p in pairs])
    Kk = np.concatenate([np.full(len(p[2]), p[1], np.int32) for p in pairs])
    Xk = np.concatenate([p[2] for p in pairs]).astype(np.float64)
    Xj = np.concatenate([p[3] for p in pairs]).astype(np.float64)
    return J, Kk, Xk, Xj


def residuals(v, n_keys, J, Kk, Xk, Xj):
    rv = np.vstack([np.zeros((1, 3)), v[:3 * (n_keys - 1)].reshape(-1, 3)])
    f = v[3 * (n_keys - 1):]
    R = rodrigues(rv)
    ray = np.stack([(Xk[:, 0] - CX) / f[Kk], (Xk[:, 1] - CY) / f[Kk], np.ones(len(Xk))], 1)
    # camera k ray -> world -> camera j ray, with R the world to camera rotation
    Rjk = np.einsum("nab,ncb->nac", R[J], R[Kk])
    r = np.einsum("nab,nb->na", Rjk, ray)
    pred = np.stack([f[J] * r[:, 0] / r[:, 2] + CX, f[J] * r[:, 1] / r[:, 2] + CY], 1)
    return (pred - Xj).ravel()


def initial_rotations(pairs, n_keys):
    """Neighbour rotations by orthogonal Procrustes with the guessed focal length, chained."""
    rel = {}
    for j, k, s, d in pairs:
        if k - j != 1:
            continue
        a = np.c_[(d[:, 0] - CX) / F0, (d[:, 1] - CY) / F0, np.ones(len(d))]
        b = np.c_[(s[:, 0] - CX) / F0, (s[:, 1] - CY) / F0, np.ones(len(s))]
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        U, _, Vt = np.linalg.svd(a.T @ b)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        rel[j] = U @ D @ Vt                      # ray in k = R ray in j  ->  R_j R_k^T
    Rs = [np.eye(3)]
    for k in range(1, n_keys):
        Rjk = rel.get(k - 1, np.eye(3))           # maps camera k rays into camera k-1
        # world to camera: R_k = R_{k-1} (R_{k-1}^T-rotation) -> R_j R_k^T = Rjk  =>  R_k = Rjk^T R_j
        Rs.append(Rjk.T @ Rs[-1])
    return np.array([cv2.Rodrigues(R)[0].ravel() for R in Rs])


def bundle_adjust(pairs, n_keys, verbose=True):
    J, Kk, Xk, Xj = _arrays(pairs)
    rv0 = initial_rotations(pairs, n_keys)
    v0 = np.concatenate([rv0[1:].ravel(), np.full(n_keys, F0)])
    n_res = 2 * len(J)
    rows = np.arange(len(J))
    rr, cc = [], []
    for who in (J, Kk):
        for a in range(3):
            sel = who > 0
            for off in (0, 1):
                rr.append(2 * rows[sel] + off)
                cc.append(3 * (who[sel] - 1) + a)
        for off in (0, 1):
            rr.append(2 * rows + off)
            cc.append(3 * (n_keys - 1) + who)
    rr, cc = np.concatenate(rr), np.concatenate(cc)
    sp = coo_matrix((np.ones(len(rr), np.uint8), (rr, cc)), shape=(n_res, len(v0))).tocsr()
    t0 = time.time()
    r = least_squares(residuals, v0, jac_sparsity=sp, args=(n_keys, J, Kk, Xk, Xj), loss="soft_l1", f_scale=2.0,
                      x_scale="jac", tr_solver="lsmr", max_nfev=200, verbose=2 if verbose else 0)
    rv = np.vstack([np.zeros((1, 3)), r.x[:3 * (n_keys - 1)].reshape(-1, 3)])
    f = r.x[3 * (n_keys - 1):]
    res = residuals(r.x, n_keys, J, Kk, Xk, Xj).reshape(-1, 2)
    err = np.linalg.norm(res, axis=1)
    print(f"bundle adjustment {time.time() - t0:.0f}s: {len(J)} matches, median error {np.median(err):.2f}px, "
          f"90th {np.percentile(err, 90):.2f}px, f range {f.min():.0f}..{f.max():.0f}")
    return rv, f


if __name__ == "__main__":
    import sys
    video = Path(sys.argv[1])
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t0 = time.time()
    pairs, n_keys = collect_pairs(video, n)
    print(f"{len(pairs)} keyframe pairs in {time.time() - t0:.0f}s", flush=True)
    rv, f = bundle_adjust(pairs, n_keys)
    np.savez_compressed(sys.argv[2], rvec=rv, f=f, key=KEY)
