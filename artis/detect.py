"""The GPU stage: find every person and every ball candidate in every frame, and remember what the shirt looked like.

Players are 25 to 100 px tall here, so each frame is cut into 3 overlapping tiles that the detector sees at a larger
scale than the full frame (tiled detection found about 20 percent more people than the full frame at 1920 px).
Results go to out/detections.npz and are reused by every later step, so the GPU only runs once.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

TILES = 3
OVERLAP = 0.2
IMGSZ = 1280
PERSON_CONF = 0.10
BALL_CONF = 0.03
BATCH_FRAMES = 4


def tile_boxes(w: int, h: int):
    tw = int(w / TILES * (1 + OVERLAP))
    out = []
    for i in range(TILES):
        x0 = min(max(0, int(i * w / TILES - w / TILES * OVERLAP / 2)), w - tw)
        out.append((x0, 0, tw, h))
    return out


def shirt_descriptor(frame: np.ndarray, box) -> np.ndarray:
    """Colour of the upper body without the grass: Lab median (3), hue histogram (12), white/dark/red/yellow/other (5)."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h, w = y2 - y1, x2 - x1
    ya, yb = y1 + int(h * 0.15), y1 + int(h * 0.55)
    xa, xb = x1 + int(w * 0.2), x2 - int(w * 0.2)
    crop = frame[max(ya, 0):max(yb, ya + 1), max(xa, 0):max(xb, xa + 1)]
    if crop.size == 0:
        return np.zeros(20, np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] > 33) & (hsv[:, 0] < 90) & (hsv[:, 1] > 50)
    keep = ~grass
    if keep.sum() < 6:
        keep = np.ones(len(hsv), bool)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)[keep]
    hs = hsv[keep]
    sat = hs[:, 1] > 45
    hist = np.histogram(hs[sat, 0], bins=12, range=(0, 180))[0].astype(np.float32)
    hist /= max(hist.sum(), 1)
    n = len(hs)
    white = ((hs[:, 2] > 170) & (hs[:, 1] < 60)).sum() / n
    dark = (hs[:, 2] < 75).sum() / n
    red = (sat & ((hs[:, 0] < 9) | (hs[:, 0] > 165)) & (hs[:, 2] > 60)).sum() / n
    yellow = (sat & (hs[:, 0] >= 18) & (hs[:, 0] <= 34) & (hs[:, 2] > 120)).sum() / n
    other = max(0.0, 1.0 - white - dark - red - yellow)
    return np.concatenate([np.median(lab, axis=0), hist, [white, dark, red, yellow, other]]).astype(np.float32)


def run(video: Path, out: Path, model_path: Path, start: int = 0, end: int | None = None) -> None:
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n if end is None else min(end, n)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tiles = tile_boxes(w, h)
    model = YOLO(str(model_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    P_frame, P_box, P_conf, P_desc = [], [], [], []
    B_frame, B_box, B_conf = [], [], []
    t0 = time.time()
    i = start
    while i < end:
        frames, idx = [], []
        while len(frames) < BATCH_FRAMES and i < end:
            ok, f = cap.read()
            if not ok:
                i = end
                break
            frames.append(f)
            idx.append(i)
            i += 1
        if not frames:
            break
        crops = [f[y0:y0 + th, x0:x0 + tw] for f in frames for (x0, y0, tw, th) in tiles]
        results = model.predict(crops, imgsz=IMGSZ, conf=min(BALL_CONF, PERSON_CONF), classes=[0, 32], verbose=False,
                                half=True, batch=len(crops))
        for fi, (frame, fidx) in enumerate(zip(frames, idx)):
            persons, balls = [], []
            for ti, (x0, y0, tw, th) in enumerate(tiles):
                r = results[fi * len(tiles) + ti]
                for b in r.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    c, k = float(b.conf), int(b.cls)
                    # a box that touches a tile edge inside the picture is a cut off copy of someone the next tile sees whole
                    if (x1 < 3 and x0 > 0) or (x2 > tw - 3 and x0 + tw < w):
                        continue
                    box = (x1 + x0, y1 + y0, x2 + x0, y2 + y0)
                    if k == 0 and c >= PERSON_CONF:
                        persons.append((*box, c))
                    elif k == 32 and c >= BALL_CONF:
                        balls.append((*box, c))
            for lst, F, Bx, C, D in ((persons, P_frame, P_box, P_conf, P_desc), (balls, B_frame, B_box, B_conf, None)):
                if not lst:
                    continue
                bx = torch.tensor([v[:4] for v in lst])
                sc = torch.tensor([v[4] for v in lst])
                for j in torchvision.ops.nms(bx, sc, 0.5 if D is not None else 0.3).tolist():
                    F.append(fidx)
                    Bx.append(lst[j][:4])
                    C.append(lst[j][4])
                    if D is not None:
                        D.append(shirt_descriptor(frame, lst[j][:4]))
        if (idx[-1] - start) % 400 < BATCH_FRAMES:
            done = idx[-1] - start + 1
            rate = (time.time() - t0) / done
            print(f"detect {done}/{end - start}  {rate:.3f}s/frame  eta {(end - start - done) * rate / 60:.1f} min", flush=True)
    np.savez_compressed(
        out, p_frame=np.array(P_frame, np.int32), p_box=np.array(P_box, np.float32), p_conf=np.array(P_conf, np.float32),
        p_desc=np.array(P_desc, np.float32), b_frame=np.array(B_frame, np.int32), b_box=np.array(B_box, np.float32),
        b_conf=np.array(B_conf, np.float32), n_frames=np.int32(end), start=np.int32(start), size=np.array([w, h]))
    print(f"saved {out}: {len(P_frame)} person boxes, {len(B_frame)} ball candidates in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]),
        int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(sys.argv[5]) if len(sys.argv) > 5 else None)
