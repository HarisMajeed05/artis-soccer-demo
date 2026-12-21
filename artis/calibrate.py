"""Place the camera in the pitch, once, from the white lines.

The bundle adjustment (rotation.py) gives the camera's rotation and zoom for every keyframe but nothing about where the
pitch is. Here we find, from the lines in a few frames spread over the clip, the remaining unknowns: where the camera
stands (X, Y, height) and how the reference camera is oriented against the pitch. The pitch is taken as 105 x 68 m
(the ground map of the line pixels in the report confirms: goal lines at +-52.5, touch lines at +-34, boxes at +-36).

Step 1 uses only the centre circle and halfway line (they are in view at 5, 210, 270 and 290 s) starting from a rough
hand estimate; step 2 adds the outline and the penalty areas of all frames and polishes with the full 105 x 68 template.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import calib, lines, pitch, rotation

FPS = 30000 / 1001
CAP = 25.0
LENGTH, WIDTH = 105.0, 68.0
TIMES = [5, 25, 45, 65, 90, 110, 130, 150, 175, 200, 225, 250, 270, 290]
CENTRE_TIMES = [5, 210, 270, 290]
START = dict(pan=0.33, tilt=0.16, C=(1.3, -37.5, 5.5), frame_t=270)       # hand estimate from one frame


def _resample(poly, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    u = np.linspace(0, d[-1], n)
    return np.c_[np.interp(u, d, poly[:, 0]), np.interp(u, d, poly[:, 1])]


class Fit:
    def __init__(self, video: Path, rotation_npz: Path, times=TIMES):
        rot = np.load(rotation_npz)
        self.F, self.key = rot["f"], int(rot["key"])
        self.RK = rotation.rodrigues(rot["rvec"])
        cap = cv2.VideoCapture(str(video))
        self.times, self.kidx, self.frames, self.fields = list(times), [], [], []
        for t in times:
            k = int(round(t * FPS / self.key))
            cap.set(cv2.CAP_PROP_POS_FRAMES, k * self.key)
            ok, f = cap.read()
            self.kidx.append(k); self.frames.append(f)
            self.fields.append(lines.distance_field(lines.line_mask(f)))
        self.nominal = {k: max(2, int(np.ceil(np.sum(np.linalg.norm(np.diff(v, axis=0), axis=1)) / 0.6)))
                        for k, v in pitch.lines(LENGTH, WIDTH, parts=("centre", "outline", "boxes")).items()}

    def template(self, parts, step=0.6):
        return {k: _resample(v, int(self.nominal[k] * 0.6 / step)) for k, v in pitch.lines(LENGTH, WIDTH, parts=parts).items()}

    def H(self, k, Rg, C):
        return calib.K(self.F[k]) @ self.RK[k] @ Rg @ np.column_stack([[1.0, 0, 0], [0, 1.0, 0], -np.asarray(C)])

    def residuals(self, v, parts, use, collect=False):
        Rg = cv2.Rodrigues(np.asarray(v[:3]))[0]; C = v[3:6]
        tp = self.template(parts)
        out, info = [], []
        for j in use:
            Hm = self.H(self.kidx[j], Rg, C)
            for name, pts in tp.items():
                q, ok = calib.project(Hm, pts)
                ok = ok & (np.abs(q[:, 0]) < 8000) & (np.abs(q[:, 1]) < 8000)
                d = np.where(ok, calib.sample_field(self.fields[j], q), np.nan)
                vis = ~np.isnan(d)
                miss = CAP if name == "circle" else 0.0            # the circle is fully in view in the frames used for it
                out.append(np.where(vis, np.minimum(d, CAP), miss))
                if collect:
                    info.append((self.times[j], name, int(vis.sum()), float(np.nanmean(d)) if vis.any() else np.nan))
        return (np.concatenate(out), info) if collect else np.concatenate(out)

    def run(self, log=print):
        k0 = int(round(START["frame_t"] * FPS / self.key))
        Rg0 = self.RK[k0].T @ calib.rotation(START["pan"], START["tilt"], 0.0)
        v = np.concatenate([cv2.Rodrigues(Rg0)[0].ravel(), START["C"]])
        centre = [j for j, t in enumerate(self.times) if t in CENTRE_TIMES]
        # step 1: circle and halfway line only, free pitch size is not needed (the circle is 9.15 m)
        lo = np.array([-3.2, -3.2, -3.2, -30, -90, 1.5]); hi = np.array([3.2, 3.2, 3.2, 30, -8, 25])
        xs = [0.1, 0.1, 0.1, 3, 5, 2]
        r = least_squares(lambda x: self.residuals(x, ("centre",), centre), v, bounds=(lo, hi), loss="soft_l1", f_scale=4.0, max_nfev=200, x_scale=xs)
        log(f"step 1 cost {r.cost:.0f}  camera at {np.round(r.x[3:6], 2)}")
        # step 2: everything, all frames, nearby bounds
        lo2, hi2 = r.x - [0.3, 0.3, 0.3, 4, 4, 2], r.x + [0.3, 0.3, 0.3, 4, 4, 2]
        allj = list(range(len(self.times)))
        r2 = least_squares(lambda x: self.residuals(x, ("centre", "outline", "boxes"), allj), r.x, bounds=(lo2, hi2), loss="soft_l1",
                           f_scale=3.0, max_nfev=300, x_scale=[0.05, 0.05, 0.05, 1, 1, 1])
        log(f"step 2 cost {r2.cost:.0f}  camera at {np.round(r2.x[3:6], 2)}")
        _, info = self.residuals(r2.x, ("centre", "outline", "boxes"), allj, True)
        return r2.x, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("rotation"); ap.add_argument("out")
    a = ap.parse_args()
    fit = Fit(Path(a.video), Path(a.rotation))
    v, info = fit.run()
    err = [m for t, n, c, m in info if c > 20 and not np.isnan(m)]
    Path(a.out).write_text(json.dumps({"camera": v.tolist(), "length": LENGTH, "width": WIDTH,
                                       "line_error_px_median": float(np.median(err)), "line_error_px_p90": float(np.percentile(err, 90))}, indent=1))
    print(f"line distance (px) median {np.median(err):.1f}, 90th percentile {np.percentile(err, 90):.1f}")


if __name__ == "__main__":
    main()
