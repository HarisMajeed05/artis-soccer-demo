"""From raw person boxes to pitch positions and roles (red team, white team, referee, goalkeeper).

A box is a player candidate when its feet land on the pitch (plus a small margin) and its pixel height matches a person of
normal height standing at that spot (this removes the people in the stands and the staff behind the fences).
Roles come from shirt colour: a small classifier trained on the colours of the clearest detections of the clip itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from . import world as W

ROLES = ["red", "white", "referee", "gk_orange", "gk_blue", "other"]
MARGIN = 2.5                       # metres beyond the lines where a person still counts (assistant referees stand there)
H_RATIO = (0.62, 1.45)             # box height against the height of a 1.77 m person at that spot


@dataclass
class Dets:
    frame: np.ndarray        # (n,) frame number
    box: np.ndarray          # (n,4)
    conf: np.ndarray
    xy: np.ndarray           # (n,2) pitch metres of the feet
    sigma: np.ndarray        # (n,2) metres, 1 sigma of the foot position
    role_p: np.ndarray       # (n, len(ROLES)) role probabilities
    desc: np.ndarray


def project(det, world: W.World, conf_min: float = 0.12) -> Dets:
    fr, box, conf, desc = det["p_frame"], det["p_box"], det["p_conf"], det["p_desc"]
    keep = conf >= conf_min
    fr, box, conf, desc = fr[keep], box[keep], conf[keep], desc[keep]
    foot = np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]]
    xy = np.zeros((len(fr), 2))
    sig = np.zeros((len(fr), 2))
    ratio = np.zeros(len(fr))
    order = np.argsort(fr, kind="stable")
    fr, box, conf, desc, foot = fr[order], box[order], conf[order], desc[order], foot[order]
    starts = np.searchsorted(fr, np.arange(world.n + 1))
    for i in range(world.n):
        a, b = starts[i], starts[i + 1]
        if a == b:
            continue
        xy[a:b] = world.to_pitch(i, foot[a:b])
        mpp = world.metres_per_pixel(i, foot[a:b])
        sig[a:b] = 3.0 * mpp                           # a foot point is good to about 3 pixels
        hp = world.head_height_px(i, xy[a:b])
        ratio[a:b] = (box[a:b, 3] - box[a:b, 1]) / np.maximum(hp, 1.0)
    on = ((np.abs(xy[:, 0]) <= W.LENGTH / 2 + MARGIN) & (np.abs(xy[:, 1]) <= W.WIDTH / 2 + MARGIN)
          & (ratio > H_RATIO[0]) & (ratio < H_RATIO[1]))
    # wide boxes are two people merged or an arm span; the ratio test already limits the height
    sig = np.clip(sig, 0.08, 3.0)
    return Dets(fr[on], box[on], conf[on], xy[on], sig[on], np.zeros((on.sum(), len(ROLES))), desc[on])


def role_features(desc: np.ndarray) -> np.ndarray:
    lab = desc[:, :3] / 255.0
    frac = desc[:, 15:20]
    return np.c_[lab * 2.0, frac]


def train_roles(d: Dets, min_h: float = 36.0):
    """Label the clearest detections with simple colour rules, then let a kNN generalise to all of them."""
    h = d.box[:, 3] - d.box[:, 1]
    L, a, b = d.desc[:, 0], d.desc[:, 1], d.desc[:, 2]
    white, dark, red, yellow = d.desc[:, 15], d.desc[:, 16], d.desc[:, 17], d.desc[:, 18]
    good = (d.conf > 0.5) & (h > min_h)
    y = np.full(len(d.frame), -1)
    y[good & (yellow > 0.35) & (b > 160)] = ROLES.index("referee")
    y[good & (red > 0.25) & (a > 133) & (yellow < 0.15) & (b < 165)] = ROLES.index("red")
    y[good & (white > 0.12) & (red < 0.08) & (np.abs(a - 128) < 6) & (b < 160) & (yellow < 0.3)] = ROLES.index("white")
    y[good & (a > 140) & (b > 165) & (red < 0.3) & (yellow < 0.35) & (L > 110)] = ROLES.index("gk_orange")
    y[good & (b < 112) & (red < 0.05) & (white < 0.15)] = ROLES.index("gk_blue")
    sel = y >= 0
    clf = KNeighborsClassifier(25, weights="distance")
    X = role_features(d.desc)
    clf.fit(X[sel], y[sel])
    return clf, y


def assign_roles(d: Dets, clf) -> None:
    X = role_features(d.desc)
    p = clf.predict_proba(X)
    full = np.zeros((len(X), len(ROLES)))
    full[:, clf.classes_] = p
    d.role_p = full
