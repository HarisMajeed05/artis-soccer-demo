"""One-page summary figure: heatmaps, territory, possession over time, team shape, passes, speeds."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

from . import pitch, stats, world as W

RED = "#c62828"
BLUE = "#2f8fd8"          # the white team, drawn blue so it reads against the pitch and the lines
INK = "#1d2a33"
GRID = "#d5dbe0"
BG = "#f6f8f5"
FPS = stats.FPS


def draw_pitch(ax):
    ax.set_facecolor("#fbfcfa")
    for name, poly in pitch.lines(W.LENGTH, W.WIDTH, parts=("centre", "outline", "boxes")).items():
        ax.plot(poly[:, 0], poly[:, 1], color="#6b7780", lw=0.9, zorder=3)
    ax.set_xlim(-W.LENGTH / 2 - 1, W.LENGTH / 2 + 1); ax.set_ylim(W.WIDTH / 2 + 1, -W.WIDTH / 2 - 1)   # y down, like the camera
    ax.set_aspect("equal"); ax.axis("off")


def _heat(ax, field, exposure, cmap, vmax=None, min_exposure=3.0, title=""):
    f = gaussian_filter(np.nan_to_num(field), 1.6)
    e = gaussian_filter(exposure, 1.6)
    z = np.where(e > min_exposure * 0.2, f / np.maximum(e, 1e-6), np.nan)
    z = np.where(exposure > min_exposure, z, np.nan)
    vmax = vmax or np.nanpercentile(z, 99)
    ax.imshow(z, extent=[-W.LENGTH / 2, W.LENGTH / 2, W.WIDTH / 2, -W.WIDTH / 2], cmap=cmap, vmin=0, vmax=vmax, alpha=0.95, zorder=1, interpolation="bilinear")
    draw_pitch(ax)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=4)


def make(root: Path, res: dict):
    t, P, shape = res["table"], res["P"], res["shape"]
    n = P.n
    fs = pd.read_csv(root / "out" / "frame_stats.csv")
    players = pd.read_csv(root / "out" / "players.csv")
    ev = pd.read_csv(root / "out" / "events.csv")
    exposure = t["exposure"]
    warm_r = LinearSegmentedColormap.from_list("r", ["#fbfcfa", "#f6c9bd", "#e57363", "#a31515"])
    warm_b = LinearSegmentedColormap.from_list("b", ["#fbfcfa", "#c8e0f5", "#6aaee8", "#1b5fa8"])
    fig = plt.figure(figsize=(19, 12.6), facecolor=BG)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.25, 1, 1], hspace=0.32, wspace=0.24, left=0.04, right=0.985, top=0.915, bottom=0.05)
    fig.text(0.04, 0.965, "Match analytics: 5-minute clip", fontsize=20, color=INK, weight="bold")
    s = pd.read_json(root / "out" / "summary.json", typ="series")
    fig.text(0.04, 0.94, f"Red {s.possession_pct['red']:.0f}% - {s.possession_pct['white']:.0f}% White possession, "
             f"{s.passes['red'] + s.passes['white']} passes, {s.sprints} sprints, top speed {s.top_speed_kmh:.0f} km/h, ball in Red's attacking third {s.field_tilt_pct['red']:.0f}% of the time. "
             f"Attack goes to the {'left' if P.red_defends > 0 else 'right'} for Red. Everything is measured only where the camera looks.",
             fontsize=11, color="#4a5a66")

    # row 1: heatmaps and territory
    ax = fig.add_subplot(gs[0, 0:2]); _heat(ax, t["occupancy"][0], exposure, warm_r, title="Red team: where the players were (per second in view)")
    ax = fig.add_subplot(gs[0, 2:4]); _heat(ax, t["occupancy"][1], exposure, warm_b, title="White team: where the players were")
    ax = fig.add_subplot(gs[0, 4:6])
    share = np.where(exposure > 8.0, t["control"][0] / np.maximum(t["control"][0] + t["control"][1], 1e-6), np.nan)
    share = gaussian_filter(np.where(np.isnan(share), 0.5, share), 1.4)
    share = np.where(exposure > 8.0, share, np.nan)
    div = LinearSegmentedColormap.from_list("d", [BLUE, "#f1f3f2", RED])
    ax.imshow(share, extent=[-W.LENGTH / 2, W.LENGTH / 2, W.WIDTH / 2, -W.WIDTH / 2], cmap=div, vmin=0.2, vmax=0.8, zorder=1)
    draw_pitch(ax); ax.set_title("Space control: who is closest to each spot (red above 50%)", fontsize=11, color=INK, loc="left", pad=4)

    # row 3: possession over time, ball heat, passes
    ax = fig.add_subplot(gs[1, 0:2])
    win = 30
    nw = int(np.ceil(n / FPS / win))
    own = t["owner_team"]
    pr, pw = [], []
    for k in range(nw):
        a, b = int(k * win * FPS), int(min((k + 1) * win * FPS, n))
        r_, w_ = (own[a:b] == 0).sum(), (own[a:b] == 1).sum()
        pr.append(r_); pw.append(w_)
    pr, pw = np.array(pr, float), np.array(pw, float)
    tot = np.maximum(pr + pw, 1)
    x = np.arange(nw) * win
    ax.bar(x, pr / tot * 100, width=win * 0.92, color=RED, align="edge", label="Red")
    ax.bar(x, pw / tot * 100, width=win * 0.92, bottom=pr / tot * 100, color=BLUE, align="edge", label="White")
    ax.set_ylim(0, 100); ax.set_xlim(0, nw * win); ax.set_ylabel("% of the time the ball was controlled", fontsize=9)
    ax.set_title("Possession in 30 s blocks", fontsize=11, color=INK, loc="left"); ax.set_xlabel("seconds", fontsize=9)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 1.12))
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[1, 2:4])
    bp = res["ball_pos"]
    ok = ~np.isnan(bp[:, 0])
    H, xe, ye = np.histogram2d(bp[ok, 1], bp[ok, 0], bins=[np.arange(-W.WIDTH / 2, W.WIDTH / 2 + 1, 1), np.arange(-W.LENGTH / 2, W.LENGTH / 2 + 1, 1)])
    # per frame exposure of the cell, to remove the camera's bias
    ball_z = gaussian_filter(H, 2.0) / max(ok.sum(), 1) * 100
    ball_z = np.where(ball_z > 0.003, ball_z, np.nan)
    ax.imshow(ball_z, extent=[-W.LENGTH / 2, W.LENGTH / 2, W.WIDTH / 2, -W.WIDTH / 2], cmap=LinearSegmentedColormap.from_list("y", ["#fdf3cf", "#f7c948", "#e08a00", "#7a3b00"]), zorder=1)
    draw_pitch(ax); ax.set_title("Where the ball was (when located)", fontsize=11, color=INK, loc="left", pad=4)

    ax = fig.add_subplot(gs[1, 4:6])
    draw_pitch(ax)
    bposs = res["ball_pos"]
    for e in res["events"]:
        if e["type"] != "pass":
            continue
        a, b = bposs[e["frame"]], bposs[e["end"]]
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=[RED, BLUE][e["team"]], lw=1.8, shrinkA=0, shrinkB=0), zorder=5)
    ax.set_title(f"Passes ({s.passes['red']} red, {s.passes['white']} white)", fontsize=11, color=INK, loc="left", pad=4)

    # row 4: team shape over time, distance by player, speed distribution
    ax = fig.add_subplot(gs[2, 0:2])
    tt = np.arange(n) / FPS
    for team, col, name in ((0, RED, "Red"), (1, BLUE, "White")):
        a = pd.Series(shape[team]["area"]).where(shape[team]["count"] >= 6).rolling(int(8 * FPS), min_periods=int(2 * FPS), center=True).median()
        ax.plot(tt, a, color=col, lw=1.8, label=name)
    ax.set_ylabel("convex hull of the players in view, m²", fontsize=9); ax.set_xlabel("seconds", fontsize=9)
    ax.set_title("Team spacing (6 or more players in view)", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[2, 2:4])
    zones = s["distance_by_speed_band_m"]
    names = ["walk", "jog", "run", "sprint"]
    shades = {"red": ["#f3c7c0", "#e9877b", "#d1473c", "#8f1111"], "white": ["#cfe3f6", "#8fc0ec", "#3f93d8", "#145a9e"]}
    for xi, team in enumerate(["red", "white"]):
        left = 0
        for nm, col in zip(names, shades[team]):
            v = zones[team][nm]
            ax.barh(xi, v, left=left, color=col, edgecolor="white", height=0.62)
            if v > 500:
                ax.text(left + v / 2, xi, f"{nm}\n{v:.0f} m", ha="center", va="center", fontsize=8, color="white" if nm in ("run", "sprint") else INK)
            elif nm == "sprint":
                ax.text(left + v + 40, xi, f"sprint {v:.0f} m", ha="left", va="center", fontsize=8, color=INK)
            left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Red", "White"]); ax.invert_yaxis(); ax.set_xlim(0, 7200)
    ax.set_xlabel("metres run by the players in view (walk <7, jog 7-14, run 14-21, sprint >21 km/h)", fontsize=9)
    ax.set_title("Distance by speed band", fontsize=11, color=INK, loc="left")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

    ax = fig.add_subplot(gs[2, 4:6])
    for team, col, name in ((0, RED, "Red"), (1, BLUE, "White")):
        sel = np.where((P.team == team) & ((P.role == 0) | (P.role == 1)))[0]
        v = P.speed[sel].ravel() * 3.6
        v = v[~np.isnan(v)]
        h, e = np.histogram(v, bins=np.arange(0, 33, 2.0), density=True)
        ax.plot(e[:-1] + 1.0, h, color=col, lw=2, label=f"{name}  (median {np.median(v):.1f} km/h)")
    ax.axvline(stats.SPRINT * 3.6, color="#6b7780", ls="--", lw=1); ax.text(stats.SPRINT * 3.6 + 0.3, ax.get_ylim()[1] * 0.9, "sprint", fontsize=8, color="#6b7780")
    ax.set_xlabel("km/h", fontsize=9); ax.set_title("How fast the players move", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.set_yticks([])
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)

    fig.savefig(root / "out" / "report.png", dpi=110, facecolor=BG)
    plt.close(fig)
