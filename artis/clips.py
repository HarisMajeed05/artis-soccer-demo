"""Cut a handful of short highlight clips (fastest runs, longest passes, turnovers, longest spell of possession) out of annotated.mp4."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats

FPS = stats.FPS


def _cut(src: Path, dst: Path, start: float, length: float):
    start = max(0.0, start)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(src), "-t", f"{length:.2f}",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-an", str(dst)], check=True)


def pick(res: dict, total_s: float):
    P, ev = res["P"], res["events"]
    picks = []
    # fastest runs: one per track, best three
    best = []
    for m in range(len(P.pos)):
        if P.team[m] < 0 or P.role[m] in (2,):
            continue
        v = np.nan_to_num(P.speed[m], nan=0.0)
        if (v > 0).sum() < 2 * FPS:
            continue
        k = int(np.argmax(v))
        run = (v[max(0, k - int(FPS)):k + int(FPS)] > stats.SPRINT).sum() / FPS
        best.append((v[k] * run, v[k], k, m))
    best.sort(reverse=True)
    used = []
    for score, vmax, k, m in best:
        t = k / FPS
        if any(abs(t - u) < 10 for u in used):
            continue
        used.append(t)
        picks.append((f"sprint_{len([p for p in picks if p[0].startswith('sprint')]) + 1}_{vmax * 3.6:.0f}kmh", t - 3.5, 7.0))
        if len(used) == 3:
            break
    passes = sorted([e for e in ev if e["type"] == "pass"], key=lambda e: -e["dist"])[:3]
    for i, e in enumerate(passes, 1):
        picks.append((f"pass_{i}_{e['dist']:.0f}m_{['red', 'white'][e['team']]}", e["frame"] / FPS - 2.5, 6.0))
    turn = [e for e in ev if e["type"] == "turnover"]
    for i, e in enumerate(turn[:: max(len(turn) // 3, 1)][:3], 1):
        picks.append((f"turnover_{i}_won_by_{['red', 'white'][e['team']]}", e["frame"] / FPS - 3.0, 6.0))
    # longest uninterrupted spell of one team
    tm = res["table"]["owner_team"]
    best_len, best_start, i = 0, 0, 0
    while i < len(tm):
        if tm[i] < 0:
            i += 1; continue
        j = i
        gap = 0
        while j + 1 < len(tm) and gap < 15:
            j += 1
            gap = gap + 1 if tm[j] != tm[i] else 0
        if j - i > best_len:
            best_len, best_start = j - i, i
        i = j + 1
    picks.append((f"longest_spell_{best_len / FPS:.0f}s_{['red', 'white'][tm[best_start]]}", best_start / FPS - 1.0, min(best_len / FPS + 2.0, 14.0)))
    return [(n, max(0, s), min(l, total_s - max(0, s))) for n, s, l in picks]


def make(root: Path, res: dict, log=print):
    src = root / "out" / "annotated.mp4"
    dst = root / "out" / "clips"
    dst.mkdir(exist_ok=True)
    from . import titles
    lead = titles.N_INTRO / FPS                       # the video opens with the title animation
    total = res["P"].n / FPS
    rows = []
    for name, start, length in pick(res, total):
        _cut(src, dst / f"{name}.mp4", start + lead, length)
        rows.append({"clip": f"{name}.mp4", "start_s": round(start, 1), "length_s": round(length, 1)})
        log(f"  {name}: {start:.0f}s +{length:.0f}s")
    pd.DataFrame(rows).to_csv(dst / "index.csv", index=False)
