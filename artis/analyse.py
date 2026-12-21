"""Stage 4: detections -> pitch positions -> tracks -> ball -> possession, passes, team shape, space control -> CSV/JSON."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import ball as ballmod, people, stats, track, world as W

FPS = stats.FPS


def run(root: Path, log=print) -> dict:
    out = root / "out"
    world = W.World(out / "rotation.npz", out / "steps.npz", root / "config.json")
    det = np.load(out / "detections.npz")
    n = world.n

    log("people: project to the pitch, classify shirts")
    d = people.project(det, world)
    clf, _ = people.train_roles(d)
    people.assign_roles(d, clf)
    log(f"  {len(d.frame)} person boxes on the pitch ({len(d.frame) / n:.1f} per frame)")

    log("tracking in pitch metres")
    raw = track.run(d, n, verbose=False)
    tr = [s for s in (track.trim_and_smooth(t) for t in raw if t.confirmed) if s is not None]
    log(f"  {len(raw)} raw tracks -> {len(tr)} after smoothing")
    tr = stats.clean_tracks(tr, n)
    tr_clean = len(tr)
    tr = stats.link_tracks(tr)
    log(f"  {tr_clean} after removing non-players -> {len(tr)} after linking broken tracks")
    P = stats.Players(tr, n, world)
    P.assign_keepers()
    stats.smooth_speed(P)

    log("ball")
    b = ballmod.track(det, world, det)
    log(f"  first pass: ball detected in {b['measured'].mean() * 100:.0f}% of frames")
    extra_path = out / "ball_extra.npz"
    if extra_path.exists():
        e = np.load(extra_path); extra = {k: e[k] for k in e.files}
    else:
        extra = ballmod.zoom_search(root / "data" / "input.mp4", world, b, root / "models" / "yolo26x.pt", log=log)
        np.savez(extra_path, **extra)
    b = ballmod.track(det, world, det, extra=extra)
    ball_pos, filled = ballmod.interpolate(b)
    ball_ok = ~np.isnan(ball_pos[:, 0])
    log(f"  ball located in {b['measured'].mean() * 100:.0f}% of frames by detection, {filled.mean() * 100:.0f}% by interpolation")

    log("possession, passes, team shape, space control")
    owner = stats.possession(P, ball_pos, ball_ok)
    seg, events = stats.passes_and_turnovers(P, owner, ball_pos)
    shape = stats.team_shape(P)
    table = stats.frame_table(P, world, owner, ball_pos, shape, events)

    P.world = None
    res = {"P": P, "ball_pos": ball_pos, "ball_measured": b["measured"], "ball_conf": b["conf"], "ball_px": b["px"], "filled": filled,
           "owner": owner, "events": events, "segments": seg, "table": table, "shape": shape, "n_raw_tracks": len(raw),
           "n_clean_tracks": tr_clean}
    with open(out / "analysis.pkl", "wb") as f:
        pickle.dump(res, f)
    P.world = world
    res["world"] = world
    write_tables(root, res, log)
    return res


def load(root: Path) -> dict:
    out = root / "out"
    # analysis.pkl is this pipeline's own cache, written by run() above; it is never read from an outside source
    with open(out / "analysis.pkl", "rb") as f:
        res = pickle.load(f)
    res["world"] = W.World(out / "rotation.npz", out / "steps.npz", root / "config.json")
    res["P"].world = res["world"]
    return res


def write_tables(root: Path, res: dict, log=print):
    out = root / "out"
    P, t, shape = res["P"], res["table"], res["shape"]
    n = P.n
    rows = stats.player_table(P)
    pd.DataFrame(rows).sort_values(["team", "distance_m"], ascending=[True, False]).to_csv(out / "players.csv", index=False)

    fs = pd.DataFrame({
        "frame": np.arange(n), "time_s": np.arange(n) / FPS,
        "ball_x_m": res["ball_pos"][:, 0], "ball_y_m": res["ball_pos"][:, 1], "ball_detected": res["ball_measured"],
        "ball_speed_ms": t["bspeed"], "possession": np.array(["none", "red", "white"])[t["owner_team"] + 1],
        "red_players_in_view": shape[0]["count"], "white_players_in_view": shape[1]["count"],
        "red_space_control": t["ctrl"][:, 0], "white_space_control": t["ctrl"][:, 1], "view_area_m2": t["view_area"],
        "red_hull_m2": shape[0]["area"], "white_hull_m2": shape[1]["area"],
        "red_width_m": shape[0]["width"], "white_width_m": shape[1]["width"],
        "red_depth_m": shape[0]["depth"], "white_depth_m": shape[1]["depth"],
        "red_centroid_x": shape[0]["cx"], "white_centroid_x": shape[1]["cx"],
        "red_dist_cum_m": t["dist"][:, 0], "white_dist_cum_m": t["dist"][:, 1],
        "red_passes_cum": t["passes"][:, 0], "white_passes_cum": t["passes"][:, 1], "total_passes_cum": t["passes"].sum(1),
    })
    fs.round(3).to_csv(out / "frame_stats.csv", index=False)

    ev = []
    for e in res["events"]:
        ev.append({"type": e["type"], "team": ["red", "white"][e["team"]], "time_s": round(e["frame"] / FPS, 2),
                   "from_track": int(P.ids[e["from"]]), "to_track": int(P.ids[e["to"]]), "ball_distance_m": round(e["dist"], 1)})
    pd.DataFrame(ev).to_csv(out / "events.csv", index=False)

    step = 3                                                       # about 10 Hz is plenty for the position file
    recs = []
    for m in range(len(P.pos)):
        fr = np.where(~np.isnan(P.pos[m, :, 0]))[0]
        fr = fr[fr % step == 0]
        if not len(fr) or P.team[m] < 0 and P.role[m] != 2:
            continue
        recs.append(pd.DataFrame({"track": int(P.ids[m]), "frame": fr, "time_s": fr / FPS,
                                  "team": ["red", "white", "referee"][P.team[m] if P.team[m] >= 0 else 2],
                                  "role": stats.ROLES[P.role[m]], "x_m": P.pos[m, fr, 0], "y_m": P.pos[m, fr, 1],
                                  "speed_ms": P.speed[m, fr]}))
    pd.concat(recs).round(3).to_csv(out / "positions.csv", index=False)

    summary(root, res)
    log("  wrote players.csv, frame_stats.csv, events.csv, positions.csv, summary.json")


def summary(root: Path, res: dict) -> dict:
    P, t, shape = res["P"], res["table"], res["shape"]
    n = P.n
    tm = t["owner_team"]
    have = (tm >= 0).sum()
    ev = res["events"]
    tab = pd.DataFrame(stats.player_table(P))
    s = {
        "clip_seconds": round(n / FPS, 1),
        "possession_pct": {k: round(float((tm == i).sum() / max(have, 1) * 100), 1) for i, k in enumerate(["red", "white"])},
        "ball_controlled_share_of_clip_pct": round(float(have / n * 100), 1),
        "ball_located_pct": round(float((~np.isnan(res["ball_pos"][:, 0])).mean() * 100), 1),
        "ball_detected_pct": round(float(res["ball_measured"].mean() * 100), 1),
        "passes": {k: sum(1 for e in ev if e["type"] == "pass" and e["team"] == i) for i, k in enumerate(["red", "white"])},
        "passes_total": sum(1 for e in ev if e["type"] == "pass"),
        "turnovers_won": {k: sum(1 for e in ev if e["type"] == "turnover" and e["team"] == i) for i, k in enumerate(["red", "white"])},
        "duels_won": {k: sum(1 for e in ev if e["type"] == "duel" and e["team"] == i) for i, k in enumerate(["red", "white"])},
        "space_control_mean_pct": {k: round(float(np.nanmean(t["ctrl"][:, i]) * 100), 1) for i, k in enumerate(["red", "white"])},
        "tracked_distance_km": {k: round(float(t["dist"][-1, i] / 1000), 2) for i, k in enumerate(["red", "white"])},
        "top_speed_kmh": round(float(tab.max_speed_ms.max() * 3.6), 1) if len(tab) else None,
        "sprints": int(tab.sprints.sum()) if len(tab) else 0,
        "tracks": {"raw": res["n_raw_tracks"], "after_cleaning": res["n_clean_tracks"], "players_kept": int(len(tab)), "all_after_linking": int(len(P.pos))},
    }
    for i, k in enumerate(["red", "white"]):
        ok = shape[i]["count"] >= 6
        s.setdefault("team_shape_median_when_6plus_in_view", {})[k] = {
            "width_m": round(float(np.nanmedian(shape[i]["width"][ok])), 1), "depth_m": round(float(np.nanmedian(shape[i]["depth"][ok])), 1),
            "hull_m2": round(float(np.nanmedian(shape[i]["area"][ok])), 0), "frames": int(ok.sum())}
    # speed bands (youth match): walk < 7, jog 7-14, run 14-21, sprint > 21 km/h; distance in metres
    bands = [("walk", 0, 7.2), ("jog", 7.2, 14.4), ("run", 14.4, 21.6), ("sprint", 21.6, 99)]
    zones = {}
    for i, k in enumerate(["red", "white"]):
        sel = np.where(P.team == i)[0]
        v = np.nan_to_num(P.speed[sel], nan=-1) * 3.6
        zones[k] = {name: round(float((v[(v >= lo) & (v < hi)] / 3.6).sum() / FPS), 0) for name, lo, hi in bands}
    s["distance_by_speed_band_m"] = zones
    # field tilt: where the ball was, as a share of the time it was in either attacking third
    bp = res["ball_pos"]
    ok = ~np.isnan(bp[:, 0])
    red_att_right = P.red_defends < 0
    x = bp[ok, 0] * (1 if red_att_right else -1)
    red_third, white_third = (x > W.LENGTH / 6).sum(), (x < -W.LENGTH / 6).sum()
    s["field_tilt_pct"] = {"red": round(float(red_third / max(red_third + white_third, 1) * 100), 1),
                           "white": round(float(white_third / max(red_third + white_third, 1) * 100), 1),
                           "note": "ball time in each team's attacking third, share of both"}
    bs = t["bspeed"]
    s["ball"] = {"speed_99_5th_percentile_kmh": round(float(np.nanpercentile(bs, 99.5) * 3.6), 0),
                 "longest_pass_m": round(max([e["dist"] for e in ev if e["type"] == "pass"] or [0]), 1),
                 "mean_pass_m": round(float(np.mean([e["dist"] for e in ev if e["type"] == "pass"] or [0])), 1)}
    # team shape with and without the ball
    own = t["owner_team"]
    phase = {}
    for i, k in enumerate(["red", "white"]):
        okf = shape[i]["count"] >= 6
        for name, m in (("with_ball", own == i), ("without_ball", (own >= 0) & (own != i))):
            sel = okf & m
            phase.setdefault(k, {})[name] = {"width_m": round(float(np.nanmedian(shape[i]["width"][sel])), 1) if sel.any() else None,
                                              "depth_m": round(float(np.nanmedian(shape[i]["depth"][sel])), 1) if sel.any() else None,
                                              "hull_m2": round(float(np.nanmedian(shape[i]["area"][sel])), 0) if sel.any() else None,
                                              "frames": int(sel.sum())}
    s["team_shape_by_phase"] = phase
    (root / "out" / "summary.json").write_text(json.dumps(s, indent=1))
    return s
