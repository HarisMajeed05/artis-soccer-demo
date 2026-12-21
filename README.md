# Match analytics from a single broadcast-style video

Football analytics demo built on the 5-minute Veo clip `data/input.mp4` (1920x1080, 29.97 fps, one camera that pans and zooms).
For the client note (what is measured, how accurate, where it breaks, what production needs) read **CLIENT_NOTE.md**.

## What you get (in `out/`)

| file | content |
|---|---|
| `annotated.mp4` | 6 s title animation, the match with player rings and speed pills, ball trail, soft space control painted on the grass, a live tactical minimap, a scoreboard with stat cards and event pop-ups, then a 16 s closing sequence (final result, heatmaps, highlights) |
| `report.png` | one-page summary: team heatmaps, territory, possession over time, ball map, pass map, team spacing, distance and speed |
| `players.csv` | one row per tracked player: team, seconds seen, distance, average and top speed, sprints, high-speed runs |
| `frame_stats.csv` | one row per frame: ball position and speed, possession, space control, team width, depth and hull area, cumulative distance and passes |
| `positions.csv` | every tracked person at about 10 Hz in pitch metres (x along the pitch, y across, origin on the centre spot) with speed |
| `events.csv` | passes, turnovers and duels with time, team, players and ball distance |
| `summary.json` | the headline numbers |
| `clips/` | highlight clips cut from the annotated video |

The video, the clips and the input footage are not in this repository (they are derived from footage that is not mine to publish); `python run.py` recreates them from `data/input.mp4`.

## How it works

1. **Camera motion** (`camera.py`, `rotation.py`): SIFT matches between frames, then a bundle adjustment of the camera's rotation and zoom over a keyframe every 10 frames. The camera is fixed in space and only pans and zooms, so this is a 4-parameter model per keyframe that does not drift (median reprojection error 0.41 px; chaining plain homographies drifted by hundreds of pixels).
2. **Pitch registration** (`calibrate.py`, `world.py`, `config.json`): the white lines of 14 frames give the camera position and the pitch orientation, once. Every frame then has a pixel-to-pitch homography in metres.
3. **Detection** (`detect.py`): YOLO26x on three overlapping tiles per frame (the far side players are 25 px tall), plus ball candidates and a shirt colour descriptor per person.
4. **People** (`people.py`): feet projected to the pitch, off-pitch and wrongly sized boxes removed, red / white / referee / goalkeeper from shirt colour.
5. **Tracking** (`track.py`): Kalman filter per player in metres with Hungarian assignment, RTS smoothing, broken tracks linked.
6. **Ball** (`ball.py`): Viterbi path through the candidates with a speed limit, penalties for static marks and for candidates inside bodies.
7. **Statistics** (`stats.py`, `analyse.py`): speed, distance, sprints, possession, passes, team shape, Voronoi space control, heatmaps.
8. **Outputs** (`render.py`, `report.py`, `clips.py`).

## Run

```
python run.py                 # every stage whose result is missing, in order
python run.py analyse report render clips
```

Needs Python 3.12 with torch (CUDA), ultralytics, opencv, scipy, scikit-learn, pandas, matplotlib and ffmpeg on the PATH. The first run downloads `models/yolo26x.pt`.
About 40 minutes end to end on an RTX 5070 (detection 14 min, video render 15 min).

`models/quarantine/` holds third-party football checkpoints that were downloaded for comparison and never loaded; they are not used.
