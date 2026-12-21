# What I tracked in the 5-minute clip, why, and how far to trust it

Footage: one Veo auto-follow camera (1920x1080, 29.97 fps) that pans and zooms by itself. Players are 25-100 px tall, the ball is 6-8 px.
Everything below was produced from `data/input.mp4` only, with no manual annotation and no football-specific training. The detector is the off-the-shelf YOLO26x (COCO weights).

## 1. What I propose to track, and why

| metric | why it is worth it for this footage |
|---|---|
| **Player positions in pitch metres, with IDs, 30 times a second** | The base of everything else. A fixed camera would be easy; this one moves and zooms, so the camera's motion is solved first and every frame is mapped onto a 105 x 68 m pitch. |
| **Team separation** (red / white / referee / goalkeepers) | Kits are clearly different here, so a colour classifier is enough and almost free. It is what turns positions into team metrics. |
| **Speed, distance, speed bands, sprints** | The load numbers coaches ask for first. Cheap once positions are in metres. Youth football: a sprint is set at 5.5 m/s (about 20 km/h) held for a second. |
| **Ball position and possession** | Possession is the headline number of any match report, and it makes passes and turnovers possible. It is also the hardest signal in this footage (ball = 6-8 px), so it is where the accuracy note matters most. |
| **Team heatmaps and territory** | Where each side lives on the pitch. Normalised by how long each part of the pitch was actually in view, since the camera follows the ball. |
| **Space control (Voronoi), team width, depth, compactness** | The tactical view in your reference image: who owns which part of the grass right now, and how stretched or compact each team is, with and without the ball. |
| **Passes, turnovers and duels** | Derived from possession changes. Included as indicative, see the limits below. |

Left out on purpose: shots and goals (none in the clip and the ball is too small to trust for them), offside (needs a ball height and a line accurate to centimetres), player names or shirt numbers (not readable at this size).

## 2. What was produced (`out/`)

`annotated.mp4` (title animation, player rings with speed pills, ball trail, space control painted on the grass, live tactical minimap, scoreboard and stat cards, closing final-result screen with heatmaps), `report.png`, `players.csv`, `frame_stats.csv`, `positions.csv`, `events.csv`, `summary.json` and highlight clips in `clips/`.

Headline numbers for the clip: possession Red 40% / White 60% (of the 64% of the time the ball was controlled), 24 passes (Red 6, White 18), ball in White's attacking third 65% of the time (Red defends the right-hand goal), space control Red 39% / White 61% of the part of the pitch in view, top speed 28.8 km/h (accurate to roughly 2-3 km/h at the far side of the pitch), 37 sprints.

## 3. Accuracy: what I measured, and on what

| part | result | how it was checked |
|---|---|---|
| Camera motion | median reprojection error **0.41 px** (90th percentile 1.2 px) over 901 keyframes and 321 k matches | bundle adjustment residuals |
| Pitch registration | white lines of the model land **0.33 m** from the real lines (90th percentile 0.62 m) | 60 random frames, distance from the 105 x 68 m template to detected line pixels |
| Scale | a player is **1.77 m** tall (10-90%: 1.61-1.86 m), within 4% of that from the near to the far touchline. The fit never used player heights, so this is an independent check | 16 k confident detections projected back |
| Players found | in 3 frames drawn out and checked by eye (15, 30 and 24 people) every player on the pitch that I could make out had a box; the scrum in the second frame was too dense to judge | visual check, small sample |
| Team assignment | about **95%** correct, the errors are people in the stands behind the far touchline | 72 random boxes inspected |
| Ball | seen by the detector in **60%** of frames, located (with gaps up to 0.7 s bridged) in **76%**; **about 93%** of the detected positions are the real ball (56 of 60 checked) | 60 random frames inspected |
| Speed | a person standing still reads 0.04-0.15 m/s on the near side, so the noise floor is about **0.4 km/h** near the camera and roughly 3 to 4 times that at the far touchline (pixels are smaller there) | people standing on the touchline |
| Plausibility | 99.9% of speed samples are below 7.3 m/s (26.4 km/h), maximum 8.0 m/s (28.8 km/h), held above 24 km/h for 2 s and confirmed by the net distance covered over 1 s | 172 k speed samples of all tracked players |
| Speed error by distance | players who stand almost still read 0.3 m/s (1.1 km/h) at 20-40 m from the camera, 0.35 m/s at 40-60 m and 0.45 m/s (1.6 km/h) at 60-80 m, so expect about **1-2.5 km/h** of noise, more at the far touchline. Accelerations are physical: the median is 0.35 m/s2, the 99th percentile 2.6-3.5 m/s2 and only 0.01% of samples exceed 7 m/s2, at every distance | 167 k acceleration samples and 225 standing-still windows |
| Speed outliers removed | an earlier version showed 30.6 km/h. It came from a 1.2 s track fragment far from the camera, where the first and last 0.4 s of a fragment are one-sided estimates. Speeds are now only reported inside fragments of 1.5 s or more, minus 0.4 s at each end, which also lowers distance by about 6% | audit of the 15 fastest samples |

There is no ground truth for this clip (no GPS, no labelled frames), so these are consistency checks and small hand audits, not benchmark scores. A proper number (HOTA or IDF1 for tracking, error against GPS for speed) needs about two hours of labelling of a minute or two.

## 4. Where it fails

- **The camera only sees about 43% of the pitch at a time** (median 3,080 of 7,140 m²). All team numbers, spacing, space control and distance cover the players in view. The heatmaps are divided by how long each cell was visible, but a team whose players are often out of frame is still under-counted.
- **Identity breaks.** A person who leaves the picture and returns gets a new ID unless the position and role make the link obvious. 890 raw tracks became 284 for about 25 people. Per-player distance is per track, not per person. Team totals and speeds are not affected.
- **Scrums.** When 3 or more players overlap, boxes merge or swap and positions are worth less for a few seconds.
- **Ball.** Lost behind players, confused with socks, the penalty spot or a spare ball near the goal (seen at 122-140 s). A lofted ball is placed where it appears on the ground, off by several metres while it is in the air.
- **Possession is sensitive to the ball path.** Changing the ball search (adding a zoomed second look) moved the possession split from 33/67 to 40/60 while every threshold I varied (1.5-3 m, detections only or with gaps filled) stayed within 1 point. Read it as 40/60 give or take 7 points, not as a precise figure.
- **Possession, passes, turnovers** come from "nearest player to the ball within 2.2 m", not from detecting a touch. A change of owner between teams where the ball barely moved is counted as a duel (19 in the clip), one where the ball travelled as a turnover (10, 5 won by each team). Treat all of these as indicative.
- **Staff and substitutes** standing on the touchline were removed by a rule (they stay still near the line); a rare mistake can remain.
- **Goalkeepers** are matched to a team by kit: the orange keeper (right-hand goal) is Red's, the blue-shirted keeper (left-hand goal) is White's, so Red defends the right goal. My first version guessed this from where the teams stood and had it backwards; it was corrected after checking with the video, and it changed the passes, space control and field-tilt numbers.
- **Calibration is semi-manual**: a rough hand estimate of where the camera stands started the fit, and the 105 x 68 m size was confirmed from the line pixels. A different venue would need that start value again.

## 5. What it takes to make it production-ready

1. **Ground truth and a metric**: label 2-3 clips (players, ball, teams, touches) and track HOTA/IDF1, ball recall, event precision; validate speed against GPS vests on a few players.
2. **A football detector for this camera**: fine-tune on Veo footage with a ball class; add a ball-specific model working on a few frames at once (the ball is almost invisible in a single frame).
3. **Identity**: shirt-number reading plus an appearance embedding (re-ID), and a roster, so the same player keeps the same ID across 90 minutes.
4. **Automatic pitch calibration**: a line and keypoint model that finds the pitch in the first frame of any venue, then the same rotation-and-zoom solution as here, with a sliding window for long matches (the full-clip bundle adjustment here would not scale to 160 k frames as is).
5. **Event detection**: ball contact from pose plus ball proximity, then passes, shots, goals, set pieces, offside; a 3D ball estimate for lofted balls.
6. **Speed**: the clip took about 40 minutes on one RTX 5070 (detection 14 min, camera solve 10 min, render 10 min on 8 processes). A 90-minute match needs batching, TensorRT, and a lighter camera step to run within a few hours, or near real time with fewer tiles.

## 6. Models and method

YOLO26x (official weights) on three overlapping tiles per frame (far-side players are 25 px tall) and a second, enlarged look at the ball wherever the path had a gap; SIFT plus bundle adjustment for the camera; Kalman filter and RTS smoother per player in metres; Viterbi path for the ball. Third-party football checkpoints found on the web were downloaded for comparison but never loaded, so none of them is in the results.
