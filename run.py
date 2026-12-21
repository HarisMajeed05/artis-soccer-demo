"""Run the whole pipeline, or one stage of it, on data/input.mp4.

    python run.py                 every stage that has no result yet
    python run.py analyse report  just these stages (they overwrite their results)

Stages, in order (results land in out/):
    camera     frame-to-frame homographies (SIFT)                      -> steps.npz        ~3 min
    rotation   bundle adjustment of camera rotation and zoom           -> rotation.npz     ~7 min
    calibrate  where the camera stands in the pitch (white lines)      -> config.json      ~3 min
    detect     players and ball candidates, tiled YOLO26x on the GPU   -> detections.npz   ~14 min
    analyse    tracks, teams, ball, possession, stats                  -> *.csv, summary.json  ~5 min
    report     figures                                                 -> report.png
    render     annotated video                                         -> annotated.mp4    ~15 min
    clips      short highlight clips cut from the annotated video      -> clips/
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "data" / "input.mp4"
OUT = ROOT / "out"
STAGES = ["camera", "rotation", "calibrate", "detect", "analyse", "report", "render", "clips"]
RESULT = {"camera": "steps.npz", "rotation": "rotation.npz", "calibrate": "../config.json", "detect": "detections.npz",
          "analyse": "analysis.pkl", "report": "report.png", "render": "annotated.mp4", "clips": "clips"}


def _module(name: str, *args):
    import subprocess
    subprocess.run([sys.executable, "-B", "-u", "-m", f"artis.{name}", *map(str, args)], cwd=ROOT, check=True)


def stage_camera():
    _module("camera", VIDEO, OUT / "steps.npz")


def stage_rotation():
    _module("rotation", VIDEO, OUT / "rotation.npz")


def stage_calibrate():
    from artis import calibrate
    sys.argv = ["calibrate", str(VIDEO), str(OUT / "rotation.npz"), str(ROOT / "config.json")]
    calibrate.main()


def stage_detect():
    _module("detect", VIDEO, OUT / "detections.npz", ROOT / "models" / "yolo26x.pt")


def stage_analyse():
    from artis import analyse
    analyse.run(ROOT)


def stage_report():
    from artis import analyse, report
    report.make(ROOT, analyse.load(ROOT))


def stage_render():
    from artis import analyse, render
    res = analyse.load(ROOT)
    import json
    scene = render.make_scene(res["world"], res["P"], res["ball_pos"], res["ball_measured"], res["owner"], res["table"], res["events"])
    summary = json.loads((OUT / "summary.json").read_text())
    render.render(scene, VIDEO, OUT / "annotated.mp4", summary)


def stage_clips():
    from artis import analyse, clips
    clips.make(ROOT, analyse.load(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", choices=STAGES)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    todo = a.stages or [s for s in STAGES if not (OUT / RESULT[s]).exists()]
    for s in todo:
        t0 = time.time()
        print(f"== {s}", flush=True)
        globals()["stage_" + s]()
        print(f"== {s} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
