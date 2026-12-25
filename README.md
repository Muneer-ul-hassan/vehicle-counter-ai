# AI Vehicle Counter + Speed Estimate

Counts cars, trucks and bikes crossing a line in a traffic camera
feed, and estimates each vehicle's speed. YOLO11l tracking
(ByteTrack) feeds a line-crossing counter with double-count guards.

**Status: working demo.** Counting is tested on the bundled aerial
expressway clip at natural speed. The first sample was a dense
timelapse where even YOLO11l with tiled detection missed far,
small, overlapping vehicles, so it was replaced with clear
footage where every vehicle in the counting area gets a box
(9-frame reel audit: 0 misses in the counting area, 3 tiny
unboxed vehicles at the far interchange edge). Speed is an
estimate from a calibration constant, not a radar measurement -
calibrate it for your camera before trusting it.

## How it works

```
video -> YOLO11l detect + ByteTrack ids
      -> line-crossing counter (armed / min-seen / lane dedupe guards)
      -> per-class counts + speed estimate per counted vehicle
```

- A vehicle counts once, when its tracked centre crosses the line
- Guards: track must be seen 5+ frames, must first be 80px away
  from the line (armed), and a second count in the same lane within
  0.1 s is suppressed (tracker ID switches near the line). Wider
  guards (0.6 s dedupe) suppressed most real vehicles in dense
  traffic - that was the first version's main counting bug.
- Class vote is weighted by confidence and box size: a far truck
  reads as "car" for many small frames, then clearly "truck" for a
  few large ones, and an unweighted vote loses it
- Speed = vertical pixel velocity at the line x calibration constant
  (`metres_per_pixel_at_line` in `config/default.yaml`)

## Quick start (clone and run)

Requires Python 3.10-3.12. First install downloads PyTorch/Ultralytics
(large, one time) and the `yolo11l.pt` weights (about 49 MB, automatic).
On CPU it runs at roughly 2-3 s/frame at imgsz 1280 - fine for
clips, use a smaller model or a GPU for live video.

```bash
git clone https://github.com/Muneer-ul-hassan/vehicle-counter-ai.git
cd vehicle-counter-ai
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
vehicle-counter demo
```

`demo` runs the bundled sample clip (`assets/sample.mp4`, Pexels
License, see `assets/SAMPLE_SOURCE.md`) and prints one JSON line per
counted vehicle, then a summary. The sample is a 13-second aerial
expressway clip at natural speed. The demo reel uses seconds 1-12:
13 vehicles counted crossing the line, 12 cars and 1 truck.

Your own video:

```bash
vehicle-counter run my_traffic.mp4 --output annotated.mp4
```

Adjust `config/default.yaml` first: ROI, `line_y`, and the speed
calibration constant are set for the sample clip's 1920x1080 view.

## Tests

```bash
python -m pytest tests -q
```

10 tests cover crossing both directions, double-count guards,
majority class vote and the speed estimate.

## Honest limits

- Dense, overlapping traffic can still cause missed or duplicate
  counts; the guards reduce this, they do not remove it. Camera
  view matters: far, tiny, overlapping vehicles get missed even
  by a large model with tiled detection.
- Speed depends entirely on the calibration constant and camera
  angle. It is a demo estimate, not enforcement-grade.
- Bikes are counted when detected; the sample highway clip has none.
