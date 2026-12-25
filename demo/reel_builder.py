"""Build the 1080x1920 demo reel from assets/sample.mp4.

The sample is a clear aerial expressway clip at natural speed
(the first sample was a dense timelapse where far vehicles were
missed; this one was chosen so every vehicle in the counting
area is boxed). Reel: seconds 1-12 + hook frames, about 12.2 s.

Layout: title bar, footage cropped to the counting area,
stats + code panel below. First/last 0.6 s hold the final result
so the reel loops.

Detections are cached in output/dets_cache.json (YOLO11l, imgsz
1280, every second frame, boxes interpolated in between);
delete it to re-run the model.
"""
from __future__ import annotations

import collections
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vehicle_counter.counter import LineCounter, group_name  # noqa: E402

W, H = 1080, 1920
LINE_Y = 620
SEG_START, SEG_END = 1.0, 12.0  # seconds in the sample
SLOW = 1                        # natural speed, no slow-down
CROP_X0, CROP_X1 = 350, 1700    # counting area, far interchange out
CROP_Y0 = 180
FOOT_Y, FOOT_H = 170, 720
SCALE = W / (CROP_X1 - CROP_X0)
RED = (229, 9, 20)
COLORS = {"car": (0, 230, 118), "truck": (255, 145, 0), "bike": (255, 64, 255)}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_M = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(size, bold=True, mono=False):
    return ImageFont.truetype(FONT_M if mono else (FONT if bold else FONT_R), size)


def load_detections():
    cache = ROOT / "output" / "dets_cache.json"
    if cache.exists():
        data = json.loads(cache.read_text())
        return data["fps"], data["frames"]
    from ultralytics import YOLO

    model = YOLO("yolo11l.pt")
    cap = cv2.VideoCapture(str(ROOT / "assets" / "sample.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model.track(frame, imgsz=1280, conf=0.2, classes=[2, 3, 5, 7],
                             persist=True, tracker="bytetrack.yaml",
                             verbose=False)[0]
        dets = []
        if result.boxes.id is not None:
            for box, tid, cls, conf in zip(result.boxes.xyxy.tolist(),
                                           result.boxes.id.tolist(),
                                           result.boxes.cls.tolist(),
                                           result.boxes.conf.tolist()):
                dets.append({"box": [round(v, 1) for v in box],
                             "tid": int(tid), "cls": int(cls),
                             "conf": round(float(conf), 3)})
        frames.append(dets)
    cap.release()
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps({"fps": fps, "frames": frames}))
    return fps, frames


def track_sample():
    fps, det_frames = load_detections()
    # Pass 1: final class per track, votes weighted by confidence and
    # box size over the track's whole life (far trucks read as cars).
    votes = collections.defaultdict(collections.Counter)
    for dets in det_frames:
        for det in dets or []:
            x1, y1, x2, y2 = det["box"]
            if (y1 + y2) / 2 < 90:
                continue
            name = group_name(det["cls"])
            votes[det["tid"]][name] += det["conf"] * ((x2 - x1) * (y2 - y1)) ** 0.5
    final_class = {tid: max(v, key=v.get) for tid, v in votes.items()}

    # Pass 2: count crossings; segment counts are final minus baseline.
    cap = cv2.VideoCapture(str(ROOT / "assets" / "sample.mp4"))
    counter = LineCounter(line_y=LINE_Y)
    frames = []
    last_seen = {}   # tid -> (frame idx, box, name) for display coasting
    prev_box = {}
    baseline = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        dets = []
        raw = det_frames[idx]
        if raw is None:  # interpolate boxes from neighbouring frames
            prev = next((det_frames[j] for j in range(idx - 1, -1, -1)
                         if det_frames[j] is not None), [])
            nxt = next((det_frames[j] for j in range(idx + 1, len(det_frames))
                        if det_frames[j] is not None), [])
            nxt_by_id = {d["tid"]: d for d in nxt}
            raw = []
            for d in prev:
                if d["tid"] in nxt_by_id:
                    nb = nxt_by_id[d["tid"]]["box"]
                    box = [(a + b) / 2 for a, b in zip(d["box"], nb)]
                    raw.append({**d, "box": box})
                else:
                    raw.append(d)
        for det in raw:
            x1, y1, x2, y2 = det["box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if cy < 90 or not (CROP_X0 - 150 < cx < CROP_X1 + 150):
                continue
            name = final_class[det["tid"]]
            if cy >= 200 and CROP_X0 < cx < CROP_X1:
                weight = det["conf"] * ((x2 - x1) * (y2 - y1)) ** 0.5 / 100.0
                counter.update(det["tid"], name, cx, cy, t, weight=weight)
            dets.append((det["box"], det["tid"], name))
            prev_box[det["tid"]] = last_seen.get(det["tid"], (idx, det["box"], name))[1]
            last_seen[det["tid"]] = (idx, det["box"], name)
        # coast boxes for tracks lost at the frame edge (display only,
        # never fed to the counter): extrapolate up to ~0.4 s, only
        # near an edge and only if no live box already covers it
        present_boxes = [b for b, _, _ in dets]
        for tid, (seen_idx, box, name) in list(last_seen.items()):
            gap = idx - seen_idx
            if tid in {t for _, t, _ in dets} or not (0 < gap <= 10):
                continue
            if not (box[2] > 1600 or box[3] > 980 or box[0] < 420):
                continue
            pb = prev_box.get(tid, box)
            vel = [(b - a) / 2.0 for a, b in zip(pb, box)]
            coast = [b + v * gap for b, v in zip(box, vel)]
            if coast[1] > 920 or coast[3] < 200:
                continue
            def iou(a, b):
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                inter = ix * iy
                area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
                return inter / (area(a) + area(b) - inter + 1e-6)
            if any(iou(coast, b) > 0.25 for b in present_boxes):
                continue
            dets.append((coast, tid, name))
        # drop duplicate boxes on the same vehicle (tracker ID switch)
        deduped = []
        for item in dets:
            b = item[0]
            dup = False
            for kept, _, _ in deduped:
                ix = max(0, min(b[2], kept[2]) - max(b[0], kept[0]))
                iy = max(0, min(b[3], kept[3]) - max(b[1], kept[1]))
                inter = ix * iy
                area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
                if inter / (area(b) + area(kept) - inter + 1e-6) > 0.25:
                    dup = True
                    break
            if not dup:
                deduped.append(item)
        dets = deduped
        if baseline is None and t >= SEG_START:
            baseline = dict(counter.counts)
        if SEG_START <= t < SEG_END:
            counts = {k: counter.counts[k] - baseline.get(k, 0)
                      for k in counter.counts}
            crop = cv2.cvtColor(frame[CROP_Y0:, CROP_X0:CROP_X1], cv2.COLOR_BGR2RGB)
            frames.append((crop, dets, counts, sum(counts.values())))
        idx += 1
    cap.release()
    final = frames[-1][2]
    print("segment counts", final, "total", sum(final.values()))
    return frames, fps, final


def render(frame_data, final_counts, hook=False):
    crop, dets, counts, total = frame_data
    img = Image.new("RGB", (W, H), (10, 10, 10))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, 160], fill=RED)
    d.text((40, 28), "AI VEHICLE COUNTER", font=font(62), fill=(255, 255, 255))
    d.text((42, 108), "Cars + trucks counted  •  YOLO11 tracking",
           font=font(32, bold=False), fill=(180, 180, 180))
    foot = Image.fromarray(crop).resize((W, FOOT_H), Image.LANCZOS)
    img.paste(foot, (0, FOOT_Y))
    d = ImageDraw.Draw(img)
    line_y = FOOT_Y + int((LINE_Y - CROP_Y0) * SCALE)
    d.line([(0, line_y), (W, line_y)], fill=(0, 220, 255), width=4)
    d.rectangle([16, line_y - 42, 206, line_y - 8], fill=(0, 0, 0))
    d.text((24, line_y - 38), "COUNT LINE", font=font(24), fill=(0, 220, 255))
    for (x1, y1, x2, y2), tid, name in dets:
        color = COLORS[name]
        bx1, by1 = int((x1 - CROP_X0) * SCALE), FOOT_Y + int((y1 - CROP_Y0) * SCALE)
        bx2, by2 = int((x2 - CROP_X0) * SCALE), FOOT_Y + int((y2 - CROP_Y0) * SCALE)
        d.rectangle([bx1, by1, bx2, by2], outline=color, width=3)
        if name == "truck" or (x2 - x1 > 110 and (y1 + y2) / 2 > 550):
            label = name.upper()
            tw = d.textlength(label, font=font(22))
            ly = max(FOOT_Y + 2, by1 - 30)
            d.rectangle([bx1, ly, bx1 + tw + 14, ly + 30], fill=color)
            d.text((bx1 + 7, ly + 3), label, font=font(22), fill=(0, 0, 0))
    if hook:
        n_truck = final_counts['truck']
        label = (f"{sum(final_counts.values())} vehicles  •  "
                 f"{n_truck} truck{'s' if n_truck != 1 else ''}")
        tw = d.textlength(label, font=font(46))
        x = (W - tw) / 2
        d.rounded_rectangle([x - 28, FOOT_Y + 24, x + tw + 28, FOOT_Y + 104],
                            radius=20, fill=RED)
        d.text((x, FOOT_Y + 38), label, font=font(46), fill=(255, 255, 255))
    y = FOOT_Y + FOOT_H + 44
    d.text((40, y), "TOTAL COUNTED", font=font(40), fill=(180, 180, 180))
    d.text((40, y + 52), str(total), font=font(170), fill=(255, 255, 255))
    sx = 470
    for name in ("car", "truck", "bike"):
        d.rectangle([sx, y + 30, sx + 28, y + 58], fill=COLORS[name])
        d.text((sx + 44, y + 16), f"{name.upper()}  {counts.get(name, 0)}",
               font=font(52), fill=(255, 255, 255))
        y += 86
    y = FOOT_Y + FOOT_H + 330
    d.rectangle([40, y, W - 40, y + 210], fill=(24, 24, 24))
    code = ["model = YOLO('yolo11l.pt')",
            "tracks = model.track(frame, persist=True)",
            "if crossed(count_line): count[cls] += 1",
            "# class vote weighted by box size + conf"]
    for i, line in enumerate(code):
        d.text((64, y + 24 + i * 48), line, font=font(30, mono=True),
               fill=(0, 230, 118))
    d.text((40, y + 248), "Natural speed. Clear footage chosen so",
           font=font(32, bold=False), fill=(170, 170, 170))
    d.text((40, y + 292), "every vehicle in the counting area",
           font=font(32, bold=False), fill=(170, 170, 170))
    d.text((40, y + 336), "gets a box. Far interchange excluded.",
           font=font(32, bold=False), fill=(170, 170, 170))
    d.text((40, H - 84), "Follow for daily computer-vision demos",
           font=font(36), fill=(255, 255, 255))
    return img


def make_audio(path, seconds):
    sr = 44100
    t = np.arange(int(sr * seconds)) / sr
    audio = np.zeros_like(t)
    notes = [220, 220, 262, 220, 330, 262, 220, 196]
    step = seconds / (len(notes) * 2)
    for i in range(len(notes) * 2):
        f = notes[i % len(notes)]
        mask = (t >= i * step) & (t < (i + 1) * step)
        tt = t[mask] - i * step
        env = np.exp(-tt * 6)
        audio[mask] += 0.16 * np.sin(2 * np.pi * f * tt) * env
        audio[mask] += 0.05 * np.sin(2 * np.pi * f * 2 * tt) * env
    audio *= np.minimum(1, t / 0.5) * np.minimum(1, (seconds - t) / 0.8)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    raw = path.with_suffix(".raw")
    pcm.tofile(raw)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(sr),
                    "-ac", "1", "-i", str(raw), str(path)], check=True)
    raw.unlink()


def main():
    frames, fps, final_counts = track_sample()
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    hook_frames = int(fps * 0.6)
    # natural speed
    # hook frame: the big truck moment, with final counts overlaid
    hook_data = frames[min(72, len(frames) - 1)]
    hook_data = (hook_data[0], hook_data[1], final_counts,
                 sum(final_counts.values()))
    sequence = [(hook_data, True)] * hook_frames
    for f in frames:
        sequence += [(f, False)] * SLOW
    sequence += [(hook_data, True)] * hook_frames
    silent = out_dir / "reel_silent.mp4"
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-crf", "19", "-preset", "medium",
         "-pix_fmt", "yuv420p", str(silent)],
        stdin=subprocess.PIPE)
    tile_imgs = []
    picks = {0, len(sequence) // 4, len(sequence) // 2,
             3 * len(sequence) // 4, len(sequence) - 1}
    for i, (frame_data, hook) in enumerate(sequence):
        img = render(frame_data, final_counts, hook=hook)
        if i in picks:
            tile_imgs.append(img.resize((270, 480)))
        proc.stdin.write(np.asarray(img).tobytes())
    proc.stdin.close()
    proc.wait()
    duration = len(sequence) / fps
    make_audio(out_dir / "audio.m4a", duration)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(silent),
         "-i", str(out_dir / "audio.m4a"), "-c:v", "copy", "-c:a", "aac",
         "-shortest", str(out_dir / "vehicle_counter_reel.mp4")], check=True)
    render(hook_data, final_counts, hook=True).save(
        out_dir / "cover.jpg", quality=90)
    tile = Image.new("RGB", (270 * len(tile_imgs), 480), (0, 0, 0))
    for i, t in enumerate(tile_imgs):
        tile.paste(t, (i * 270, 0))
    tile.save(out_dir / "check_tile.jpg", quality=88)
    print(f"reel {duration:.1f}s frames={len(sequence)} counts={final_counts}")


if __name__ == "__main__":
    main()
