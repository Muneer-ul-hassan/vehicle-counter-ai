"""CLI: vehicle-counter demo | run <video> [--output out.mp4]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .counter import LineCounter, group_name

ROOT = Path(__file__).resolve().parents[2]


def _load_config() -> dict:
    cfg = {
        "weights": "yolo11l.pt", "confidence": 0.2, "imgsz": 1280,
        "roi_x_min": 350, "roi_x_max": 1700, "roi_y_min": 200,
        "line_y": 620, "metres_per_pixel_at_line": 0.045,
    }
    path = ROOT / "config" / "default.yaml"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.split("#")[0].strip()
            if ":" in line:
                key, value = [p.strip() for p in line.split(":", 1)]
                if key in cfg:
                    try:
                        cfg[key] = type(cfg[key])(value)
                    except ValueError:
                        cfg[key] = value
    return cfg


def run_video(source: str, output: str | None = None) -> dict:
    import cv2
    from ultralytics import YOLO

    cfg = _load_config()
    model = YOLO(cfg["weights"])
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    counter = LineCounter(
        line_y=cfg["line_y"],
        metres_per_pixel_at_line=cfg["metres_per_pixel_at_line"],
    )
    writer = None
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model.track(
            frame, imgsz=cfg["imgsz"], conf=cfg["confidence"],
            classes=[2, 3, 5, 7], persist=True,
            tracker="bytetrack.yaml", verbose=False,
        )[0]
        if result.boxes.id is not None:
            for box, tid, cls, conf in zip(result.boxes.xyxy.tolist(),
                                           result.boxes.id.tolist(),
                                           result.boxes.cls.tolist(),
                                           result.boxes.conf.tolist()):
                x1, y1, x2, y2 = box
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                name = group_name(int(cls))
                if name is None or not (cfg["roi_x_min"] < cx < cfg["roi_x_max"]
                                        and cy > cfg["roi_y_min"]):
                    continue
                weight = float(conf) * ((x2 - x1) * (y2 - y1)) ** 0.5 / 100.0
                event = counter.update(int(tid), name, cx, cy,
                                       frame_idx / fps, weight=weight)
                if event:
                    print(json.dumps({
                        "event": "counted", "class": event.vehicle_class,
                        "direction": event.direction,
                        "speed_kmh_estimate": event.speed_kmh,
                        "total": counter.total, "counts": counter.counts,
                    }), flush=True)
                if output:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 255, 120), 2)
        if output:
            cv2.line(frame, (cfg["roi_x_min"], cfg["line_y"]),
                     (cfg["roi_x_max"], cfg["line_y"]), (0, 220, 255), 3)
            cv2.putText(frame, f"TOTAL {counter.total}", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 220, 255), 4)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(
                    output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        frame_idx += 1
    cap.release()
    if writer:
        writer.release()
    summary = {"total": counter.total, "counts": counter.counts,
               "frames": frame_idx}
    print(json.dumps({"summary": summary}))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="vehicle-counter")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="run the bundled sample clip")
    run = sub.add_parser("run", help="run on your own video")
    run.add_argument("video")
    run.add_argument("--output", default=None, help="annotated mp4 path")
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        run_video(str(ROOT / "assets" / "sample.mp4"))
    else:
        run_video(args.video, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
