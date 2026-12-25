"""Line-crossing vehicle counter with speed estimation.

Pure logic, no OpenCV/YOLO imports, so it is unit-testable anywhere.
Feed it tracked detections (track id, class name, centre x/y, time)
and it counts each vehicle once when it crosses the counting line.

Speed is an ESTIMATE: pixel velocity at the line multiplied by a
calibration constant (metres per pixel at the line). Calibrate the
constant for your camera before trusting the numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CLASS_GROUPS = {2: "car", 3: "bike", 5: "truck", 7: "truck"}  # COCO ids


def group_name(coco_class_id: int) -> str | None:
    return CLASS_GROUPS.get(int(coco_class_id))


@dataclass
class CountEvent:
    track_id: int
    vehicle_class: str
    direction: str  # "down" (towards camera) or "up" (away)
    time_s: float
    speed_kmh: float | None


@dataclass
class _Track:
    prev_y: float
    seen: int = 1
    votes: dict = field(default_factory=dict)
    armed: bool = False
    counted: bool = False
    history: list = field(default_factory=list)  # (time_s, y)


class LineCounter:
    """Count tracked vehicles crossing a horizontal line, once each.

    Guards against the usual double-counts:
    - a track must be seen at least ``min_seen`` times,
    - it must first be ``arm_distance_px`` away from the line,
    - a second count in the same lane within ``dedupe_seconds``
      is suppressed (tracker ID switches near the line).
    """

    def __init__(
        self,
        line_y: float,
        min_seen: int = 5,
        arm_distance_px: float = 80.0,
        dedupe_seconds: float = 0.1,
        dedupe_lane_px: float = 60.0,
        metres_per_pixel_at_line: float = 0.045,
    ):
        self.line_y = line_y
        self.min_seen = min_seen
        self.arm_distance_px = arm_distance_px
        self.dedupe_seconds = dedupe_seconds
        self.dedupe_lane_px = dedupe_lane_px
        self.metres_per_pixel_at_line = metres_per_pixel_at_line
        self.counts = {"car": 0, "truck": 0, "bike": 0}
        self.events: list[CountEvent] = []
        self._tracks: dict[int, _Track] = {}
        self._counted_at: list[tuple[float, float]] = []  # (time, x)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def _speed_kmh(self, track: _Track, time_s: float) -> float | None:
        """Estimate from vertical pixel velocity over the last ~0.5 s."""
        window = [(t, y) for t, y in track.history if time_s - t <= 0.5]
        if len(window) < 3:
            return None
        dt = window[-1][0] - window[0][0]
        if dt <= 0.1:
            return None
        px_per_s = abs(window[-1][1] - window[0][1]) / dt
        kmh = px_per_s * self.metres_per_pixel_at_line * 3.6
        return round(kmh) if 5 <= kmh <= 160 else None

    def update(
        self, track_id: int, vehicle_class: str, cx: float, cy: float,
        time_s: float, weight: float = 1.0,
    ) -> CountEvent | None:
        """Feed one tracked detection.

        ``weight`` scales this frame's class vote. Pass a larger weight
        for larger, more confident boxes: a truck far away is often
        classified "car" for many small frames, then clearly "truck"
        for a few large ones, and an unweighted vote loses it.
        """
        track = self._tracks.get(track_id)
        if track is None:
            self._tracks[track_id] = _Track(
                prev_y=cy,
                votes={vehicle_class: weight},
                armed=abs(cy - self.line_y) > self.arm_distance_px,
                history=[(time_s, cy)],
            )
            return None

        prev_y = track.prev_y
        track.seen += 1
        track.votes[vehicle_class] = track.votes.get(vehicle_class, 0) + weight
        track.history.append((time_s, cy))
        track.history = track.history[-40:]
        if abs(cy - self.line_y) > self.arm_distance_px:
            track.armed = True
        track.prev_y = cy

        crossed = (prev_y < self.line_y <= cy) or (prev_y > self.line_y >= cy)
        if not (crossed and track.armed and not track.counted
                and track.seen >= self.min_seen):
            return None

        track.counted = True
        if any(abs(time_s - t) < self.dedupe_seconds
               and abs(cx - x) < self.dedupe_lane_px
               for t, x in self._counted_at):
            return None  # same vehicle, new tracker id

        self._counted_at.append((time_s, cx))
        cls = max(track.votes, key=track.votes.get)
        self.counts[cls] = self.counts.get(cls, 0) + 1
        event = CountEvent(
            track_id=track_id,
            vehicle_class=cls,
            direction="down" if cy > prev_y else "up",
            time_s=time_s,
            speed_kmh=self._speed_kmh(track, time_s),
        )
        self.events.append(event)
        return event
