import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vehicle_counter.counter import LineCounter, group_name


def drive(counter, tid, cls, cx, ys, fps=30):
    event = None
    for i, y in enumerate(ys):
        event = counter.update(tid, cls, cx, y, i / fps) or event
    return event


def test_group_name():
    assert group_name(2) == "car"
    assert group_name(3) == "bike"
    assert group_name(5) == "truck"
    assert group_name(7) == "truck"
    assert group_name(0) is None


def test_counts_downward_crossing_once():
    c = LineCounter(line_y=820)
    ys = [500 + i * 20 for i in range(25)]  # 500 -> 980, crosses 820
    event = drive(c, 1, "car", 600, ys)
    assert event is not None and event.direction == "down"
    assert c.counts == {"car": 1, "truck": 0, "bike": 0}
    # crossing back must not recount the same track
    drive(c, 1, "car", 600, list(reversed(ys)))
    assert c.total == 1


def test_counts_upward_crossing():
    c = LineCounter(line_y=820)
    ys = [1000 - i * 15 for i in range(25)]
    event = drive(c, 7, "truck", 1200, ys)
    assert event is not None and event.direction == "up"
    assert c.counts["truck"] == 1


def test_short_track_not_counted():
    c = LineCounter(line_y=820)
    drive(c, 2, "car", 600, [600, 700, 900])  # seen only 3 times
    assert c.total == 0


def test_unarmed_track_born_near_line_not_counted():
    c = LineCounter(line_y=820)
    ys = [780 + i * 5 for i in range(20)]  # born 40px from line, crosses
    drive(c, 3, "car", 600, ys)
    assert c.total == 0


def test_dedupe_same_lane_same_time():
    c = LineCounter(line_y=820)
    ys = [500 + i * 20 for i in range(25)]
    drive(c, 1, "car", 600, ys)
    drive(c, 99, "car", 620, ys)  # ID switch duplicate, same lane/time
    assert c.total == 1


def test_speed_estimate_present_and_sane():
    c = LineCounter(line_y=820, metres_per_pixel_at_line=0.058)
    ys = [500 + i * 10 for i in range(40)]  # 300 px/s -> ~63 km/h
    event = drive(c, 5, "car", 600, ys)
    assert event is not None
    assert event.speed_kmh is not None
    assert 50 <= event.speed_kmh <= 75


def test_majority_class_vote():
    c = LineCounter(line_y=820)
    ys = [500 + i * 20 for i in range(25)]
    for i, y in enumerate(ys):
        c.update(4, "truck" if i > 5 else "car", 600, y, i / 30)
    assert c.counts["truck"] == 1 and c.counts["car"] == 0


def test_weighted_class_vote_large_truck_frames_win():
    # far away: many small "car" frames; near: few large "truck" frames
    c = LineCounter(line_y=820)
    ys = [500 + i * 20 for i in range(25)]
    for i, y in enumerate(ys):
        if i < 12:
            c.update(6, "car", 600, y, i / 30, weight=0.2)
        else:
            c.update(6, "truck", 600, y, i / 30, weight=2.0)
    assert c.counts["truck"] == 1 and c.counts["car"] == 0


def test_distinct_vehicles_same_lane_not_deduped():
    # two real vehicles in one lane 0.3 s apart must both count
    c = LineCounter(line_y=820)
    ys = [500 + i * 20 for i in range(25)]
    drive(c, 1, "car", 600, ys)
    event = None
    for i, y in enumerate(ys):
        event = c.update(2, "truck", 610, y, 0.3 + i / 30) or event
    assert c.total == 2 and c.counts["truck"] == 1
