"""Run: python test_dwell_engine.py (13 base tests + 1 crossing/alias test = 14 tests)."""
import math, random
from dwell_engine import DwellEngine, timeseries, summary, prf, dwell_errors, count_at

FPS = 24.0


def drive(eng, seconds, who, fps=FPS):
    peak = 0
    for i in range(int(seconds * fps)):
        t = i / fps
        eng.update(t, who(t))
        peak = max(peak, eng.live_count())
    return peak


def test_cold_start_is_not_an_arrival_burst():
    e = DwellEngine(confirm_sec=5, grace_sec=15)
    drive(e, 120, lambda t: {b: None for b in range(50)})
    ev = e.finish()
    s = summary(ev, 120)
    assert s["arrivals"] == 0 and s["initial_occupants"] == 50 and s["still_present"] == 50
    rows = timeseries(ev, 0, 120, step=1, window=60)
    assert all(r["arrivals_per_min"] == 0 for r in rows if not math.isnan(r["arrivals_per_min"]))
    assert math.isnan(rows[30]["arrivals_per_min"]) and rows[60]["arrivals_per_min"] == 0
    assert rows[0]["count"] == 50


def one_car(t):
    return {1: (100, 100)} if t < 10 else ({} if t < 12 else {2: (103, 98)})


def test_id_switch_is_relinked():
    e = DwellEngine(confirm_sec=5, grace_sec=15, initial_sec=0, link_dist=50)
    assert drive(e, 60, one_car) == 1
    ev = e.finish()
    s = summary(ev, 60)
    assert len(ev) == 1 and s["departures"] == 0 and ev[0]["t_arrive"] == 0.0


def test_without_link_dist_the_switch_double_counts():
    e = DwellEngine(confirm_sec=5, grace_sec=15, initial_sec=0)
    assert drive(e, 60, one_car) == 2
    assert len(e.finish()) == 2


def test_far_apart_ids_are_different_people():
    e = DwellEngine(confirm_sec=2, grace_sec=4, initial_sec=0, link_dist=50)
    drive(e, 40, lambda t: {1: (100, 100)} if t < 10 else ({2: (600, 500)} if t >= 12 else {}))
    ev = e.finish()
    assert len(ev) == 2 and ev[0]["t_depart"] is not None and ev[1]["censored"]


def test_occlusion_longer_than_tracker_buffer_but_shorter_than_grace():
    e = DwellEngine(confirm_sec=2, grace_sec=6, initial_sec=0, link_dist=60)
    drive(e, 40, lambda t: {1: (50, 50)} if t < 10 else ({} if t < 15 else {2: (55, 52)}))
    ev = e.finish()
    assert len(ev) == 1 and ev[0]["censored"]


def test_departure_is_stamped_at_last_seen_and_dwell_is_exact():
    e = DwellEngine(confirm_sec=2, grace_sec=4, initial_sec=0)
    drive(e, 30, lambda t: {7: None} if 3 <= t <= 13 else {})
    ev = e.finish()
    assert len(ev) == 1 and abs(ev[0]["t_arrive"] - 3) < 1e-9 and abs(ev[0]["t_depart"] - 13) < 1e-9


def test_flicker_shorter_than_confirm_is_ignored():
    e = DwellEngine(confirm_sec=2, grace_sec=4, initial_sec=0)
    drive(e, 30, lambda t: {7: None} if 5 <= t < 6.5 else {})
    assert e.finish() == []


def test_right_censoring_is_reported_not_averaged_in():
    e = DwellEngine(confirm_sec=1, grace_sec=2, initial_sec=0)
    drive(e, 30, lambda t: {1: None} if t >= 5 else {})
    ev = e.finish(); s = summary(ev, 30)
    assert ev[0]["censored"] and ev[0]["t_depart"] is None
    assert s["still_present"] == 1 and s["n_completed"] == 0 and math.isnan(s["mean_dwell_completed"])
    assert abs(s["mean_age_still_present"] - 25) < 0.1


def test_rates_nan_until_one_window_then_exact():
    e = DwellEngine(confirm_sec=1, grace_sec=2, initial_sec=0)
    drive(e, 80, lambda t: {i: None for i in range(1, 7) if t >= 10 * i})
    rows = timeseries(e.finish(), 0, 80, step=1, window=60)
    assert math.isnan(rows[30]["arrivals_per_min"]) and rows[60]["arrivals_per_min"] == 6.0
    assert rows[70]["arrivals_per_min"] == 5.0


def test_bay_reoccupied_makes_two_events():
    e = DwellEngine(confirm_sec=1, grace_sec=2, initial_sec=0)
    drive(e, 70, lambda t: {5: None} if (5 <= t <= 20 or t >= 40) else {})
    ev = e.finish()
    assert [(x["t_arrive"], x["t_depart"]) for x in ev] == [(5.0, 20.0), (40.0, None)]


def test_area_under_count_equals_total_dwell():
    rnd, spans = random.Random(0), []
    for i in range(30):
        a = rnd.uniform(5, 300); spans.append((i, a, a + rnd.uniform(5, 100)))
    e = DwellEngine(confirm_sec=0.5, grace_sec=1.0, initial_sec=0)
    drive(e, 450, lambda t: {i: None for i, a, b in spans if a <= t <= b})
    ev = e.finish(); step = 0.25
    area = sum(r["count"] for r in timeseries(ev, 0, 450, step=step, window=60)) * step
    total = sum((x["t_depart"] if x["t_depart"] is not None else 450) - x["t_arrive"] for x in ev)
    assert len(ev) == 30 and abs(area - total) <= step * 30


def test_sparse_samples_gap_longer_than_grace_is_a_departure():
    e = DwellEngine(confirm_sec=0, grace_sec=630, initial_sec=0)
    for i, seen in enumerate([1, 1, 0, 0, 1, 1]):
        e.update(i * 300.0, {"s": None} if seen else {})
    ev = e.finish()
    assert [(x["t_arrive"], x["t_depart"]) for x in ev] == [(0.0, 300.0), (1200.0, None)]


def test_event_matching_and_dwell_error():
    r = prf([10, 20, 31], [10.5, 20, 40], tol=1)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    ev = [dict(t_arrive=10, t_depart=40, initial=False, censored=False)]
    assert dwell_errors(ev, [(10.5, 38)], tol=1) == [2.5]


def test_two_people_crossing_within_link_dist():
    e = DwellEngine(confirm_sec=1, grace_sec=5, initial_sec=0, link_dist=50)
    e.update(0, {1: (100, 100)})
    e.update(2, {1: (100, 100)})
    e.update(3, {2: (110, 100)})                  # 1 briefly occluded; 2 relinks to 1
    e.update(4, {1: (100, 100), 2: (130, 100)})   # both 1 and 2 appear together
    e.update(6, {1: (100, 100), 2: (180, 100)})   # both confirmed as separate people
    assert e.live_count() == 2
    assert len(e.finish()) == 2


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn(); print("ok  ", fn.__name__)
    print(len(tests), "passed")
