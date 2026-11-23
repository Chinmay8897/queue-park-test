"""pklot_study.py - parking track P2: PKLot per-space labels -> engine -> label-noise study."""
import csv, random, re, sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from dwell_engine import DwellEngine, summary

STEP = 300.0  # 5 minutes (300 seconds) between PKLot samples


def parse(root):
    days = defaultdict(list)
    for p in sorted(Path(root).rglob("*.xml")):
        m = re.match(r"(\d{4}-\d{2}-\d{2})_(\d\d)_(\d\d)_(\d\d)$", p.stem)
        lot = re.search(r"(UFPR04|UFPR05|PUCPR)", str(p), re.I)
        if not (m and lot):
            continue
        states = {s.get("id"): s.get("occupied") == "1" for s in ET.parse(p).getroot().iter("space")
                  if s.get("occupied") in ("0", "1")}
        if states:
            sec = int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))
            days[(lot.group(1).upper(), m.group(1))].append((sec, states))
    return {k: sorted(v, key=lambda x: x[0]) for k, v in days.items() if len(v) >= 2}


def normalize_grid(day):
    """Map sequential samples onto a regular 300s index grid so minor camera clock jitter (>330s) does not cause false expirations."""
    return [(i * STEP, st) for i, (_, st) in enumerate(day)]


def flip(day, e, rng):
    return [(t, {s: (not o if rng.random() < e else o) for s, o in st.items()}) for t, st in day]


def run_day(day, confirm, grace):
    gday = normalize_grid(day)
    eng = DwellEngine(confirm, grace, initial_sec=1.0)
    for t, st in gday:
        eng.update(t, {s: None for s, o in st.items() if o})
    ev = eng.finish()
    all_sids = {sid for _, st in gday for sid in st}
    return ev, summary(ev, gday[-1][0]), len(all_sids)


def direct(day):
    gday = normalize_grid(day)
    all_sids = sorted({sid for _, st in gday for sid in st})
    arr = dep = 0
    for sid in all_sids:
        seq = [int(st.get(sid, 0)) for _, st in gday]
        arr += sum(1 for i in range(1, len(seq)) if seq[i] and not seq[i - 1])
        dep += sum(1 for i in range(1, len(seq) - 1) if seq[i - 1] and not seq[i])
    return arr, dep


def occupancy_pct(day, events, n_spaces):
    gday = normalize_grid(day)
    return [
        100.0 * sum(
            e["t_arrive"] <= t and (e["t_depart"] is None or t <= e["t_depart"])
            for e in events
        ) / max(n_spaces, 1)
        for t, _ in gday
    ]


def study(days, levels=(0.0, 0.01, 0.02, 0.05), seed=0):
    cfgs = {
        "naive (confirm 0, grace 330 s)": (0.0, 1.1 * STEP),
        "debounced (confirm 300, grace 630 s)": (STEP, 2.1 * STEP),
    }
    base = {}
    for k, day in days.items():
        ev, s, n = run_day(day, 0.0, 1.1 * STEP)
        base[k] = (ev, s, n, occupancy_pct(day, ev, n))
    rows = []
    for e in levels:
        for name, (c, g) in cfgs.items():
            rng = random.Random(f"{seed}_{e}")  # Paired RNG so naive and debounced see identical flipped labels
            arr = dep = 0; mae = []; ref_arr = sum(b[1]["arrivals"] for b in base.values())
            for k, day in days.items():
                noisy = flip(day, e, rng) if e else day
                ev, s, n = run_day(noisy, c, g); arr += s["arrivals"]; dep += s["departures"]
                mae.append(sum(abs(x - y) for x, y in zip(occupancy_pct(noisy, ev, n), base[k][3])) / len(noisy))
            rows.append((seed, e, name, arr, round(100 * (arr - ref_arr) / max(ref_arr, 1), 1), round(sum(mae) / len(mae), 2)))
    print(f"\n--- Seed {seed} ---")
    print("seed | flip_rate | config | arrivals | arrivals_err_pct | occupancy_mae_pp")
    for r in rows:
        print(*r, sep=" | ")
    return rows


if __name__ == "__main__":
    d = parse(sys.argv[1])
    lots_summary = defaultdict(int)
    spaces_per_lot = {}
    for (lot, _), day in d.items():
        lots_summary[lot] += 1
        spaces_per_lot[lot] = max(spaces_per_lot.get(lot, 0), len({sid for _, st in day for sid in st}))
    print(f"Loaded {len(d)} lot-days:", dict(lots_summary), "| Spaces per lot:", spaces_per_lot)

    # Criterion #4: Engine on ground truth must equal direct transition count on every lot-day
    lot_stats = defaultdict(lambda: {"days": 0, "arrivals": 0, "departures": 0, "completed_dwells": [], "hours": 0.0})
    for (lot, day_str), day in d.items():
        ev, s, n_sp = run_day(day, 0.0, 1.1 * STEP)
        assert (s["arrivals"], s["departures"]) == direct(day), (lot, day_str, s["arrivals"], s["departures"], direct(day))
        lot_stats[lot]["days"] += 1
        lot_stats[lot]["arrivals"] += s["arrivals"]
        lot_stats[lot]["departures"] += s["departures"]
        lot_stats[lot]["hours"] += (len(day) * STEP) / 3600.0
        lot_stats[lot]["completed_dwells"].extend([
            (x["t_depart"] - x["t_arrive"]) / 60.0 for x in ev if not x["initial"] and not x["censored"] and x["t_depart"] > x["t_arrive"]
        ])
    print(f"PASS Criterion #4: engine == direct count on all {len(d)} lot-days!")

    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/content/out")
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_rows = []
    for lot, st in sorted(lot_stats.items()):
        n_sp = spaces_per_lot[lot]
        dwells = sorted(st["completed_dwells"])
        mean_d = sum(dwells) / len(dwells) if dwells else 0.0
        med_d = dwells[len(dwells) // 2] if dwells else 0.0
        turnover_per_hr = st["departures"] / max(n_sp * st["hours"], 1e-9)
        gt_rows.append([lot, st["days"], n_sp, st["arrivals"], st["departures"], round(mean_d, 1), round(med_d, 1), round(turnover_per_hr, 4)])

    with open(out_dir / "p2_ground_truth_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lot", "days", "spaces", "total_arrivals", "total_departures", "mean_dwell_min", "median_dwell_min", "turnover_per_space_hr"])
        w.writerows(gt_rows)

    all_noise_rows = []
    for seed in (0, 1, 2):
        all_noise_rows.extend(study(d, seed=seed))
    with open(out_dir / "p2_noise_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "flip_rate", "config", "arrivals", "arrivals_err_pct", "occupancy_mae_pp"])
        w.writerows(all_noise_rows)
