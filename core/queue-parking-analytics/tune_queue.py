"""tune_queue.py - replay saved observations (obs.json) over a parameter grid on the 60% tuning split."""
import argparse, csv, itertools, json
from statistics import median
from dwell_engine import DwellEngine, dwell_errors, prf

GRID = dict(confirm=[2, 5, 10], grace=[2, 4, 6], link=[None, 40, 80, 120])


def replay(obs, confirm, grace, link, initial=2.0):
    eng = DwellEngine(confirm, grace, initial, link)
    for t, o in obs:
        eng.update(t, {int(k): tuple(v) for k, v in o.items()})
    return eng.finish()


def score(events, truth, lo, hi, tol=3.0):
    inw = lambda x: x is not None and lo < x <= hi
    joins = [r[0] for r in truth if inw(r[0])]
    leaves = [r[1] for r in truth if inw(r[1])]
    pj = [e["t_arrive"] for e in events if not e["initial"] and inw(e["t_arrive"])]
    pl = [e["t_depart"] for e in events if inw(e["t_depart"])]
    both = [(a, d) for a, d in truth if inw(a) and inw(d)]
    errs = dwell_errors([e for e in events if inw(e["t_arrive"])], both, tol)
    return dict(join_f1=prf(pj, joins, tol)["f1"], leave_f1=prf(pl, leaves, tol)["f1"],
                dwell_mae_med=median(errs) if errs else float("nan"), matched=len(errs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("events"); p.add_argument("obs", nargs="+")
    p.add_argument("--split", type=float, default=0.6)
    p.add_argument("--final", help="confirm,grace,link: score the held-out tail once"); a = p.parse_args()
    truth = [(float(r["t_join"]) if r["t_join"] else None, float(r["t_leave"]) if r["t_leave"] else None)
             for r in csv.DictReader(open(a.events))]
    if a.final:
        c, g, l = (None if v == "none" else float(v) for v in a.final.split(","))
        obs = json.load(open(a.obs[0])); cut = a.split * obs[-1][0]
        if not any(x is not None and x > cut for row in truth for x in row):
            raise SystemExit("no labelled joins or leaves in the held-out tail")
        r = score(replay(obs, c, g, l), truth, cut, obs[-1][0] + 1)
        print("FINAL held-out tail", a.final, {k: (round(v, 3) if v == v else v) for k, v in r.items()}); raise SystemExit
    rows = []
    max_g = max(GRID["grace"])
    for path in a.obs:
        obs = json.load(open(path)); cut = a.split * obs[-1][0]
        tune = [x for x in obs if x[0] <= cut + max_g]  # allow leaves just before cut to expire
        for c, g, l in itertools.product(GRID["confirm"], GRID["grace"], GRID["link"]):
            r = score(replay(tune, c, g, l), truth, -1.0, cut); rows.append((r["join_f1"] + r["leave_f1"], path, c, g, l, r))
    print("rank | obs file | confirm | grace | link | join F1 | leave F1 | median |dwell error| s | matched")
    for k, (_, path, c, g, l, r) in enumerate(sorted(rows, key=lambda x: -x[0])[:10], 1):
        print(k, path, c, g, l, round(r["join_f1"], 2), round(r["leave_f1"], 2), round(r["dwell_mae_med"], 1), r["matched"], sep=" | ")
