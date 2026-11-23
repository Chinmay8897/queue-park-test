"""dwell_engine.py - per-frame observations -> arrivals, departures, dwell times."""
import math
from bisect import bisect_right
from statistics import mean, median


class DwellEngine:
    def __init__(self, confirm_sec, grace_sec, initial_sec=1.0, link_dist=None):
        self.confirm, self.grace, self.initial_sec, self.link_dist = confirm_sec, grace_sec, initial_sec, link_dist
        self.live, self.alias, self.events, self.t0 = {}, {}, [], None

    def update(self, t, obs):
        if self.t0 is None:
            self.t0 = t
        for k in [k for k, e in self.live.items() if t - e["t_last"] > self.grace]:
            e = self.live.pop(k)
            if e["ok"]:
                self.events.append(dict(id=k, t_arrive=e["t0"], t_depart=e["t_last"], initial=e["initial"], censored=False))
        seen, new = set(), []
        for raw, pos in obs.items():
            key = self.alias.get(raw, raw)
            if key in self.live and key not in seen:
                self._touch(key, t, pos); seen.add(key)
            else:
                self.alias.pop(raw, None); new.append((raw, pos))
        if new and self.link_dist is not None:
            pairs = sorted((math.dist(pos, e["pos"]), raw, k) for raw, pos in new if pos is not None
                           for k, e in self.live.items()
                           if k not in seen and e["pos"] is not None and t - e["t_last"] <= self.grace)
            done, newpos = set(), dict(new)
            for d, raw, k in pairs:
                if d <= self.link_dist and raw not in done and k not in seen:
                    self.alias[raw] = k; self._touch(k, t, newpos[raw]); seen.add(k); done.add(raw)
            new = [(r, p) for r, p in new if r not in done]
        for raw, pos in new:
            self.live[raw] = dict(t0=t, t_last=t, pos=pos, ok=False, initial=(t - self.t0) <= self.initial_sec)
        for e in self.live.values():
            if not e["ok"] and e["t_last"] == t and t - e["t0"] >= self.confirm:
                e["ok"] = True

    def _touch(self, k, t, pos):
        self.live[k]["t_last"] = t
        if pos is not None:
            self.live[k]["pos"] = pos

    def live_count(self):
        return sum(e["ok"] for e in self.live.values())

    def finish(self):
        for k, e in self.live.items():
            if e["ok"]:
                self.events.append(dict(id=k, t_arrive=e["t0"], t_depart=None, initial=e["initial"], censored=True))
        self.live = {}
        return self.events


def count_at(events, t):
    return sum(e["t_arrive"] <= t and (e["t_depart"] is None or t < e["t_depart"]) for e in events)


def timeseries(events, t0, t1, step=1.0, window=60.0):
    arr = sorted(e["t_arrive"] for e in events if not e["initial"])
    dep = sorted(e["t_depart"] for e in events if e["t_depart"] is not None)
    rows, i = [], 0
    while t0 + i * step <= t1 + 1e-9:
        t = t0 + i * step
        rate = lambda xs: ((bisect_right(xs, t) - bisect_right(xs, t - window)) * 60.0 / window
                           if t - t0 >= window else math.nan)
        rows.append(dict(t=t, count=count_at(events, t), arrivals_per_min=rate(arr), departures_per_min=rate(dep),
                         cum_arrivals=bisect_right(arr, t), cum_departures=bisect_right(dep, t)))
        i += 1
    return rows


def summary(events, t_end):
    done = [e["t_depart"] - e["t_arrive"] for e in events if not e["initial"] and not e["censored"]]
    age = [t_end - e["t_arrive"] for e in events if not e["initial"] and e["censored"]]
    nan = math.nan
    return dict(arrivals=sum(not e["initial"] for e in events),
                departures=sum(e["t_depart"] is not None for e in events),
                initial_occupants=sum(e["initial"] for e in events),
                still_present=sum(e["censored"] for e in events),
                n_completed=len(done), mean_dwell_completed=mean(done) if done else nan,
                median_dwell_completed=median(done) if done else nan,
                mean_age_still_present=mean(age) if age else nan)


def match(pred, truth, tol):
    pred, truth, i, j, tp = sorted(pred), sorted(truth), 0, 0, 0
    while i < len(pred) and j < len(truth):
        d = pred[i] - truth[j]
        if abs(d) <= tol:
            tp += 1; i += 1; j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return tp, len(pred) - tp, len(truth) - tp


def prf(pred, truth, tol):
    tp, fp, fn = match(pred, truth, tol)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9))


def dwell_errors(events, truth, tol):
    pred = sorted((e["t_arrive"], e["t_depart"]) for e in events if not e["initial"])
    truth, i, j, errs = sorted(truth), 0, 0, []
    while i < len(pred) and j < len(truth):
        d = pred[i][0] - truth[j][0]
        if abs(d) <= tol:
            if pred[i][1] is not None and truth[j][1] is not None:
                errs.append(abs((pred[i][1] - pred[i][0]) - (truth[j][1] - truth[j][0])))
            i += 1; j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return errs
