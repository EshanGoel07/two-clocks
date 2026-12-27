"""Turn timestamps into the numbers the judge scores (docs/kit/evaluation.md)."""
import math
from statistics import median


def p95(values):
    """Nearest rank: with 12 values it is the 12th, with 4 it is the 4th."""
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def trial_metrics(trial, fixture, oracle):
    commits, arrival = trial["commit_ms"], trial["scheduled_arrival_ms"]
    exact = [trial["token_ids"][rid] == oracle[rid] for rid in oracle]
    steady = [r["request_id"] for r in fixture if r.get("steady")]
    gaps = [max(b - a for a, b in zip(commits[rid], commits[rid][1:])) for rid in steady]
    return {
        "exact": sum(exact) / len(exact),
        "ttft": p95([commits[rid][0] - arrival[rid] for rid in commits]),
        "gap": p95(gaps) if gaps else None,
        "makespan": max(c[-1] for c in commits.values()) - min(arrival.values()),
    }


def summarize(trials):
    """Median of the timings, but the WORST exact fraction."""
    out = {k: median(t[k] for t in trials) for k in ("ttft", "makespan")}
    out["gap"] = None if trials[0]["gap"] is None else median(t["gap"] for t in trials)
    out["exact"] = min(t["exact"] for t in trials)
    return out


def latency_points(base, mine):
    """Estimated points out of 20 for one trace, and why it is zero if it is."""
    if mine["exact"] < 1:
        return 0.0, "not exact"
    if mine["makespan"] > 1.25 * base["makespan"]:
        return 0.0, "makespan over 125% of baseline"
    key = "ttft" if base["gap"] is None else "gap"
    if key == "gap" and mine["ttft"] > 1.25 * base["ttft"]:
        return 0.0, "TTFT over 125% of baseline"
    return 20 * min(1, base[key] / (2 * max(0.001, mine[key]))), ""
