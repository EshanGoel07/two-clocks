"""Print the results table from a saved run. Needs no GPU and no model.

    python benchmark/show_results.py [results/practice.json]

"Matches baseline" is the worst of the three trials: the fraction of requests whose
tokens equal the baseline's, which decodes every request alone.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.metrics import latency_points, summarize, trial_metrics

COLUMNS = ("Trace", "Variant", "Matches baseline", "TTFT p95 (ms)", "Worst gap p95 (ms)",
           "Makespan (ms)", "Peak GPU (MiB)", "Speed points")


def rows(result):
    steady = {r["request_id"]
              for r in json.loads((ROOT / "public-workloads.json").read_text())["pressure"]
              if r.get("steady")}
    for trace, variants in result["workloads"].items():
        expected = variants["baseline"]["trials"][0]["token_ids"]
        fixture = [{"request_id": rid, "steady": trace == "pressure" and rid in steady}
                   for rid in expected]
        base = None
        for name in ("baseline", "optimized", "ablation"):
            trials = variants[name]["trials"]
            s = summarize([trial_metrics(t, fixture, expected) for t in trials])
            base = base or s
            yield (trace, name, f"{s['exact']:.0%}", f"{s['ttft']:.0f}",
                   "-" if s["gap"] is None else f"{s['gap']:.0f}", f"{s['makespan']:.0f}",
                   f"{max(t['peak_allocated_mib'] for t in trials):.0f}",
                   f"{latency_points(base, s)[0]:.1f}/20")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "practice.json"
    result = json.loads(path.read_text())
    print(", ".join(f"{k} {v}" for k, v in result["environment"].items()), end="\n\n")
    print("| " + " | ".join(COLUMNS) + " |\n|" + " --- |" * len(COLUMNS))
    for row in rows(result):
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
