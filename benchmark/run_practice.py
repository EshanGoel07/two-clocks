"""Run the practice experiment and write results/practice.json.

    python benchmark/run_practice.py                       full run, Colab T4
    python benchmark/run_practice.py --variants baseline   baseline only
    python benchmark/run_practice.py --tiny                laptop check, fake timings
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import transformers

from harness.metrics import latency_points, summarize, trial_metrics
from harness.models import TARGET_REVISION, load_target, load_tiny
from harness.oracle import first_mismatch, oracle_tokens
from harness.replay import WARMUP, replay
from submission import make_engine
from twoclocks.baseline import BaselineEngine

VARIANTS = ("baseline", "optimized", "ablation")


def build(context, variant):
    return BaselineEngine(context) if variant == "baseline" else make_engine(context, variant)


def load_inputs(vocab):
    path = ROOT / "public-inputs.json"
    if not path.is_file():
        subprocess.run([sys.executable, str(ROOT / "benchmark/prepare_inputs.py"),
                        "--out", str(path)], check=True)
    inputs = json.loads(path.read_text())
    for trace in inputs.values():
        for r in trace:
            r["prompt_ids"] = [t % vocab for t in r["prompt_ids"]]  # only changes --tiny
    return inputs


def run_trial(context, variant, trace):
    engine = build(context, variant)    # fresh state every time
    cuda = context.device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    trial = replay(engine, trace)
    trial["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
    return trial, getattr(engine, "passes", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    context = load_tiny() if args.tiny else load_target()
    inputs = load_inputs(context.target.config.vocab_size)
    result = {"environment": {
        "gpu": "none (tiny model)" if args.tiny else torch.cuda.get_device_name(0),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "target_revision": "tiny-random" if args.tiny else TARGET_REVISION}, "workloads": {}}

    ran = set()
    for name, trace in inputs.items():
        print(f"\n== {name} ==\ncomputing correct answers...")
        oracle = {r["request_id"]: oracle_tokens(context.target, context.device, r) for r in trace}
        base, result["workloads"][name] = None, {}
        for variant in args.variants:
            try:
                replay(build(context, variant), WARMUP)
            except NotImplementedError as e:
                print(f"{variant:10} skipped: {e}")
                continue
            trials, passes = [], None
            for _ in range(args.trials):
                trial, passes = run_trial(context, variant, trace)
                trials.append(trial)
            result["workloads"][name][variant] = {"trials": trials}
            ran.add(variant)
            s = summarize([trial_metrics(t, trace, oracle) for t in trials])
            line = f"{variant:10} exact {s['exact']:.0%}  TTFT p95 {s['ttft']:.0f} ms  "
            if s["gap"] is not None:
                line += f"worst gap p95 {s['gap']:.0f} ms  "
            line += f"makespan {s['makespan']:.0f} ms  peak {max(t['peak_allocated_mib'] for t in trials):.0f} MiB"
            if passes:
                line += f"  passes {passes}"
            if variant == "baseline":
                base = s
            elif base:
                points, why = latency_points(base, s)
                line += f"  -> about {points:.1f}/20" + (f" ({why})" if why else "")
            print(line)
            for rid, want in oracle.items():
                at = first_mismatch(want, trials[0]["token_ids"][rid])
                if at is not None:
                    print(f"  MISMATCH {rid} at token {at}")

    # Only a complete T4 run may become the submitted evidence.
    complete = not args.tiny and ran == set(VARIANTS) and args.trials == 3
    out = ROOT / "results" / ("practice.json" if complete else "partial.json")
    out.write_text(json.dumps(result) + "\n")
    print(f"\nsaved {out.relative_to(ROOT)}" + ("" if complete else "  (partial: not submission evidence)"))


if __name__ == "__main__":
    main()
