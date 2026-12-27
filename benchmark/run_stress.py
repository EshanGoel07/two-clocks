"""Exactness check on random traces. Correctness only; ignore the speed.

    python benchmark/run_stress.py --tiny --variant baseline
    python benchmark/run_stress.py --variant optimized --count 6     (Colab T4)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.run_practice import VARIANTS, build
from harness.models import load_target, load_tiny
from harness.oracle import first_mismatch, oracle_tokens
from harness.replay import replay
from harness.traces import random_trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--variant", choices=VARIANTS, default="optimized")
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    context = load_tiny() if args.tiny else load_target()
    vocab = min(context.target.config.vocab_size, 150000)

    bad = 0
    for seed in range(args.seed, args.seed + args.count):
        family = ("burst", "pressure")[seed % 2]
        trace = random_trace(seed, family, vocab)
        got = replay(build(context, args.variant), trace)["token_ids"]
        wrong = []
        for r in trace:
            at = first_mismatch(oracle_tokens(context.target, context.device, r), got[r["request_id"]])
            if at is not None:
                wrong.append(f"{r['request_id']}@{at}")
        bad += bool(wrong)
        print(f"seed {seed:3} {family:8} {len(trace):2} requests  {'OK' if not wrong else 'WRONG ' + ' '.join(wrong)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
