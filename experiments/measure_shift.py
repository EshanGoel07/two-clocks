"""How far does plain batching move the scores? This is why it was rejected.

    python experiments/measure_shift.py                 Colab T4, saves results/shift.json
    python experiments/measure_shift.py --tokens 64     more samples
    python experiments/measure_shift.py --tiny          laptop logic check only

Every decode is run three ways with the same input token:
  batched  the plain batched pass in experiments/plain_batch.py (not the engine's)
  alone    one request, from the same cache as the batched pass: effect of ONE pass
  oracle   one request, from a cache that never saw batching: also includes the
           small errors that batched key/values leave behind in the cache
Batched key/values are always kept here (no reruns), which is the worst case.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmark.run_practice import load_inputs
from experiments.plain_batch import (
    TIE_MARGIN,
    forward_batch,
    save_new_column,
    top_two_gaps,
)
from harness.models import load_target, load_tiny
from twoclocks.model_ops import CHUNK, forward_one, new_cache, pick_tokens

WIDTHS = (8, 5, 4, 3, 2, 2)     # batch sizes; together they use the 24 public prompts
MARGINS = sorted({0.0, 0.03, 0.06, 0.1, 0.2, 0.3, 0.5, 1.0, TIE_MARGIN})


def prefill(ctx, prompt):
    cache = new_cache()
    for i in range(0, len(prompt), CHUNK):
        logits = forward_one(ctx.target, ctx.device, prompt[i:i + CHUNK], cache)
    return cache, pick_tokens(logits)[0]


def compare(batched, solo):
    """How much the lead of the solo winner over the solo runner-up changed."""
    values, (first, second) = solo[0].float().topk(2)
    lead = (batched[first].float() - batched[second].float()).item()
    gap = (values[0] - values[1]).item()
    return {"gap": gap, "moved": abs(lead - gap),
            "flipped": pick_tokens(batched[None])[0] != pick_tokens(solo)[0]}


def measure_group(ctx, prompts, tokens):
    """Decode one group together. Returns one record per request per step."""
    model, device, records = ctx.target, ctx.device, []
    mixed, last = map(list, zip(*(prefill(ctx, p) for p in prompts)))   # caches fed by batching
    clean = [prefill(ctx, p)[0] for p in prompts]                       # solo-only caches
    for step in range(tokens - 1):
        batched, block = forward_batch(model, device, last, mixed)
        gaps = top_two_gaps(batched)
        for row, cache in enumerate(mixed):
            length = cache.get_seq_length()
            alone = forward_one(model, device, [last[row]], cache)
            cache.crop(-1)                          # undo, then keep the batched column
            save_new_column(block, row, cache)
            oracle = forward_one(model, device, [last[row]], clean[row])
            records.append({"width": len(prompts), "length": length, "step": step,
                            "batched_gap": gaps[row],
                            "alone": compare(batched[row], alone),
                            "oracle": compare(batched[row], oracle)})
            last[row] = pick_tokens(oracle)[0]      # stay on the correct text
    return records


def summarize(records):
    out = {"decodes": len(records)}
    for ref in ("alone", "oracle"):
        moved = sorted(r[ref]["moved"] for r in records)
        flips = [r["batched_gap"] for r in records if r[ref]["flipped"]]
        out[ref] = {"moved_median": moved[len(moved) // 2],
                    "moved_p99": moved[int(0.99 * (len(moved) - 1))],
                    "moved_max": moved[-1], "flips": len(flips),
                    "largest_batched_gap_at_a_flip": max(flips, default=None)}
    out["margins"] = [{"margin": m,
                       "rerun_fraction": sum(r["batched_gap"] < m for r in records) / len(records),
                       "missed_flips": sum(r["oracle"]["flipped"] and r["batched_gap"] >= m
                                           for r in records)} for m in MARGINS]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--tokens", type=int, default=32, help="tokens per request")
    args = ap.parse_args()
    ctx = load_tiny() if args.tiny else load_target()
    inputs = load_inputs(ctx.target.config.vocab_size)
    prompts = [r["prompt_ids"] for trace in inputs.values() for r in trace]

    records, start = [], 0
    for width in WIDTHS:
        records += measure_group(ctx, prompts[start:start + width], args.tokens)
        start += width
        print(f"batch of {width}: done, {len(records)} decodes so far", flush=True)

    s = summarize(records)
    for ref in ("alone", "oracle"):
        x = s[ref]
        print(f"batched vs {ref:6}  moved: median {x['moved_median']:.4g}  p99 {x['moved_p99']:.4g}  "
              f"max {x['moved_max']:.4g}   flips {x['flips']}/{s['decodes']}  "
              f"largest batched gap at a flip {x['largest_batched_gap_at_a_flip']}")
    print("margin  rerun   flips missed (vs oracle)")
    for m in s["margins"]:
        print(f"{m['margin']:6.2f}  {m['rerun_fraction']:5.1%}  {m['missed_flips']}")

    out = ROOT / "results" / ("shift_tiny.json" if args.tiny else "shift.json")
    out.write_text(json.dumps({
        "environment": {"gpu": "none (tiny model)" if args.tiny else torch.cuda.get_device_name(0),
                        "torch": torch.__version__},
        "tokens_per_request": args.tokens, "summary": s, "records": records}) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
