"""Prove the main claim: shared decoding and prompt reuse give the same BITS as
running alone.

    python benchmark/verify_exact.py           Colab T4
    python benchmark/verify_exact.py --tiny    laptop logic check

Reads the public prompts, copying chunks that an earlier prompt already read, then
decodes them in groups. After every step it compares each row with the reference pass,
which only ever sees one request. Scores and KV caches must match exactly on the T4.
(On a CPU only closeness is required.)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from benchmark.run_practice import load_inputs
from harness.models import load_target, load_tiny
from twoclocks.exact_pass import ExactPass, Notes
from twoclocks.model_ops import CHUNK, forward_one, new_cache, pick_tokens
from twoclocks.prompt_library import PromptLibrary

GROUPS = (8, 5, 4, 3, 2, 1)


@torch.inference_mode()
def check_group(context, runner, library, prompts, steps, same):
    """Returns (chunks copied, score rows compared, rows wrong, caches wrong, tokens wrong)."""
    model, device = context.target, context.device
    notes = [Notes(model, len(p) + steps) for p in prompts]
    caches = [new_cache() for _ in prompts]
    copied = compared = bad_scores = bad_tokens = 0
    last = []
    for prompt, note, cache in zip(prompts, notes, caches):
        for i in range(0, len(prompt), CHUNK):
            chunk = prompt[i:i + CHUNK]
            reference = forward_one(model, device, chunk, cache)
            match = library.copy_into(prompt[:i + CHUNK], note)
            if match:
                hidden = match.hidden
                copied += 1
            else:
                hidden = runner.run([chunk], [note])
                library.add(prompt, note.length, note, hidden)
            compared += 1
            bad_scores += not same(F.linear(hidden, runner.head)[:, 0], reference)
        last.append(pick_tokens(reference)[0])
    for _ in range(steps):
        hidden = runner.run([[t] for t in last], notes)
        tokens, _ = runner.read_pick(runner.queue_pick(hidden))
        for row, cache in enumerate(caches):
            reference = forward_one(model, device, [last[row]], cache)
            compared += 1
            bad_scores += not same(F.linear(hidden[row:row + 1], runner.head)[:, 0], reference)
            last[row] = pick_tokens(reference)[0]
            bad_tokens += tokens[row] != last[row]
    bad_caches = sum(
        not all(same(note.keys[i][:, :, :note.length], layer.keys)
                and same(note.values[i][:, :, :note.length], layer.values)
                for i, layer in enumerate(cache.layers))
        for note, cache in zip(notes, caches))
    return copied, compared, bad_scores, bad_caches, bad_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    context = load_tiny() if args.tiny else load_target()
    same = (lambda a, b: torch.allclose(a, b, atol=1e-4)) if args.tiny else torch.equal
    inputs = load_inputs(context.target.config.vocab_size)
    prompts = [r["prompt_ids"] for trace in inputs.values() for r in trace]
    runner, library = ExactPass(context.target), PromptLibrary()

    failed, start = False, 0
    for size in GROUPS:
        copied, compared, scores, caches, tokens = check_group(
            context, runner, library, prompts[start:start + size], args.steps, same)
        start += size
        failed |= bool(scores or caches or tokens)
        print(f"{size} together, {copied:2} chunks copied: {compared:3} score rows compared, {scores} differ; "
              f"caches differing {caches}/{size}; tokens differing {tokens}", flush=True)
    print("FAILED" if failed else "EXACT")
    sys.exit(failed)


if __name__ == "__main__":
    main()
