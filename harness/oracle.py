"""The correct answer: each request run completely alone, greedy, 128-token chunks.

Kept separate from the engines so that a bug in an engine cannot hide here.
"""
from twoclocks.model_ops import CHUNK, forward_one, new_cache, pick_tokens


def oracle_tokens(model, device, request, full_logits=False):
    cache, prompt = new_cache(), request["prompt_ids"]
    for i in range(0, len(prompt), CHUNK):
        logits = forward_one(model, device, prompt[i:i + CHUNK], cache, full_logits)
    out = [pick_tokens(logits)[0]]
    while len(out) < request["output_tokens"]:
        out.append(pick_tokens(forward_one(model, device, [out[-1]], cache))[0])
    return out


def first_mismatch(expected, actual):
    """Index of the first different token, or None when identical."""
    for i, (a, b) in enumerate(zip(expected, actual)):
        if a != b:
            return i
    return None if len(expected) == len(actual) else min(len(expected), len(actual))
