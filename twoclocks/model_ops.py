"""The two GPU operations every engine needs, for ONE request at a time."""
import torch
from transformers import DynamicCache

CHUNK = 128  # prefill chunk size used by the judge's reference engine


def pick_tokens(logits):
    """Greedy choice per row. If scores tie, the LOWEST token ID wins.

    torch.argmax does not promise which tied index it returns, so find every
    position equal to the row's maximum and take the smallest one.
    logits: [rows, vocab] -> returns a Python list of ints (waits for the GPU).
    """
    best = logits.amax(dim=-1, keepdim=True)
    ids = torch.arange(logits.shape[-1], device=logits.device)
    return torch.where(logits == best, ids, logits.shape[-1]).amin(dim=-1).tolist()


def new_cache():
    """An empty KV cache: the model's notes about one request."""
    return DynamicCache()


@torch.inference_mode()
def forward_one(model, device, token_ids, cache, full_logits=False):
    """Run one request through the model. `cache` is updated in place.

    Prefill: token_ids is a chunk of the prompt. Decode: it is the last token.
    Returns the scores for the next token, shape [1, vocab].
    """
    ids = torch.tensor([token_ids], device=device)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True,
                logits_to_keep=0 if full_logits else 1)
    return out.logits[:, -1, :]
