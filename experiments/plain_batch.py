"""The ordinary batched pass this project started with. NOT used by the engine.

Kept only so experiments/measure_shift.py can reproduce why it was rejected: on the
T4 it shifts FP16 scores slightly and leaves those shifts in the KV cache.
"""
import torch
import torch.nn.functional as F

from twoclocks.model_ops import new_cache

TIE_MARGIN = 0.1    # the near-tie limit the rejected version used


@torch.inference_mode()
def forward_batch(model, device, tokens, caches):
    """One decode pass for several requests of different lengths.

    The caches are copied into one block, padded on the LEFT so each new token
    sits right after its own history. The mask hides the padding, and
    position_ids give each token its real position. `caches` are not changed.
    Returns the scores [rows, vocab] and the block, whose last column is new.
    """
    lengths = [c.get_seq_length() for c in caches]
    longest = max(lengths)

    def stack(tensors):         # each is [1, heads, length, head_dim]
        return torch.cat([F.pad(t, (0, 0, longest - t.shape[2], 0)) for t in tensors])

    block = new_cache()
    for i in range(len(caches[0].layers)):
        block.update(stack([c.layers[i].keys for c in caches]),
                     stack([c.layers[i].values for c in caches]), i)
    mask = [[0] * (longest - n) + [1] * (n + 1) for n in lengths]
    out = model(input_ids=torch.tensor(tokens, device=device)[:, None],
                attention_mask=torch.tensor(mask, device=device),
                position_ids=torch.tensor(lengths, device=device)[:, None],
                past_key_values=block, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1, :], block


@torch.inference_mode()
def save_new_column(block, row, cache):
    """Append one row's new key/value to that request's own cache."""
    for i, layer in enumerate(block.layers):
        cache.update(layer.keys[row:row + 1, :, -1:], layer.values[row:row + 1, :, -1:], i)


def top_two_gaps(logits):
    """Best score minus second best, per row."""
    best = logits.topk(2, dim=-1).values.float()
    return (best[:, 0] - best[:, 1]).tolist()
