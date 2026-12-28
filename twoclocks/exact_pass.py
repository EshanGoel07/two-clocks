"""Decode several requests per step with scores BIT-IDENTICAL to running each alone.

Why an ordinary batched pass is not enough: on the T4, three FP16 operations round
differently when several rows go in together:

    1. linear layers      2. attention      3. the mean inside RMSNorm

The shift is tiny, but it is saved in the KV cache and can flip a later token when
two scores tie. So those three run one row at a time here, and only operations that
are safe to share run on all rows at once.

Two things keep it fast. There is much less Python per layer than in the library's
forward pass, and GPU work is queued without waiting between requests.

Shape names used below: rows = requests in this pass, q = new tokens per request.
"""
from typing import NamedTuple

import torch
import torch.nn.functional as F

# Running lm_head on all rows together moves a score by at most ~0.016 (measured on
# the T4). A row whose best two scores are closer than this gets the head redone alone.
HEAD_MARGIN = 0.0625

MAX_POSITIONS = 1024    # the longest legal request is 768 prompt + 64 output tokens


class LayerWeights(NamedTuple):
    """The weights of one transformer layer, in the order they are used."""
    attention_norm: torch.Tensor
    query: torch.Tensor
    query_bias: torch.Tensor
    key: torch.Tensor
    key_bias: torch.Tensor
    value: torch.Tensor
    value_bias: torch.Tensor
    attention_out: torch.Tensor
    mlp_norm: torch.Tensor
    mlp_gate: torch.Tensor
    mlp_up: torch.Tensor
    mlp_down: torch.Tensor

    @classmethod
    def of(cls, layer):
        attention, mlp = layer.self_attn, layer.mlp
        return cls(layer.input_layernorm.weight,
                   attention.q_proj.weight, attention.q_proj.bias,
                   attention.k_proj.weight, attention.k_proj.bias,
                   attention.v_proj.weight, attention.v_proj.bias,
                   attention.o_proj.weight,
                   layer.post_attention_layernorm.weight,
                   mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)


class Notes:
    """One request's KV cache, allocated once at its final size.

    Only its own request writes to it. Written positions never change, so other
    requests may copy from them.
    """

    def __init__(self, model, max_tokens):
        config, weight = model.config, model.lm_head.weight
        shape = (1, config.num_key_value_heads, max_tokens,
                 config.hidden_size // config.num_attention_heads)
        self.keys = [torch.empty(shape, dtype=weight.dtype, device=weight.device)
                     for _ in model.model.layers]
        self.values = [torch.empty_like(k) for k in self.keys]
        self.length = 0         # tokens stored so far

    def write(self, layer, start, end, key, value):
        """Store new entries. Returns this layer's keys and values up to `end`."""
        self.keys[layer][:, :, start:end] = key
        self.values[layer][:, :, start:end] = value
        return self.keys[layer][:, :, :end], self.values[layer][:, :, :end]

    @torch.inference_mode()
    def copy_from(self, other, end):
        """Take over another request's entries, from our current length up to `end`."""
        new = slice(self.length, end)
        for mine, theirs in zip(self.keys + self.values, other.keys + other.values):
            mine[:, :, new] = theirs[:, :, new]
        self.length = end


class Ticket(NamedTuple):
    """Tokens that the GPU is still choosing. Redeem with ExactPass.read_pick()."""
    hidden: torch.Tensor
    answer: torch.Tensor        # row 0: token IDs, row 1: gap between the best two scores
    ready: object               # CUDA event, or None on a CPU


class ExactPass:
    def __init__(self, model):
        config = model.config
        self.model = model
        self.device = model.lm_head.weight.device
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.kv_repeat = config.num_attention_heads // config.num_key_value_heads
        self.attention_scale = self.head_dim ** -0.5
        self.norm_eps = config.rms_norm_eps
        self.embedding = model.model.embed_tokens.weight
        self.layers = [LayerWeights.of(layer) for layer in model.model.layers]
        self.final_norm = model.model.norm.weight
        self.head = model.lm_head.weight
        with torch.inference_mode():
            positions = torch.arange(MAX_POSITIONS, device=self.device)[None]
            cos, sin = model.model.rotary_emb(self.embedding[:1][None], positions)
        self.cos, self.sin = cos[0], sin[0]

    # ---- the forward pass ----

    @torch.inference_mode()
    def run(self, tokens, notes):
        """Read `tokens` (one list per request, equal lengths) and extend `notes`.

        Decode: many requests, one token each. Prefill: one request, one chunk.
        Returns the hidden state of each row's last token, [rows, 1, width].
        This only queues GPU work; it does not wait for it.
        """
        q = len(tokens[0])
        if q > 1 and len(tokens) > 1:
            raise ValueError("prompt chunks are read one request at a time")
        starts = [n.length for n in notes]
        rotary = self._rotary(starts, q)
        mask = self._chunk_mask(starts[0], q)

        ids = torch.tensor(tokens).to(self.device, non_blocking=True)
        x = F.embedding(ids, self.embedding)
        for i, layer in enumerate(self.layers):
            x = x + self._attention(i, layer, self._norm(x, layer.attention_norm),
                                    notes, starts, rotary, mask)
            x = x + self._mlp(layer, self._norm(x, layer.mlp_norm))
        for n in notes:
            n.length += q
        return self._norm(x, self.final_norm)[:, -1:]

    def _attention(self, i, layer, x, notes, starts, rotary, mask):
        rows, q = x.shape[:2]
        per_row = x.split(1)

        def heads(t):           # [rows, q, width] -> [rows, heads, q, head_dim]
            return t.view(t.shape[0], q, -1, self.head_dim).transpose(1, 2)

        query = join([F.linear(r, layer.query, layer.query_bias) for r in per_row])
        key = join([F.linear(r, layer.key, layer.key_bias) for r in per_row])
        queries = rotate(heads(query), *rotary).split(1)        # rotation is safe to share
        keys = rotate(heads(key), *rotary).split(1)

        out = []
        for row in range(rows):
            value = heads(F.linear(per_row[row], layer.value, layer.value_bias))
            k, v = notes[row].write(i, starts[row], starts[row] + q, keys[row], value)
            seen = self._look_back(queries[row], k, v, mask)
            out.append(F.linear(seen.transpose(1, 2).reshape(1, q, -1), layer.attention_out))
        return join(out)

    def _look_back(self, query, keys, values, mask):
        """Attention for one request, using the same GPU routine as the reference."""
        if mask is None:
            return F.scaled_dot_product_attention(
                query, keys, values, is_causal=query.shape[2] > 1,
                scale=self.attention_scale, enable_gqa=True)
        return F.scaled_dot_product_attention(
            query, keys.repeat_interleave(self.kv_repeat, 1),
            values.repeat_interleave(self.kv_repeat, 1),
            attn_mask=mask, scale=self.attention_scale)

    def _mlp(self, layer, x):
        return join([F.linear(F.silu(F.linear(r, layer.mlp_gate)) * F.linear(r, layer.mlp_up),
                              layer.mlp_down) for r in x.split(1)])

    def _norm(self, x, weight):
        """RMSNorm. Only the mean is sensitive to batching."""
        full = x.to(torch.float32)
        mean = join([r.mean(-1, keepdim=True) for r in full.pow(2).split(1)])
        return weight * (full * torch.rsqrt(mean + self.norm_eps)).to(x.dtype)

    def _rotary(self, starts, q):
        """Position tables, shaped to multiply [rows, heads, q, head_dim]."""
        if q == 1:              # every row sits at its own position
            at = torch.tensor(starts).to(self.device, non_blocking=True)
            return self.cos[at][:, None, None], self.sin[at][:, None, None]
        here = slice(starts[0], starts[0] + q)
        return self.cos[here][None, None], self.sin[here][None, None]

    def _chunk_mask(self, start, q):
        """Later prompt chunks need an explicit mask, exactly like the reference."""
        if q == 1 or start == 0:
            return None
        mask = torch.ones(q, start + q, dtype=torch.bool, device=self.device)
        return mask.tril(start)[None, None]

    # ---- choosing tokens ----

    @torch.inference_mode()
    def queue_pick(self, hidden):
        """Start choosing one token per row (ties: lowest ID). Does not wait."""
        logits = F.linear(hidden, self.head)[:, 0]
        best_two = logits.topk(2, dim=-1).values
        ids = torch.arange(logits.shape[-1], device=self.device)
        token = torch.where(logits == best_two[:, :1], ids, logits.shape[-1]).amin(-1)
        gap = best_two[:, 0].double() - best_two[:, 1].double()
        answer = torch.stack((token.double(), gap))
        if self.device.type != "cuda":
            return Ticket(hidden, answer, None)
        on_cpu = torch.empty(answer.shape, dtype=answer.dtype, pin_memory=True)
        on_cpu.copy_(answer, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        return Ticket(hidden, on_cpu, ready)

    @torch.inference_mode()
    def read_pick(self, ticket):
        """Wait for the tokens. Returns (tokens, how many heads were redone alone)."""
        if ticket.ready is not None:
            ticket.ready.synchronize()
        tokens, gaps = ticket.answer.tolist()
        tokens = [int(t) for t in tokens]
        too_close = [r for r, gap in enumerate(gaps) if gap < HEAD_MARGIN]
        if len(tokens) == 1 or not too_close:
            return tokens, 0
        for row in too_close:   # hidden states are exact, so only the head is redone
            alone = self.queue_pick(ticket.hidden[row:row + 1])
            tokens[row] = self.read_pick(alone)[0][0]
        return tokens, len(too_close)


def join(rows):
    """Stack one-row results back into a batch."""
    return rows[0] if len(rows) == 1 else torch.cat(rows)


def rotate(x, cos, sin):
    """Rotary position embedding."""
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin
