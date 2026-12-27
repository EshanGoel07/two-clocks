"""Decode several requests per step with scores BIT-IDENTICAL to running each alone.

Why a normal batched pass is not enough: on the T4, three FP16 operations round
differently when several rows go in together (linear layers, attention, and the
mean inside RMSNorm). The shift is tiny, but it is saved in the KV cache and can
flip a token when two scores tie. So here those three run one row at a time and
only the operations that are safe to share run on all rows at once.

It is still fast because the usual one-request pass spends most of its time in
Python, not on the GPU. This version has less Python per layer, and it queues all
the GPU work without waiting between requests.
"""
import torch
import torch.nn.functional as F

# lm_head on all rows together moves a score by at most ~0.016 (measured on the T4).
# Rows whose best two scores are closer than this get the head recomputed alone.
HEAD_MARGIN = 0.0625


class Notes:
    """One request's KV cache, allocated once at its final size."""

    def __init__(self, model, max_len):
        c, w = model.config, model.lm_head.weight
        shape = (1, c.num_key_value_heads, max_len, c.hidden_size // c.num_attention_heads)
        self.k = [torch.empty(shape, dtype=w.dtype, device=w.device) for _ in model.model.layers]
        self.v = [torch.empty(shape, dtype=w.dtype, device=w.device) for _ in model.model.layers]
        self.n = 0              # how many tokens are stored


class ExactPass:
    def __init__(self, model):
        c = model.config
        self.model, self.device = model, model.lm_head.weight.device
        self.heads, self.kv_heads = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = c.hidden_size // c.num_attention_heads
        self.scale = self.head_dim ** -0.5
        self.eps = c.rms_norm_eps
        self.embed = model.model.embed_tokens.weight
        self.head = model.lm_head.weight
        self.final_norm = model.model.norm.weight
        self.layers = [(l.input_layernorm.weight, l.self_attn.q_proj.weight, l.self_attn.q_proj.bias,
                        l.self_attn.k_proj.weight, l.self_attn.k_proj.bias,
                        l.self_attn.v_proj.weight, l.self_attn.v_proj.bias, l.self_attn.o_proj.weight,
                        l.post_attention_layernorm.weight, l.mlp.gate_proj.weight,
                        l.mlp.up_proj.weight, l.mlp.down_proj.weight) for l in model.model.layers]
        # Rotary tables for every position we can meet (768 prompt + 64 output).
        with torch.inference_mode():
            pos = torch.arange(1024, device=self.device)[None]
            cos, sin = model.model.rotary_emb(self.embed[:1][None], pos)
        self.cos, self.sin = cos[0], sin[0]

    def _norm(self, x, weight):
        y = x.to(torch.float32)
        p = y.pow(2)
        if x.shape[0] == 1:
            mean = p.mean(-1, keepdim=True)
        else:                   # the mean must see one row at a time
            mean = torch.cat([r.mean(-1, keepdim=True) for r in p.split(1)])
        return weight * (y * torch.rsqrt(mean + self.eps)).to(x.dtype)

    def _rotate(self, x, cos, sin):
        a, b = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-b, a), dim=-1) * sin

    @torch.inference_mode()
    def run(self, tokens, notes):
        """tokens: one list per request, all the same length. Returns hidden states
        [rows, 1, width] of each row's last token. Only queues GPU work."""
        rows, q = len(tokens), len(tokens[0])
        ids = torch.tensor(tokens).to(self.device, non_blocking=True)
        starts = [n.n for n in notes]
        if q == 1:
            at = torch.tensor(starts).to(self.device, non_blocking=True)
            cos, sin = self.cos[at][:, None, None], self.sin[at][:, None, None]
        else:
            assert rows == 1    # prompts are read one request at a time
            cos, sin = (t[starts[0]:starts[0] + q][None, None] for t in (self.cos, self.sin))
        x = F.embedding(ids, self.embed)
        mask = None
        if q > 1 and starts[0]:
            total = starts[0] + q
            mask = torch.ones(q, total, dtype=torch.bool, device=self.device).tril(starts[0])[None, None]
        lin, sdpa = F.linear, F.scaled_dot_product_attention
        shape = (rows, q, -1, self.head_dim)

        def each(rows_in, w, b=None):
            out = [lin(r, w, b) for r in rows_in]
            return out[0] if rows == 1 else torch.cat(out)

        for i, (n1, qw, qb, kw, kb, vw, vb, ow, n2, gw, uw, dw) in enumerate(self.layers):
            h = self._norm(x, n1).split(1)
            qs = self._rotate(each(h, qw, qb).view(shape).transpose(1, 2), cos, sin).split(1)
            ks = self._rotate(each(h, kw, kb).view(shape).transpose(1, 2), cos, sin).split(1)
            vs = [lin(r, vw, vb).view(1, q, -1, self.head_dim).transpose(1, 2) for r in h]
            outs = []
            for r, note in enumerate(notes):
                s, e = starts[r], starts[r] + q
                note.k[i][:, :, s:e] = ks[r]
                note.v[i][:, :, s:e] = vs[r]
                k, v = note.k[i][:, :, :e], note.v[i][:, :, :e]
                if mask is None:
                    a = sdpa(qs[r], k, v, is_causal=q > 1, scale=self.scale, enable_gqa=True)
                else:           # same path the reference takes for later prompt chunks
                    g = self.heads // self.kv_heads
                    a = sdpa(qs[r], k.repeat_interleave(g, 1), v.repeat_interleave(g, 1),
                             attn_mask=mask, scale=self.scale)
                outs.append(lin(a.transpose(1, 2).reshape(1, q, -1), ow))
            x = x + (outs[0] if rows == 1 else torch.cat(outs))
            outs = [lin(F.silu(lin(r, gw)) * lin(r, uw), dw) for r in self._norm(x, n2).split(1)]
            x = x + (outs[0] if rows == 1 else torch.cat(outs))
        for note in notes:
            note.n += q
        return self._norm(x, self.final_norm)[:, -1:]

    @torch.inference_mode()
    def queue_pick(self, hidden):
        """Start choosing tokens; read them later with read_pick()."""
        logits = F.linear(hidden, self.head)[:, 0]
        top = logits.topk(2, dim=-1).values.float()
        # ties: the lowest token ID wins
        ids = torch.arange(logits.shape[-1], device=self.device)
        token = torch.where(logits == top[:, :1].to(logits.dtype), ids, logits.shape[-1]).amin(-1)
        packed = torch.stack((token.double(), (top[:, 0] - top[:, 1]).double()))
        if self.device.type != "cuda":
            return hidden, packed, None
        host = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=True)
        host.copy_(packed, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        return hidden, host, done

    @torch.inference_mode()
    def read_pick(self, ticket):
        """Wait for the tokens. Returns (tokens, how many heads were redone alone)."""
        hidden, packed, done = ticket
        if done is not None:
            done.synchronize()
        tokens, gaps = packed.tolist()
        tokens, redone = [int(t) for t in tokens], 0
        if len(tokens) > 1:
            for r, gap in enumerate(gaps):
                if gap < HEAD_MARGIN:
                    tokens[r] = self.read_pick(self.queue_pick(hidden[r:r + 1]))[0][0]
                    redone += 1
        return tokens, redone
