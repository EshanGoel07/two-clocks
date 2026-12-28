"""Checks for twoclocks/engine.py on the tiny model."""
import random
from copy import copy

import pytest
import torch

import twoclocks.exact_pass as exact_module
from harness.models import load_tiny
from harness.oracle import oracle_tokens
from harness.replay import replay
from submission import make_engine
from twoclocks.exact_pass import ExactPass, Notes
from twoclocks.model_ops import CHUNK, forward_one, new_cache

VARIANTS = ("optimized", "ablation")
MIXED = [(1, 20), (127, 9), (300, 14), (128, 1), (40, 17), (513, 12), (129, 16), (2, 20)]


def make_trace(shapes, seed=0):
    """shapes: (prompt length, output length) per request, all arriving at 0 ms."""
    rng = random.Random(seed)
    return [{"request_id": f"r{i}", "arrival_ms": 0, "output_tokens": out,
             "prompt_ids": [rng.randrange(512) for _ in range(n)]}
            for i, (n, out) in enumerate(shapes)]


def oracle(ctx, trace):
    return {r["request_id"]: oracle_tokens(ctx.target, ctx.device, r) for r in trace}


@pytest.fixture(scope="module")
def ctx():
    return load_tiny()


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("shapes", [
    pytest.param(MIXED, id="mixed lengths"),
    pytest.param([(1, 12)] * 5, id="1-token prompts"),
    pytest.param([(n, 1) for n in (1, 5, 128, 129, 300)], id="1-token outputs"),
    pytest.param([(1, 1), (768, 64), (1, 64)], id="extremes"),
])
def test_matches_oracle(ctx, variant, shapes):
    trace = make_trace(shapes)
    assert replay(make_engine(ctx, variant), trace)["token_ids"] == oracle(ctx, trace)


@pytest.mark.parametrize("variant", VARIANTS)
def test_more_than_8_requests_queue_in_order(ctx, variant):
    trace = make_trace([(10 + 13 * i, 5 + i % 4) for i in range(19)])
    engine, seats, admitted = make_engine(ctx, variant), [], []
    step = engine.step

    def watched(arrivals, emit):
        def spy(rid, token):
            seats.append(len(engine.active))
            admitted.extend(r.id for r in engine.active if r.id not in admitted)
            emit(rid, token)
        step(arrivals, spy)

    engine.step = watched
    assert replay(engine, trace)["token_ids"] == oracle(ctx, trace)
    assert max(seats) == 8
    assert admitted == [r["request_id"] for r in trace]


def test_batching_saves_decode_passes_and_nothing_else(ctx):
    trace, passes = make_trace(MIXED), {}
    for variant in VARIANTS:
        engine = make_engine(ctx, variant)
        replay(engine, trace)
        passes[variant] = engine.passes
    decodes = sum(r["output_tokens"] - 1 for r in trace)    # the first token comes from prefill
    assert passes["ablation"]["decode"] == decodes
    assert passes["optimized"]["decode"] < decodes / 2
    assert passes["optimized"]["prefill"] == passes["ablation"]["prefill"]


def read_prompts(ctx, runner, trace):
    """Read every prompt with both paths. Returns (our notes, reference caches)."""
    notes, caches = [], []
    for r in trace:
        p = r["prompt_ids"]
        note, cache = Notes(ctx.target, len(p) + 8), new_cache()
        for i in range(0, len(p), CHUNK):
            runner.run([p[i:i + CHUNK]], [note])
            forward_one(ctx.target, ctx.device, p[i:i + CHUNK], cache)
        notes.append(note)
        caches.append(cache)
    return notes, caches


@torch.inference_mode()
def test_batched_scores_and_cache_equal_the_reference(ctx):
    """Stricter than comparing tokens: scores and saved notes must agree."""
    runner = ExactPass(ctx.target)
    notes, caches = read_prompts(ctx, runner, make_trace([(1, 1), (90, 1), (257, 1), (129, 1)]))
    hidden = runner.run([[7], [8], [9], [10]], notes)
    ours = torch.nn.functional.linear(hidden, ctx.target.lm_head.weight)[:, 0]
    solo = torch.cat([forward_one(ctx.target, ctx.device, [t], c)
                      for t, c in zip([7, 8, 9, 10], caches)])
    assert torch.allclose(ours, solo, atol=1e-4)
    for note, cache in zip(notes, caches):
        assert note.length == cache.get_seq_length()
        for i, layer in enumerate(cache.layers):
            assert torch.allclose(note.keys[i][:, :, :note.length], layer.keys, atol=1e-4)
            assert torch.allclose(note.values[i][:, :, :note.length], layer.values, atol=1e-4)


def test_near_tie_recomputes_the_head_alone(ctx, monkeypatch):
    trace = make_trace(MIXED)
    want = oracle(ctx, trace)
    monkeypatch.setattr(exact_module, "HEAD_MARGIN", float("inf"))
    engine = make_engine(ctx, "optimized")
    assert replay(engine, trace)["token_ids"] == want
    assert engine.passes["head_redo"] > 0


def test_ties_pick_the_lowest_token(ctx):
    runner = ExactPass(ctx.target)
    hidden = torch.zeros(2, 1, ctx.target.config.hidden_size)      # every score is 0
    assert runner.read_pick(runner.queue_pick(hidden))[0] == [0, 0]


@pytest.mark.parametrize("bug", ["positions off by one", "rows share one length"])
def test_a_broken_pass_is_caught(ctx, monkeypatch, bug):
    """Break the pass on purpose; the oracle comparison must notice."""
    good = ExactPass.run

    def broken(self, tokens, notes):
        if len(tokens) > 1:
            if bug == "positions off by one":
                self = copy(self)
                self.cos, self.sin = self.cos.roll(-1, 0), self.sin.roll(-1, 0)
            else:
                shortest = min(n.length for n in notes)
                for n in notes:
                    n.length = shortest
        return good(self, tokens, notes)

    trace = make_trace(MIXED)
    want = oracle(ctx, trace)
    monkeypatch.setattr(ExactPass, "run", broken)
    got = replay(make_engine(ctx, "optimized"), trace)["token_ids"]
    assert sum(got[rid] != want[rid] for rid in want) >= 2


def shared_start_trace():
    """Same prompt twice, a longer one, a near match, and one cut at a chunk edge."""
    rng = random.Random(5)
    base = [rng.randrange(512) for _ in range(400)]
    near = base[:200] + [(base[200] + 1) % 512] + base[201:]
    prompts = [base[:300], base[:300], base, near, base[:128], base[:256], base[:255], near]
    return [{"request_id": f"p{i}", "arrival_ms": 0, "output_tokens": 6 + i, "prompt_ids": p}
            for i, p in enumerate(prompts)]


@pytest.mark.parametrize("variant", VARIANTS)
def test_reused_prompts_stay_exact(ctx, variant):
    trace = shared_start_trace()
    engine = make_engine(ctx, variant)
    assert replay(engine, trace)["token_ids"] == oracle(ctx, trace)
    chunks = sum(-(-len(r["prompt_ids"]) // 128) for r in trace)
    assert engine.passes["reused"] + engine.passes["prefill"] == chunks
    # Newly read, by hand: p0 all 3; p2 its last 2; p3 the 3 from its changed token on;
    # p6 its short last chunk. p1, p4, p5 and p7 are copied completely.
    assert engine.passes["prefill"] == 9


def test_reuse_from_a_wrong_match_is_caught(ctx, monkeypatch):
    """Match only on the newest chunk, ignoring what came before: must fail."""
    from twoclocks.prompt_library import PromptLibrary, ReadChunk

    def add(self, prompt, end, owner, hidden):
        self.chunks[tuple(prompt[(end - 1) // 128 * 128:end])] = ReadChunk(owner, hidden)

    class LastChunkOnly(dict):
        def get(self, key, default=None):
            return dict.get(self, key[(len(key) - 1) // 128 * 128:], default)

    monkeypatch.setattr(PromptLibrary, "add", add)
    monkeypatch.setattr(PromptLibrary, "__init__", lambda self: setattr(self, "chunks", LastChunkOnly()))
    trace = shared_start_trace()
    assert replay(make_engine(ctx, "optimized"), trace)["token_ids"] != oracle(ctx, trace)


def test_reuse_does_not_cross_replays(ctx):
    trace = shared_start_trace()
    first, second = make_engine(ctx, "optimized"), make_engine(ctx, "optimized")
    replay(first, trace)
    replay(second, trace)
    assert first.passes == second.passes
