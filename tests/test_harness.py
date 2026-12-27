"""Checks for the practice driver, oracle, scoring and baseline."""
import json
from pathlib import Path

import pytest
import torch

from harness.metrics import latency_points, p95
from harness.models import load_tiny
from harness.oracle import oracle_tokens
from harness.replay import ContractError, replay
from harness.traces import random_trace
from twoclocks.baseline import BaselineEngine
from twoclocks.model_ops import pick_tokens

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ctx():
    return load_tiny()


def test_kit_canary_ties_and_eos():
    kit = json.loads((ROOT / "adapter-canary.json").read_text())
    assert pick_tokens(torch.tensor(kit["next_token_logits"])) == kit["expected_token_ids"]


@pytest.mark.parametrize("seed,family", [(0, "burst"), (1, "pressure"), (2, "burst"), (3, "pressure")])
def test_baseline_matches_oracle(ctx, seed, family):
    trace = random_trace(seed, family, 512)
    got = replay(BaselineEngine(ctx), trace)["token_ids"]
    for r in trace:
        assert got[r["request_id"]] == oracle_tokens(ctx.target, ctx.device, r)


def test_oracle_matches_plain_model_without_cache(ctx):
    """Check the oracle itself against the slowest, simplest method there is."""
    r = {"prompt_ids": [(i * 37) % 512 for i in range(300)], "output_tokens": 8}
    ids = list(r["prompt_ids"])
    for _ in range(8):
        with torch.inference_mode():
            ids += pick_tokens(ctx.target(input_ids=torch.tensor([ids])).logits[:, -1])
    assert oracle_tokens(ctx.target, ctx.device, r) == ids[300:]


def test_pressure_requests_wait_for_the_trigger(ctx):
    trace = random_trace(1, "pressure", 512)
    out = replay(BaselineEngine(ctx), trace)
    steady = [r["request_id"] for r in trace if r.get("steady")]
    trigger = min(out["commit_ms"][s][3] for s in steady)
    for r in trace:
        if not r.get("steady"):
            assert out["scheduled_arrival_ms"][r["request_id"]] == trigger + r["arrival_ms"]


def test_driver_hides_steady_and_rejects_extra_tokens():
    req = {"request_id": "a", "arrival_ms": 0, "prompt_ids": [1], "output_tokens": 1}

    class Greedy:
        def step(self, arrivals, emit):
            for r in arrivals:
                assert set(r) == {"request_id", "arrival_ms", "prompt_ids", "output_tokens"}
                emit(r["request_id"], 1)
                emit(r["request_id"], 1)

    with pytest.raises(ContractError):
        replay(Greedy(), [req])


def test_scoring_examples():
    assert p95(range(1, 13)) == 12 and p95([1, 2, 3, 4]) == 4 and p95(range(1, 25)) == 23
    base = {"exact": 1, "ttft": 1000, "gap": 400, "makespan": 9000}
    assert latency_points(base, base)[0] == 10
    assert latency_points(base, {**base, "gap": 250})[0] == 16
    assert latency_points(base, {**base, "gap": 100, "exact": 0.9})[0] == 0


@pytest.mark.parametrize("bug", ["lost prompt token", "wrong position"])
def test_checker_catches_a_broken_engine(ctx, monkeypatch, bug):
    """The checks are only worth something if a wrong engine fails them."""
    import twoclocks.baseline as baseline
    trace = random_trace(0, "burst", 512)
    good = {r["request_id"]: oracle_tokens(ctx.target, ctx.device, r) for r in trace}

    @torch.inference_mode()
    def broken(model, device, ids, cache):
        at = cache.get_seq_length()
        if bug == "lost prompt token" and at == 0 and len(ids) > 1:
            ids = ids[1:]
        shift = 1 if bug == "wrong position" and at else 0
        positions = torch.arange(at, at + len(ids))[None] + shift
        return model(input_ids=torch.tensor([ids]), position_ids=positions,
                     past_key_values=cache, use_cache=True).logits[:, -1]

    monkeypatch.setattr(baseline, "forward_one", broken)
    got = replay(BaselineEngine(ctx), trace)["token_ids"]
    assert sum(got[rid] != good[rid] for rid in good) >= len(good) // 2
