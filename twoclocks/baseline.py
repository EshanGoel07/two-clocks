"""The judge's reference engine, written from the problem statement.

Each step:
  1. admit waiting requests in arrival order, up to 8 active
  2. one decode forward per request that is already generating
  3. one 128-token prefill chunk for the oldest request still reading its prompt
Every forward contains one request. This is the engine to beat.
"""
from collections import deque

from .model_ops import CHUNK, forward_one, new_cache, pick_tokens


class Active:
    """Everything we remember about one admitted request."""

    def __init__(self, request):
        self.id = request["request_id"]
        self.prompt = request["prompt_ids"]
        self.budget = request["output_tokens"]
        self.cache = new_cache()
        self.read = 0           # prompt tokens processed so far
        self.produced = 0       # tokens emitted so far
        self.last_token = None  # fed back in on the next decode

    @property
    def decoding(self):
        return self.read == len(self.prompt)

    @property
    def done(self):
        return self.produced == self.budget


class BaselineEngine:
    def __init__(self, context):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.queue = deque()
        self.active = []        # in admission order
        self.passes = {"decode": 0, "prefill": 0}

    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(Active(self.queue.popleft()))

        for r in [r for r in self.active if r.decoding]:
            logits = forward_one(self.model, self.device, [r.last_token], r.cache)
            self.passes["decode"] += 1
            self._commit(r, logits, emit)

        reading = next((r for r in self.active if not r.decoding), None)
        if reading:
            chunk = reading.prompt[reading.read:reading.read + CHUNK]
            logits = forward_one(self.model, self.device, chunk, reading.cache)
            self.passes["prefill"] += 1
            reading.read += len(chunk)
            if reading.decoding:    # that was the last chunk: first token is ready
                self._commit(reading, logits, emit)

        self.active = [r for r in self.active if not r.done]

    def _commit(self, r, logits, emit):
        r.last_token = pick_tokens(logits)[0]
        r.produced += 1
        emit(r.id, r.last_token)
