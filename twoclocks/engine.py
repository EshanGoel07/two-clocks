"""The optimized engine: exact batched decode, with GPU work queued ahead.

Each step:
  1. admit waiting requests in arrival order, up to 8 active
  2. decode one token for every request that is already writing, in one shared pass
  3. queue one 128-token prompt chunk for the oldest request still reading,
     while the GPU is still busy with the decode
  4. collect the new tokens and emit them
With mechanism_on=False, step 2 runs one pass per request and waits for each
answer before starting the next. Nothing else changes.
"""
from collections import deque

from .baseline import Active
from .exact_pass import ExactPass, Notes
from .model_ops import CHUNK


class MyEngine:
    def __init__(self, context, mechanism_on=True):
        self.runner = ExactPass(context.target)
        self.max_active = context.max_active
        self.mechanism_on = mechanism_on
        self.queue = deque()
        self.active = []        # in admission order
        self.passes = {"decode": 0, "prefill": 0, "head_redo": 0}

    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.max_active:
            r = Active(self.queue.popleft())
            r.cache = Notes(self.runner.model, len(r.prompt) + r.budget)
            self.active.append(r)

        writing = [r for r in self.active if r.decoding]
        reading = next((r for r in self.active if not r.decoding), None)

        waiting = None
        if self.mechanism_on and writing:
            waiting = self._queue_decode(writing)
        else:
            for r in writing:
                self._collect([r], self._queue_decode([r]), emit)

        first_token = self._queue_prefill(reading) if reading else None
        if waiting:
            self._collect(writing, waiting, emit)
        if first_token:
            self._collect([reading], first_token, emit)

        self.active = [r for r in self.active if not r.done]

    def _queue_decode(self, requests):
        hidden = self.runner.run([[r.last_token] for r in requests], [r.cache for r in requests])
        self.passes["decode"] += 1
        return self.runner.queue_pick(hidden)

    def _queue_prefill(self, r):
        """Queue the next prompt chunk. Returns a ticket only if it was the last one."""
        chunk = r.prompt[r.read:r.read + CHUNK]
        hidden = self.runner.run([chunk], [r.cache])
        self.passes["prefill"] += 1
        r.read += len(chunk)
        return self.runner.queue_pick(hidden) if r.decoding else None

    def _collect(self, requests, ticket, emit):
        tokens, redone = self.runner.read_pick(ticket)
        self.passes["head_redo"] += redone
        for r, token in zip(requests, tokens):
            r.last_token = token
            r.produced += 1
            emit(r.id, token)
