"""The optimized engine: exact shared decode, prompt reuse, GPU work queued ahead.

Each step:
  1. admit waiting requests in arrival order, up to 8 active
  2. decode one token for every request that is already writing, in one shared pass
  3. for the oldest request still reading: copy prompt chunks that were already read
     in this replay, then queue one new 128-token chunk
  4. collect the new tokens and emit them
The GPU is still busy with 2 while Python prepares 3.

With mechanism_on=False, 2 runs one pass per request and waits for each answer before
starting the next. Nothing else changes.
"""
from collections import deque

from .baseline import Active
from .exact_pass import ExactPass, Notes
from .model_ops import CHUNK
from .prompt_library import PromptLibrary


class MyEngine:
    def __init__(self, context, mechanism_on=True):
        self.runner = ExactPass(context.target)
        self.max_active = context.max_active
        self.mechanism_on = mechanism_on
        self.library = PromptLibrary()
        self.queue = deque()
        self.active = []        # in admission order
        self.passes = {"decode": 0, "prefill": 0, "reused": 0, "head_redo": 0}

    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.max_active:
            r = Active(self.queue.popleft())
            r.cache = Notes(self.runner.model, len(r.prompt) + r.budget)
            self.active.append(r)

        writing = [r for r in self.active if r.decoding]
        reading = [r for r in self.active if not r.decoding]

        waiting = None
        if self.mechanism_on and writing:
            waiting = self._queue_decode(writing)
        else:
            for r in writing:
                self._collect([r], self._queue_decode([r]), emit)

        first_tokens = self._queue_prefill(reading)
        if waiting:
            self._collect(writing, waiting, emit)
        for r, ticket in first_tokens:
            self._collect([r], ticket, emit)

        self.active = [r for r in self.active if not r.done]

    def _queue_decode(self, requests):
        hidden = self.runner.run([[r.last_token] for r in requests], [r.cache for r in requests])
        self.passes["decode"] += 1
        return self.runner.queue_pick(hidden)

    def _queue_prefill(self, reading):
        """Reuse what we can, and queue at most one new chunk.

        Returns (request, ticket) for every request that finished reading its prompt.
        """
        finished = []
        for r in reading:
            hidden = self._reuse(r)
            read_new_chunk = not r.decoding
            if read_new_chunk:
                hidden = self._read_chunk(r)
            if r.decoding:
                finished.append((r, self.runner.queue_pick(hidden)))
            if read_new_chunk:
                break
        return finished

    def _reuse(self, r):
        """Copy already-read chunks. Returns the last one's hidden state, or None."""
        copied = self.library.copy_into(r.prompt, r.cache)
        if copied is None:
            return None
        self.passes["reused"] += -(-(r.cache.length - r.read) // CHUNK)
        r.read = r.cache.length
        return copied.hidden

    def _read_chunk(self, r):
        chunk = r.prompt[r.read:r.read + CHUNK]
        hidden = self.runner.run([chunk], [r.cache])
        self.passes["prefill"] += 1
        r.read += len(chunk)
        self.library.add(r.prompt, r.read, r.cache, hidden)
        return hidden

    def _collect(self, requests, ticket, emit):
        tokens, redone = self.runner.read_pick(ticket)
        self.passes["head_redo"] += redone
        for r, token in zip(requests, tokens):
            r.last_token = token
            r.produced += 1
            emit(r.id, token)
