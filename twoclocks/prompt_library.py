"""Prompt reuse: a request copies KV cache entries another request already computed.

The library remembers every prompt chunk read in this replay, under the exact tokens
from the start of the prompt to the end of that chunk. A match means the same tokens
were read from position 0 in the same 128-token chunks, one request at a time. That is
the same computation the reference would run, so the copied entries are bit-identical.

Entries point into the Notes of the request that did the reading. Those positions are
never written again, so they stay valid after that request finishes. The library
belongs to one engine object and starts empty for every replay.
"""
from typing import NamedTuple

import torch

from .exact_pass import Notes
from .model_ops import CHUNK


class ReadChunk(NamedTuple):
    owner: Notes
    hidden: torch.Tensor        # hidden state of the chunk's last token


class PromptLibrary:
    def __init__(self):
        self.chunks = {}        # prompt tokens up to a chunk's end -> ReadChunk

    def add(self, prompt, end, owner, hidden):
        self.chunks[tuple(prompt[:end])] = ReadChunk(owner, hidden)

    def copy_into(self, prompt, notes):
        """Copy as many following chunks as possible into `notes`.

        Returns the last copied ReadChunk, or None if the next chunk is new.
        """
        found, end = None, notes.length
        while end < len(prompt):
            next_end = min(end + CHUNK, len(prompt))
            match = self.chunks.get(tuple(prompt[:next_end]))
            if match is None:
                break
            found, end = match, next_end
        if found:
            notes.copy_from(found.owner, end)
        return found
