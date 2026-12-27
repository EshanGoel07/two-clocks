"""YOUR ENGINE. Nothing here is solved yet, on purpose.

Start by copying the ideas (not the slowness) from baseline.py, then decide:
  1. Admission: when a slot frees up, which waiting request gets it?
  2. Each step: how much prefill and how much decode?
  3. Decode: how do you run several requests in ONE forward when each has a
     different length? (cache layout, attention mask, position_ids)
  4. Exactness: how do you notice that batching may have changed a token?
  5. Ablation: `mechanism_on=False` must switch off ONE idea and change nothing else.

Rules to keep: at most 8 active requests, emit every token as soon as it is
ready, never stop at EOS, no state shared between engine objects.
"""


class MyEngine:
    def __init__(self, context, mechanism_on=True):
        raise NotImplementedError("twoclocks/engine.py is not written yet")

    def step(self, arrivals, emit):
        raise NotImplementedError
