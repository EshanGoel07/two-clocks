"""Practice driver: plays the users, and timestamps every token.

Follows the replay rules in docs/kit/problem-statement.md.
"""
import time

FIELDS = ("request_id", "arrival_ms", "prompt_ids", "output_tokens")
MAX_COMMITS_PER_STEP = 8

WARMUP = [
    {"request_id": "warm0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
    {"request_id": "warm1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
]


class ContractError(RuntimeError):
    """The engine broke a rule. In judging this trace would score zero."""


def replay(engine, fixture, deadline_s=90):
    """Run one trace. Returns token_ids, scheduled_arrival_ms and commit_ms by request."""
    by_id = {r["request_id"]: r for r in fixture}
    steady = {r["request_id"] for r in fixture if r.get("steady")}
    tokens = {rid: [] for rid in by_id}
    commits = {rid: [] for rid in by_id}
    scheduled = {}
    # With steady streams, all other requests wait for the trigger (their
    # arrival_ms is then an offset from it).
    held = [r for r in fixture if steady and r["request_id"] not in steady]
    pending = []            # (release time, fixture order, request)
    order = {r["request_id"]: i for i, r in enumerate(fixture)}
    delivered = set()
    in_step = False
    step_commits = {}

    def schedule(request, at):
        rid = request["request_id"]
        scheduled[rid] = at
        pending.append((at, order[rid], request))
        pending.sort(key=lambda p: p[:2])

    def emit(rid, token):
        now = (time.perf_counter() - start) * 1000
        if not in_step:
            raise ContractError("emit called outside step")
        if type(rid) is not str or type(token) is not int:
            raise ContractError(f"emit needs (str, int), got {type(rid)}, {type(token)}")
        if rid not in delivered:
            raise ContractError(f"{rid}: emitted before it arrived")
        if len(tokens[rid]) >= by_id[rid]["output_tokens"]:
            raise ContractError(f"{rid}: more tokens than requested")
        step_commits[rid] = step_commits.get(rid, 0) + 1
        if step_commits[rid] > MAX_COMMITS_PER_STEP:
            raise ContractError(f"{rid}: more than {MAX_COMMITS_PER_STEP} tokens in one step")
        tokens[rid].append(token)
        commits[rid].append(now)
        if held and rid in steady and len(tokens[rid]) == 4:
            for r in held:
                schedule(r, now + r["arrival_ms"])
            held.clear()

    for r in fixture:
        if not steady or r["request_id"] in steady:
            schedule(r, float(r["arrival_ms"]))

    start = time.perf_counter()
    while any(len(tokens[rid]) < r["output_tokens"] for rid, r in by_id.items()):
        now = (time.perf_counter() - start) * 1000
        if now > deadline_s * 1000:
            raise ContractError(f"replay passed the {deadline_s} s deadline")
        busy = any(len(tokens[rid]) < by_id[rid]["output_tokens"] for rid in delivered)
        if not busy and pending and pending[0][0] > now:
            time.sleep((pending[0][0] - now) / 1000)
            continue
        arrivals = []
        while pending and pending[0][0] <= now:
            at, _, r = pending.pop(0)
            arrival = {k: r[k] for k in FIELDS}     # "steady" is never revealed
            arrival["arrival_ms"] = at
            arrival["prompt_ids"] = list(r["prompt_ids"])
            arrivals.append(arrival)
            delivered.add(r["request_id"])
        step_commits.clear()
        in_step = True
        engine.step(arrivals, emit)
        in_step = False

    return {"token_ids": tokens, "scheduled_arrival_ms": scheduled, "commit_ms": commits}
