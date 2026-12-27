# Notes

## 28 Dec 2026: engine parts A to E, on a laptop with the tiny model

Tiny timings mean nothing, so none are recorded here. Nothing below was run on a T4.

| Part | pytest | stress, optimized | stress, ablation |
| --- | --- | --- | --- |
| A step loop | 11 passed | 10/10 OK | 10/10 OK |
| B batched decode | 11 passed | 10/10 OK | 10/10 OK |
| C near-tie check | 11 passed | 10/10 OK | 10/10 OK |
| D tests/test_engine.py | 28 passed (17 new) | 10/10 OK | 10/10 OK |
| E benchmark/measure_shift.py | 28 passed | 10/10 OK | 10/10 OK |

Stress seeds 0 to 9. pytest files and seed ranges were run as separate processes at once.

Decode passes on the public traces (tiny model, so rerun counts will differ on the T4):

| Trace | ablation | optimized | reruns |
| --- | --- | --- | --- |
| Burst | 276 | 112 | 53 |
| Pressure | 308 | 99 | 49 |

## Problems and open questions

- No token mismatch was seen in any part.
- TIE_MARGIN = 0.1 is unproven. The tiny model never flipped a token, not even in FP16
  with the check switched off (seeds 0 to 7). Only the T4 can test it.
- Cache drift: a row that is NOT rerun keeps its batched key/value, which can differ
  slightly from the solo one. Later solo reruns read that cache, so a rerun is not
  guaranteed to equal the oracle. measure_shift.py reports this as "batched vs oracle",
  next to the one-pass effect, "batched vs alone".
- Reruns happen inside the step, so they add to the freeze on Pressure.
- measure_shift.py first used a deprecated cache.crop(length); now cache.crop(-1).

## T4 results, 28 Dec

- Old engine (plain batching + near-tie rerun): Burst exact, TTFT 2854 ms.
  Pressure 92% exact, gap 200 ms. Stress 8/10; seeds 5 and 6 wrong.
  Cause: reruns read a KV cache already shifted by batching.
- New engine: Burst TTFT 8508 -> 4370 ms (ablation 7868). Pressure gap
  425 -> 217 ms (ablation 369). 100% exact. Same decode code in a test
  engine: stress 20/20, 0 cache mismatches.
- Decode pass for 8 users: plain batching 60 ms (not exact), exact inside
  the library 165 ms, exact lean version 138-146 ms.

## Final run of commit 699a1ab, fresh T4

- Burst TTFT: baseline 8313, optimized 4595, ablation 8333 ms
- Pressure gap: baseline 450, optimized 252, ablation 331 ms
- 100% exact, stress 12/12
- An earlier run on another T4 gave 4370 ms and 217 ms: machine variation
- measure_shift: 1512 plain-batched decodes, max score shift 0.047 in one
  pass, 0.0625 including cache drift
