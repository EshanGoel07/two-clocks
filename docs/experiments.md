# Experiment log

What was tried, what was measured and what was decided, in order. All numbers are from a
Colab T4 unless marked "tiny model". Timings differ between Colab machines, so compare
numbers only within one run.

## 1. Plain batching with a near-tie check (rejected)

**Idea.** Decode all writers in one ordinary batched pass. If a row's best two scores are
closer than 0.1, throw that row away and rerun the request alone.

| | Exact | Result |
| --- | --- | --- |
| Burst | 100% | first-token wait p95 2854 ms |
| Pressure | 92% | worst gap p95 200 ms |
| Random traces | 8 of 10 | seeds 5 and 6 each had one wrong token |

It passed every test on the tiny model. Only the T4 showed the problem.

## 2. Why the tokens were wrong

All three wrong tokens came from *reruns*, so the near-tie check had caught them. In each
case the best two scores were tied, or one FP16 step apart. The rerun was wrong because it
read a KV cache that earlier batched passes had already shifted.

`experiments/measure_shift.py`, 1512 decodes (`results/shift.json`):

| Compared with | Largest score shift | Tokens flipped |
| --- | --- | --- |
| Running alone from the same cache (one pass) | 0.047 | 0 |
| Running alone from a clean cache (with cache drift) | 0.0625 | 0 |

**Decision.** A larger margin cannot fix this. The cache itself must stay exact.

## 3. Which operations shift

Each operation's batched output was compared with its one-row output, bit by bit.

| Operation | Same bits when batched? |
| --- | --- |
| Linear layers | No, at every batch size from 2 to 32 |
| Attention | No. A padded batch needs a mask, and with a mask the library takes a different GPU routine |
| Mean inside RMSNorm | Not always (about 1 row in 70) |
| Add, multiply, activation, rotation | Yes |

Making only some of these exact was not enough. With all three run one row at a time,
0 of 228 score rows differed and every KV cache matched.

## 4. The cost of being exact

One decode pass for 8 requests:

| Version | Time | Exact |
| --- | --- | --- |
| Plain batching | 60 ms | No |
| Exact, patched into the library | 165 ms | Yes |
| Exact, `twoclocks/exact_pass.py` | 138 to 146 ms | Yes |

**The trade-off.** A plain batched pass reads the weights once for all rows. The exact pass
reads the large ones again for each row, so decode time still grows with the number of
writers. That is the main limit of this design.

## 5. Final runs

Same engine logic, two fresh Colab runtimes, medians of three trials. Run A is commit
`699a1ab`. Run B is the current code, after `exact_pass.py` was split into smaller
functions, and is the submitted `results/practice.json`.

| Trace, metric | Run | Baseline | Optimized | Ablation |
| --- | --- | --- | --- | --- |
| Burst, first token p95 | A | 8313 ms | 4595 ms | 8333 ms |
| Pressure, worst gap p95 | A | 450 ms | 252 ms | 331 ms |
| Burst, first token p95 | B | 8082 ms | 5030 ms | 7194 ms |
| Pressure, worst gap p95 | B | 383 ms | 221 ms | 408 ms |

Every request was exact in both runs, and so were 12 of 12 random traces.
`benchmark/verify_exact.py` on the current code: 628 score rows and 23 KV caches compared
with the reference, 0 bits different.

**What the counters show.** On Burst, the optimized engine needs 59 decode passes and the
ablation 276, for the same tokens. On Pressure it is 66 and 308.

**Surprise.** The lean pass alone (the ablation) is an unreliable win. In run A it did not
help Burst, and in run B its Pressure gap was worse than the baseline's.

**Timing noise.** The code before and after the split was raced on one T4, six replays each,
alternating. Burst first-token p95 was 4498 ms before and 4763 ms after; the Pressure gap was
229 ms and 210 ms. Single replays ranged from 4303 to 5306 ms and from 162 to 287 ms, so no
real difference was measurable.
