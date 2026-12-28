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

## 5. Runs before prompt reuse

Same engine logic, two fresh Colab runtimes, medians of three trials. Run A is commit
`699a1ab`. Run B is after `exact_pass.py` was split into smaller
functions.

| Trace, metric | Run | Baseline | Optimized | Ablation |
| --- | --- | --- | --- | --- |
| Burst, first token p95 | A | 8313 ms | 4595 ms | 8333 ms |
| Pressure, worst gap p95 | A | 450 ms | 252 ms | 331 ms |
| Burst, first token p95 | B | 8082 ms | 5030 ms | 7194 ms |
| Pressure, worst gap p95 | B | 383 ms | 221 ms | 408 ms |

Every request was exact in both runs, and so were 12 of 12 random traces.
`benchmark/verify_exact.py`: 628 score rows and 23 KV caches compared
with the reference, 0 bits different.

**What the counters show.** On Burst, the optimized engine needs 59 decode passes and the
ablation 276, for the same tokens. On Pressure it is 66 and 308.

**Surprise.** The lean pass alone (the ablation) is an unreliable win. In run A it did not
help Burst, and in run B its Pressure gap was worse than the baseline's.

**Timing noise.** The code before and after the split was raced on one T4, six replays each,
alternating. Burst first-token p95 was 4498 ms before and 4763 ms after; the Pressure gap was
229 ms and 210 ms. Single replays ranged from 4303 to 5306 ms and from 162 to 287 ms, so no
real difference was measurable.

## 6. Prompt reuse (kept) and fewer seats (rejected)

**Ideas.** Copy KV cache chunks that an earlier request already read, and allow fewer than 8
active requests so that each step is shorter. All versions were raced on one T4, against the
baseline on that machine. Mean estimated speed points out of 20:

| Version | Public Burst | Public Pressure | Random Burst (6) | Random Pressure (6) |
| --- | --- | --- | --- | --- |
| No reuse, 8 seats | 17.2 | 20.0 | 15.5 | 17.3 |
| **Reuse, 8 seats** | **20.0** | **19.0** | **16.1** | **16.4** |
| Reuse, 7 seats | 20.0 | 20.0 | 15.2 | 17.6 |
| Reuse, 6 seats | 20.0 | 20.0 | 14.1 | 18.5 |

Every request was exact in every version.

**Decisions.** Reuse stays: on public Burst it copies 8 of 30 prompt chunks. Fewer seats
shorten the Pressure gap but make crowded Burst traces wait longer, so 8 seats stay.

**Pressure check.** Reuse looked slightly worse on Pressure, so the two engines were raced
again on one T4, alternating. Median worst gap:

| Trace | Replays each | No reuse | Reuse |
| --- | --- | --- | --- |
| Public | 12 | 210 ms | 227 ms |
| Random, seed 21 | 12 | 138 ms | 122 ms |
| Random, seed 25 | 12 | 130 ms | 125 ms |
| Random, seed 27 | 6 | 240 ms | 237 ms |

On the public trace, single replays ranged from 178 to 275 ms without reuse and from 172 to
273 ms with it. The difference is noise.

**Limit.** With one or two requests there is little to share, and the engine is only slightly
faster than the baseline (10.6 to 12.3 points on single-request traces).

## 7. Final run

`results/practice.json`, medians of three trials. 24 of 24 random traces were exact.
`benchmark/verify_exact.py` compared 628 score rows and 23 KV caches, including 30 copied
prompt chunks: 0 bits different. A first attempt of this run was cut off before its raw file
was saved. It was also exact, with 4113 ms (Burst) and 236 ms (Pressure) for the optimized
engine, against baselines of 8501 ms and 411 ms.

| Metric | Baseline | Optimized | Ablation |
| --- | --- | --- | --- |
| Burst, first token p95 | 8514 ms | 3998 ms | 7463 ms |
| Pressure, worst gap p95 | 403 ms | 212 ms | 421 ms |
