# Two Clocks

An LLM inference engine for the IICPC Winter AI Hackathon 2026, Track 2 ("Drafts on Two Clocks").
It serves Qwen2.5-1.5B (FP16) on one NVIDIA T4.

**Status:** on a T4, both public traces are 100% exact. Burst p95 first-token wait fell from 8313 to 4595 ms, and Pressure p95 worst freeze from 450 to 252 ms (medians of three runs, from `results/practice.json`). Timings vary between Colab machines. Details are in `notes.md`.

## How the engine works

Each step of `twoclocks/engine.py`:

1. Admit waiting requests in arrival order, up to 8 active.
2. Decode one token for every request already writing, in one shared pass.
3. Queue one 128-token prompt chunk for the oldest request still reading, while the GPU is still busy with the decode.
4. Collect the new tokens and emit them.

**Why it stays exact.** Plain batching rounds FP16 numbers slightly differently, and the KV cache keeps those shifts. So `twoclocks/exact_pass.py` runs the sensitive operations (linear layers, attention, the mean inside RMSNorm) one row at a time, and shares only the rest. The final scoring layer is shared too; a row whose best two scores are closer than `HEAD_MARGIN` gets that layer redone alone.

**Why it is still fast.** It spends less Python time per layer than the library, and queues GPU work without waiting between requests.

**Ablation.** `mechanism_on=False` runs one decode pass per request and waits for each answer before starting the next. It uses the same lean pass, so any gain it shows over the baseline comes from that pass, not from sharing.

## Reproduce `results/practice.json`

On a Colab T4 (see `colab.ipynb`), run the setup once per runtime:

    python benchmark/setup_t4.py

Then this one command:

    python benchmark/run_practice.py

## Develop on a laptop (no GPU)

    python3 -m venv .venv && source .venv/bin/activate
    pip install torch transformers==5.15.1 pytest
    python -m pytest -q
    python benchmark/run_practice.py --tiny
    python benchmark/run_stress.py --tiny --variant baseline

`--tiny` uses a small random model with the same architecture. It finds logic bugs. Its timings mean nothing, and it cannot show FP16 rounding problems.

## Where things are

| Path | Role |
| --- | --- |
| `submission.py` | What the judge imports |
| `twoclocks/engine.py` | The optimized engine: the step loop and its ablation |
| `twoclocks/exact_pass.py` | The shared decode pass that keeps every row exact |
| `twoclocks/baseline.py` | The reference engine, from the problem statement |
| `twoclocks/model_ops.py` | One forward pass, and greedy choice with lowest-ID ties |
| `harness/replay.py` | Practice driver: sends requests, timestamps tokens |
| `harness/oracle.py` | Correct tokens, one request at a time |
| `harness/metrics.py` | p95, makespan, estimated points |
| `harness/traces.py` | Random traces inside the official limits |
| `benchmark/plain_batch.py` | The rejected plain batched pass. Not used by the engine |
| `benchmark/measure_shift.py` | Measures how far plain batching moves the scores |
| `tests/test_engine.py` | Engine checks, including deliberately broken passes |
| `notes.md` | Test log, T4 results and problems |
| `docs/kit/` | Organizers' problem statement and scoring rules |

## Credits

`benchmark/prepare_inputs.py`, `benchmark/setup_t4.py`, `benchmark/requirements*.txt`, `public-workloads.json`, `adapter-canary.json` and `docs/kit/` come from the organizers' participant kit. Libraries: PyTorch, Hugging Face Transformers. The engine code, baseline, harness and tests were written with AI assistance (Claude).
