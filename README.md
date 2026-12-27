# Two Clocks

An LLM inference engine for the IICPC Winter AI Hackathon 2026, Track 2 ("Drafts on Two Clocks").
It serves Qwen2.5-1.5B (FP16) on one NVIDIA T4, for up to 8 active requests.

**In one line:** all writers share one decode pass, and every score and KV cache entry stays bit-identical to running each request alone.

## Results

| Trace | Variant | Exact | First token p95 | Worst gap p95 | Makespan |
| --- | --- | --- | --- | --- | --- |
| Burst | baseline | 100% | 8082 ms | - | 11565 ms |
| Burst | **optimized** | 100% | **5030 ms** | - | **7067 ms** |
| Burst | ablation | 100% | 7194 ms | - | 10979 ms |
| Pressure | baseline | 100% | 12308 ms | 383 ms | 13704 ms |
| Pressure | **optimized** | 100% | **6990 ms** | **221 ms** | **8250 ms** |
| Pressure | ablation | 100% | 11824 ms | 408 ms | 13174 ms |

Medians of three runs, from [`results/practice.json`](results/practice.json). Print this table without a GPU: `python benchmark/show_results.py`. Timings vary between Colab machines.

## Run it

On a Colab T4 (or open [`colab.ipynb`](colab.ipynb)), install the pinned versions once per runtime:

    python benchmark/setup_t4.py

Then **one command reproduces `results/practice.json`**:

    python benchmark/run_practice.py

| Also useful | What it does |
| --- | --- |
| `python benchmark/verify_exact.py` | Compares scores and KV caches with the reference, bit by bit |
| `python benchmark/run_stress.py --count 12` | Checks tokens on random traces inside the official limits |

## How one step works

```mermaid
flowchart LR
    A[Admit in arrival order<br/>up to 8 active] --> B[Queue one shared decode<br/>1 token per writer]
    B --> C[Queue one 128-token chunk<br/>for the oldest reader]
    C --> D[Collect tokens<br/>and emit]
    D --> A
```

The chunk is queued while the GPU is still busy with the decode, so the GPU does not wait for Python.

**Why it stays exact.** On a T4, linear layers, attention and the mean inside RMSNorm round FP16 numbers differently when rows are batched. The shift is tiny, but the KV cache keeps it, and later it can flip a tied token. So those three run one row at a time, and only the rest is shared. The final scoring layer is shared too, because it never touches the cache. A row whose best two scores are closer than `HEAD_MARGIN` gets that layer redone alone.

**Why it is faster.** The GPU work of all writers is queued in one go, with little Python per layer and no waiting between requests. The ablation shows that this sharing, not the leaner code alone, is what reliably helps.

**Cache ownership.** Each request owns one `Notes` object, sized for its prompt and output. It is dropped when the request finishes. Nothing is shared between requests or replays.

**Ablation.** `mechanism_on=False` runs one decode pass per request and waits for each answer. Everything else is the same, including the lean pass.

**Limit.** The large weights are still read once per writer, so decode time grows with the number of writers.

The path to this design, including the version that was rejected, is in [`docs/experiments.md`](docs/experiments.md).

## Code tour

Read in this order:

| File | Role |
| --- | --- |
| `submission.py` | What the judge imports: `make_engine` |
| `twoclocks/engine.py` | The step loop and its ablation |
| `twoclocks/exact_pass.py` | The shared, bit-exact forward pass and the KV cache |
| `twoclocks/baseline.py`, `model_ops.py` | The reference engine and its one-request forward pass |

| Folder | Role |
| --- | --- |
| `harness/` | Practice driver, oracle, scoring and random traces |
| `benchmark/` | The commands above |
| `experiments/` | The rejected plain batching, and how far it shifts the scores |
| `tests/` | Laptop checks, including engines broken on purpose |
| `docs/kit/` | The organizers' problem statement and scoring rules |

## Test on a laptop (no GPU)

    python3 -m venv .venv && source .venv/bin/activate
    pip install torch transformers==5.15.1 pytest
    python -m pytest -q

The benchmark scripts also accept `--tiny`: a small random model with the same architecture. It finds logic bugs. Its timings mean nothing, and it cannot show FP16 rounding problems.

## Credits

`benchmark/prepare_inputs.py`, `benchmark/setup_t4.py`, `benchmark/requirements*.txt`, `public-workloads.json`, `adapter-canary.json` and `docs/kit/` come from the organizers' participant kit. Libraries: PyTorch, Hugging Face Transformers.
