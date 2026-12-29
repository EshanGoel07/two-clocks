# Two Clocks

**An LLM inference engine that serves many people on one GPU, about twice as fast as the baseline, without changing a single token.**

It runs Qwen2.5-1.5B (FP16) on one NVIDIA T4, with up to 8 active requests. Built for Track 2 of the IICPC Winter AI Hackathon 2026 ("Drafts on Two Clocks").

![Burst first token p95: 8,514 ms baseline, 3,998 ms Two Clocks, 7,463 ms with sharing off. Pressure worst gap p95: 403 ms, 212 ms, 421 ms.](docs/results.png)

**[Report (PDF)](report.pdf)** · [Experiment log](docs/experiments.md) · [Raw results](results/practice.json) · [Run it on Colab](colab.ipynb)

## The problem

When many people share one GPU, there are two waits to keep short:

- **First token:** how long a new person waits before anything appears. The *Burst* trace tests this.
- **Freeze:** the longest gap between two tokens for someone already writing. The *Pressure* trace tests this.

Helping one side makes the other wait. And there is a strict rule: every answer must have exactly the same tokens as when each request runs alone.

## The idea

1. **Share the decode pass.** All writers get their next token from one pass, so each step is shorter and seats free up sooner.
2. **Read long prompts in chunks.** One 128-token chunk per step, so a long prompt cannot freeze the writers.
3. **Read a shared start only once.** If two prompts begin with the same tokens, those KV cache chunks are copied.
4. **Stay exact.** Ordinary batching was faster, but it gave wrong tokens, because the GPU rounds FP16 numbers differently for a group. The operations that cause this run one request at a time. Checked on the T4: 628 score rows and 23 KV caches, **0 bits different**.

## Results

| Trace | Variant | Exact | First token p95 | Worst gap p95 | Makespan |
| --- | --- | --- | --- | --- | --- |
| Burst | baseline | 100% | 8514 ms | - | 11847 ms |
| Burst | **optimized** | 100% | **3998 ms** | - | **6166 ms** |
| Burst | ablation | 100% | 7463 ms | - | 10895 ms |
| Pressure | baseline | 100% | 12468 ms | 403 ms | 13871 ms |
| Pressure | **optimized** | 100% | **6798 ms** | **212 ms** | **8181 ms** |
| Pressure | ablation | 100% | 11314 ms | 421 ms | 12845 ms |

Medians of three runs, from [`results/practice.json`](results/practice.json). Print this table without a GPU: `python benchmark/show_results.py`. Timings vary between Colab machines.

## Run it

On a Colab T4 (or open [`colab.ipynb`](colab.ipynb)), get the code and install the pinned versions once per runtime:

    git clone https://github.com/EshanGoel07/two-clocks.git
    cd two-clocks
    python benchmark/setup_t4.py

Then **one command reproduces `results/practice.json`**:

    python benchmark/run_practice.py

| Also useful | What it does |
| --- | --- |
| `python benchmark/verify_exact.py` | Compares scores and KV caches with the reference, bit by bit |
| `python benchmark/run_stress.py --count 12` | Checks tokens on random traces inside the official limits |

## How it works

One step of the engine:

```mermaid
flowchart LR
    A[Admit in arrival order<br/>up to 8 active] --> B[Queue one shared decode<br/>1 token per writer]
    B --> C[Oldest reader: copy chunks<br/>already read, queue one new]
    C --> D[Collect tokens<br/>and emit]
    D --> A
```

The chunk is queued while the GPU is still busy with the decode, so the GPU does not wait for Python.

**Why it stays exact.** On a T4, linear layers, attention and the mean inside RMSNorm round FP16 numbers differently when rows are batched. The shift is tiny, but the KV cache keeps it, and later it can flip a tied token. So those three run one row at a time, and only the rest is shared. The final scoring layer is shared too, because it never touches the cache. A row whose best two scores are closer than `HEAD_MARGIN` gets that layer redone alone.

**Why it is faster.** The GPU work of all writers is queued in one go, with little Python per layer and no waiting between requests. The ablation shows that this sharing, not the leaner code alone, is what reliably helps.

**Prompt reuse.** If an earlier request in the same replay read the same tokens from the start of its prompt, their KV cache entries are copied. Matches are whole 128-token chunks with everything before them equal, so the copy is what the reference would compute.

**Cache ownership.** Each request writes only to its own `Notes` object, sized for its prompt and output. Written positions never change, so others may copy from them. The library of read chunks belongs to one engine object and starts empty for every replay.

**Ablation.** `mechanism_on=False` runs one decode pass per request and waits for each answer. Everything else is the same, including the lean pass and prompt reuse.

**Limit.** The large weights are still read once per writer, so decode time grows with the number of writers.

The path to this design, including the version that was rejected, is in [`docs/experiments.md`](docs/experiments.md).

## Code tour

Read in this order:

| File | Role |
| --- | --- |
| `submission.py` | What the judge imports: `make_engine` |
| `twoclocks/engine.py` | The step loop and its ablation |
| `twoclocks/exact_pass.py` | The shared, bit-exact forward pass and the KV cache |
| `twoclocks/prompt_library.py` | Prompt reuse: which chunks were read, and copying them |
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
