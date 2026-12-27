# Two Clocks

An LLM inference engine for the IICPC Winter AI Hackathon 2026, Track 2 ("Drafts on Two Clocks").
It serves Qwen2.5-1.5B (FP16) on one NVIDIA T4.

**Status:** baseline, practice driver and exactness checker work. The optimized engine is not written yet.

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
| `twoclocks/engine.py` | The optimized engine |
| `twoclocks/baseline.py` | The reference engine, from the problem statement |
| `twoclocks/model_ops.py` | One forward pass, and greedy choice with lowest-ID ties |
| `harness/replay.py` | Practice driver: sends requests, timestamps tokens |
| `harness/oracle.py` | Correct tokens, one request at a time |
| `harness/metrics.py` | p95, makespan, estimated points |
| `harness/traces.py` | Random traces inside the official limits |
| `docs/kit/` | Organizers' problem statement and scoring rules |

## Credits

`benchmark/prepare_inputs.py`, `benchmark/setup_t4.py`, `benchmark/requirements*.txt`, `public-workloads.json`, `adapter-canary.json` and `docs/kit/` come from the organizers' participant kit. Libraries: PyTorch, Hugging Face Transformers. The baseline, harness and tests were written with AI assistance (Claude).
