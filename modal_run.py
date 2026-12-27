"""Run a benchmark on a Modal T4, for development only.

The rules require the submitted results/practice.json to come from a Colab T4,
so this only prints output. It never copies result files back.

    modal run modal_run.py
    modal run modal_run.py --cmd "benchmark/run_stress.py --variant optimized --count 6"
"""
import shlex
import subprocess
import sys

import modal

app = modal.App("two-clocks")
weights = modal.Volume.from_name("two-clocks-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.12.0+cu126", extra_index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("transformers==5.15.1")
    .env({"HF_HOME": "/weights"})
    .add_local_dir(".", "/root/app", ignore=[".venv", ".git", "**/__pycache__", "*.zip", "results"])
)


@app.function(image=image, gpu="T4", timeout=1200, volumes={"/weights": weights})
def run(cmd: str):
    subprocess.run(["mkdir", "-p", "/root/app/results"], check=True)
    code = subprocess.run([sys.executable, *shlex.split(cmd)], cwd="/root/app").returncode
    weights.commit()  # keep the 3 GB download for next time
    return code


@app.local_entrypoint()
def main(cmd: str = "benchmark/run_practice.py --variants baseline"):
    sys.exit(run.remote(cmd))
