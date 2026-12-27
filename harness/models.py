"""Load the real model (Colab T4) or a tiny random one (any laptop)."""
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def load_target():
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0).split()[-1] != "T4":
        raise SystemExit("The real model needs a Colab T4. On a laptop, add --tiny.")
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa")
    return context_for(model.to("cuda").eval(), "cuda")


def load_tiny(vocab=512):
    """Same architecture, random weights. Good for logic bugs, useless for timing.

    initializer_range is 10x the default: with the default, the output hardly
    depends on earlier tokens, so a broken KV cache would go unnoticed.
    """
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
        bos_token_id=0, eos_token_id=0, attn_implementation="sdpa",
        initializer_range=0.2))
    return context_for(model.eval(), "cpu")


def context_for(model, device):
    eos = model.config.eos_token_id
    return SimpleNamespace(target=model, device=device, max_active=8,
                           eos_id=eos[0] if isinstance(eos, list) else eos)
