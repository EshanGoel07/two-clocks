"""Judge adapter. The judge calls make_engine() for warmup and every replay."""
from twoclocks.engine import MyEngine


def make_engine(context, variant):
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant: {variant}")
    return MyEngine(context, mechanism_on=(variant == "optimized"))
