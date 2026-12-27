"""Random valid traces inside the official envelope, to catch bugs early."""
import random

LENGTHS = (1, 2, 127, 128, 129, 255, 256, 257, 640, 767, 768)


def random_trace(seed, family, vocab):
    rng = random.Random(seed)
    shared = [rng.randrange(vocab) for _ in range(768)]

    def request(rid, at, out, **extra):
        n = rng.choice(LENGTHS) if rng.random() < 0.6 else rng.randint(1, 768)
        kind = rng.random()
        if kind < 0.3:                      # shared prefix, then different
            cut = rng.randint(0, n)
            ids = shared[:cut] + [rng.randrange(vocab) for _ in range(n - cut)]
        elif kind < 0.4:                    # exact repeat
            ids = shared[:n]
        else:
            ids = [rng.randrange(vocab) for _ in range(n)]
        return {"request_id": rid, "arrival_ms": at, "prompt_ids": ids,
                "output_tokens": out, **extra}

    def out_len():
        return rng.choice((1, 2, 64)) if rng.random() < 0.4 else rng.randint(1, 64)

    def offset():
        return 0 if rng.random() < 0.3 else rng.randint(0, 1500)

    if family == "burst":
        return [request(f"r{i}", offset(), out_len()) for i in range(rng.choice((1, 9, 24)))]
    trace = [request(f"r{i}", 0, rng.randint(12, 64), steady=True) for i in range(4)]
    trace += [request(f"r{i + 4}", 0 if i == 0 else offset(), out_len())
              for i in range(rng.choice((1, 8, 20)))]
    return trace
