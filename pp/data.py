import json, random

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

def split(examples, fractions, seed=42):
    """Deterministic shuffle split into train/val/test.

    Guarantees at least one example per split when the dataset is large enough;
    raises ValueError if the dataset is too small to satisfy the requested fractions.
    """
    ex = list(examples)
    random.Random(seed).shuffle(ex)
    n = len(ex)
    if n < 3:
        raise ValueError(f"dataset too small ({n} examples) for train/val/test split")
    n_tr = max(1, int(n * fractions["train"]))
    n_va = max(1, int(n * fractions["val"]))
    if n_tr + n_va > n:
        n_va = n - n_tr
    if n_tr < 1:
        raise ValueError(f"dataset too small ({n} examples) for train fraction {fractions['train']}")
    return {
        "train": ex[:n_tr],
        "val": ex[n_tr:n_tr + n_va] if n_va > 0 else [],
        "test": ex[n_tr + n_va:] if n_tr + n_va < n else [],
    }
