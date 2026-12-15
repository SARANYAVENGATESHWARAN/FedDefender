"""
Backwards-compatible facade (Phase 1 import path). The generator now lives in
data/synthetic_dataset.py; the real-benchmark loaders live in data/loaders/.
"""
from data.classes import ATTACK_CLASSES
from data.synthetic_dataset import (  # noqa: F401
    RNG_SEED, FEATURE_NAMES, SYNTHETIC_SCHEMA, load_or_generate, load_synthetic, partition_non_iid,
)

if __name__ == "__main__":
    df = load_or_generate()
    print(df.label.value_counts())
