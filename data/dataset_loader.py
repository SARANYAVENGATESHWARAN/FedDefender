"""Dataset selection entry point. A real benchmark never silently falls back to synthetic data."""
from __future__ import annotations

from data.dataset_validator import dataset_statistics
from data.loaders.base import DatasetBundle
from data.schema import DataValidationError

SUPPORTED = ("synthetic", "cicids2017", "unsw_nb15", "ton_iot")


def load_dataset(name="synthetic", paths=None, seed=42, n_total=12000, max_rows_per_class=20000) -> DatasetBundle:
    name = (name or "synthetic").strip().lower()
    if name not in SUPPORTED:
        raise DataValidationError([f"unknown dataset '{name}'; choose one of {list(SUPPORTED)}"])
    if name == "synthetic":
        from data.synthetic_dataset import SYNTHETIC_SCHEMA, load_synthetic
        df = load_synthetic(n_total=n_total, seed=seed)
        stats = dataset_statistics(df, SYNTHETIC_SCHEMA, {
            "rows_read": len(df), "duplicates_removed": 0, "unmapped_rows_excluded": 0,
            "notes": "Synthetic IDS-style data; class-separated by construction. Results prove the pipeline, not real-world detection."})
        return DatasetBundle("synthetic", df, SYNTHETIC_SCHEMA, stats, sources=["generated"], is_synthetic=True)
    if name == "cicids2017":
        from data.loaders import cicids2017 as m
    elif name == "unsw_nb15":
        from data.loaders import unsw_nb15 as m
    else:
        from data.loaders import ton_iot as m
    return m.load(paths, seed=seed, max_rows_per_class=max_rows_per_class)
