"""
Non-IID (or IID) partitioning of a dataset across enterprise clients.

* Rows are drawn WITHOUT replacement (by row_id) -> client datasets are disjoint (no cross-client leakage).
* Emphasis classes that the dataset does not contain are never invented: the report records the substitution.
* Shortfalls (class pool exhausted) are reported instead of silently producing smaller clients.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.schema import DataValidationError

MIN_ROWS_PER_CLIENT = 40


def partition_clients(df, client_specs, seed=42, n_per_client=1000, emphasis_share=0.5,
                      benign_share=0.3, mode="non_iid"):
    """client_specs: list of {"id":..., "emphasis":[...]} -> (dict[id] -> DataFrame, report dict)."""
    rng = np.random.default_rng(seed)
    avail = sorted(df["label"].unique())
    attacks = [c for c in avail if c != "BENIGN"]
    if not attacks:
        raise ValueError("dataset contains no attack classes; cannot build federated IDS clients")
    pools = {c: list(rng.permutation(df.index[df["label"] == c].to_numpy())) for c in avail}
    parts, report = {}, {"mode": mode, "seed": seed, "available_classes": avail, "clients": {}}

    for i, spec in enumerate(client_specs):
        cid, notes = spec["id"], []
        if mode == "iid":
            emph, shares = [], {c: 1.0 / len(avail) for c in avail}
            # proportional to dataset prevalence
            prev = df["label"].value_counts(normalize=True)
            shares = {c: float(prev[c]) for c in avail}
        else:
            emph = [c for c in spec.get("emphasis", []) if c in attacks]
            missing = [c for c in spec.get("emphasis", []) if c not in attacks]
            if missing:
                notes.append(f"emphasis class(es) {missing} not present in this dataset")
            if not emph:
                emph = [attacks[i % len(attacks)]]
                notes.append(f"substituted emphasis {emph} (rotation over available attack classes)")
            others = [c for c in attacks if c not in emph]
            has_benign = "BENIGN" in avail
            e_share = emphasis_share
            b_share = benign_share if has_benign else 0.0
            o_share = max(0.0, 1.0 - e_share - b_share)
            if not others:
                e_share += o_share
                o_share = 0.0
            shares = {c: e_share / len(emph) for c in emph}
            if has_benign:
                shares["BENIGN"] = b_share
            for c in others:
                shares[c] = o_share / len(others)

        drawn, requested, shortfall = [], {}, {}
        for c, sh in shares.items():
            want = int(round(n_per_client * sh))
            take = min(want, len(pools[c]))
            requested[c] = want
            if take < want:
                shortfall[c] = want - take
            drawn += [pools[c].pop() for _ in range(take)]
        cdf = df.loc[drawn].sample(frac=1.0, random_state=seed + i).reset_index(drop=True)
        parts[cid] = cdf
        report["clients"][cid] = {
            "emphasis": emph, "requested_total": n_per_client, "actual_total": int(len(cdf)),
            "requested_per_class": requested, "actual_per_class": {k: int(v) for k, v in cdf["label"].value_counts().items()},
            "shortfall": shortfall, "notes": notes,
        }
    too_small = {c: r["actual_total"] for c, r in report["clients"].items() if r["actual_total"] < MIN_ROWS_PER_CLIENT}
    if too_small:
        demand = {}
        for r in report["clients"].values():
            for c, n in r["requested_per_class"].items():
                demand[c] = demand.get(c, 0) + n
        pool = df["label"].value_counts()
        f = min([1.0] + [pool[c] / n for c, n in demand.items() if n > 0])
        raise DataValidationError(
            [f"client '{c}' received only {n} rows (< {MIN_ROWS_PER_CLIENT})" for c, n in too_small.items()],
            f"The dataset is too small for partition.n_per_client={n_per_client}: class pools ran out "
            f"({too_small}). Lower partition.n_per_client (try about {max(MIN_ROWS_PER_CLIENT, int(n_per_client * f * 0.9))}) "
            f"or provide more data.")
    return parts, report
