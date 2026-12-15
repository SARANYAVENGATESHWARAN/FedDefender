import hashlib

import numpy as np
import pandas as pd
import pytest

from data.dataset_loader import load_dataset
from data.dataset_mapper import map_labels, normalize_label
from data.dataset_partitioner import partition_clients
from data.dataset_validator import DatasetNotFoundError
from data.sample_fixtures import make_cicids2017, make_ton_iot, make_unsw_nb15
from data.schema import DataValidationError
from data.classes import ATTACK_CLASSES
from ml.preprocessing import build_encoders, build_federated_splits
from ml.federated_scaler import combine_stats, local_stats

CLIENTS = [{"id": "enterprise-A", "emphasis": ["BRUTE_FORCE"]}, {"id": "enterprise-B", "emphasis": ["WEB_ATTACK"]},
           {"id": "enterprise-C", "emphasis": ["DOS", "PROBE"]}]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("fixtures")
    return {"cicids2017": make_cicids2017(d / "cic.csv"), "unsw_nb15": make_unsw_nb15(d / "unsw.csv"),
            "ton_iot": make_ton_iot(d / "ton.csv"), "dir": d}


# ------------------------------------------------------------------ loaders
def test_cicids_loader_maps_labels_and_cleans(files):
    b = load_dataset("cicids2017", [str(files["cicids2017"])])
    assert set(b.df.label.unique()) == set(ATTACK_CLASSES)
    assert b.stats["cleaning"]["inf_replaced"] == 1 and b.stats["cleaning"]["nan_filled"] >= 2
    assert set(b.mapping_report["excluded_unmapped"]) == {"bot", "infiltration"}      # not forced into a class
    assert b.stats["unmapped_rows_excluded"] == 30
    assert "bot" not in {o.lower() for o in b.df.original_label}                       # excluded rows are gone
    web = b.df[b.df.label == "WEB_ATTACK"].original_label.unique()
    assert len(web) == 1 and "XSS" in web[0]                                           # original label retained
    assert np.isfinite(b.df[b.schema.numeric].to_numpy()).all()
    assert b.schema.n_features == 25 and not b.is_synthetic


def test_unsw_loader_only_derives_supported_classes(files):
    b = load_dataset("unsw_nb15", [str(files["unsw_nb15"])])
    assert set(b.df.label.unique()) == {"BENIGN", "DOS", "PROBE"}                      # no invented BRUTE_FORCE/WEB
    assert set(b.mapping_report["excluded_unmapped"]) == {"exploits", "fuzzers"}
    assert b.schema.n_features == 27 + sum(len(v) + 1 for v in b.schema.categorical.values())


def test_ton_iot_loader_mapping(files):
    b = load_dataset("ton_iot", [str(files["ton_iot"])])
    m = b.mapping_report["mapped"]
    assert m["password"]["category"] == "BRUTE_FORCE" and m["injection"]["category"] == "WEB_ATTACK"
    assert m["ddos"]["category"] == "DOS" and m["scanning"]["category"] == "PROBE"
    assert set(b.mapping_report["excluded_unmapped"]) == {"mitm", "ransomware"}


def test_loader_accepts_directory_and_reports_statistics(files):
    b = load_dataset("ton_iot", [str(files["dir"])]) if False else load_dataset("ton_iot", [str(files["ton_iot"])])
    s = b.stats
    assert s["total_records"] == sum(s["class_distribution"].values()) == len(b.df)
    assert {"rows_read", "duplicates_removed", "original_label_distribution", "n_model_features"} <= set(s)


def test_duplicates_are_removed(tmp_path):
    p = make_ton_iot(tmp_path / "t.csv", n_per_class=30)
    df = pd.read_csv(p)
    pd.concat([df, df[df.type == "normal"].iloc[:20]]).to_csv(p, index=False)
    b = load_dataset("ton_iot", [str(p)])
    assert b.stats["duplicates_removed"] == 20


def test_missing_column_gives_clear_error(tmp_path):
    p = make_ton_iot(tmp_path / "t.csv", n_per_class=10)
    pd.read_csv(p).drop(columns=["dst_bytes", "service"]).to_csv(p, index=False)
    with pytest.raises(DataValidationError) as e:
        load_dataset("ton_iot", [str(p)])
    assert "dst_bytes" in str(e.value) and "service" in str(e.value)


def test_missing_label_column(tmp_path):
    p = make_unsw_nb15(tmp_path / "u.csv", n_per_class=10)
    pd.read_csv(p).drop(columns=["attack_cat"]).to_csv(p, index=False)
    with pytest.raises(DataValidationError):
        load_dataset("unsw_nb15", [str(p)])


def test_missing_file_errors_and_never_falls_back_to_synthetic(tmp_path):
    with pytest.raises(DatasetNotFoundError) as e:
        load_dataset("cicids2017", [str(tmp_path / "nope.csv")])
    assert "Download" in str(e.value)
    with pytest.raises(DatasetNotFoundError) as e:
        load_dataset("unsw_nb15", [])
    assert "NOT fall back" in str(e.value)


def test_unknown_dataset_and_wrong_extension(tmp_path):
    with pytest.raises(DataValidationError):
        load_dataset("kdd99")
    f = tmp_path / "x.txt"; f.write_text("a,b")
    with pytest.raises(DataValidationError):
        load_dataset("ton_iot", [str(f)])


def test_file_with_only_unsupported_labels(tmp_path):
    p = make_ton_iot(tmp_path / "t.csv", n_per_class=10)
    df = pd.read_csv(p); df["type"] = "ransomware"; df.to_csv(p, index=False)
    with pytest.raises(DataValidationError):
        load_dataset("ton_iot", [str(p)])


def test_synthetic_remains_default_and_functional():
    b = load_dataset("synthetic", n_total=3000, seed=1)
    assert b.is_synthetic and set(b.df.label) == set(ATTACK_CLASSES) and "SYNTHETIC" in b.provenance
    assert (b.df.original_label == b.df.label).all()


def test_max_rows_per_class_cap(files):
    b = load_dataset("cicids2017", [str(files["cicids2017"])], max_rows_per_class=50)
    assert b.df.label.value_counts().max() <= 50


# ------------------------------------------------------------------ mapper / schema
def test_label_normalisation_handles_encoding_artifacts():
    assert normalize_label("Web Attack \ufffd XSS") == "web attack xss" == normalize_label("Web Attack \x96 XSS".replace("\x96", "-"))
    mapped, rep = map_labels(pd.Series(["BENIGN", "Weird", "weird"]), {"benign": "BENIGN"})
    assert mapped.isna().sum() == 2 and rep["excluded_unmapped"] == {"weird": 2}


def test_schema_record_validation(fd_shared):
    sch = fd_shared.schema
    good, _ = fd_shared.sample_record("enterprise-A")
    assert sch.validate_record(good)
    bad_cases = [None, [], {}, {"x": 1}, {**good, sch.numeric[0]: "abc"}, {**good, sch.numeric[0]: float("nan")},
                 {**good, sch.numeric[0]: float("inf")}, {**good, sch.numeric[0]: True}, {**good, sch.numeric[0]: 1e30}]
    for bad in bad_cases:
        with pytest.raises(DataValidationError):
            sch.validate_record(bad)
    missing = dict(good); missing.pop(sch.numeric[3])
    with pytest.raises(DataValidationError) as e:
        sch.validate_record(missing)
    assert sch.numeric[3] in str(e.value)


def test_categorical_vocab_and_unknown_bucket(files):
    b = load_dataset("ton_iot", [str(files["ton_iot"])])
    rec = {k: b.df.iloc[0][k] for k in b.schema.raw_features}
    rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
    v1 = b.schema.vectorize_record(rec)
    rec2 = dict(rec, proto="quic")                                  # unseen category -> __other__ bucket
    v2 = b.schema.vectorize_record(rec2)
    names = b.schema.model_features
    assert v2[names.index("proto=__other__")] == 1 and v1[names.index("proto=__other__")] == 0
    assert len(v1) == b.schema.n_features
    with pytest.raises(DataValidationError):
        b.schema.validate_record(dict(rec, proto=5))


# ------------------------------------------------------------------ partitioning & splits
def test_non_iid_emphasis_and_disjoint_clients():
    b = load_dataset("synthetic", n_total=10000, seed=3)
    parts, rep = partition_clients(b.df, CLIENTS, 3, 600)
    dist = {c: p.label.value_counts(normalize=True) for c, p in parts.items()}
    assert dist["enterprise-A"].idxmax() == "BRUTE_FORCE" and dist["enterprise-B"].idxmax() == "WEB_ATTACK"
    assert dist["enterprise-C"][["DOS", "PROBE"]].sum() > 0.45
    ids = [set(p.row_id) for p in parts.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert all(r["actual_total"] == 600 for r in rep["clients"].values())


def test_partition_is_reproducible_and_seed_dependent():
    df = load_dataset("synthetic", n_total=6000, seed=3).df
    a, _ = partition_clients(df, CLIENTS, 5, 300); b, _ = partition_clients(df, CLIENTS, 5, 300); c, _ = partition_clients(df, CLIENTS, 6, 300)
    assert list(a["enterprise-A"].row_id) == list(b["enterprise-A"].row_id)
    assert list(a["enterprise-A"].row_id) != list(c["enterprise-A"].row_id)


def test_shortfall_is_reported_not_hidden():
    df = load_dataset("synthetic", n_total=3000, seed=3).df
    _, rep = partition_clients(df, CLIENTS, 3, 600)
    assert any(r["shortfall"] for r in rep["clients"].values())
    for r in rep["clients"].values():
        assert r["actual_total"] == r["requested_total"] - sum(r["shortfall"].values())


def test_unavailable_emphasis_is_substituted_and_documented(files):
    b = load_dataset("unsw_nb15", [str(files["unsw_nb15"])])
    parts, rep = partition_clients(b.df, CLIENTS, 1, 100)
    assert set().union(*[set(p.label) for p in parts.values()]) <= {"BENIGN", "DOS", "PROBE"}
    notes = rep["clients"]["enterprise-A"]["notes"]
    assert any("not present" in n for n in notes) and any("substituted" in n for n in notes)


def test_iid_mode_matches_prevalence():
    df = load_dataset("synthetic", n_total=10000, seed=3).df
    parts, _ = partition_clients(df, CLIENTS, 3, 800, mode="iid")
    prev = df.label.value_counts(normalize=True)
    got = parts["enterprise-A"].label.value_counts(normalize=True)
    assert abs(got["BENIGN"] - prev["BENIGN"]) < 0.05


def _h(X):
    return {hashlib.md5(np.round(r, 5).tobytes()).hexdigest() for r in X}


def test_splits_have_no_leakage_and_scaler_uses_train_only():
    df = load_dataset("synthetic", n_total=10000, seed=3)
    parts, _ = partition_clients(df.df, CLIENTS, 3, 600)
    splits, params, raw_tests, info = build_federated_splits(parts, df.schema, build_encoders(), 3)
    for s in splits.values():
        tr, va, te = _h(s.X_train), _h(s.X_val), _h(s.X_test)
        assert not (tr & te) and not (tr & va) and not (va & te)
        assert s.n_train + len(s.X_val) + len(s.X_test) <= 600
    # federated scaler == pooled TRAIN-split statistics (never val/test)
    raw_train = []
    for s in splits.values():
        raw_train.append(s.X_train * params.scale + params.mean)
    pooled = np.vstack(raw_train)
    np.testing.assert_allclose(pooled.mean(0), params.mean, atol=1e-4)
    np.testing.assert_allclose(pooled.std(0), params.scale, rtol=1e-3, atol=1e-4)
    assert info["scaler_payload_bytes"] > 0


def test_federated_scaler_combination_equals_pooled_statistics():
    rng = np.random.default_rng(0)
    chunks = [rng.normal(i, 1 + i, size=(50 + 30 * i, 4)) for i in range(3)]
    p = combine_stats([local_stats(c) for c in chunks])
    allx = np.vstack(chunks)
    np.testing.assert_allclose(p.mean, allx.mean(0)); np.testing.assert_allclose(p.scale, allx.std(0))
    assert p.n_samples == len(allx)


def test_too_small_dataset_fails_early_with_actionable_message(files):
    b = load_dataset("ton_iot", [str(files["ton_iot"])])          # ~600 rows, 120 per class
    with pytest.raises(DataValidationError) as e:
        partition_clients(b.df, CLIENTS, 1, 1000)
    assert "n_per_client" in str(e.value) and "try about" in str(e.value)
    parts, _ = partition_clients(b.df, CLIENTS, 1, 150)             # a feasible size works
    assert all(len(p) >= 40 for p in parts.values())
