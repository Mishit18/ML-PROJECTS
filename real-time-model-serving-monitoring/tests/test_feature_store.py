from src.ml_monitoring.feature_store import SQLiteFeatureStore


def test_sqlite_feature_store_round_trip_and_contract_isolation(tmp_path):
    store = SQLiteFeatureStore(tmp_path / "features.sqlite")
    store.upsert_many(
        [(101, {"AMT_CREDIT": 100.0, "credit_income_ratio": 2.0})],
        "contract-a",
        "feature-v1",
        "verified",
    )
    snapshot = store.get(101, "contract-a")
    assert snapshot["feature_values"]["AMT_CREDIT"] == 100.0
    assert snapshot["feature_version"] == "feature-v1"
    try:
        store.get(101, "contract-b")
    except KeyError:
        pass
    else:
        raise AssertionError("feature snapshots must not cross contract versions")
