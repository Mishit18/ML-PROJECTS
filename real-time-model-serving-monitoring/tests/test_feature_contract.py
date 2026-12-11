from src.ml_monitoring.feature_contract import build_feature_contract, validate_contract


def test_feature_contract_is_deterministic_and_order_sensitive():
    names = ["AMT_CREDIT", "credit_income_ratio", "bureau_debt_ratio"]
    contract = build_feature_contract(names)
    assert contract["feature_count"] == 3
    assert contract["definitions"][0]["source"] == "application_train.csv"
    assert contract["definitions"][1]["source"] == "derived"
    assert contract["definitions"][2]["source"] == "derived"
    validate_contract(contract, names)
    try:
        validate_contract(contract, list(reversed(names)))
    except ValueError as exc:
        assert "names/order" in str(exc)
    else:
        raise AssertionError("expected an order mismatch")
