"""Single source of truth for the deployed feature schema and semantics."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


CONTRACT_VERSION = "home-credit-feature-contract-v1"

DERIVED_FEATURES = {
    "age_years": "Applicant age derived from DAYS_BIRTH.",
    "employment_years": "Employment duration derived from DAYS_EMPLOYED after sentinel handling.",
    "credit_income_ratio": "Requested credit divided by total income.",
    "annuity_income_ratio": "Loan annuity divided by total income.",
    "credit_term_proxy": "Requested credit divided by annuity.",
    "external_score_mean": "Mean of EXT_SOURCE_1, EXT_SOURCE_2 and EXT_SOURCE_3.",
    "bureau_debt_ratio": "Aggregated bureau debt divided by aggregated bureau credit.",
}


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    source: str
    definition: str
    data_type: str = "float"
    missing_value_policy: str = "training_median_imputation"
    freshness_requirement: str = "available at application decision time"
    point_in_time_rule: str = "use only records available on or before the application decision time"


def _feature_definition(name: str) -> FeatureDefinition:
    if name in DERIVED_FEATURES:
        return FeatureDefinition(name, "derived", DERIVED_FEATURES[name])
    if name.startswith("bureau_"):
        return FeatureDefinition(name, "bureau.csv", "Applicant-level aggregation of external bureau history.")
    if name.startswith("previous_"):
        return FeatureDefinition(name, "previous_application.csv", "Applicant-level aggregation of prior internal applications.")
    if name.startswith("installment_"):
        return FeatureDefinition(name, "installments_payments.csv", "Applicant-level aggregation of repayment events.")
    return FeatureDefinition(name, "application_train.csv", "Numeric field on the current loan application.")


def build_feature_contract(feature_names: list[str]) -> dict[str, object]:
    definitions = [asdict(_feature_definition(name)) for name in feature_names]
    canonical = json.dumps(definitions, sort_keys=True, separators=(",", ":"))
    return {
        "contract_version": CONTRACT_VERSION,
        "feature_count": len(feature_names),
        "feature_names": list(feature_names),
        "definitions": definitions,
        "contract_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "parity_rule": "offline and online paths must produce all and only these names in this order",
    }


def validate_contract(contract: dict[str, object], feature_names: list[str]) -> None:
    if contract.get("feature_names") != list(feature_names):
        raise ValueError("feature contract names/order do not match model metadata")
    if contract.get("feature_count") != len(feature_names):
        raise ValueError("feature contract count does not match model metadata")
