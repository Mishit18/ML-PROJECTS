from src.ml_monitoring.registry import RegistryError, current_models, register_model, transition_model, verify_registry


def test_registry_requires_human_gate_before_canary_and_promotion(tmp_path):
    path = tmp_path / "registry.jsonl"
    hashes = {"model": "a" * 64, "calibrator": "b" * 64}
    register_model(path, "candidate-v1", hashes, {"code_commit": "abc"})
    try:
        transition_model(path, "candidate-v1", "canary", "reviewer", "approved after validation")
    except RegistryError as exc:
        assert "registered to canary" in str(exc)
    else:
        raise AssertionError("canary must require approval")
    transition_model(path, "candidate-v1", "human_approved", "reviewer", "approved after validation")
    transition_model(path, "candidate-v1", "shadow", "engineer", "shadow evidence is sufficient")
    transition_model(path, "candidate-v1", "canary", "reviewer", "canary criteria are satisfied")
    transition_model(path, "candidate-v1", "champion", "reviewer", "promotion review is complete")
    assert current_models(path)["candidate-v1"]["status"] == "champion"
    assert verify_registry(path) is True
