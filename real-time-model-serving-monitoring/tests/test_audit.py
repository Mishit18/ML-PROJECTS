import json

from src.ml_monitoring.audit import append_audit_record, verify_audit_chain


def test_audit_hash_chain_detects_record_tampering(tmp_path):
    log_path = tmp_path / "audit.jsonl"
    append_audit_record(log_path, {"request_id": "one", "decision": "approve"})
    append_audit_record(log_path, {"request_id": "two", "decision": "decline"})
    assert verify_audit_chain(log_path)["status"] == "valid"

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    records[0]["decision"] = "changed"
    log_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    report = verify_audit_chain(log_path)
    assert report["status"] == "invalid"
    assert report["invalid_line"] == 1
