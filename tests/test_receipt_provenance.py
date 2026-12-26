"""Verify deterministic, read-only evidence metadata inventory."""
import importlib.util
import json
from pathlib import Path

def load_inventory():
    spec = importlib.util.spec_from_file_location(
        "audit_receipt_provenance",
        Path(__file__).parents[1] / "scripts" / "audit_receipt_provenance.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.inventory


def test_inventory_snapshot_and_metadata(tmp_path):
    inventory = load_inventory()
    net = tmp_path / "network"
    receipt = net / "receipts" / "synthetic" / "example.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"parameters": {"synthetic": True},
                                  "tool_versions": {"fixture": "1"},
                                  "artifacts": [{"url": "https://example.invalid/file"}]}))
    (net / "registry.jsonl").write_text("{}\n")
    original_bytes = receipt.read_bytes()
    first = inventory(net)
    assert first == inventory(net)
    assert first["receipt_count"] == 1
    assert first["coverage"] == {k: 1 for k in first["coverage"]}
    assert receipt.read_bytes() == original_bytes

    # A change to receipt bytes or ledger policy inputs must change snapshot identity.
    receipt.write_bytes(original_bytes + b"\n")
    second = inventory(net)
    assert second["input_manifest_sha256"] != first["input_manifest_sha256"]
    assert second["coverage"] == first["coverage"]
    (net / "bonus_awards.json").write_text("[]\n")
    third = inventory(net)
    assert third["input_manifest_sha256"] != second["input_manifest_sha256"]

    empty = net / "receipts" / "synthetic" / "empty.json"
    empty.write_text("{}")
    last = inventory(net)
    assert last["receipt_count"] == 2
    assert last["coverage"] == first["coverage"]
