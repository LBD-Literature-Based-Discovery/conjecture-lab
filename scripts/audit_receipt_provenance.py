#!/usr/bin/env python3
"""Read-only inventory of committed receipt provenance and snapshot identity.

This measures recorded metadata, not scientific correctness or eligibility.
No network calls or artifact downloads are made.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def inventory(network_dir: Path) -> dict:
    receipt_dir = network_dir / "receipts"
    paths = sorted(receipt_dir.glob("*/*.json"))
    rows = []
    coverage = Counter()
    for path in paths:
        content = path.read_bytes()
        doc = json.loads(content)
        artifacts = doc.get("artifacts") or []
        fields = {
            "has_parameters": bool(doc.get("parameters")),
            "has_tool_versions": bool(doc.get("tool_versions")),
            "has_artifacts": bool(artifacts),
            "has_artifact_url": any(bool(a.get("url")) for a in artifacts),
            "all_artifacts_have_urls": bool(artifacts) and all(bool(a.get("url")) for a in artifacts),
        }
        coverage.update(k for k, present in fields.items() if present)
        rows.append({
            "path": path.relative_to(network_dir).as_posix(),
            "sha256": hashlib.sha256(content).hexdigest(),
            **fields,
        })
    # Digest the full input snapshot, including policy inputs affecting the ledger.
    files = ["registry.jsonl", "accepted_disputes.json", "bonus_awards.json",
             "stewards.json", "track_leads.json"]
    policy = []
    for name in files:
        path = network_dir / name
        if path.is_file():
            policy.append({"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = [{"path": r["path"], "sha256": r["sha256"]} for r in rows] + policy
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": 1,
        "scope": "Local metadata inventory only; not artifact verification or scientific validation.",
        "receipt_count": len(rows),
        "coverage": {key: coverage[key] for key in (
            "has_parameters", "has_tool_versions", "has_artifacts",
            "has_artifact_url", "all_artifacts_have_urls")},
        "input_manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "policy_files": policy,
        "receipts": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network-dir", type=Path, default=Path("network"))
    args = parser.parse_args()
    print(json.dumps(inventory(args.network_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
