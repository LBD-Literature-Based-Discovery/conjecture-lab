"""Regression controls for catalog metadata vs. biological sequence evidence."""

import json
from pathlib import Path

from conjecture_lab.audit.bayesian import _gate_likelihood_ratio
from conjecture_lab.audit.pipeline import _gate3_conservation
from conjecture_lab.catalog import conjecture_to_audit_input, extract_accessions
from conjecture_lab.config import load_config
from conjecture_lab.db import LabDB
from conjecture_lab.models import AuditInput, ConjectureRecord, GateStatus
from conjecture_lab.mcp_server import tool_get_conjecture
from conjecture_lab.network.pack import extract_metrics_from_file, pack_receipt
from conjecture_lab.network.registry import generate_registry, load_registry
from conjecture_lab.network.runner import auto_run_task
from conjecture_lab.network.verify import verify_receipt_file
from conjecture_lab.opportunity import build_opportunity_map


def record():
    return ConjectureRecord(
        id="999",
        title="Synthetic comparative dataset candidate",
        section="cellular-complexity",
        current_version=1,
        summary="References: PRJNA100 SAMN101 SAMN102 SAMEA103 SAMD104 PRJNA100.",
        url="https://example.invalid/999",
    )


def test_catalog_mentions_not_project_replication():
    inp = conjecture_to_audit_input(record())
    assert inp.homolog_projects == []
    assert inp.candidate_bioprojects == ["PRJNA100"]
    assert inp.candidate_biosamples == ["SAMD104", "SAMEA103", "SAMN101", "SAMN102"]
    assert "SAMEA103" in extract_accessions(record().summary)
    gate = _gate3_conservation(inp, load_config())
    assert gate.status == GateStatus.SKIP
    assert gate.score == 50
    assert gate.metrics["independent_project_count"] == 0
    assert gate.metrics["candidate_bioproject_count"] == 1
    assert gate.metrics["candidate_biosample_count"] == 4
    assert gate.metrics["evidence_scope"] == "catalog_metadata_only"
    assert _gate_likelihood_ratio(gate)[0] == 1.0


def test_many_distinct_projects_still_metadata_only():
    r = record()
    r.summary = "Candidate references: PRJNA1 PRJNA2 PRJEB3 PRJDB4 PRJNA5."
    gate = _gate3_conservation(conjecture_to_audit_input(r), load_config())
    assert gate.status == GateStatus.SKIP
    assert gate.metrics["candidate_bioproject_count"] == 5
    assert _gate_likelihood_ratio(gate)[0] == 1.0


def test_explicit_homolog_input_preserves_legacy_behavior():
    inp = AuditInput(
        target_id="synthetic",
        title="Synthetic",
        claim="Synthetic evidence control",
        homolog_projects=["PRJNA1", "PRJNA2", "PRJNA3"],
        candidate_bioprojects=["PRJNA4", "PRJNA5"],
    )
    gate = _gate3_conservation(inp, load_config())
    assert gate.status == GateStatus.PASS
    assert gate.metrics["independent_project_count"] == 3
    assert gate.metrics["candidate_bioproject_count"] == 2
    assert gate.metrics["evidence_scope"] == "supplied_homolog_or_cds"


def test_opportunity_and_runner_scope(tmp_path: Path):
    cfg = load_config()
    cfg.root = tmp_path
    cfg.paths.db = tmp_path / "db.duckdb"
    cfg.paths.catalog_dir = tmp_path / "catalog"
    cfg.paths.runs_dir = tmp_path / "runs"
    cfg.ensure_dirs()
    net = tmp_path / "network"
    (net / "receipts").mkdir(parents=True)
    detail = {
        "id": "999", "version": 1, "files": [],
        "body": {"related": [], "blocks": [
            {"id": "evidence", "markdown": record().summary}
        ]},
    }
    (cfg.paths.catalog_dir / "c_999_v1.json").write_text(json.dumps(detail))
    with LabDB(cfg.paths.db) as db:
        db.upsert_conjectures([record()])
        generate_registry(cfg, db, out_path=net / "registry.jsonl")
        entry = build_opportunity_map(cfg, db)["entries"][0]
        assert entry["bioproject_count"] == 1
        assert entry["biosample_count"] == 4
        ran = auto_run_task(cfg, db, "conj_999__T3_dnds_phylo", "alice", offline=True)
        assert ran["mode"] == "needs_input"
        assert not list((net / "receipts").glob("*/*.json"))

    detail_view = tool_get_conjecture(cfg, {"conjecture_id": "999"})
    assert detail_view["opportunity"]["bioproject_count"] == 1
    assert detail_view["opportunity"]["biosample_count"] == 4
    assert detail_view["accessions"]["bioprojects"] == ["PRJNA100"]
    assert len(detail_view["accessions"]["biosamples"]) == 4

    report = tmp_path / "report.json"
    gate = _gate3_conservation(conjecture_to_audit_input(record()), cfg)
    report.write_text(json.dumps({"gates": [gate.model_dump(mode="json")]}))
    metrics = extract_metrics_from_file(report, "T3_dnds_phylo")
    assert metrics == {
        "independent_projects": 0, "candidate_bioproject_count": 1,
        "candidate_biosample_count": 4, "evidence_scope": "catalog_metadata_only",
    }
    registry = {t.task_id: t for t in load_registry(net / "registry.jsonl")}
    path, _ = pack_receipt(net, "conj_999__T3_dnds_phylo", "alice",
                           verdict="INCONCLUSIVE", from_file=report)
    valid = verify_receipt_file(path, registry)
    assert valid.ok and valid.relation == "skipped_unscored"
    path, _ = pack_receipt(net, "conj_999__T3_dnds_phylo", "bob",
                           verdict="SUPPORT", from_file=report)
    invalid = verify_receipt_file(path, registry)
    assert not invalid.ok
    assert any("metadata alone" in e for e in invalid.errors)
    path, _ = pack_receipt(net, "conj_999__T3_dnds_phylo", "dave",
                           verdict="INCONCLUSIVE", metrics={**metrics, "species_count": 3})
    assert not verify_receipt_file(path, registry).ok
    path, _ = pack_receipt(net, "conj_999__T3_dnds_phylo", "carol",
                           verdict="SUPPORT", metrics={"independent_projects": 4})
    legacy = verify_receipt_file(path, registry)
    assert legacy.ok
    assert any("Legacy/support" in warning for warning in legacy.warnings)
