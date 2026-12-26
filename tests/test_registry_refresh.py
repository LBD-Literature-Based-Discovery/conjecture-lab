"""Tests for fail-closed registry regeneration and credit preservation."""
from pathlib import Path
import shutil

import pytest

from conjecture_lab.config import load_config
from conjecture_lab.db import LabDB
from conjecture_lab.models import ConjectureRecord
from conjecture_lab.network.ledger import rebuild_ledger
from conjecture_lab.network.registry import generate_registry, load_registry, save_registry
from conjecture_lab.network.schema import TASK_SPECS
from conjecture_lab.network.verify import verify_all_receipts


def cfg_at(tmp_path):
    cfg = load_config()
    cfg.root = tmp_path
    cfg.paths.db = tmp_path / "empty.duckdb"
    cfg.paths.catalog_dir = tmp_path / "catalog"
    cfg.paths.runs_dir = tmp_path / "runs"
    cfg.ensure_dirs()
    return cfg


def record(cid):
    return ConjectureRecord(id=cid, title=f"Synthetic catalog {cid}",
                            section="test", summary="s", url=f"https://example.invalid/{cid}")


@pytest.mark.parametrize("keep_status", [True, False])
def test_official_registry_rejects_empty_catalog_without_changing_credit(tmp_path, keep_status):
    # Use a temporary, exact copy of the checked-in registry and receipt inputs.
    source = Path(__file__).parents[1] / "network"
    net = tmp_path / "network"
    shutil.copytree(source, net)
    before = {p.relative_to(net): p.read_bytes() for p in net.rglob("*") if p.is_file()}
    ledger_before = rebuild_ledger(net, tmp_path, write_files=False)
    cfg = cfg_at(tmp_path)
    with LabDB(cfg.paths.db) as db:
        with pytest.raises(ValueError, match="catalog"):
            generate_registry(cfg, db, keep_existing_status=keep_status)
    after = {p.relative_to(net): p.read_bytes() for p in net.rglob("*") if p.is_file()}
    assert before == after
    ledger_after = rebuild_ledger(net, tmp_path, write_files=False)
    ledger_before.pop("updated_at")
    ledger_after.pop("updated_at")
    assert ledger_before == ledger_after
    assert verify_all_receipts(net)["ok"]


def test_partial_catalog_rejected_and_additive_refresh_still_works(tmp_path):
    cfg = cfg_at(tmp_path)
    with LabDB(cfg.paths.db) as db:
        db.upsert_conjectures([record("1"), record("2")])
        tasks, path = generate_registry(cfg, db)
        tasks[0].status = "SUBMITTED"
        tasks[0].receipt_count = 1
        tasks[0].verified_by = ["synthetic-account"]
        retained_id = tasks[0].task_id
        save_registry(tasks, path)
        before = path.read_bytes()
        db.conn.execute("DELETE FROM conjectures WHERE id = '2'")
        for keep in (True, False):
            with pytest.raises(ValueError, match="catalog"):
                generate_registry(cfg, db, keep_existing_status=keep)
            assert path.read_bytes() == before
        db.upsert_conjectures([record("2"), record("3")])
        refreshed, _ = generate_registry(cfg, db)
        assert len(refreshed) == 3 * len(TASK_SPECS)
        retained = next(t for t in load_registry(path) if t.task_id == retained_id)
        assert (retained.status, retained.receipt_count, retained.verified_by) == (
            "SUBMITTED", 1, ["synthetic-account"])
        reset, _ = generate_registry(cfg, db, keep_existing_status=False)
        assert all(t.status == "OPEN" and t.receipt_count == 0 for t in reset)


def test_missing_registry_cannot_orphan_existing_receipt_directory(tmp_path):
    cfg = cfg_at(tmp_path)
    orphan = tmp_path / "network" / "receipts" / "conj_2__T1_lit_audit"
    orphan.mkdir(parents=True)
    (orphan / "synthetic.json").write_text("{}")
    with LabDB(cfg.paths.db) as db:
        db.upsert_conjectures([record("1")])
        with pytest.raises(ValueError, match="catalog"):
            generate_registry(cfg, db)
    assert not (tmp_path / "network" / "registry.jsonl").exists()


def test_fresh_empty_catalog_rejects_instead_of_writing_empty_registry(tmp_path):
    cfg = cfg_at(tmp_path)
    with LabDB(cfg.paths.db) as db:
        with pytest.raises(ValueError, match="catalog"):
            generate_registry(cfg, db)
    assert not (tmp_path / "network" / "registry.jsonl").exists()


def test_net_init_cli_failure_is_nonzero_and_leaves_official_files_unchanged(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from conjecture_lab import cli

    source = Path(__file__).parents[1]
    shutil.copytree(source / "network", tmp_path / "network")
    for name in ("CONTRIBUTORS.md", "CITATION.cff"):
        shutil.copyfile(source / name, tmp_path / name)
    watched = [p for p in (tmp_path / "network").rglob("*") if p.is_file()]
    watched.extend(tmp_path / name for name in ("CONTRIBUTORS.md", "CITATION.cff"))
    before = {p: p.read_bytes() for p in watched}
    cfg = cfg_at(tmp_path)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    result = CliRunner().invoke(cli.app, ["net", "init"])
    assert result.exit_code == 1
    assert "catalog" in result.output and "sync" in result.output
    assert before == {p: p.read_bytes() for p in watched}
