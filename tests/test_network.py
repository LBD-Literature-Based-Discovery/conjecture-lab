"""Tests for the GitHub-native micro-bounty network, anti-farming verifier, and CRediT ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conjecture_lab.config import load_config
from conjecture_lab.db import LabDB
from conjecture_lab.models import ConjectureRecord
from conjecture_lab.network.ledger import rebuild_ledger
from conjecture_lab.network.pack import pack_receipt, submit_receipt_pr
from conjecture_lab.network.registry import generate_registry, load_registry, pick_next_tasks
from conjecture_lab.network.schema import TASK_SPECS
from conjecture_lab.network.verify import verify_all_receipts


def _setup_net(tmp_path: Path):
    cfg = load_config()
    cfg.root = tmp_path
    cfg.paths.db = tmp_path / "db.duckdb"
    cfg.paths.catalog_dir = tmp_path / "catalog"
    cfg.paths.runs_dir = tmp_path / "runs"
    cfg.ensure_dirs()
    net = tmp_path / "network"
    (net / "receipts").mkdir(parents=True)
    (net / "stewards.json").write_text('["founder"]\n', encoding="utf-8")
    (net / "track_leads.json").write_text('["lead-user"]\n', encoding="utf-8")
    (net / "accepted_disputes.json").write_text("[]\n", encoding="utf-8")
    (net / "bonus_awards.json").write_text("[]\n", encoding="utf-8")
    recs = [
        ConjectureRecord(id="4", title="GAA 23rd aa", section="genetic-codes", summary="s", url="https://example.org/4"),
        ConjectureRecord(id="31", title="FRIDGE nuclease", section="gene-editors", summary="s", url="https://example.org/31"),
    ]
    with LabDB(cfg.paths.db) as db:
        db.upsert_conjectures(recs)
        tasks, reg_path = generate_registry(cfg, db, out_path=net / "registry.jsonl")
    assert len(tasks) == 2 * len(TASK_SPECS)
    assert reg_path.exists()
    return cfg, net


def test_pick_next_respects_hardware_and_exclude(tmp_path: Path):
    _, net = _setup_net(tmp_path)
    tasks = load_registry(net / "registry.jsonl")
    cpu_only = pick_next_tasks(tasks, hardware="cpu", limit=20)
    assert all(t.hardware == "cpu" for t in cpu_only)
    all_hw = pick_next_tasks(tasks, hardware="gpu_24gb", limit=20)
    assert len(all_hw) > len(cpu_only)


def test_pack_verify_replicate_conflict_and_ledger(tmp_path: Path):
    _, net = _setup_net(tmp_path)
    tsv = tmp_path / "redteam_summary.tsv"
    tsv.write_text(
        "query\ttarget\tz_fwd\tz_rev_pair\tz_mir_pair\tdelta_z_pair\tverdict\n"
        "q\tt1\t14.2\t1.1\t0.5\t13.1\tGENUINE_FOLD_PREFERENCE\n",
        encoding="utf-8",
    )

    # 1. Initial T5 receipt by alice (auto-extracts metrics from TSV + sha256)
    p1, r1 = pack_receipt(
        net,
        task_id="conj_31__T5_via_decoy",
        contributor="alice",
        verdict="SUPPORT",
        from_file=tsv,
        artifact_paths=[tsv],
        orcid="0000-0002-1825-0097",
        display_name="Alice Chen",
    )
    assert r1.kind == "initial"
    assert r1.metrics["delta_z_pair"] == 13.1
    assert len(r1.artifacts[0].sha256) == 64

    # 2. Consistent replication by bob -> 0.8x and task becomes VERIFIED
    p2, r2 = pack_receipt(
        net,
        task_id="conj_31__T5_via_decoy",
        contributor="bob",
        verdict="SUPPORT",
        metrics={"z_fwd": 14.0, "z_rev_pair": 1.3, "delta_z_pair": 12.7},
        artifact_paths=[tsv],
    )
    assert r2.kind == "replication"

    # 3. Third consistent duplicate by carol -> capped at 0.1x
    pack_receipt(
        net,
        task_id="conj_31__T5_via_decoy",
        contributor="carol",
        verdict="SUPPORT",
        metrics={"z_fwd": 14.1, "z_rev_pair": 1.2, "delta_z_pair": 12.9},
        artifact_paths=[tsv],
    )

    # 4. Conflicting replication on T4 -> marks task DISPUTED
    cif = tmp_path / "model.cif"
    cif.write_text("data_test\n", encoding="utf-8")
    pack_receipt(net, "conj_4__T4_boltz2_fold", "alice", verdict="SUPPORT", metrics={"iptm": 0.82, "plddt": 88.0}, artifact_paths=[cif])
    pack_receipt(net, "conj_4__T4_boltz2_fold", "dave", verdict="REFUTE", metrics={"iptm": 0.31, "plddt": 54.0}, artifact_paths=[cif])

    vr = verify_all_receipts(net)
    assert vr["ok"] is True

    # 5. Accepted dispute by eve -> 2.0x and promoted straight to Tier 2 Co-Author!
    pack_receipt(
        net,
        "conj_4__T4_boltz2_fold",
        "eve",
        kind="dispute",
        verdict="REFUTE",
        metrics={"iptm": 0.29, "plddt": 52.0},
        artifact_paths=[cif],
        notes="Confirmed chimeric input alignment in initial run.",
    )
    (net / "accepted_disputes.json").write_text(
        json.dumps([{"task_id": "conj_4__T4_boltz2_fold", "contributor": "eve"}]),
        encoding="utf-8",
    )

    ledger = rebuild_ledger(net, tmp_path, write_files=True)
    by_h = {c["handle"]: c for c in ledger["leaderboard"]}
    assert by_h["founder"]["tier"] == "Tier 4 · Steward"
    assert by_h["alice"]["points"] == pytest.approx(10.0 + 18.0)
    assert by_h["bob"]["points"] == pytest.approx(8.0)
    assert by_h["carol"]["points"] == pytest.approx(1.0)  # anti-farming cap
    assert by_h["eve"]["points"] == pytest.approx(36.0)   # 2.0x of 18
    assert by_h["eve"]["tier"] == "Tier 2 · Co-Author"    # dispute won unlocks Co-Author!

    reg_after = {t.task_id: t for t in load_registry(net / "registry.jsonl")}
    assert reg_after["conj_31__T5_via_decoy"].status == "VERIFIED"
    assert reg_after["conj_4__T4_boltz2_fold"].status == "DISPUTED"

    contrib_md = (tmp_path / "CONTRIBUTORS.md").read_text(encoding="utf-8")
    cff = (tmp_path / "CITATION.cff").read_text(encoding="utf-8")
    assert "@alice" in contrib_md and "@eve" in contrib_md
    assert "Conjecture-Lab Consortium" in cff
    assert "eve" in cff

    # Dry-run submit prints commands without mutating git
    sub = submit_receipt_pr(tmp_path, "conj_31__T5_via_decoy", "alice", dry_run=True)
    assert sub["dry_run"] is True and len(sub["commands"]) >= 4


def test_verifier_blocks_self_approved_dispute_and_bad_path(tmp_path: Path):
    _, net = _setup_net(tmp_path)
    p, _ = pack_receipt(
        net,
        "conj_4__T1_lit_audit",
        "mallory",
        verdict="SUPPORT",
        metrics={"strict_hits": 0},
    )
    data = json.loads(p.read_text(encoding="utf-8"))
    data["dispute_accepted"] = True
    p.write_text(json.dumps(data), encoding="utf-8")
    vr = verify_all_receipts(net)
    assert vr["ok"] is False
    assert any("dispute_accepted" in e for e in vr["results"][0]["errors"])


def test_skip_inconclusive_receipt_awards_zero_points(tmp_path: Path):
    _, net = _setup_net(tmp_path)
    pack_receipt(
        net,
        "conj_4__T3_dnds_phylo",
        "skipper",
        verdict="INCONCLUSIVE",
        metrics={"independent_projects": 0},
        notes="Auto-run gate G3 (SKIP): 未提供独立 BioProject 列表。",
    )
    vr = verify_all_receipts(net)
    assert vr["ok"] is True
    assert any("0 pts" in w for w in vr["results"][0]["warnings"])

    ledger = rebuild_ledger(net, tmp_path, write_files=False)
    by_h = {c["handle"]: c for c in ledger["leaderboard"]}
    assert by_h["skipper"]["points"] == 0.0
    events = [e for e in ledger["recent_events"] if e["contributor"] == "skipper"]
    assert events and events[0]["award_kind"] == "skipped_unscored"


def test_uninformative_receipt_does_not_anchor_replication(tmp_path: Path):
    _, net = _setup_net(tmp_path)
    task = "conj_4__T3_dnds_phylo"
    pack_receipt(net, task, "first-skip", verdict="INCONCLUSIVE",
                 metrics={"independent_projects": 0}, notes="Gate G3 (SKIP)")
    alone = rebuild_ledger(net, tmp_path, write_files=True)
    # Preserve existing receipt/task-state history: a skip submission is logged.
    assert alone["stats"]["submitted"] == 1
    assert alone["stats"]["verified"] == 0

    _, r = pack_receipt(net, task, "first-evidence", verdict="SUPPORT",
                        metrics={"independent_projects": 3})
    assert r.kind == "initial"
    v = verify_all_receipts(net)
    evidence = next(x for x in v["results"] if x["contributor"] == "first-evidence")
    assert evidence["relation"] == "initial"
    ledger = rebuild_ledger(net, tmp_path, write_files=True)
    row = next(x for x in ledger["leaderboard"] if x["handle"] == "first-evidence")
    assert row["points"] == 15
    assert ledger["stats"]["verified"] == 0
    assert ledger["stats"]["submitted"] == 1


def test_unresolved_disputes_do_not_complete_conjecture(tmp_path: Path):
    _, net = _setup_net(tmp_path)
    attachment = tmp_path / "synthetic.txt"
    attachment.write_text("synthetic test fixture, not a scientific artifact")
    metrics = {
        "T1_lit_audit": {"strict_hits": 1},
        "T2_sra_contam": {"max_gc_zscore": 0.0},
        "T3_dnds_phylo": {"independent_projects": 2},
        "T4_boltz2_fold": {"iptm": 0.5, "plddt": 80},
        "T5_via_decoy": {"z_fwd": 5.0, "z_rev_pair": 1.0, "delta_z_pair": 4.0},
        "T6_ala_md": {"ddg": 1.0},
    }
    for task_type, vals in metrics.items():
        pack_receipt(net, f"conj_4__{task_type}", "observer",
                     kind="dispute", verdict="INCONCLUSIVE", metrics=vals,
                     artifact_paths=[attachment], notes="Synthetic unresolved case")
    ledger = rebuild_ledger(net, tmp_path, write_files=False)
    row = next(x for x in ledger["leaderboard"] if x["handle"] == "observer")
    assert row["points"] == 0
    assert row["full_conjectures_completed"] == 0
    assert row["tier_rank"] == 1


def test_pending_dispute_not_reference_for_initial_or_replication(tmp_path: Path):
    _, net = _setup_net(tmp_path)
    tid = "conj_4__T1_lit_audit"
    pack_receipt(net, tid, "reviewer", kind="dispute", verdict="REFUTE",
                 metrics={"strict_hits": 1}, notes="Pending synthetic dispute")
    _, evidence = pack_receipt(net, tid, "initial-author", verdict="SUPPORT",
                              metrics={"strict_hits": 2})
    assert evidence.kind == "initial"
    _, replica = pack_receipt(net, tid, "replica", verdict="SUPPORT",
                             metrics={"strict_hits": 2})
    assert replica.kind == "replication"
    verify = verify_all_receipts(net)
    relations = {r["contributor"]: r["relation"] for r in verify["results"]}
    assert relations == {"reviewer": "dispute", "initial-author": "initial",
                         "replica": "consistent_replication"}
    ledger = rebuild_ledger(net, tmp_path, write_files=False)
    awards = {r["handle"]: r["points"] for r in ledger["leaderboard"]}
    assert awards["reviewer"] == 0
    assert awards["initial-author"] == 5
    assert awards["replica"] == 4
