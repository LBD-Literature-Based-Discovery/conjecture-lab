"""Regression tests for T1 literature query quality and automatic provenance capture."""

from __future__ import annotations

import json
from pathlib import Path

from conjecture_lab.config import load_config
from conjecture_lab.db import LabDB
from conjecture_lab.models import ConjectureRecord
from conjecture_lab.network.pack import extract_parameters_from_file, pack_receipt
from conjecture_lab.network.registry import generate_registry
from conjecture_lab.network.runner import auto_run_task
from conjecture_lab.tools.literature import extract_query_terms


def test_extract_query_terms_filters_generic_stopwords_and_sentence_starters():
    cases = [
        (
            "Unlike other mammals, some jerboas may lack gamma-delta T cells through loss of their receptor genes",
            ["Jaculus", "Orientallactaga"],
            {"unlike", "other", "lack", "through", "loss"},
            {"Jaculus", "Orientallactaga"},
        ),
        (
            "Many BEL/Pao retrotransposons may use RNA splicing to build their own reverse transcription primers",
            ["Nematostella", "Invertebrates"],
            {"many", "build", "own"},
            {"Nematostella"},
        ),
        (
            "Some algal RNA viruses may encode RNases that cut at trinucleotides their own genomes nearly lack",
            ["RNases"],
            {"nearly", "lack", "own", "encode", "cut"},
            {"RNases", "trinucleotides"},
        ),
        (
            "Some pangolins and jerboas may have independently lost the widely conserved immune checkpoint receptor PD-1",
            ["Jaculus", "PD-1"],
            {"independently", "widely", "lost"},
            {"Jaculus", "PD-1"},
        ),
        (
            "Group I intron-like elements may splice themselves onto fungal and protist RNAs and spread via retrotransposons",
            ["Samsoniella"],
            {"group", "onto", "rnas", "spread", "via", "themselves"},
            {"Samsoniella"},
        ),
    ]
    for title, kws, forbidden, expected_any in cases:
        terms = extract_query_terms(title, kws)
        low_terms = {t.lower() for t in terms}
        assert not (low_terms & forbidden), f"Unexpected stopwords in {terms} for title={title!r}"
        assert expected_any & set(terms), f"Expected one of {expected_any} in {terms}"


def test_t1_auto_run_persists_provenance_and_avoids_false_refute(tmp_path: Path, monkeypatch):
    cfg = load_config()
    cfg.root = tmp_path
    cfg.paths.db = tmp_path / "db.duckdb"
    cfg.paths.catalog_dir = tmp_path / "catalog"
    cfg.paths.runs_dir = tmp_path / "runs"
    cfg.ensure_dirs()
    net = tmp_path / "network"
    (net / "receipts").mkdir(parents=True)
    (net / "stewards.json").write_text('["founder"]\n', encoding="utf-8")

    fake_lit = {
        "offline": False,
        "engine": "openalex",
        "strict_query": "Nematostella retrotransposons splicing primers",
        "broad_query": "Nematostella OR retrotransposons OR splicing",
        "strict_hits": 203,
        "broad_hits": 203,
        "papers": [
            {
                "id": "W1971924113",
                "source": "OpenAlex",
                "title": "BEL/Pao retrotransposons in metazoan genomes",
                "year": "2011",
                "journal": "BMC Evolutionary Biology",
                "doi": "10.1186/1471-2148-11-154",
                "cited_by": 95,
            },
            {
                "id": "W2129622728",
                "source": "OpenAlex",
                "title": "Pre-Bilaterian Origins of the Hox Cluster",
                "year": "2007",
                "journal": "PLoS ONE",
                "doi": "10.1371/journal.pone.0000153",
                "cited_by": 140,
            },
        ],
        "fallback_errors": [],
    }
    monkeypatch.setattr(
        "conjecture_lab.audit.pipeline.check_literature_novelty",
        lambda **kwargs: fake_lit,
    )

    rec = ConjectureRecord(
        id="257",
        title="Many BEL/Pao retrotransposons may use RNA splicing to build their own reverse transcription primers",
        section="mobile-dna",
        summary="Nematostella BEL/Pao retrotransposon hypothesis.",
        url="https://example.org/257",
    )
    with LabDB(cfg.paths.db) as db:
        db.upsert_conjectures([rec])
        generate_registry(cfg, db, out_path=net / "registry.jsonl")

        res = auto_run_task(
            cfg=cfg,
            db=db,
            task_id="conj_257__T1_lit_audit",
            contributor="tester",
            offline=False,
        )

    assert res["mode"] == "packed"
    assert res["verified_ok"] is True
    # Automated >15 hit count must NOT auto-REFUTE without manual relevance screening
    assert res["verdict"] == "INCONCLUSIVE"

    receipt = json.loads(Path(res["receipt_path"]).read_text(encoding="utf-8"))
    params = receipt["parameters"]
    assert params["strict_query"] == fake_lit["strict_query"]
    assert params["broad_query"] == fake_lit["broad_query"]
    assert params["engine"] == "openalex"
    assert len(params["representative_works"]) == 2
    assert params["representative_works"][0]["id"] == "W1971924113"
    assert params["representative_works"][0]["doi"] == "10.1186/1471-2148-11-154"

    notes = receipt["notes"]
    assert "W1971924113" in notes
    assert "10.1186/1471-2148-11-154" in notes
    assert "manual relevance screening" in notes.lower()


def test_pack_receipt_merges_explicit_parameters_over_extracted(tmp_path: Path):
    cfg = load_config()
    cfg.root = tmp_path
    cfg.paths.db = tmp_path / "db.duckdb"
    cfg.paths.catalog_dir = tmp_path / "catalog"
    cfg.paths.runs_dir = tmp_path / "runs"
    cfg.ensure_dirs()
    net = tmp_path / "network"
    (net / "receipts").mkdir(parents=True)

    rec = ConjectureRecord(id="14", title="Jerboa gamma-delta", section="immune", summary="s", url="https://example.org/14")
    with LabDB(cfg.paths.db) as db:
        db.upsert_conjectures([rec])
        generate_registry(cfg, db, out_path=net / "registry.jsonl")

    rep = tmp_path / "report.json"
    rep.write_text(
        json.dumps(
            {
                "gates": [
                    {
                        "gate": 1,
                        "metrics": {
                            "strict_hits": 0,
                            "broad_hits": 5,
                            "engine": "openalex",
                            "strict_query": "Jaculus gamma-delta",
                            "broad_query": "Jaculus OR gamma-delta",
                            "papers": [{"id": "W123456", "title": "Paper A", "doi": "10.1000/a"}],
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    extracted = extract_parameters_from_file(rep, "T1_lit_audit")
    assert extracted["strict_query"] == "Jaculus gamma-delta"
    assert extracted["representative_works"][0]["id"] == "W123456"

    _, packed = pack_receipt(
        net,
        task_id="conj_14__T1_lit_audit",
        contributor="alice",
        verdict="SUPPORT",
        from_file=rep,
        parameters={"custom_note": "checked"},
    )
    assert packed.parameters["strict_query"] == "Jaculus gamma-delta"
    assert packed.parameters["custom_note"] == "checked"
