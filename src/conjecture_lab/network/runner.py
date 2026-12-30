"""30-second one-command micro-task runner and lightweight GitHub Issue soft-claimer."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

from ..audit.pipeline import run_audit
from ..audit.reporter import write_audit_markdown
from ..catalog import conjecture_to_audit_input, fetch_conjecture_detail
from ..config import AppConfig
from ..db import LabDB
from ..llm import LLMRouter
from ..models import GateStatus
from .pack import pack_receipt
from .registry import load_registry
from .verify import load_all_receipts, verify_receipt_file


def _gate_to_verdict(status: GateStatus) -> Literal["SUPPORT", "REFUTE", "INCONCLUSIVE"]:
    if status == GateStatus.PASS:
        return "SUPPORT"
    if status == GateStatus.FAIL:
        return "REFUTE"
    return "INCONCLUSIVE"


def _format_t1_auto_notes(
    gate_res: Any,
    verdict: str,
    demoted_high_hit: bool,
) -> str:
    """Format reproducible T1 provenance notes with queries and top representative works."""
    m = gate_res.metrics or {}
    engine = m.get("engine") or "literature"
    strict_q = m.get("strict_query") or ""
    broad_q = m.get("broad_query") or ""
    strict_hits = int(m.get("strict_hits") or 0)
    broad_hits = int(m.get("broad_hits") or 0)

    parts = [f"Auto-run gate G1 (verdict={verdict}, status={gate_res.status.value}) via {engine}."]
    if strict_q or broad_q:
        parts.append(
            f'Queries: strict_query="{strict_q}" (strict_hits={strict_hits}), '
            f'broad_query="{broad_q}" (broad_hits={broad_hits}).'
        )
    if demoted_high_hit:
        parts.append(
            "Defaulted verdict from REFUTE to INCONCLUSIVE because automated hit counts (>15) "
            "require manual relevance screening to distinguish genuine prior art from broad/off-topic hits."
        )
    elif not m.get("offline"):
        parts.append("Manual relevance screening recommended before finalizing submission.")

    papers = m.get("papers") or []
    if isinstance(papers, list) and papers:
        cite_items: list[str] = []
        for p in papers[:5]:
            if not isinstance(p, dict):
                continue
            pid = str(p.get("id") or "").strip()
            year = str(p.get("year") or "").strip()
            title = str(p.get("title") or "").strip()
            journal = str(p.get("journal") or "").strip()
            doi = str(p.get("doi") or "").strip()
            meta = ", ".join(x for x in (journal, f"doi:{doi}" if doi else "") if x)
            label = " ".join(x for x in (pid, f"({year})" if year else "") if x)
            snippet = f'{label} "{title}"' if label else f'"{title}"'
            if meta:
                snippet += f" ({meta})"
            cite_items.append(snippet.strip())
        if cite_items:
            parts.append("Representative hits: " + "; ".join(cite_items) + ".")
    return " ".join(parts)


_TASK_TO_GATE: dict[str, int] = {
    "T1_lit_audit": 1,
    "T2_sra_contam": 2,
    "T3_dnds_phylo": 3,
    "T4_boltz2_fold": 4,
    "T5_via_decoy": 5,
    "T6_ala_md": 6,
}


def auto_run_task(
    cfg: AppConfig,
    db: LabDB,
    task_id: str,
    contributor: str,
    offline: bool = False,
    orcid: str = "",
    display_name: str = "",
    affiliation: str = "",
    hardware_used: str = "",
    dna_fasta: Path | None = None,
    protein_fasta: Path | None = None,
    structure: Path | None = None,
    structure_db: Path | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Execute the matching dry-lab gate for a micro-task, pack its receipt, and verify locally."""
    net_dir = cfg.root / "network"
    reg = {t.task_id: t for t in load_registry(net_dir / "registry.jsonl")}
    task = reg.get(task_id)
    if task is None:
        raise ValueError(f"Unknown task_id `{task_id}`.")

    rec = db.get_conjecture(task.conjecture_id)
    if rec is None:
        raise ValueError(
            f"Conjecture #{task.conjecture_id} not found in local DuckDB. "
            "Run `conjecture-lab catalog sync` first."
        )

    detail: dict[str, Any] = {}
    try:
        detail = fetch_conjecture_detail(cfg, rec, offline=offline)
    except Exception:
        detail = {}

    inp = conjecture_to_audit_input(rec, detail)
    if dna_fasta:
        inp.dna_fasta_path = str(dna_fasta.resolve())
    if protein_fasta:
        inp.protein_fasta_path = str(protein_fasta.resolve())
    if structure:
        inp.structure_path = str(structure.resolve())
    if structure_db:
        inp.structure_db_path = str(structure_db.resolve())

    gate_num = _TASK_TO_GATE[task.task_type]
    router = LLMRouter(cfg, mode_override="heuristic" if offline else None)
    report = run_audit(
        inp,
        cfg,
        router,
        offline=offline,
        enabled_gates={gate_num},
        reverse_decoy=(gate_num == 5),
    )
    md_path = write_audit_markdown(report)
    db.save_audit(report)

    gate_res = report.gates[0]
    run_dir = Path(report.report_dir)
    report_json = run_dir / "report.json"

    # For T4/T6 without external metrics, return exported cloud job guidance instead of a failing receipt.
    if task.task_type in ("T4_boltz2_fold", "T6_ala_md") and gate_res.status in (
        GateStatus.SKIP,
        GateStatus.PENDING_CLOUD,
    ):
        return {
            "mode": "cloud_exported",
            "task_id": task_id,
            "report_md": str(md_path),
            "cloud_jobs": report.cloud_jobs,
            "message": (
                f"{task.task_type} requires GPU execution or external metrics. "
                "Exported any available Boltz-2 / AlphaFold Server job files; once finished, pack via "
                f"`conjecture-lab net pack --task {task_id} --metrics '{{\"iptm\":...,\"plddt\":...}}' --artifact <model.cif>`."
            ),
        }

    # For T2/T3/T5, refuse to pack empty SKIP receipts (no scientific signal).
    g_metrics = gate_res.metrics or {}
    t3_empty = (
        task.task_type == "T3_dnds_phylo"
        and int(g_metrics.get("independent_project_count") or 0) == 0
        and (g_metrics.get("dnds") or {}).get("dN_dS") is None
        and g_metrics.get("species_count") is None
    )
    if task.task_type in ("T2_sra_contam", "T3_dnds_phylo", "T5_via_decoy") and (
        gate_res.status == GateStatus.SKIP or t3_empty
    ):
        hints_map = {
            "T2_sra_contam": [
                "Provide `--dna-fasta <contig.fasta>` to compute GC z-score, ambiguous fraction, and tetranucleotide consistency.",
            ],
            "T3_dnds_phylo": [
                "Catalog BioProject or BioSample mentions do not establish homolog replication.",
                "Inspect candidate accessions and supply independently supported homolog evidence "
                "or aligned CDS with documented provenance via net pack.",
            ],
            "T5_via_decoy": [
                "Provide `--structure <query.cif> --structure-db <target_dir_or_file>` to run VIA-align retro-backbone decoy checks.",
            ],
        }
        return {
            "mode": "needs_input",
            "task_id": task_id,
            "report_md": str(md_path),
            "reason": f"Gate G{gate_num} returned {gate_res.status.value}: {gate_res.summary}",
            "hints": hints_map.get(task.task_type, []),
        }

    artifacts: list[Path] = []
    if gate_num == 5:
        tsv = run_dir / "structures" / "reverse_decoy" / "redteam_summary.tsv"
        if tsv.exists():
            artifacts.append(tsv)
    elif gate_num == 2 and report_json.exists() and gate_res.status != GateStatus.SKIP:
        artifacts.append(report_json)

    verdict = _gate_to_verdict(gate_res.status)
    demoted_high_hit = False
    if task.task_type == "T1_lit_audit" and gate_res.status == GateStatus.FAIL:
        # High automated hit counts often reflect broad/off-topic matches; avoid auto-REFUTE without manual screening.
        verdict = "INCONCLUSIVE"
        demoted_high_hit = True
    if notes:
        auto_notes = notes
    elif task.task_type == "T1_lit_audit":
        auto_notes = _format_t1_auto_notes(gate_res, verdict=verdict, demoted_high_hit=demoted_high_hit)
    else:
        auto_notes = f"Auto-run gate G{gate_num} ({gate_res.status.value}): {gate_res.summary}"
    receipt_path, receipt = pack_receipt(
        network_dir=net_dir,
        task_id=task_id,
        contributor=contributor,
        verdict=verdict,
        from_file=report_json,
        artifact_paths=artifacts,
        orcid=orcid,
        display_name=display_name,
        affiliation=affiliation,
        hardware_used=hardware_used,
        notes=auto_notes,
    )
    priors = [r for _, r in load_all_receipts(net_dir / "receipts") if r.task_id == task_id]
    vr = verify_receipt_file(receipt_path, reg, priors)
    return {
        "mode": "packed",
        "task_id": task_id,
        "report_md": str(md_path),
        "receipt_path": str(receipt_path),
        "verdict": receipt.verdict,
        "relation": vr.relation,
        "verified_ok": vr.ok,
        "errors": vr.errors,
        "warnings": vr.warnings,
    }


def claim_task_issue(
    root_dir: Path,
    task_id: str,
    repo_slug: str,
    note: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Open a lightweight soft-claim GitHub Issue to reduce duplicate GPU runs."""
    reg = {t.task_id: t for t in load_registry(root_dir / "network" / "registry.jsonl")}
    task = reg.get(task_id)
    if task is None:
        raise ValueError(f"Unknown task_id `{task_id}`.")
    title = f"[Claim] {task_id} ({task.hardware}, {task.points} pts)"
    body = (
        f"Soft-claiming micro-task **`{task_id}`** (`{task.title}`).\n\n"
        f"- **Current status**: `{task.status}` | **Hardware**: `{task.hardware}` | **Est**: `{task.est_minutes} min`\n"
        f"- **Track**: `{task.meta_cluster or 'unclustered'}` | **Section**: `{task.section}`\n"
        f"- **Note**: {note or 'Running now; will link receipt PR shortly.'}\n\n"
        "_Soft claims are non-exclusive hints to reduce redundant GPU compute; independent replications are still welcome (0.8x)._"
    )
    cmd = ["gh", "issue", "create", "-R", repo_slug, "--title", title, "--body", body]
    if dry_run or not shutil.which("gh"):
        return {"created": False, "dry_run": True, "command": " ".join(cmd[:6]) + ' --body "..."', "title": title}
    proc = subprocess.run(cmd, cwd=root_dir, capture_output=True, text=True, check=True)
    return {"created": True, "issue_url": proc.stdout.strip(), "title": title}
