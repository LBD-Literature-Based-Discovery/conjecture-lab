"""Deterministic CI receipt verifier & replication conflict detector."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .registry import load_registry
from .schema import REPLICATION_TOLERANCES, TASK_SPECS, MicroTask, Receipt


@dataclass
class VerifyResult:
    path: Path
    ok: bool
    task_id: str = ""
    contributor: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    relation: str = "initial"  # initial | consistent_replication | conflict | dispute | skipped_unscored | duplicate
    receipt: Receipt | None = None


def is_empty_skip_receipt(rec: Receipt) -> bool:
    """Detect non-informative SKIP/empty INCONCLUSIVE receipts so they cannot farm points."""
    if rec.verdict != "INCONCLUSIVE":
        return False
    notes_up = (rec.notes or "").upper()
    if "(SKIP)" in notes_up or "GATE G" in notes_up and "SKIP:" in notes_up:
        return True
    if rec.task_type == "T3_dnds_phylo":
        if rec.metrics.get("evidence_scope") == "catalog_metadata_only":
            return True
        indep = rec.metrics.get("independent_projects") or 0
        has_dnds = rec.metrics.get("dN_dS") is not None
        has_species = rec.metrics.get("species_count") is not None
        if indep == 0 and not has_dnds and not has_species:
            return True
    return False


def is_reference_receipt(rec: Receipt) -> bool:
    """Only informative, non-dispute receipts can anchor a replication."""
    return rec.kind != "dispute" and not is_empty_skip_receipt(rec)


def compare_receipts(ref: Receipt, cand: Receipt) -> tuple[bool, list[str]]:
    """Return (is_consistent, discrepancy_messages) between an initial and replication receipt."""
    diffs: list[str] = []
    if (
        ref.verdict in ("SUPPORT", "REFUTE")
        and cand.verdict in ("SUPPORT", "REFUTE")
        and ref.verdict != cand.verdict
    ):
        diffs.append(f"verdict conflict: initial={ref.verdict} vs cand={cand.verdict}")
    for key, tol in REPLICATION_TOLERANCES.items():
        if key in ref.metrics and key in cand.metrics:
            v1, v2 = ref.metrics[key], cand.metrics[key]
            if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                delta = abs(float(v1) - float(v2))
                if delta > tol:
                    diffs.append(f"metric `{key}` differs by {delta:.3f} (tol={tol}): {v1} vs {v2}")
    return len(diffs) == 0, diffs


def verify_receipt_file(
    receipt_path: Path,
    registry_map: dict[str, MicroTask],
    prior_receipts_for_task: list[Receipt] | None = None,
) -> VerifyResult:
    res = VerifyResult(path=receipt_path, ok=False)
    try:
        raw = json.loads(receipt_path.read_text(encoding="utf-8"))
        rec = Receipt.model_validate(raw)
    except Exception as exc:
        res.errors.append(f"Invalid receipt JSON/schema: {exc}")
        return res

    res.receipt = rec
    res.task_id = rec.task_id
    res.contributor = rec.contributor

    # 1. Path convention: .../receipts/<task_id>/<contributor>.json
    if receipt_path.parent.name != rec.task_id:
        res.errors.append(
            f"Parent directory `{receipt_path.parent.name}` must equal task_id `{rec.task_id}`."
        )
    if receipt_path.stem.lower() != rec.contributor.lower():
        res.errors.append(
            f"Filename stem `{receipt_path.stem}` must equal contributor `{rec.contributor}`."
        )

    # 2. Task ID integrity & registry membership
    expected_tid = f"conj_{rec.conjecture_id}__{rec.task_type}"
    if rec.task_id != expected_tid:
        res.errors.append(f"task_id `{rec.task_id}` does not match `{expected_tid}`.")
    task = registry_map.get(rec.task_id)
    if task is None:
        res.errors.append(f"Unknown task_id `{rec.task_id}` (not found in network/registry.jsonl).")

    # 3. License, anti-self-approval & attribution hygiene
    if rec.dispute_accepted:
        res.errors.append(
            "Contributors may not set `dispute_accepted: true` inside a receipt; "
            "accepted disputes are recorded exclusively in `network/accepted_disputes.json` by stewards."
        )
    if rec.license != "CC-BY-4.0":
        res.errors.append(f"Receipt data license must be `CC-BY-4.0`, got `{rec.license}`.")
    if not rec.orcid:
        res.warnings.append("ORCID is empty; strongly recommended so Zenodo/paper credit binds cleanly.")
    if is_empty_skip_receipt(rec):
        res.warnings.append(
            "Empty/SKIP INCONCLUSIVE receipt (0 informative signal); awards 0 pts in the attribution ledger."
        )

    # 4. Task-specific metric & artifact requirements
    spec = TASK_SPECS[rec.task_type]
    for req_k in spec["required_metrics"]:
        if req_k not in rec.metrics or rec.metrics[req_k] is None:
            res.errors.append(f"Missing required metric `{req_k}` for `{rec.task_type}`.")
    for mk, (lo, hi) in spec["metric_bounds"].items():
        if mk in rec.metrics and rec.metrics[mk] is not None:
            val = rec.metrics[mk]
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                res.errors.append(f"Metric `{mk}` must be numeric, got {type(val).__name__}.")
            elif not (lo <= float(val) <= hi):
                res.errors.append(f"Metric `{mk}`={val} out of valid bounds [{lo}, {hi}].")

    if rec.task_type == "T3_dnds_phylo":
        scope = rec.metrics.get("evidence_scope")
        if scope == "catalog_metadata_only":
            if rec.verdict != "INCONCLUSIVE":
                res.errors.append("Catalog metadata alone cannot support or refute a biological conjecture.")
            if ((rec.metrics.get("independent_projects") or 0) != 0
                    or rec.metrics.get("dN_dS") is not None
                    or rec.metrics.get("species_count") is not None):
                res.errors.append("Metadata-only receipts cannot claim independent homologs or sequence-derived metrics.")
        elif (rec.verdict == "SUPPORT" and rec.metrics.get("dN_dS") is None
              and not rec.artifacts and not rec.parameters):
            res.warnings.append(
                "Legacy/support receipt lacks a dN/dS estimate or recorded artifact/parameters; "
                "independent-project count alone does not establish homolog replication. "
                "Review underlying evidence before interpreting biological support."
            )

    if spec["require_artifact"] and len(rec.artifacts) == 0:
        res.errors.append(
            f"Task type `{rec.task_type}` requires at least one artifact entry with a SHA-256 digest."
        )
    for art in rec.artifacts:
        if art.size_bytes > 50 * 1024 * 1024 and not art.url:
            res.warnings.append(
                f"Artifact `{art.filename}` is >50 MB; host externally (Zenodo/HF) and provide `url`."
            )

    # 5. Consistency & anti-self-replication check (strictly scoped to same task_id)
    priors = [
        p
        for p in (prior_receipts_for_task or [])
        if p.task_id == rec.task_id and p.contributor.lower() != rec.contributor.lower()
        and is_reference_receipt(p)
    ]
    if rec.kind == "dispute":
        if not rec.notes.strip():
            res.errors.append("Dispute receipts must include detailed `notes` explaining the falsification.")
        res.relation = "dispute"
    elif is_empty_skip_receipt(rec):
        res.relation = "skipped_unscored"
    elif priors:
        first = sorted(priors, key=lambda p: (p.created_at, p.contributor.lower()))[0]
        consistent, diffs = compare_receipts(first, rec)
        if consistent:
            res.relation = "consistent_replication"
        else:
            res.relation = "conflict"
            res.warnings.append(
                "Discrepancy vs initial receipt (will mark task DISPUTED for 3rd-party arbitration): "
                + "; ".join(diffs)
            )
    else:
        if rec.kind == "replication":
            res.warnings.append("Marked `replication` but no prior receipt exists; treating as initial.")
        res.relation = "initial"

    res.ok = len(res.errors) == 0
    return res


def load_all_receipts(receipts_dir: Path) -> list[tuple[Path, Receipt]]:
    if not receipts_dir.exists():
        return []
    out: list[tuple[Path, Receipt]] = []
    for p in sorted(receipts_dir.glob("*/*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        out.append((p, Receipt.model_validate(raw)))
    out.sort(key=lambda pair: (pair[1].created_at, pair[1].contributor.lower()))
    return out


def verify_all_receipts(network_dir: Path) -> dict[str, Any]:
    reg_path = network_dir / "registry.jsonl"
    registry_map = {t.task_id: t for t in load_registry(reg_path)}
    receipts_dir = network_dir / "receipts"
    files = sorted(receipts_dir.glob("*/*.json")) if receipts_dir.exists() else []

    by_task: dict[str, list[Receipt]] = {}
    parsed: list[tuple[Path, Receipt | None, str | None]] = []
    for p in files:
        try:
            r = Receipt.model_validate_json(p.read_text(encoding="utf-8"))
            parsed.append((p, r, None))
        except Exception as exc:
            parsed.append((p, None, str(exc)))

    # Process in deterministic created_at order so "initial" is always earliest
    parsed.sort(key=lambda x: (x[1].created_at if x[1] else "9999", str(x[0])))

    results: list[VerifyResult] = []
    for p, r, err in parsed:
        if r is None:
            results.append(VerifyResult(path=p, ok=False, errors=[f"Invalid JSON/schema: {err}"]))
            continue
        vr = verify_receipt_file(p, registry_map, by_task.get(r.task_id, []))
        results.append(vr)
        if vr.ok:
            by_task.setdefault(r.task_id, []).append(r)

    n_ok = sum(1 for r in results if r.ok)
    n_fail = len(results) - n_ok
    return {
        "total": len(results),
        "passed": n_ok,
        "failed": n_fail,
        "ok": n_fail == 0,
        "results": [
            {
                "path": str(r.path),
                "ok": r.ok,
                "task_id": r.task_id,
                "contributor": r.contributor,
                "relation": r.relation,
                "errors": r.errors,
                "warnings": r.warnings,
            }
            for r in results
        ],
    }
