"""Compact JSONL registry of micro-tasks (270 conjectures x 6 task types = 1,620 tasks)."""

from __future__ import annotations

import json
from pathlib import Path

from ..config import AppConfig
from ..db import LabDB
from ..discovery.resonance import build_resonance_graph
from ..opportunity import build_opportunity_map
from .schema import HARDWARE_RANK, TASK_SPECS, HardwareTier, MicroTask, TaskType


def load_registry(path: Path) -> list[MicroTask]:
    if not path.exists():
        return []
    tasks: list[MicroTask] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            tasks.append(MicroTask.model_validate_json(ln))
    return tasks


def save_registry(tasks: list[MicroTask], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic order keeps git diffs minimal (one line changed per updated task)
    ordered = sorted(
        tasks,
        key=lambda t: (
            int(t.conjecture_id) if t.conjecture_id.isdigit() else 999999,
            t.conjecture_id,
            t.task_type,
        ),
    )
    lines = [
        json.dumps(t.model_dump(), ensure_ascii=False, separators=(",", ":"))
        for t in ordered
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


class RegistryRefreshError(ValueError):
    """The local catalog cannot safely regenerate the existing registry."""


def generate_registry(
    cfg: AppConfig,
    db: LabDB,
    out_path: Path | None = None,
    keep_existing_status: bool = True,
) -> tuple[list[MicroTask], Path]:
    target = out_path or (cfg.root / "network" / "registry.jsonl")
    # Always check the existing task identities, including when status reset is
    # requested. Resetting status is not permission to erase task history.
    previous = load_registry(target)
    records = db.query_conjectures(limit=2000)
    if not records:
        raise RegistryRefreshError(
            "Local catalog is empty; run `conjecture-lab catalog sync` before `net init`."
        )
    expected = {f"conj_{rec.id}__{ttype}" for rec in records for ttype in TASK_SPECS}
    # Protect receipts even if a checkout has lost its registry file.
    receipt_ids = {p.parent.name for p in (target.parent / "receipts").glob("*/*.json")}
    missing = ({t.task_id for t in previous} | receipt_ids) - expected
    if missing:
        examples = ", ".join(sorted(missing)[:3])
        raise RegistryRefreshError(
            f"Local catalog would omit {len(missing)} existing task(s) ({examples}); "
            "refresh the full catalog with `conjecture-lab catalog sync`. "
            "The registry has not been changed."
        )
    existing = {t.task_id: t for t in previous} if keep_existing_status else {}

    graph = build_resonance_graph(cfg, db, top_edges=220, min_score=0.22)
    meta_by_id: dict[str, str] = {}
    for mc in graph["meta_conjectures"]:
        mid_label = str(mc.get("meta_id") or "")
        for member in mc["member_ids"]:
            if member not in meta_by_id:
                meta_by_id[member] = mid_label
    meta_ids = set(meta_by_id.keys())
    opp = build_opportunity_map(cfg, db, meta_member_ids=meta_ids)
    opp_by_id = {e["id"]: e for e in opp["entries"]}
    tasks: list[MicroTask] = []
    for rec in records:
        oe = opp_by_id.get(rec.id) or {}
        opp_score = float(oe.get("opportunity_score", 20.0))
        lab_status = str(oe.get("outcome_status", "UNCACHED"))
        for ttype, spec in TASK_SPECS.items():
            tid = f"conj_{rec.id}__{ttype}"
            prev = existing.get(tid)
            priority = round((0.4 + opp_score / 100.0) * float(spec["priority_weight"]) * 50.0, 2)
            tasks.append(
                MicroTask(
                    task_id=tid,
                    conjecture_id=rec.id,
                    section=rec.section,
                    title=rec.title[:120],
                    task_type=ttype,
                    hardware=spec["hardware"],
                    est_minutes=int(spec["est_minutes"]),
                    points=int(spec["points"]),
                    priority=priority,
                    status=prev.status if prev else "OPEN",
                    receipt_count=prev.receipt_count if prev else 0,
                    verified_by=prev.verified_by if prev else [],
                    lab_status=lab_status,
                    meta_cluster=meta_by_id.get(rec.id, ""),
                )
            )
    save_registry(tasks, target)
    return tasks, target


def _load_bioproject_counts(hint_path: Path | None = None) -> dict[str, int]:
    """Load cached BioProject counts per conjecture from opportunity_map.json if available."""
    candidates: list[Path] = []
    if hint_path is not None:
        candidates.append(hint_path)
    candidates.append(Path("data/runs/opportunity/opportunity_map.json"))
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return {
                    str(e["id"]): int(e.get("bioproject_count") or 0)
                    for e in (data.get("entries") or [])
                    if "id" in e
                }
            except Exception:
                continue
    return {}


def pick_next_tasks(
    tasks: list[MicroTask],
    hardware: HardwareTier = "cpu",
    task_type: TaskType | None = None,
    section: str | None = None,
    track: str | None = None,
    mode: str = "any",
    exclude_user: str | None = None,
    limit: int = 10,
    ready_only: bool = False,
    opportunity_map_path: Path | None = None,
) -> list[MicroTask]:
    max_hw = HARDWARE_RANK.get(hardware, 0)
    ex = (exclude_user or "").strip().lstrip("@").lower()
    allowed_status = {
        "any": {"OPEN", "SUBMITTED", "DISPUTED"},
        "open": {"OPEN"},
        "replicate": {"SUBMITTED"},
        "dispute": {"DISPUTED"},
    }.get(mode, {"OPEN", "SUBMITTED", "DISPUTED"})
    prj_map = _load_bioproject_counts(opportunity_map_path) if ready_only else {}

    out: list[MicroTask] = []
    for t in tasks:
        if t.status not in allowed_status:
            continue
        if HARDWARE_RANK.get(t.hardware, 0) > max_hw:
            continue
        if task_type and t.task_type != task_type:
            continue
        if section and t.section.lower() != section.lower():
            continue
        if track and t.meta_cluster.upper() != track.strip().upper():
            continue
        if ex and any(u.lower() == ex for u in t.verified_by):
            continue
        if ready_only and prj_map and t.task_type == "T3_dnds_phylo":
            if prj_map.get(t.conjecture_id, 0) < 2:
                continue
        out.append(t)

    # Slightly boost DISPUTED & SUBMITTED so replication/arbitration stays snappy
    def _rank(t: MicroTask) -> tuple[int, float, int]:
        boost = 2 if t.status == "DISPUTED" else (1 if t.status == "SUBMITTED" else 0)
        return (boost, t.priority, -int(t.conjecture_id) if t.conjecture_id.isdigit() else 0)

    out.sort(key=_rank, reverse=True)
    return out[:limit]
