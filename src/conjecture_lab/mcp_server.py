"""Zero-dependency stdio MCP server for Conjecture Lab (JSON-RPC 2.0, MCP 2024-11-05).

Provides 7 safe, read-only offline tools so AI coding agents (Claude Code, Cursor,
Antigravity, Codex, OpenClaw) can inspect the 270 conjectures, resonance blind spots,
opportunity map, 1,620 micro-task ledger, offline Bayesian audits, and DNA FFT signals.
"""

from __future__ import annotations

import inspect
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from . import __version__
from .audit.pipeline import run_audit
from .catalog import conjecture_to_audit_input, extract_accessions, extract_plain_text
from .config import AppConfig, load_config
from .db import LabDB
from .llm import LLMRouter
from .models import AuditInput
from .network.registry import load_registry, pick_next_tasks
from .network.schema import TASK_SPECS, HardwareTier, MicroTask, TaskType
from .network.verify import load_all_receipts
from .tools.info_theory import analyze_dna_signal
from .tools.sequence import read_fasta

MCP_PROTOCOL_VERSION = "2024-11-05"

SAMPLE_FASTA_MAP: dict[str, str] = {
    "alien_8bp": "sample_alien_8bp.fasta",
    "phage": "sample_phage.fasta",
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_network_status",
        "description": (
            "Return Conjecture Lab micro-task network ledger summary, active META track "
            "counts, open task breakdown by hardware tier and task type, and leaderboard."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "list_open_tasks",
        "description": (
            "List prioritized open (or replicable/disputed) micro-tasks filtered by hardware "
            "tier, META track, and task type, with exact CLI run/claim/submit commands."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "hardware": {
                    "type": "string",
                    "enum": ["cpu", "gpu_8gb", "gpu_24gb", "all"],
                    "default": "cpu",
                    "description": "Maximum hardware tier available (default: cpu).",
                },
                "track": {
                    "type": "string",
                    "description": "Optional META track filter, e.g. META-06.",
                },
                "task_type": {
                    "type": "string",
                    "enum": list(TASK_SPECS.keys()),
                    "description": "Optional task type filter (T1_lit_audit .. T6_ala_md).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 10,
                    "description": "Maximum tasks to return (default: 10).",
                },
                "ready_only": {
                    "type": "boolean",
                    "default": True,
                    "description": "Prefer/filter to data-ready tasks (e.g. T3 with >=2 cached BioProjects).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_conjecture",
        "description": (
            "Return full cached dossier for one conjecture: catalog metadata, outcome status/org, "
            "BioProject/SRR/assembly accessions, top resonance neighbors, META clusters, "
            "linked micro-tasks, and existing receipts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "conjecture_id": {
                    "type": ["integer", "string"],
                    "description": "Official Claude Conjecture ID, e.g. 138 or '284'.",
                },
            },
            "required": ["conjecture_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_opportunity_map",
        "description": (
            "Return top unclaimed (or claimed/confirmed/all) biology conjecture targets ranked "
            "by opportunity score alongside claimed institution statistics."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "default": "unclaimed",
                    "description": "Filter status: unclaimed | claimed | confirmed | refuted | all.",
                },
                "section": {
                    "type": "string",
                    "description": "Optional section filter, e.g. gene-editors or mobile-dna.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 15,
                    "description": "Maximum targets to return (default: 15).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_resonance",
        "description": (
            "Search cross-section resonance edges, verified blind spots, and Meta-Conjecture "
            "clusters by text query, conjecture ID, or META cluster ID."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional case-insensitive text query across titles, anchors, terms, and accessions.",
                },
                "conjecture_id": {
                    "type": ["integer", "string"],
                    "description": "Optional conjecture ID to filter edges and clusters.",
                },
                "meta_id": {
                    "type": "string",
                    "description": "Optional Meta-Conjecture ID, e.g. META-06.",
                },
                "blind_spots_only": {
                    "type": "boolean",
                    "default": False,
                    "description": "Only return edges not listed in official related links.",
                },
                "cross_section_only": {
                    "type": "boolean",
                    "default": False,
                    "description": "Only return cross-section edges.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 15,
                    "description": "Maximum edges/clusters to return (default: 15).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "run_offline_audit",
        "description": (
            "Run a deterministic, read-only offline Bayesian + 6-gate audit on a conjecture ID "
            "or bundled sample ('fridge') and return posterior, Bayes factor, gate scores, "
            "and highest bits/$ next action."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "conjecture_id": {
                    "type": ["integer", "string"],
                    "description": "Optional official conjecture ID to audit offline.",
                },
                "sample": {
                    "type": "string",
                    "default": "fridge",
                    "description": "Bundled sample name when conjecture_id is omitted (default: 'fridge').",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "analyze_signal",
        "description": (
            "Run Voss 4-channel FFT periodicity, LZMA/zlib compression novelty (NCD proxy), "
            "Chargaff PR2 skew, and CGR 4-mer analysis on FASTA text or a bundled sample "
            "('alien_8bp' or 'phage')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "fasta_text": {
                    "type": "string",
                    "description": "Optional raw FASTA or plain DNA/RNA sequence text.",
                },
                "sample": {
                    "type": "string",
                    "enum": ["alien_8bp", "phage"],
                    "default": "alien_8bp",
                    "description": "Bundled sample sequence when fasta_text is omitted (default: 'alien_8bp').",
                },
            },
            "additionalProperties": False,
        },
    },
]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_snapshot(cfg: AppConfig) -> dict[str, Any]:
    return _read_json(cfg.root / "docs" / "observatory_snapshot.json")


def _load_resonance_data(cfg: AppConfig) -> tuple[dict[str, Any], str]:
    live_path = cfg.paths.runs_dir / "resonance" / "resonance.json"
    data = _read_json(live_path)
    if data.get("nodes") or data.get("edges"):
        return data, "live_cache"
    snap = _load_snapshot(cfg)
    graph = snap.get("graph")
    if isinstance(graph, dict) and (graph.get("nodes") or graph.get("edges")):
        return graph, "snapshot"
    return {"nodes": [], "edges": [], "meta_conjectures": [], "stats": {}}, "empty"


def _load_opportunity_data(cfg: AppConfig) -> tuple[dict[str, Any], str]:
    live_path = cfg.paths.runs_dir / "opportunity" / "opportunity_map.json"
    data = _read_json(live_path)
    if data.get("entries"):
        return data, "live_cache"
    snap = _load_snapshot(cfg)
    opp = snap.get("opportunity")
    if isinstance(opp, dict) and opp.get("entries"):
        return opp, "snapshot"
    return {"stats": {}, "entries": []}, "empty"


def _load_cached_detail(cfg: AppConfig, cid: str) -> dict[str, Any]:
    cat_dir = cfg.paths.catalog_dir
    if not cat_dir.exists():
        return {}
    best_ver = -1
    best_data: dict[str, Any] = {}
    for p in cat_dir.glob(f"c_{cid}_v*.json"):
        parts = p.stem.split("_v")
        ver = int(parts[-1]) if len(parts) == 2 and parts[-1].isdigit() else 0
        if ver >= best_ver:
            data = _read_json(p)
            if data:
                best_ver = ver
                best_data = data
    return best_data


def _parse_fasta_text(fasta_text: str) -> tuple[str, str]:
    lines = [ln.strip() for ln in fasta_text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty fasta_text provided.")
    if lines[0].startswith(">"):
        header = lines[0][1:].split()[0] or "inline_fasta"
        seq = "".join(ln for ln in lines[1:] if not ln.startswith(">"))
    else:
        header = "inline_sequence"
        seq = "".join(lines)
    seq = "".join(ch for ch in seq.upper() if ch.isalpha())
    if len(seq) < 64:
        raise ValueError(f"Sequence too short for FFT analysis ({len(seq)} bp; minimum 64 bp).")
    return header, seq


def _pick_tasks_compat(
    tasks: list[MicroTask],
    *,
    hardware: HardwareTier = "cpu",
    task_type: TaskType | None = None,
    track: str | None = None,
    limit: int = 10,
    ready_only: bool = True,
    opp_by_id: dict[str, dict[str, Any]] | None = None,
    opp_map_path: Path | None = None,
) -> list[MicroTask]:
    params = inspect.signature(pick_next_tasks).parameters
    kwargs: dict[str, Any] = {
        "hardware": hardware,
        "task_type": task_type,
        "track": track,
        "limit": limit if ("ready_only" in params or not ready_only) else max(len(tasks), limit),
    }
    if "ready_only" in params:
        kwargs["ready_only"] = ready_only
        if "opportunity_map_path" in params and opp_map_path is not None:
            kwargs["opportunity_map_path"] = opp_map_path
        return pick_next_tasks(tasks, **kwargs)

    candidates = pick_next_tasks(tasks, **kwargs)
    if not ready_only:
        return candidates[:limit]

    # Fallback data-readiness filter until registry.pick_next_tasks adds ready_only natively
    opp_map = opp_by_id or {}
    ready: list[MicroTask] = []
    for t in candidates:
        bp_cnt = getattr(t, "bioproject_count", None)
        if bp_cnt is None or bp_cnt == 0:
            oe = opp_map.get(t.conjecture_id) or {}
            bp_cnt = int(oe.get("bioproject_count", 0))
        if t.task_type == "T3_dnds_phylo" and bp_cnt < 2:
            continue
        ready.append(t)
        if len(ready) >= limit:
            break
    return ready


def tool_get_network_status(cfg: AppConfig, _args: dict[str, Any]) -> dict[str, Any]:
    net_dir = cfg.root / "network"
    ledger = _read_json(net_dir / "ledger.json")
    tasks = load_registry(net_dir / "registry.jsonl")
    opp, _ = _load_opportunity_data(cfg)
    opp_by_id = {str(e.get("id")): e for e in opp.get("entries", [])}

    open_by_hw: Counter[str] = Counter()
    open_by_type: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    ready_cpu_t3 = 0
    for t in tasks:
        status_counts[t.status] += 1
        if t.status in ("OPEN", "SUBMITTED", "DISPUTED"):
            open_by_hw[t.hardware] += 1
            open_by_type[t.task_type] += 1
        if t.status == "OPEN" and t.task_type == "T3_dnds_phylo":
            bp = getattr(t, "bioproject_count", 0) or int((opp_by_id.get(t.conjecture_id) or {}).get("bioproject_count", 0))
            if bp >= 2:
                ready_cpu_t3 += 1

    receipts = load_all_receipts(net_dir / "receipts") if (net_dir / "receipts").exists() else []
    stats = ledger.get("stats") or {}
    return {
        "repo": ledger.get("repo", cfg.org.repo_slug),
        "consortium": ledger.get("consortium", cfg.org.consortium_name),
        "updated_at": ledger.get("updated_at", ""),
        "stats": {
            "total_tasks": stats.get("total_tasks", len(tasks)),
            "open": stats.get("open", status_counts.get("OPEN", 0)),
            "submitted": stats.get("submitted", status_counts.get("SUBMITTED", 0)),
            "verified": stats.get("verified", status_counts.get("VERIFIED", 0)),
            "disputed": stats.get("disputed", status_counts.get("DISPUTED", 0)),
            "total_receipts": stats.get("total_receipts", len(receipts)),
            "total_contributors": stats.get("total_contributors", 0),
            "coauthors_count": stats.get("coauthors_count", 0),
            "completion_pct": stats.get("completion_pct", 0.0),
        },
        "open_by_hardware": dict(open_by_hw),
        "open_by_task_type": dict(open_by_type),
        "ready_cpu_t3_count": ready_cpu_t3,
        "by_track": stats.get("by_track", {}),
        "by_type": stats.get("by_type", {}),
        "leaderboard": (ledger.get("leaderboard") or [])[:10],
    }


def tool_list_open_tasks(cfg: AppConfig, args: dict[str, Any]) -> dict[str, Any]:
    hardware_raw = str(args.get("hardware", "cpu")).strip().lower()
    if hardware_raw not in ("cpu", "gpu_8gb", "gpu_24gb", "all"):
        raise ValueError(f"Invalid hardware tier: {hardware_raw}")
    hw_filter: HardwareTier = "gpu_24gb" if hardware_raw == "all" else hardware_raw  # type: ignore[assignment]
    track = str(args["track"]).strip() if args.get("track") else None
    task_type_raw = str(args["task_type"]).strip() if args.get("task_type") else None
    if task_type_raw and task_type_raw not in TASK_SPECS:
        raise ValueError(f"Invalid task_type: {task_type_raw}")
    task_type: TaskType | None = task_type_raw  # type: ignore[assignment]
    limit = max(1, min(100, int(args.get("limit", 10))))
    ready_only = bool(args.get("ready_only", True))

    tasks = load_registry(cfg.root / "network" / "registry.jsonl")
    opp, _ = _load_opportunity_data(cfg)
    opp_by_id = {str(e.get("id")): e for e in opp.get("entries", [])}

    picks = _pick_tasks_compat(
        tasks,
        hardware=hw_filter,
        task_type=task_type,
        track=track,
        limit=limit,
        ready_only=ready_only,
        opp_by_id=opp_by_id,
        opp_map_path=cfg.paths.runs_dir / "opportunity" / "opportunity_map.json",
    )

    items = []
    for t in picks:
        oe = opp_by_id.get(t.conjecture_id) or {}
        bp_cnt = getattr(t, "bioproject_count", 0) or int(oe.get("bioproject_count", 0))
        srr_cnt = getattr(t, "srr_count", 0) or int(oe.get("srr_count", 0))
        items.append(
            {
                "task_id": t.task_id,
                "conjecture_id": t.conjecture_id,
                "title": t.title,
                "section": t.section,
                "task_type": t.task_type,
                "hardware": t.hardware,
                "est_minutes": t.est_minutes,
                "points": t.points,
                "priority": t.priority,
                "status": t.status,
                "lab_status": t.lab_status,
                "meta_cluster": t.meta_cluster,
                "bioproject_count": bp_cnt,
                "srr_count": srr_cnt,
                "hint": TASK_SPECS[t.task_type]["hint"],
                "commands": {
                    "claim": f"conjecture-lab net claim --task {t.task_id}",
                    "run": f"conjecture-lab net run --task {t.task_id}",
                    "submit": f"conjecture-lab net submit --task {t.task_id}",
                },
            }
        )
    return {
        "filters": {
            "hardware": hardware_raw,
            "track": track,
            "task_type": task_type,
            "limit": limit,
            "ready_only": ready_only,
        },
        "count": len(items),
        "tasks": items,
    }


def tool_get_conjecture(cfg: AppConfig, args: dict[str, Any]) -> dict[str, Any]:
    if "conjecture_id" not in args or args["conjecture_id"] is None:
        raise ValueError("Missing required parameter: conjecture_id")
    cid = str(args["conjecture_id"]).strip().lstrip("#")
    if not cid:
        raise ValueError("conjecture_id cannot be empty.")

    rec_dict: dict[str, Any] | None = None
    if cfg.paths.db.exists():
        try:
            with LabDB(cfg.paths.db) as db:
                rec = db.get_conjecture(cid)
                if rec:
                    rec_dict = {
                        "id": rec.id,
                        "title": rec.title,
                        "section": rec.section,
                        "status": rec.status,
                        "current_version": rec.current_version,
                        "url": rec.url,
                        "topics": rec.topics,
                        "summary": rec.summary,
                    }
        except Exception:
            rec_dict = None

    opp, _ = _load_opportunity_data(cfg)
    opp_entry = next((e for e in opp.get("entries", []) if str(e.get("id")) == cid), None)

    graph, _ = _load_resonance_data(cfg)
    node = next((n for n in graph.get("nodes", []) if str(n.get("id")) == cid), None)

    if not rec_dict and not opp_entry and not node:
        raise ValueError(f"Conjecture #{cid} not found in local catalog, opportunity map, or resonance graph.")

    detail = _load_cached_detail(cfg, cid)
    bioprojects: list[str] = []
    biosamples: list[str] = []
    srrs: list[str] = []
    assemblies: list[str] = []
    if detail:
        accs = extract_accessions(extract_plain_text(detail))
        bioprojects = sorted({a for a in accs if a.startswith("PRJ")})
        biosamples = sorted({a for a in accs if a.startswith("SAM")})
        srrs = sorted({a for a in accs if a.startswith(("SRR", "ERR", "DRR"))})
        assemblies = sorted({a for a in accs if a.startswith(("GCA_", "GCF_"))})

    neighbors = []
    for e in graph.get("edges", []):
        src, dst = str(e.get("source")), str(e.get("target"))
        if src == cid or dst == cid:
            other = dst if src == cid else src
            neighbors.append(
                {
                    "neighbor_id": other,
                    "cross_section": bool(e.get("cross_section")),
                    "blind_spot": bool(e.get("blind_spot")),
                    "relation_status": e.get("relation_status", ""),
                    "surprise_score": e.get("surprise_score", 0.0),
                    "shared_accessions": e.get("shared_accessions", []),
                    "shared_entities": e.get("shared_entities", []),
                }
            )
    neighbors.sort(key=lambda x: float(x["surprise_score"]), reverse=True)

    meta_clusters = [
        {
            "meta_id": mc.get("meta_id"),
            "sections": mc.get("sections", []),
            "anchors": mc.get("anchors", []),
            "member_ids": mc.get("member_ids", []),
        }
        for mc in graph.get("meta_conjectures", [])
        if cid in [str(m) for m in (mc.get("member_ids") or [])]
    ]

    net_dir = cfg.root / "network"
    tasks = [t for t in load_registry(net_dir / "registry.jsonl") if t.conjecture_id == cid]
    linked_tasks = [
        {
            "task_id": t.task_id,
            "task_type": t.task_type,
            "hardware": t.hardware,
            "status": t.status,
            "points": t.points,
            "priority": t.priority,
            "verified_by": t.verified_by,
        }
        for t in tasks
    ]

    receipts = []
    if (net_dir / "receipts").exists():
        for p, r in load_all_receipts(net_dir / "receipts"):
            if str(r.conjecture_id) == cid:
                receipts.append(
                    {
                        "task_id": r.task_id,
                        "contributor": r.contributor,
                        "kind": r.kind,
                        "verdict": r.verdict,
                        "metrics": r.metrics,
                        "notes": r.notes,
                        "created_at": r.created_at,
                        "path": str(p.relative_to(cfg.root)) if cfg.root in p.parents else str(p),
                    }
                )

    base = rec_dict or {
        "id": cid,
        "title": (opp_entry or node or {}).get("title", ""),
        "section": (opp_entry or node or {}).get("section", ""),
        "url": (opp_entry or node or {}).get("url", f"https://conjectures.claude.com/genome-gazing/{cid}"),
    }
    return {
        "conjecture": base,
        "opportunity": {
            "outcome_status": (opp_entry or {}).get("outcome_status", "UNKNOWN"),
            "outcome_org": (opp_entry or {}).get("outcome_org", ""),
            "opportunity_score": (opp_entry or {}).get("opportunity_score", None),
            "prior": (opp_entry or {}).get("prior", None),
            "bioproject_count": len(bioprojects) if detail else (opp_entry or {}).get("bioproject_count", 0),
            "biosample_count": len(biosamples) if detail else (opp_entry or {}).get("biosample_count", 0),
            "srr_count": (opp_entry or {}).get("srr_count", len(srrs)),
            "assembly_count": (opp_entry or {}).get("assembly_count", len(assemblies)),
            "in_meta_cluster": (opp_entry or {}).get("in_meta_cluster", bool(meta_clusters)),
        },
        "accessions": {
            "bioprojects": bioprojects[:40],
            "biosamples": biosamples[:40],
            "srrs": srrs[:40],
            "assemblies": assemblies[:20],
        },
        "meta_clusters": meta_clusters,
        "resonance_neighbors": neighbors[:10],
        "linked_tasks": linked_tasks,
        "receipts": receipts,
    }


def tool_get_opportunity_map(cfg: AppConfig, args: dict[str, Any]) -> dict[str, Any]:
    status_filter = str(args.get("status", "unclaimed")).strip().upper()
    section_filter = str(args["section"]).strip().lower() if args.get("section") else None
    limit = max(1, min(100, int(args.get("limit", 15))))

    opp, source = _load_opportunity_data(cfg)
    entries = opp.get("entries", [])
    rows = [
        e
        for e in entries
        if (status_filter == "ALL" or str(e.get("outcome_status", "")).upper() == status_filter)
        and (not section_filter or str(e.get("section", "")).lower() == section_filter)
    ]
    rows.sort(key=lambda e: float(e.get("opportunity_score", 0.0)), reverse=True)
    stats = opp.get("stats") or {}
    return {
        "source": source,
        "filters": {"status": status_filter, "section": section_filter, "limit": limit},
        "stats": stats,
        "top_orgs": stats.get("top_orgs", []),
        "count": len(rows[:limit]),
        "targets": rows[:limit],
    }


def tool_search_resonance(cfg: AppConfig, args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip().lower()
    cid = str(args["conjecture_id"]).strip().lstrip("#") if args.get("conjecture_id") is not None else None
    meta_id = str(args["meta_id"]).strip().upper() if args.get("meta_id") else None
    blind_only = bool(args.get("blind_spots_only", False))
    cross_only = bool(args.get("cross_section_only", False))
    limit = max(1, min(100, int(args.get("limit", 15))))

    graph, source = _load_resonance_data(cfg)
    node_title = {str(n.get("id")): str(n.get("title", "")) for n in graph.get("nodes", [])}

    metas = graph.get("meta_conjectures", [])
    matched_metas = []
    meta_member_filter: set[str] | None = None
    for mc in metas:
        mid = str(mc.get("meta_id", "")).upper()
        members = [str(m) for m in (mc.get("member_ids") or [])]
        if meta_id and mid != meta_id:
            continue
        if cid and cid not in members:
            continue
        if query:
            hay = " ".join(
                [
                    mid,
                    " ".join(str(x) for x in (mc.get("anchors") or [])),
                    " ".join(str(x) for x in (mc.get("sections") or [])),
                    " ".join(str(x) for x in (mc.get("bridges") or [])),
                    str(mc.get("prompt_idea", "")),
                    " ".join(node_title.get(m, "") for m in members),
                ]
            ).lower()
            if query not in hay:
                continue
        matched_metas.append(mc)
        if meta_id:
            meta_member_filter = set(members)

    if meta_id and meta_member_filter is None:
        meta_member_filter = set()

    edges = []
    for e in graph.get("edges", []):
        src, dst = str(e.get("source")), str(e.get("target"))
        if blind_only and not e.get("blind_spot"):
            continue
        if cross_only and not e.get("cross_section"):
            continue
        if cid and src != cid and dst != cid:
            continue
        if meta_member_filter is not None and not (src in meta_member_filter and dst in meta_member_filter):
            continue
        if query:
            hay = " ".join(
                [
                    src,
                    dst,
                    node_title.get(src, ""),
                    node_title.get(dst, ""),
                    str(e.get("source_section", "")),
                    str(e.get("target_section", "")),
                    " ".join(str(x) for x in (e.get("shared_entities") or [])),
                    " ".join(str(x) for x in (e.get("shared_accessions") or [])),
                    " ".join(str(x) for x in (e.get("shared_terms") or [])),
                    " ".join(str(x) for x in (e.get("bridges") or [])),
                ]
            ).lower()
            if query not in hay:
                continue
        enriched = dict(e)
        enriched["source_title"] = node_title.get(src, "")
        enriched["target_title"] = node_title.get(dst, "")
        edges.append(enriched)

    edges.sort(key=lambda x: float(x.get("surprise_score", 0.0)), reverse=True)
    return {
        "source": source,
        "stats": graph.get("stats", {}),
        "filters": {
            "query": query or None,
            "conjecture_id": cid,
            "meta_id": meta_id,
            "blind_spots_only": blind_only,
            "cross_section_only": cross_only,
            "limit": limit,
        },
        "matched_edge_count": len(edges),
        "edges": edges[:limit],
        "meta_conjectures": matched_metas[:limit],
    }


def tool_run_offline_audit(cfg: AppConfig, args: dict[str, Any]) -> dict[str, Any]:
    cid_raw = args.get("conjecture_id")
    sample = str(args.get("sample", "fridge")).strip().lower()

    if cid_raw is not None and str(cid_raw).strip():
        cid = str(cid_raw).strip().lstrip("#")
        rec = None
        if cfg.paths.db.exists():
            with LabDB(cfg.paths.db) as db:
                rec = db.get_conjecture(cid)
        if not rec:
            raise ValueError(f"Conjecture #{cid} not found in local DuckDB.")
        detail = _load_cached_detail(cfg, cid)
        inp = conjecture_to_audit_input(rec, detail)
    else:
        if sample != "fridge":
            raise ValueError(f"Unsupported audit sample '{sample}'. Supported: 'fridge'.")
        sample_path = cfg.root / "data" / "samples" / "sample_conjecture_fridge.json"
        if not sample_path.exists():
            raise ValueError(f"Sample file not found: {sample_path}")
        inp = AuditInput.model_validate_json(sample_path.read_text(encoding="utf-8"))

    router = LLMRouter(cfg, mode_override="heuristic")
    report = run_audit(inp, cfg, router, offline=True, reverse_decoy=False)
    b = report.bayesian
    plan = [step.model_dump() for step in (b.falsification_plan[:5] if b else [])]
    return {
        "mode": "offline_heuristic",
        "target_id": report.target_id,
        "title": report.title,
        "verdict": report.verdict.value,
        "overall_score": report.overall_score,
        "outcome_note": report.outcome_note,
        "bayesian": (
            {
                "prior": b.prior,
                "posterior": b.posterior,
                "total_log10_bf": b.total_log10_bf,
                "falsification_plan": plan,
            }
            if b
            else None
        ),
        "gates": [
            {
                "gate": g.gate,
                "name": g.name,
                "status": g.status.value,
                "score": g.score,
                "summary": g.summary,
            }
            for g in report.gates
        ],
        "next_best_action": plan[0] if plan else None,
    }


def tool_analyze_signal(cfg: AppConfig, args: dict[str, Any]) -> dict[str, Any]:
    fasta_text = args.get("fasta_text")
    sample = str(args.get("sample", "alien_8bp")).strip().lower()

    if fasta_text is not None and str(fasta_text).strip():
        seq_id, seq = _parse_fasta_text(str(fasta_text))
        source = "inline_fasta"
    else:
        fname = SAMPLE_FASTA_MAP.get(sample)
        if not fname:
            raise ValueError(f"Unsupported signal sample '{sample}'. Supported: 'alien_8bp', 'phage'.")
        fpath = cfg.root / "data" / "samples" / fname
        if not fpath.exists():
            raise ValueError(f"Sample FASTA not found: {fpath}")
        entries = read_fasta(fpath)
        if not entries:
            raise ValueError(f"Sample FASTA is empty: {fpath}")
        seq_id, seq = entries[0].id, entries[0].sequence
        source = f"sample:{sample}"

    sig = analyze_dna_signal(seq)
    fft = dict(sig.get("fft") or {})
    # Keep spectrum_preview compact for agent context windows
    fft.pop("spectrum_preview", None)
    comp = dict(sig.get("compression_curve") or {})
    comp_summary = {
        "codec": comp.get("codec", "zlib"),
        "n_windows": len(comp.get("points") or []),
        "max_cond_novelty": comp.get("max_cond_novelty", 0.0),
        "min_self_ratio": comp.get("min_self_ratio", 0.0),
        "mean_cond_novelty": comp.get("mean_cond_novelty", 0.0),
        "std_cond_novelty": comp.get("std_cond_novelty", 0.0),
    }
    return {
        "source": source,
        "sequence_id": seq_id,
        "length_bp": sig["length_bp"],
        "lzma_ratio": sig["lzma_ratio"],
        "fft": fft,
        "compression_summary": comp_summary,
        "pr2": sig["pr2"],
        "cgr": sig["cgr"],
        "flags": sig["flags"],
    }


_TOOL_HANDLERS = {
    "get_network_status": tool_get_network_status,
    "list_open_tasks": tool_list_open_tasks,
    "get_conjecture": tool_get_conjecture,
    "get_opportunity_map": tool_get_opportunity_map,
    "search_resonance": tool_search_resonance,
    "run_offline_audit": tool_run_offline_audit,
    "analyze_signal": tool_analyze_signal,
}


def call_tool(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    cfg: AppConfig | None = None,
) -> dict[str, Any]:
    handler = _TOOL_HANDLERS.get(name)
    if handler is None:
        raise KeyError(f"Unknown tool: {name}")
    app_cfg = cfg or load_config()
    return handler(app_cfg, arguments or {})


def _jsonrpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def handle_message(msg: dict[str, Any], *, cfg: AppConfig | None = None) -> dict[str, Any] | None:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return _jsonrpc_error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")

    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    # Notifications carry no id and expect no reply
    if method == "notifications/initialized" or (isinstance(method, str) and method.startswith("notifications/") and msg_id is None):
        return None
    if not isinstance(method, str):
        return _jsonrpc_error(msg_id, -32600, "Invalid Request: missing method")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "conjecture-lab", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOL_DEFINITIONS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments")
        if not isinstance(name, str) or name not in _TOOL_HANDLERS:
            return _jsonrpc_error(msg_id, -32602, f"Unknown tool: {name}")
        if args is not None and not isinstance(args, dict):
            return _jsonrpc_error(msg_id, -32602, "Tool arguments must be a JSON object")
        try:
            payload = call_tool(name, args or {}, cfg=cfg)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                },
            }

    return _jsonrpc_error(msg_id, -32601, f"Method not found: {method}")


def _write_response(out_stream: Any, payload: dict[str, Any], framed: bool) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if framed:
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        out_stream.write(header + encoded)
    else:
        out_stream.write(encoded + b"\n")
    out_stream.flush()


def run_stdio_server(cfg: AppConfig | None = None) -> None:
    """Run JSON-RPC 2.0 MCP server over stdin/stdout (newline-delimited or Content-Length framed)."""
    app_cfg = cfg or load_config()
    in_buf = sys.stdin.buffer
    out_buf = sys.stdout.buffer

    while True:
        line = in_buf.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        framed = False
        raw_body: bytes
        if stripped.lower().startswith(b"content-length:"):
            framed = True
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                _write_response(out_buf, _jsonrpc_error(None, -32700, "Invalid Content-Length header"), framed=True)
                continue
            # Consume remaining headers up to blank line
            while True:
                hline = in_buf.readline()
                if not hline or hline in (b"\r\n", b"\n"):
                    break
            raw_body = in_buf.read(length)
        else:
            raw_body = stripped

        try:
            msg = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            _write_response(out_buf, _jsonrpc_error(None, -32700, f"Parse error: {exc}"), framed=framed)
            continue

        if isinstance(msg, list):
            responses = []
            for item in msg:
                resp = handle_message(item, cfg=app_cfg)
                if resp is not None:
                    responses.append(resp)
            if responses:
                encoded = json.dumps(responses, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                if framed:
                    out_buf.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
                else:
                    out_buf.write(encoded + b"\n")
                out_buf.flush()
            continue

        resp = handle_message(msg, cfg=app_cfg)
        if resp is not None:
            _write_response(out_buf, resp, framed=framed)
